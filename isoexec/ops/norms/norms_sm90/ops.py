"""SM90 norm APIs backed by graph-capturable C++ forward/autograd entry points without device synchronization.
Operands are bf16 with unit normalized stride, weights bf16/fp32; the widths are the built kernels' (RMS_WIDTHS, GATED_WIDTHS).
Residual-add norm first rounds x+residual to bf16; gated norm accepts [T,hv,N] and returns [T,hv*N]."""

from __future__ import annotations

# The recipe version is DECLARED in spec.py and imported here, never restated. The import runs in
# this direction because spec.py must stay import-light -- reading op metadata may not load a
# kernel -- so it cannot import this module, while this module already depends on the package.
from isoexec.ops.norms.norms_sm90._extension import extension
from isoexec.ops.norms.norms_sm90.spec import GATED_RECIPE_VERSION, RECIPE_VERSION


#: Widths with an instantiated forward AND backward kernel, per op (mirrors ``csrc/launch_fwd.cu``
#: FWD_WIDTHS / GATED_WIDTHS and ``csrc/launch_bwd.cu`` BWD_WIDTHS / GATED_BWD_WIDTHS without building
#: anything; ``tests/test_widths_built_cpu.py`` reads the tables, ``tests/test_widths_built_gpu.py`` launches
#: every width of the recipe's domain). The recipe itself has a fold for every N % 256 == 0 and 128 / 384
#: (``schedule.supported``); a width outside these sets is refused at resolve time rather than at the first
#: launch.
RMS_WIDTHS: frozenset[int] = frozenset((128, 256, 384, 512, 768, 1024, 2048, 4096, 5120, 6144, 8192))
GATED_WIDTHS: frozenset[int] = frozenset((128, 384, 512))


def supported_width(n: int) -> bool:
    """RMSNorm / add + RMSNorm widths this build serves (forward and backward)."""
    return int(n) in RMS_WIDTHS


def gated_supported_width(n: int) -> bool:
    """Gated out-norm widths this build serves (forward and backward)."""
    return int(n) in GATED_WIDTHS


def rms_norm(x, weight, eps: float, zero_centered: bool):
    return extension().rms_norm(x, weight, eps, zero_centered)


def add_rms_norm(x, residual, weight, eps: float, zero_centered: bool):
    return extension().add_rms_norm(x, residual, weight, eps, zero_centered)


class _AddRMSNorm:
    """Autograd for the fused residual join + RMSNorm whose backward is the UNFUSED program's backward.

    The C++ ``AddRMSNormFn`` folds the incoming residual gradient into the norm-backward kernel (one fp32
    add before the bf16 round). The unfused program rounds the norm's input gradient to bf16 first and
    autograd then adds the residual gradient in bf16. Those can differ in the last bit, so the trainer
    path uses this function instead: forward = the fused kernel, backward = ``raw_rms_bwd`` (the same
    kernel ``RMSNormFn`` runs, same bands) with its round-then-add epilogue, which performs the bf16
    accumulation autograd would do inside the same kernel (no separate add pass).
    """

    _fn = None

    @classmethod
    def get(cls):
        if cls._fn is None:
            import torch

            class Fn(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x, residual, weight, eps, zero_centered):
                    out, h, rstd = extension().raw_rms_fwd(x, residual, weight, eps, zero_centered)
                    # An unconsumed output must reach backward as None, not as zeros: dx + 0 would turn
                    # a -0 gradient into +0, which the unfused program never does.
                    ctx.set_materialize_grads(False)
                    ctx.save_for_backward(h, weight, rstd)
                    ctx.zero_centered = zero_centered
                    return out, h

                @staticmethod
                def backward(ctx, dy, dh):
                    h, weight, rstd = ctx.saved_tensors
                    dw = None
                    if dy is not None:
                        # dres_after_round: the kernel rounds dx to bf16 and then adds dh in fp32 with one
                        # bf16 round -- autograd's bf16 ``dx + dh`` bit for bit, without the extra pass.
                        fold = dh is not None and dh.dtype == h.dtype and dh.shape == h.shape and dh.stride(-1) == 1
                        dx, dw = extension().raw_rms_bwd(dy, h, rstd, weight, dh if fold else None,
                                                         ctx.zero_centered, 0, fold)
                        dsum = dx if (dh is None or fold) else dx + dh
                    else:
                        dsum = dh
                    if dsum is None:
                        return None, None, None, None, None
                    # raw_rms_bwd reads the weight as the forward did (its normalized [N] copy) and returns dw
                    # as [N]; hand it back in the weight's own shape.
                    if dw is not None and ctx.needs_input_grad[2]:
                        dw = dw.view(weight.shape)
                    return dsum, dsum, (dw if ctx.needs_input_grad[2] else None), None, None

            cls._fn = Fn
        return cls._fn


def add_rms_norm_fused(x, residual, weight, eps: float, zero_centered: bool):
    """``(rms(residual + x), residual + x)`` with one kernel; bit-identical to the unfused pair.

    Returns ``(y, h)``. Falls back to the unfused statement (``residual + x`` then ``rms_norm``) for
    operands outside the fused kernel's domain, which is the same program, so the result never depends
    on which branch ran.
    """
    import torch

    if not (
        isinstance(x, torch.Tensor) and isinstance(residual, torch.Tensor)
        and x.dtype == torch.bfloat16 and residual.dtype == torch.bfloat16
        and x.shape == residual.shape and x.is_cuda and residual.is_cuda and x.device == residual.device
        and x.dim() >= 1 and supported_width(int(x.shape[-1]))
    ):
        h = residual + x
        return rms_norm(h, weight, eps, zero_centered), h
    if torch.is_grad_enabled() and (x.requires_grad or residual.requires_grad or weight.requires_grad):
        return _AddRMSNorm.get().apply(x, residual, weight, eps, zero_centered)
    return extension().add_rms_norm(x, residual, weight, eps, zero_centered)


def gated_rms_norm(x, z, weight, eps: float, zero_centered: bool = True):
    return extension().gated_rms_norm(x, z, weight, eps, zero_centered)


def recipe(n: int):
    """``(fwd_lanes, fwd_leaves_per_lane, bwd_lanes, bwd_chunks)`` for width ``n``; the first two are the RMS
    recipe's (``reference_v2.lanes``)."""
    return extension().recipe(n)


__all__ = ["GATED_RECIPE_VERSION", "GATED_WIDTHS", "RECIPE_VERSION", "RMS_WIDTHS", "add_rms_norm", "add_rms_norm_fused",
           "gated_rms_norm", "gated_supported_width", "recipe", "rms_norm", "supported_width"]
