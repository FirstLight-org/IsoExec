"""V4.1 low-bit dense projection provider (``linear_fn``): native MXFP8 precision under the Policy 7.4 schedule.
The backward is straight-through: ``dX = dY W_deq``, ``dW = dY^T X`` on the BF16 input, reaching the master as is."""
from __future__ import annotations

import torch

from isoexec.ops.mm.deepseek_fp8_sm100 import ops
from isoexec.ops.mm.deepseek_fp8_sm100.deployment import RELEASE, TP_LEAVES, projection_schedule


def holds_release(holder) -> bool:
    """The holder holds the release's E4M3 ``weight`` and UE8M0 32x32 ``scale``."""
    return holder.weight.dtype == torch.float8_e4m3fn and getattr(holder, "scale", None) is not None


def _derives(holder) -> bool:
    return bool(getattr(holder, "derives_codes", False))


def _shape(holder) -> tuple[int, ...]:
    return tuple(holder.code_shape) if _derives(holder) else tuple(holder.weight.shape)


def _sources(holders):
    return tuple(t for h in holders for t in ((h.weight, h.scale) if holds_release(h) else (h.weight,)))


def _cached_weight(owner, name, holders):
    """The row-stacked FP8 weight of ``holders``, cached per (id, data_ptr, version) of each source tensor."""
    from isoexec.ops.attention.deepseek_v41_cache_sm100.ops import _cache

    if any(_derives(h) for h in holders):
        # codes derived on use live for this call only
        with torch.no_grad():
            parts = [ops.Fp8Weight.from_release(h.codes(), h.scale) if holds_release(h)
                     else ops.Fp8Weight.from_master(h.weight) for h in holders]
        return parts[0] if len(parts) == 1 else ops.Fp8Weight.cat_rows(parts)

    def make():
        parts = [ops.Fp8Weight.from_release(h.weight, h.scale) if holds_release(h)
                 else ops.Fp8Weight.from_master(h.weight) for h in holders]
        w = parts[0] if len(parts) == 1 else ops.Fp8Weight.cat_rows(parts)
        return (w.codes, w.block_scale, w.row_scales)
    return ops.Fp8Weight(*_cache(owner).get(name, _sources(holders), make))


def master(holder):
    """The parameter a weight gradient reaches: a release holder's BF16 master (None on an engine), else the weight."""
    return getattr(holder, "master", None) if holds_release(holder) else holder.weight


def _tracked(x, *weights):
    return torch.is_grad_enabled() and (x.requires_grad or any(w is not None and w.requires_grad for w in weights))


def _project(x, w, segments, fp32_root):
    if segments is None:
        return ops.project(x, w, 1, rule="fi")
    return ops.project(x, w, segments, rule="dg", out_dtype=torch.float32 if fp32_root else torch.bfloat16)


class _Fp8LinearFn(torch.autograd.Function):
    """``ops.project`` with the straight-through backward; dgrad multiplies by ``w_deq``, ``dW`` goes to ``master``."""

    @staticmethod
    def forward(ctx, x, master, w_deq, w, segments, fp32_root):
        ctx.save_for_backward(x, w_deq)
        ctx.master_dtype = None if master is None else master.dtype
        return _project(x, w, segments, fp32_root)

    @staticmethod
    def backward(ctx, dy):
        from isoexec.ops.attention.deepseek_v41_cache_sm100.ops import mm_grads
        x, w_deq = ctx.saved_tensors
        need_dx, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        k = x.shape[-1]
        dx2, dw = mm_grads(dy.reshape(-1, w_deq.shape[0]), x.reshape(-1, k), w_deq, need_da=need_dx, need_dw=need_dw)
        dx = None if dx2 is None else dx2.to(x.dtype).view(x.shape)
        return dx, (None if dw is None else dw.to(ctx.master_dtype)), None, None, None, None


class _SteValues(torch.autograd.Function):
    """Forward ``values`` (the exact decode); the gradient reaches ``master`` unchanged."""

    @staticmethod
    def forward(ctx, master, values):
        ctx.master_dtype = master.dtype
        return values.view_as(values)

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.master_dtype), None


def _wo_b_segments(w, leaves):
    tp = TP_LEAVES // max(int(leaves), 1)
    if leaves * tp != TP_LEAVES:
        raise ValueError(f"wo_b: {leaves} leaves is not a TP share of the declared {TP_LEAVES} segments")
    projection_schedule(RELEASE, "attn.wo_b", w.n, w.k * tp)
    return int(leaves)


class Fp8Linear:
    """``linear_fn`` / ``dequant_fn`` of the V4.1 low-bit recipe."""

    implementation = "isoexec_mxfp8_policy_7_4"
    grouped_deepgemm = True          # wo_a on DeepGEMM's grouped einsum
    supports_leaf_tree = True        # wo_b: the declared d_max = 8 segments
    release_codes = True

    def __call__(self, holder, x, *, leaves=None, fp32_root=False):
        w = _cached_weight(holder, "mxfp8", [holder])
        segments = None if leaves is None else _wo_b_segments(w, leaves)
        m = master(holder)
        if _tracked(x, m):
            return _Fp8LinearFn.apply(x, m, self._values(holder).detach(), w, segments, bool(fp32_root))
        return _project(x, w, segments, fp32_root)

    def codes(self, holder, codes, scales, *, leaves, fp32_root=False):
        """``wo_b`` on wo_a's MXFP8 output as produced, without requantizing; == ``self`` on its decode, bit for bit."""
        if _tracked(codes, master(holder)):
            raise NotImplementedError("wo_b on wo_a's codes is forward only; under autograd the composition hands "
                                      "the linear wo_a's decoded output (ops.attention_lowbit)")
        w = _cached_weight(holder, "mxfp8", [holder])
        segments = _wo_b_segments(w, leaves)
        return ops.project_codes(codes, scales, w, segments,
                                 out_dtype=torch.float32 if fp32_root else torch.bfloat16)

    def dequant_fn(self, holder):
        """The weight's exact BF16 values; under autograd the master gets their gradient unchanged."""
        values = self._values(holder)
        m = master(holder)
        if values is not m and m is not None and torch.is_grad_enabled() and m.requires_grad:
            return _SteValues.apply(m, values)
        return values

    @staticmethod
    def _values(holder):
        """The holder's BF16 values, decoded per call and never cached."""
        if not holds_release(holder):
            return holder.weight
        if _derives(holder):
            return holder.values()
        with torch.no_grad():
            return ops.decode_release(holder.weight, holder.scale)

    def packs(self, holders) -> bool:
        """Whether the members can run as one projection: modules of one K, whole 32-row blocks but the last."""
        return (all(isinstance(h, torch.nn.Module) for h in holders)
                and all(_shape(h)[0] % 32 == 0 for h in holders[:-1])
                and len({_shape(h)[1] for h in holders}) == 1
                and len({holds_release(h) for h in holders}) == 1)

    def packed(self, holders, x):
        """``tuple(self(h, x) for h in holders)`` in one launch; each output column is its own chain over K."""
        if _tracked(x, *(master(h) for h in holders)) or not self.packs(holders):
            return tuple(self(h, x) for h in holders)
        w = _cached_weight(holders[0], "mxfp8_packed", list(holders))
        return ops.project(x, w, 1, rule="fi").split([_shape(h)[0] for h in holders], dim=-1)


__all__ = ["Fp8Linear", "holds_release", "master"]
