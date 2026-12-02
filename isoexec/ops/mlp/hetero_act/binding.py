"""One side of the class's ``mlp.act``: ``mlp_sm90/csrc`` built for that side's device, behind ``mlp_sm90``'s own
torch binding instantiated on that build (``_hetero_source.rebind``)."""

from __future__ import annotations

from functools import lru_cache

from isoexec.ops import _hetero_source as hs
from isoexec.ops.mlp import hetero_recipe as recipe


class Side:
    def __init__(self, arch: str):
        self.arch = arch
        self._ext, self._ready = None, False
        self.ops = hs.rebind("isoexec.ops.mlp.mlp_sm90.ops", f"{__package__}._ops_{arch}", extension=self.ext)
        #: ``fn(g, u)``: what ``ops/mlp/resolve.py`` binds under the class
        self.silu_mul = self._entry()

    def build(self):
        if self._ext is None:
            self._ext = hs.build("mlp_act", self.arch, recipe.CSRC, recipe.SOURCES, digest=recipe.source_digest())
        return self._ext

    def ext(self):
        """For RUNNING: refuses the other generation's device (checked once, on the first use)."""
        if not self._ready:
            hs.require_device(self.arch, f"mlp_{'sm90_100' if self.arch == 'sm90' else 'sm100_90'}")
            self.build()
            self.ops.extension = hs.constant(self._ext)
            self._ready = True
        return self._ext

    def _entry(self):
        """The bound ``mlp.act``: ``silu(g) * (u + 0.0)``, bf16 CUDA operands of one shape (views allowed).

        One Python frame per call, like the family's entry point (decode calls are host-bound: a second operand
        check and two more frames cost 12% at [64, 17408]). The dispatch below is ``mlp_sm90.ops.silu_mul_fused``'s
        with one difference: operands outside the kernel's domain run the eager statement there, which is ATen's
        program, not the class's source, so the class refuses them instead. The kernel is looked up on the first
        call (binding a side builds nothing and needs no device)."""
        import torch

        ops, kernel = self.ops, []
        in_domain, autograd, grad_enabled = ops._in_domain, ops._SiluMul, torch.is_grad_enabled

        def silu_mul(g, u):
            if not in_domain(g, u):
                raise ValueError("mlp.act of the heterogeneous class takes bf16 CUDA operands of one shape on one device; "
                                 f"got {g.dtype}{tuple(g.shape)} / {u.dtype}{tuple(u.shape)}")
            if grad_enabled() and (g.requires_grad or u.requires_grad):
                return autograd.apply(g, u)
            if not kernel:
                kernel.append(self.ext().silu_mul)
            return kernel[0](g, u)

        return silu_mul


@lru_cache(None)
def side(arch: str) -> Side:
    if arch not in ("sm90", "sm100"):
        raise ValueError(f"the heterogeneous class has a side for sm90 and sm100, not {arch!r}")
    return Side(arch)


__all__ = ["Side", "side"]
