"""One side of the class's ``mlp.act``: ``mlp_sm90/csrc`` built for that side's device, behind ``mlp_sm90``'s own
torch binding instantiated on that build (``_hetero_source.rebind``)."""

from __future__ import annotations

from functools import lru_cache

from isoexec.ops import _hetero_source as hs
from isoexec.ops.mlp import hetero_recipe as recipe


class Side:
    def __init__(self, arch: str):
        self.arch = arch
        self._ext = None
        self.ops = hs.rebind("isoexec.ops.mlp.mlp_sm90.ops", f"{__package__}._ops_{arch}", extension=self.ext)

    def build(self):
        if self._ext is None:
            self._ext = hs.build("mlp_act", self.arch, recipe.CSRC, recipe.SOURCES, digest=recipe.source_digest())
        return self._ext

    def ext(self):
        if self._ext is None:
            hs.require_device(self.arch, f"mlp_{'sm90_100' if self.arch == 'sm90' else 'sm100_90'}")
            self.build()
        return self._ext

    def silu_mul(self, g, u):
        """The bound ``mlp.act``: ``silu(g) * (u + 0.0)``, bf16 CUDA operands of one shape (views allowed).

        The family binding runs the eager statement for operands outside the kernel's domain; that is ATen's
        program, not the class's source, so the class refuses them instead."""
        if not self.ops._in_domain(g, u):
            raise ValueError("mlp.act of the heterogeneous class takes bf16 CUDA operands of one shape on one device; "
                             f"got {g.dtype}{tuple(g.shape)} / {u.dtype}{tuple(u.shape)}")
        return self.ops.silu_mul_fused(g, u)


@lru_cache(None)
def side(arch: str) -> Side:
    if arch not in ("sm90", "sm100"):
        raise ValueError(f"the heterogeneous class has a side for sm90 and sm100, not {arch!r}")
    return Side(arch)


__all__ = ["Side", "side"]
