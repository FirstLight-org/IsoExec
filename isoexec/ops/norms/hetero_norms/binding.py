"""One side of the class's norms: ``norms_sm90/csrc`` built for that side's device, behind ``norms_sm90``'s own
torch binding (operand checks, the autograd wrappers) instantiated on that build (``_hetero_source.rebind``)."""

from __future__ import annotations

from functools import lru_cache

from isoexec.ops import _hetero_source as hs
from isoexec.ops.norms import hetero_recipe as recipe


class Side:
    """``arch`` is the device arch tag (``sm90`` / ``sm100``). Constructing a side builds nothing."""

    RMS_IMPL, ADD_RMS_IMPL, GATED_IMPL = recipe.RMS_IMPL, recipe.ADD_RMS_IMPL, recipe.GATED_IMPL

    def __init__(self, arch: str):
        self.arch = arch
        self._ext, self._ready = None, False
        #: ``norms_sm90/ops.py`` on this side's extension: rms_norm, add_rms_norm_fused, gated_rms_norm, ...
        self.ops = hs.rebind("isoexec.ops.norms.norms_sm90.ops", f"{__package__}._ops_{arch}",
                             extension=self.ext, RECIPE_VERSION=recipe.VERSION)

    def build(self):
        """Compile and load this side's extension (no GPU needed)."""
        if self._ext is None:
            self._ext = hs.build("norms", self.arch, recipe.CSRC, recipe.SOURCES, digest=recipe.source_digest(),
                                 extra_cuda_flags=recipe.EXTRA_CUDA_FLAGS)
        return self._ext

    def ext(self):
        """The extension, for RUNNING: refuses the other generation's device (checked once, on the first use;
        from then on the rebound binding reads the loaded extension without a Python frame)."""
        if not self._ready:
            hs.require_device(self.arch, f"norms_{'sm90_100' if self.arch == 'sm90' else 'sm100_90'}")
            self.build()
            self.ops.extension = hs.constant(self._ext)
            self._ready = True
        return self._ext

    # ---- the callables ``ops/norms/resolve.py`` binds (signatures of ``norms_sm90/integration.py``)
    # Each factory closes over the module function itself, as ``norms_sm90/integration.py`` does: the same
    # number of Python frames per call as the family's bound callable.
    def rms(self, zero_centered: bool):
        """``fn(x, w, eps) -> y``."""
        rms_norm = self.ops.rms_norm

        def fn(x, w, eps):
            return rms_norm(x, w, eps, zero_centered)

        return fn

    def add_rms(self, zero_centered: bool):
        """``fn(x, residual, w, eps) -> (y, h)``; ``h = rn_bf16(residual + x)`` is the stored stream."""
        add_rms_norm_fused = self.ops.add_rms_norm_fused

        def fn(x, residual, w, eps):
            return add_rms_norm_fused(x, residual, w, eps, zero_centered)

        return fn

    def gated(self, zero_centered: bool = True):
        """``fn(x [T, hv, dv], z [T, hv, dv], w, eps) -> [T, hv * dv]``."""
        gated_rms_norm = self.ops.gated_rms_norm

        def fn(x, z, w, eps):
            return gated_rms_norm(x, z, w, eps, zero_centered)

        return fn


@lru_cache(None)
def side(arch: str) -> Side:
    if arch not in ("sm90", "sm100"):
        raise ValueError(f"the heterogeneous class has a side for sm90 and sm100, not {arch!r}")
    return Side(arch)


__all__ = ["Side", "side"]
