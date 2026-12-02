"""One side of the class's log-softmax: ``logprobs_sm90/csrc`` built for that side's device (two extensions, as
in the family: the leaf / merge kernels and the vocab-parallel sampling head), behind private instances of
``logprobs_sm90``'s own ``ops`` and ``integration`` modules (``_hetero_source.rebind``)."""

from __future__ import annotations

from functools import lru_cache

from isoexec.ops import _hetero_source as hs
from isoexec.ops.logprobs import hetero_recipe as recipe


class Side:
    IMPL = recipe.IMPL_ID

    def __init__(self, arch: str):
        self.arch = arch
        self._ext = self._shard = None
        self._ready = self._shard_ready = False
        self.ops = hs.rebind("isoexec.ops.logprobs.logprobs_sm90.ops", f"{__package__}._ops_{arch}",
                             extension=self.ext, shard_extension=self.shard_ext, RECIPE_VERSION=recipe.VERSION)
        self.integration = hs.rebind("isoexec.ops.logprobs.logprobs_sm90.integration",
                                     f"{__package__}._integration_{arch}", ops=self.ops, IMPL=recipe.IMPL_ID)

    def build(self):
        if self._ext is None:
            self._ext = hs.build("logprobs", self.arch, recipe.CSRC, recipe.SOURCES, digest=recipe.source_digest(),
                                 include_cccl=True, extra_cuda_flags=recipe.EXTRA_CUDA_FLAGS)
        return self._ext

    def build_shard(self):
        if self._shard is None:
            self._shard = hs.build("logprobs_shard", self.arch, recipe.CSRC, recipe.SHARD_SOURCES,
                                   digest=recipe.source_digest(), include_cccl=True,
                                   extra_cuda_flags=recipe.EXTRA_CUDA_FLAGS)
        return self._shard

    def _require(self):
        hs.require_device(self.arch, f"logprobs_{'sm90_100' if self.arch == 'sm90' else 'sm100_90'}")

    def ext(self):
        """For RUNNING: the device arch is checked once, on the first use; from then on the rebound binding
        reads the loaded extension without a Python frame."""
        if not self._ready:
            self._require()
            self.build()
            self.ops.extension = hs.constant(self._ext)
            self._ready = True
        return self._ext

    def shard_ext(self):
        if not self._shard_ready:
            self._require()
            self.build_shard()
            self.ops.shard_extension = hs.constant(self._shard)
            self._shard_ready = True
        return self._shard


@lru_cache(None)
def side(arch: str) -> Side:
    if arch not in ("sm90", "sm100"):
        raise ValueError(f"the heterogeneous class has a side for sm90 and sm100, not {arch!r}")
    return Side(arch)


__all__ = ["Side", "side"]
