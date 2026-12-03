"""One side of the class's log-softmax: ``logprobs_sm90/csrc`` built for that side's device (two extensions, as
in the family: the leaf / merge kernels and the vocab-parallel sampling head), behind private instances of
``logprobs_sm90``'s own ``ops`` and ``integration`` modules (``_hetero_source.rebind``); and the class's draw kernel
(``csrc/draw.cu``, recipe ``hetero_recipe_draw``) built for the same device."""

from __future__ import annotations

from functools import lru_cache

from isoexec.ops import _hetero_source as hs
from isoexec.ops.logprobs import hetero_recipe as recipe
from isoexec.ops.logprobs import hetero_recipe_draw as draw_recipe


class Side:
    IMPL = recipe.IMPL_ID

    def __init__(self, arch: str):
        self.arch = arch
        self._ext = self._shard = self._draw = None
        self._ready = self._shard_ready = self._draw_ready = False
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

    def build_draw(self):
        if self._draw is None:
            self._draw = hs.build("logprobs_draw", self.arch, draw_recipe.DRAW_CSRC, draw_recipe.DRAW_SOURCES,
                                  digest=draw_recipe.digest(), include_cccl=True,
                                  extra_cuda_flags=recipe.EXTRA_CUDA_FLAGS)
        return self._draw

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

    def draw_ext(self):
        if not self._draw_ready:
            self._require()
            self.build_draw()
            self._draw_ready = True
        return self._draw

    def topkp_draw(self, logits, req_of_row, req_temperature, req_top_k, req_top_p, req_seed, row_pos, nan_col: int,
                   select: bool | None = None):
        """The draw recipe's token of every row of ``logits`` ([rows, V] bf16, or fp32 holding bf16 values;
        contiguous along V): per-request temperature (fp32), top_k (int32, V = off), top_p (fp32, 1 = off) and seed
        (int64) indexed by ``req_of_row`` (int32, -1 = padding), the row's position (int64). int64 [rows].

        ``select``: whether some row has top-k or top-p at t > 0 (the launch then carries the selection storage); a
        launch told False draws no such row (its token is -1). None: read from the device tensors (synchronizes)."""
        import torch

        rows, V = logits.shape
        if select is None:
            r = req_of_row[:rows].long()
            rr = r.clamp(min=0)
            k = req_top_k[rr]
            select = bool(((r >= 0) & (req_temperature[rr] != 0)
                           & (((k > 0) & (k < V)) | (req_top_p[rr] < 1))).any())
        out = torch.empty(rows, dtype=torch.int64, device=logits.device)
        self.draw_ext().topkp_draw(logits, req_of_row, req_temperature, req_top_k, req_top_p, req_seed, row_pos,
                                   int(nan_col), bool(select), out)
        return out


@lru_cache(None)
def side(arch: str) -> Side:
    if arch not in ("sm90", "sm100"):
        raise ValueError(f"the heterogeneous class has a side for sm90 and sm100, not {arch!r}")
    return Side(arch)


__all__ = ["Side", "side"]
