"""The engine's vocab-parallel sampling head on the class kernels (``ops.shard_sample``): its logprob is
this recipe's ``full_logprobs(...)[row, token]``; its token is the class's draw recipe
(``ops/logprobs/hetero_recipe_draw.py``). The B200 engine serves it under ``sm100_90`` (``vllm_patches``)."""

from __future__ import annotations

from isoexec.ops.logprobs.hetero_logprobs.binding import side
from isoexec.ops.logprobs.logprobs_sm100_90.spec import ARCH


def shard_sample(*args, **kwargs):
    return side(ARCH).ops.shard_sample(*args, **kwargs)


def build():
    """Compile and load the head's extension now (the engine calls this at model init, not mid-step)."""
    return side(ARCH).shard_ext()


__all__ = ["build", "shard_sample"]
