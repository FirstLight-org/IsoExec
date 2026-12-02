"""Import-light declaration of ``logprobs_sm100_90``: the arch-neutral recipe's, verbatim."""

from __future__ import annotations

from isoexec.ops.logprobs import hetero_recipe as recipe

ARCH = "sm100"
OP_CLASS = "sm100_90"
TWIN_OP_CLASS = "sm90_100"
RECIPE_ID = recipe.RECIPE_ID
RECIPE_VERSION = recipe.VERSION
IMPL = recipe.IMPL_ID
SHARD_SAMPLE_IMPL = recipe.SHARD_SAMPLE_IMPL
TWIN_CLASS = recipe.TWIN_CLASS
LEAVES = recipe.VOCAB_SHARDS
STRIP = recipe.STRIP
LANES = recipe.LANES
ACCUM = "fp32"
IMPLS = recipe.IMPLS

__all__ = ["ACCUM", "ARCH", "IMPL", "IMPLS", "LANES", "LEAVES", "OP_CLASS", "RECIPE_ID", "RECIPE_VERSION",
           "SHARD_SAMPLE_IMPL", "STRIP", "TWIN_CLASS", "TWIN_OP_CLASS"]
