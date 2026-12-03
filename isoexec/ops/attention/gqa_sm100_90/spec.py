"""What this package owns: the Blackwell kernels of ``hetero_attn_segtree_v2``. The declarations are the recipe
module's (one tuple for both sides: impl ids and version are arch-neutral)."""

from __future__ import annotations

from isoexec.ops.attention import hetero_recipe as recipe

ARCH = "sm100"
OP_CLASS = "sm100_90"
TWIN_OP_CLASS = "sm90_100"

RECIPE_ID = recipe.RECIPE_ID
TRAINER_IMPL = recipe.TRAINER_IMPL
PAGED_IMPL = recipe.PAGED_IMPL
RECIPE_VERSION = recipe.VERSION
TWIN_CLASS = recipe.TWIN_CLASS
HEAD_DIMS = recipe.HEAD_DIMS
#: upstream's span: a test binding only (``recipe.bound_span``). What the kernels are handed:
SEG_KEYS = recipe.SEG_KEYS
#: the schedule policy's span at the class's one specification (the SAME function object on both sides: nothing
#: here may depend on this side's device)
segment_span = recipe.segment_span
schedule = recipe.schedule
LONGEST_CONTEXT = recipe.LONGEST_CONTEXT
MODEL_KV_HEADS = recipe.MODEL_KV_HEADS
TARGET_BATCH = recipe.TARGET_BATCH

#: The same tuple object on both sides.
IMPLS = recipe.IMPLS
