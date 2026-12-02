"""What this package owns: the Hopper build of ``hetero_rms_lanes32_v1``. The declarations are the recipe module's
(one ImplSpec per op for both sides: impl ids and versions are arch-neutral)."""

from __future__ import annotations

from isoexec.ops.norms import hetero_recipe as recipe

ARCH = "sm90"
OP_CLASS = "sm90_100"
TWIN_OP_CLASS = "sm100_90"

RECIPE_ID = recipe.RECIPE_ID
RECIPE_VERSION = recipe.VERSION
RMS_IMPL, ADD_RMS_IMPL, GATED_IMPL = recipe.RMS_IMPL, recipe.ADD_RMS_IMPL, recipe.GATED_IMPL
TWIN_CLASS = recipe.TWIN_CLASS
OPS = (*recipe.RMS_STAGES, "norms.gated_out")

#: The same tuple object on both sides.
IMPLS = recipe.IMPLS
