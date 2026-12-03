"""What this package owns: the Blackwell build of ``hetero_conv_v1`` (``conv.short``). The declaration is the recipe
module's (one tuple for both sides)."""

from __future__ import annotations

from isoexec.ops.gdn import hetero_recipe_conv as recipe

ARCH = "sm100"
OP_CLASS = "sm100_90"
TWIN_OP_CLASS = "sm90_100"

RECIPE_ID = recipe.RECIPE_ID
IMPL_ID = recipe.IMPL_ID
RECIPE_VERSION = recipe.VERSION
TWIN_CLASS = recipe.TWIN_CLASS
WIDTH = recipe.WIDTH
OPS = recipe.OPS

#: The same tuple object on both sides.
IMPLS = recipe.IMPLS
