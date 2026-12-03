"""What this package owns: the Hopper build of ``hetero_conv_v1`` (``conv.short``). The declaration is the recipe
module's (one tuple for both sides)."""

from __future__ import annotations

from isoexec.ops.gdn import hetero_recipe_conv as recipe

ARCH = "sm90"
OP_CLASS = "sm90_100"
TWIN_OP_CLASS = "sm100_90"

RECIPE_ID = recipe.RECIPE_ID
IMPL_ID = recipe.IMPL_ID
RECIPE_VERSION = recipe.VERSION
TWIN_CLASS = recipe.TWIN_CLASS
WIDTH = recipe.WIDTH
OPS = recipe.OPS

#: The same tuple object on both sides.
IMPLS = recipe.IMPLS
