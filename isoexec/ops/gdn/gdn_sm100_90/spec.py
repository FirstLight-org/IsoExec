"""What this package owns: the Blackwell build of ``hetero_gdn_cpr_v1`` (``gdn.core`` with the l2 norm and the gates).
The declarations are the recipe module's (one tuple for both sides: the impl id and version are arch-neutral)."""

from __future__ import annotations

from isoexec.ops.gdn import hetero_recipe as recipe

ARCH = "sm100"
OP_CLASS = "sm100_90"
TWIN_OP_CLASS = "sm90_100"

RECIPE_ID = recipe.RECIPE_ID
IMPL_ID = recipe.IMPL_ID
RECIPE_VERSION = recipe.VERSION
TWIN_CLASS = recipe.TWIN_CLASS
#: The chunk is the recipe's block (``schedule_policy.no_merge``), anchored at absolute position 0.
CHUNK = recipe.BLOCK
OPS = recipe.OPS

#: The same tuple object on both sides.
IMPLS = recipe.IMPLS
