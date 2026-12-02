"""Import-light declaration of ``mlp_sm90_100``: the arch-neutral recipe's, verbatim."""

from __future__ import annotations

from isoexec.ops.mlp import hetero_recipe as recipe

ARCH = "sm90"
OP_CLASS = "sm90_100"
TWIN_OP_CLASS = "sm100_90"
RECIPE_ID = recipe.RECIPE_ID
RECIPE_VERSION = recipe.VERSION
ACT_IMPL = recipe.IMPL_ID
TWIN_CLASS = recipe.TWIN_CLASS
IMPLS = recipe.IMPLS

__all__ = ["ACT_IMPL", "ARCH", "IMPLS", "OP_CLASS", "RECIPE_ID", "RECIPE_VERSION", "TWIN_CLASS", "TWIN_OP_CLASS"]
