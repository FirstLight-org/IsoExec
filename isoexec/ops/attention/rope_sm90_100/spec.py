"""Import-light declaration of ``rope_sm90_100``: the arch-neutral recipe's, verbatim."""

from __future__ import annotations

from isoexec.ops.attention import hetero_recipe_rope as recipe

ARCH = "sm90"
OP_CLASS = "sm90_100"
TWIN_OP_CLASS = "sm100_90"
RECIPE_ID = recipe.RECIPE_ID
RECIPE_VERSION = recipe.VERSION
ROPE_IMPL = recipe.ROPE_IMPL
QK_IMPL = recipe.QK_IMPL
TWIN_CLASS = recipe.TWIN_CLASS
IMPLS = recipe.IMPLS

__all__ = ["ARCH", "IMPLS", "OP_CLASS", "QK_IMPL", "RECIPE_ID", "RECIPE_VERSION", "ROPE_IMPL", "TWIN_CLASS",
           "TWIN_OP_CLASS"]
