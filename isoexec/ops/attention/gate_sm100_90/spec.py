"""Import-light declaration of ``gate_sm100_90``: the arch-neutral recipe's, verbatim."""

from __future__ import annotations

from isoexec.ops.attention import hetero_recipe_gate as recipe

ARCH = "sm100"
OP_CLASS = "sm100_90"
TWIN_OP_CLASS = "sm90_100"
RECIPE_ID = recipe.RECIPE_ID
RECIPE_VERSION = recipe.VERSION
GATE_IMPL = recipe.IMPL_ID
TWIN_CLASS = recipe.TWIN_CLASS
IMPLS = recipe.IMPLS

__all__ = ["ARCH", "GATE_IMPL", "IMPLS", "OP_CLASS", "RECIPE_ID", "RECIPE_VERSION", "TWIN_CLASS", "TWIN_OP_CLASS"]
