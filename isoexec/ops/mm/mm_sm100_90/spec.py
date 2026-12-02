"""What this package owns: the Blackwell kernels of ``hetero_gemm_segtree_v1``. The declaration itself is the
recipe module's (one ImplSpec for both sides: the impl id and version are arch-neutral)."""

from __future__ import annotations

from isoexec.ops.mm import hetero_recipe as recipe

ARCH = "sm100"
OP_CLASS = "sm100_90"
TWIN_OP_CLASS = "sm90_100"

RECIPE_ID = recipe.RECIPE_ID
IMPL_ID = recipe.IMPL_ID
IMPL_VERSION = recipe.VERSION
TWIN_CLASS = recipe.TWIN_CLASS
OPS = ("mm",)

#: The same tuple object on both sides.
IMPLS = recipe.IMPLS
