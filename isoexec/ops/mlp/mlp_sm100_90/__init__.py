"""The Blackwell side of the heterogeneous class's ``mlp.act`` (``sm100_90``; twin: ``mlp_sm90_100``).

Recipe: ``ops/mlp/hetero_recipe.py``; kernel: ``mlp_sm90/csrc`` built for sm100 (``ops/mlp/hetero_act``).
Importing this package builds nothing."""

from isoexec.ops.mlp.mlp_sm100_90.spec import ARCH, IMPLS, OP_CLASS, RECIPE_ID, TWIN_OP_CLASS

__all__ = ["ARCH", "IMPLS", "OP_CLASS", "RECIPE_ID", "TWIN_OP_CLASS"]
