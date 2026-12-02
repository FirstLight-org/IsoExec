"""Blackwell side of the heterogeneous op class's norms (recipe ``hetero_rms_lanes32_v1``; twin: ``norms_sm90_100``).

RMSNorm, fused residual join + RMSNorm and the GDN gated output norm: ``norms_sm90/csrc`` compiled for
sm_100a under the class profile (``ops/norms/hetero_norms/binding.py``). The recipe, its schedule and its digest
live in ``ops/norms/hetero_recipe.py``, which both sides bind. Importing this package builds nothing.
"""

from .spec import ARCH, IMPLS, OP_CLASS, RECIPE_ID, TWIN_OP_CLASS

__all__ = ["ARCH", "IMPLS", "OP_CLASS", "RECIPE_ID", "TWIN_OP_CLASS"]
