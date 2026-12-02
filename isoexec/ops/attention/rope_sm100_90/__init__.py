"""The Blackwell side of the heterogeneous class's RoPE and fused q/k norm (``sm100_90``; twin: ``rope_sm90_100``).

Recipe: ``ops/attention/hetero_recipe_rope.py``; kernels: ``rope_sm90/csrc`` built for sm100, cos/sin table
built on the CPU (``ops/attention/hetero_rope``). Importing this package builds nothing."""

from isoexec.ops.attention.rope_sm100_90.spec import ARCH, IMPLS, OP_CLASS, RECIPE_ID, TWIN_OP_CLASS

__all__ = ["ARCH", "IMPLS", "OP_CLASS", "RECIPE_ID", "TWIN_OP_CLASS"]
