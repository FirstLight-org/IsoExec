"""The Blackwell side of the heterogeneous class's ``attention.gate`` (``sm100_90``; twin: ``gate_sm90_100``).

Recipe: ``ops/attention/hetero_recipe_gate.py``; kernel: ``hetero_gate/csrc`` built for sm100.
Importing this package builds nothing."""

from isoexec.ops.attention.gate_sm100_90.spec import ARCH, IMPLS, OP_CLASS, RECIPE_ID, TWIN_OP_CLASS

__all__ = ["ARCH", "IMPLS", "OP_CLASS", "RECIPE_ID", "TWIN_OP_CLASS"]
