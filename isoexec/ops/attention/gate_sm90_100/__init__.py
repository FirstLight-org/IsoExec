"""The Hopper side of the heterogeneous class's ``attention.gate`` (``sm90_100``; twin: ``gate_sm100_90``).

Recipe: ``ops/attention/hetero_recipe_gate.py``; kernel: ``hetero_gate/csrc`` built for sm90.
Importing this package builds nothing."""

from isoexec.ops.attention.gate_sm90_100.spec import ARCH, IMPLS, OP_CLASS, RECIPE_ID, TWIN_OP_CLASS

__all__ = ["ARCH", "IMPLS", "OP_CLASS", "RECIPE_ID", "TWIN_OP_CLASS"]
