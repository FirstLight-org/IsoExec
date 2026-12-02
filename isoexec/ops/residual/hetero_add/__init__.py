"""Battery and twin bundle of the heterogeneous class's residual join (the arch-neutral eager add).
Recipe: ``ops/residual/hetero_recipe.py``."""

from pathlib import Path

ORACLE = Path(__file__).resolve().parent / "oracle" / "h100_residual_add_isoexec.json"
