"""Both sides' norm kernels of the heterogeneous op class: binding, literal reference, battery, twin bundle.

Recipe: ``ops/norms/hetero_recipe.py``. Importing this package builds nothing."""

from pathlib import Path

ORACLE = Path(__file__).resolve().parent / "oracle" / "h100_norms_isoexec.json"
