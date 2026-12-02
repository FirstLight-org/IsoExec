"""Both sides' ``mlp.act`` kernel of the heterogeneous op class: binding, literal reference, battery, twin bundle.

Recipe: ``ops/mlp/hetero_recipe.py``. Importing this package builds nothing."""

from pathlib import Path

ORACLE = Path(__file__).resolve().parent / "oracle" / "h100_mlp_act_isoexec.json"
