"""Both sides' log-softmax kernels of the heterogeneous op class: binding, literal reference, battery, twin
bundle. Recipe: ``ops/logprobs/hetero_recipe.py``. Importing this package builds nothing."""

from pathlib import Path

ORACLE = Path(__file__).resolve().parent / "oracle" / "h100_logprobs_isoexec.json"
