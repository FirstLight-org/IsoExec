"""Both sides' log-softmax kernels of the heterogeneous op class: binding, literal reference, battery, twin
bundle. Recipe: ``ops/logprobs/hetero_recipe.py``. Importing this package builds nothing."""

from pathlib import Path

ORACLE = Path(__file__).resolve().parent / "oracle" / "h100_logprobs_isoexec.json"
#: The token draw's twin bundles (``draw_battery``): each side compares with the OTHER device's file.
DRAW_ORACLE_H100 = Path(__file__).resolve().parent / "oracle" / "h100_draw_isoexec.json"
DRAW_ORACLE_B200 = Path(__file__).resolve().parent / "oracle" / "b200_draw_bitwise.json"
