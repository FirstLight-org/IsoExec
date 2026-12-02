"""Both sides' RoPE / fused q/k-norm kernels of the heterogeneous op class: CPU table builder, binding, literal
reference, battery, twin bundle. Recipe: ``ops/attention/hetero_recipe_rope.py``. Importing builds nothing."""

from pathlib import Path

ORACLE = Path(__file__).resolve().parent / "oracle" / "h100_rope_isoexec.json"
