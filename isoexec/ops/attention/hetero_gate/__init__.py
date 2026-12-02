"""Both sides' ``attention.gate`` kernel of the heterogeneous op class: source, binding, literal reference,
battery, twin bundle. Recipe: ``ops/attention/hetero_recipe_gate.py``. Importing this package builds nothing."""

from pathlib import Path

ORACLE = Path(__file__).resolve().parent / "oracle" / "h100_attention_gate_isoexec.json"
