"""Battery and twin bundle of the heterogeneous class's embedding lookup (the arch-neutral eager row gather).
Recipe: ``ops/embed/hetero_recipe.py``."""

from pathlib import Path

ORACLE = Path(__file__).resolve().parent / "oracle" / "h100_embed_lookup_isoexec.json"
