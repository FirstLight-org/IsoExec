"""Vendored cross-device GEMM kernels (``kernels/``, byte-identical to upstream; ``SOURCES.json``) and the
committed Blackwell output hashes (``oracle/``). The IsoExec bindings are ``ops/mm/mm_sm90_100`` (Hopper) and
``ops/mm/mm_sm100_90`` (Blackwell); the recipe both bind is ``ops/mm/hetero_recipe.py``."""

from pathlib import Path

TREE = Path(__file__).resolve().parent
KERNELS = TREE / "kernels"
ORACLE = TREE / "oracle" / "b200_gemm_bitwise.json"
