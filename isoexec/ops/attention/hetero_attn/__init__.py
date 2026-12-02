"""Vendored cross-device GQA attention kernels (``kernels/``, byte-identical to upstream; ``SOURCES.json``)
and the committed Blackwell output hashes (``oracle/``). The IsoExec bindings are
``ops/attention/gqa_sm90_100`` (Hopper) and ``ops/attention/gqa_sm100_90`` (Blackwell); the recipe both bind is
``ops/attention/hetero_recipe.py``."""

from pathlib import Path

TREE = Path(__file__).resolve().parent
KERNELS = TREE / "kernels"
ORACLE = TREE / "oracle" / "b200_attn_bitwise.json"
#: The kernels the class runs: IsoExec-modified copies of ``kernels/`` (per-sequence lengths, paged K/V, head dim
#: 256), each file's status and reason in ``v2/SOURCES.json``. ``kernels/`` stays the byte-identical anchor.
TREE_V2 = TREE / "v2"
