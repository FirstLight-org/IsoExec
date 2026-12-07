"""Build the V4.1 low-bit derive extension (``derive.py``) lazily, never on import, with the SM100 build profile
(``compute_100a``, ``build_cache.NUMERICS_FLAGS``: ``--ftz=false --fmad=false``, IEEE division), so its binary32
operations round as the torch program of ``requant.py`` does."""
from __future__ import annotations

from functools import lru_cache

from isoexec.ops.build_cache import build_sm100_extension

SOURCES = ("bindings.cpp", "derive.cu")
FAMILY = "v41_quant"


@lru_cache(None)
def extension():
    """The loaded ``isoexec_v41_quant_sm100_cuda`` module; compiled on the first call."""
    return build_sm100_extension(FAMILY, __file__, SOURCES, include_csrc=True)
