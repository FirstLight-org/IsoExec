"""Lazy build of the derive extension with ``NUMERICS_FLAGS``, so its binary32 ops round as ``requant.py``'s do."""
from __future__ import annotations

from functools import lru_cache

from isoexec.ops.build_cache import build_sm100_extension

SOURCES = ("bindings.cpp", "derive.cu")
FAMILY = "v41_quant"


@lru_cache(None)
def extension():
    return build_sm100_extension(FAMILY, __file__, SOURCES, include_csrc=True)
