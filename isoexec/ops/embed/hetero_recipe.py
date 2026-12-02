"""The embedding lookup in the heterogeneous op class (``embed.lookup``). Import-light.

No new kernel: the binding is the arch-neutral eager row gather both arch families already resolve
(``ops/embed/eager.py``: ``F.embedding``, impl ``eager``, declared for sm90 and sm100 in ``spec.py``):

    out[t, :] = weight[ids[t], :]        a copy of bits

No arithmetic at all: no rounding, no reduction, nothing for :mod:`isoexec.ops.schedule_policy` to schedule,
no hardware specification. The vocab-parallel form (each rank gathers the rows it owns, the owner's row is
selected) is a collective resolved from the placement and moves the same bits. The battery
(``hetero_lookup``) holds the gather to ``weight[ids]`` on either device, NaN payloads included, and to the
Hopper-written bundle.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

RECIPE_ID = "hetero_embed_lookup_eager_v1"
IMPL_ID = "eager"
VERSION = 1
TWIN_CLASS = "embed.hetero_lookup_eager_v1"
REDUCTIONS: tuple[str, ...] = ()
STATEMENT = "out[t, :] = weight[ids[t], :] (bit copy)"
#: Already declared for both arches by ``ops/embed/spec.py``; the class adds no declaration.
IMPLS: tuple = ()
SOURCE = Path(__file__).resolve().parent / "eager.py"


def constants() -> dict:
    return {"recipe": RECIPE_ID, "impl": IMPL_ID, "version": VERSION, "statement": STATEMENT, "reductions": []}


@lru_cache(None)
def digest() -> str:
    from isoexec.ops._hetero_source import files_digest, recipe_digest

    return recipe_digest(constants(), files_digest((SOURCE,)))


__all__ = ["IMPLS", "IMPL_ID", "RECIPE_ID", "STATEMENT", "TWIN_CLASS", "VERSION", "constants", "digest"]
