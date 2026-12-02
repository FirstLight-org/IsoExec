"""The residual join in the heterogeneous op class (``residual.add.attn`` / ``residual.add.mlp``). Import-light.

No new kernel: the binding is the arch-neutral eager statement both arch families already resolve
(``ops/residual/eager.py``, impl ``eager``, declared for sm90 and sm100 in ``spec.py``), and it is order-free:

    out[i] = rn_bf16(add_rn(fl32(h[i]), fl32(y[i])))      (y cast to h's dtype first when it differs)

One IEEE fp32 addition (commutative, nothing to contract or reassociate) and one round-to-nearest-even
narrowing per element: no reduction, so nothing for :mod:`isoexec.ops.schedule_policy` to schedule, no
hardware specification, no approximate instruction, no dependence on batch, position, shard or device. ATen
evaluates it; the battery (``hetero_add``) holds it to the literal statement on either device and to the
Hopper-written bundle. Under the class the fused add + RMSNorm (``norms.hetero_add_rms_v1``) owns the join
where the model fuses it, with the same statement for the stored sum.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

RECIPE_ID = "hetero_residual_add_eager_v1"
IMPL_ID = "eager"
VERSION = 1
TWIN_CLASS = "residual.hetero_add_eager_v1"
STAGES = ("residual.add.attn", "residual.add.mlp")
REDUCTIONS: tuple[str, ...] = ()
STATEMENT = "rn_bf16(add_rn(fl32(h), fl32(cast(y, h.dtype))))"
#: Already declared for both arches by ``ops/residual/spec.py``; the class adds no declaration.
IMPLS: tuple = ()
SOURCE = Path(__file__).resolve().parent / "eager.py"


def constants() -> dict:
    return {"recipe": RECIPE_ID, "impl": IMPL_ID, "version": VERSION, "statement": STATEMENT, "reductions": []}


@lru_cache(None)
def digest() -> str:
    from isoexec.ops._hetero_source import files_digest, recipe_digest

    return recipe_digest(constants(), files_digest((SOURCE,)))


__all__ = ["IMPLS", "IMPL_ID", "RECIPE_ID", "STAGES", "STATEMENT", "TWIN_CLASS", "VERSION", "constants", "digest"]
