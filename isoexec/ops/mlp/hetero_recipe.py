"""The ``mlp.act`` recipe of the heterogeneous op class (``silu(gate) * up`` of the dense MLP): the ONE module
``mlp_sm90_100`` (Hopper) and ``mlp_sm100_90`` (Blackwell) both bind. Import-light.

One kernel source for both devices: ``mlp_sm90/csrc`` (explicit round-to-nearest intrinsics throughout) compiled
for sm_90a and sm_100a under the class profile. ``mlp_sm100``'s source spells the same formula with operators
and was not chosen: the class wants every rounding point explicit in the one source it digests.

Numerical program, per element (bf16 operands widened exactly, fp32, round-to-nearest-even, no fma):

    s   = rn_bf16(div_rn(g, add_rn(1, expf(-g))))      libdevice expf of the pinned toolkit
    uf  = add_rn(u, +0)                                 maps -0 to +0, exact otherwise
    out = rn_bf16(mul_rn(fl32(s), uf))

This is the trainer's eager ``F.silu(g) * (u + 0.0)`` rounded where it rounds. Elementwise: there is no
reduction, so nothing for :mod:`isoexec.ops.schedule_policy` to schedule and no hardware specification; the
intermediate width is column-sharded under TP and a shard computes the same elements. Grid shape (the source's
block cap ``132 * 16`` among it) is execution, never arithmetic. Backward is not part of the recipe.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from isoexec.core.registry import ImplSpec

RECIPE_ID = "hetero_silu_mul_v1"
IMPL_ID = "hetero_silu_mul_v1"
VERSION = 1
TWIN_CLASS = "mlp.hetero_silu_mul_v1"
#: No reduction: the policy has nothing to schedule (stated so the class record can say it).
REDUCTIONS: tuple[str, ...] = ()
#: The 27B intermediate width and what one rank sees at the deployment's TP degrees.
INTERMEDIATE_27B = 17408
SHARD_WIDTHS_27B = {1: 17408, 2: 8704, 4: 4352, 8: 2176}

CSRC = Path(__file__).resolve().parent / "mlp_sm90" / "csrc"
SOURCES = ("host.cpp", "silu_mul.cu")
BINDING = Path(__file__).resolve().parent / "mlp_sm90" / "ops.py"


def constants() -> dict:
    return {"recipe": RECIPE_ID, "impl": IMPL_ID, "version": VERSION, "reductions": list(REDUCTIONS),
            "silu": "rn_bf16(div_rn(g, add_rn(1, expf(-g))))", "up": "add_rn(u, +0)",
            "output": "rn_bf16(mul_rn(fl32(s), uf))"}


def source_files() -> tuple[Path, ...]:
    return (*(CSRC / f for f in SOURCES), BINDING)


@lru_cache(None)
def source_digest() -> str:
    from isoexec.ops._hetero_source import files_digest

    return files_digest(source_files())


@lru_cache(None)
def digest() -> str:
    from isoexec.ops._hetero_source import recipe_digest

    return recipe_digest(constants(), source_digest())


IMPLS: tuple[ImplSpec, ...] = (
    ImplSpec(op="mlp.act", impl_id=IMPL_ID, version=VERSION, supported_archs=frozenset({"sm90", "sm100"})),
)

__all__ = ["IMPLS", "IMPL_ID", "RECIPE_ID", "TWIN_CLASS", "VERSION", "constants", "digest", "source_digest"]
