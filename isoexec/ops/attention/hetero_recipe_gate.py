"""The ``attention.gate`` recipe of the heterogeneous op class (sigmoid output gate of the 27B attention
layers): the ONE module ``gate_sm90_100`` (Hopper) and ``gate_sm100_90`` (Blackwell) both bind. Import-light.

The arch families bind megatron's ``torch.compile``d gate: its arithmetic is whatever inductor's code generator
emits on that host (its sigmoid differs from ATen's by an ulp on some inputs, ``attention_gate.py``), which is
not a program two devices can be held to. The class binds a kernel instead: ONE source, ``hetero_gate/csrc``,
compiled for sm_90a and sm_100a under the class profile.

Numerical program, per element (bf16 operands widened exactly, fp32, round-to-nearest-even, no fma):

    sg  = div_rn(1, add_rn(1, expf(-g)))      libdevice expf of the pinned toolkit
    out = rn_bf16(mul_rn(x, sg))

Elementwise: no reduction, so nothing for :mod:`isoexec.ops.schedule_policy` to schedule and no hardware
specification; heads are sharded across TP ranks and a shard computes the same elements. The ``swish`` gate
(another function, not used by the 27B model) is not in the class and refuses. Backward is the trainer's and is
not part of the recipe.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from isoexec.core.registry import ImplSpec

RECIPE_ID = "hetero_sigmoid_gate_v1"
IMPL_ID = "hetero_sigmoid_gate_v1"
VERSION = 1
TWIN_CLASS = "attention.hetero_sigmoid_gate_v1"
GATE = "sigmoid"
REDUCTIONS: tuple[str, ...] = ()
#: 27B attention: 24 heads x 256; the heads one rank holds at the deployment's TP degrees.
HEAD_DIM_27B = 256
HEADS_27B = {1: 24, 2: 12, 4: 6, 8: 3}

CSRC = Path(__file__).resolve().parent / "hetero_gate" / "csrc"
SOURCES = ("host.cpp", "gate.cu")
BINDING = Path(__file__).resolve().parent / "hetero_gate" / "binding.py"


def constants() -> dict:
    return {"recipe": RECIPE_ID, "impl": IMPL_ID, "version": VERSION, "gate": GATE, "reductions": list(REDUCTIONS),
            "sigmoid": "div_rn(1, add_rn(1, expf(-g)))", "output": "rn_bf16(mul_rn(x, sg))"}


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
    ImplSpec(op="attention.gate", impl_id=IMPL_ID, version=VERSION, supported_archs=frozenset({"sm90", "sm100"})),
)

__all__ = ["GATE", "IMPLS", "IMPL_ID", "RECIPE_ID", "TWIN_CLASS", "VERSION", "constants", "digest", "source_digest"]
