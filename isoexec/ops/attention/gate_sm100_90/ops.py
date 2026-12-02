"""Entry points of ``gate_sm100_90``: the class's ``attention.gate`` on sm100 devices."""

from __future__ import annotations

from isoexec.ops.attention.gate_sm100_90.spec import ARCH
from isoexec.ops.attention.hetero_gate.binding import side


#: ``rn_bf16(o * sigmoid(gate))`` under the class recipe (bf16 CUDA operands): this side's bound entry point
#: itself, not a wrapper around it (one Python frame per call). Importing this builds nothing.
sigmoid_gate = side(ARCH).sigmoid_gate


def build() -> str:
    """Compile (or load from the build cache) this side's extension; no GPU needed. Returns the .so path."""
    return side(ARCH).build().__file__


__all__ = ["build", "sigmoid_gate"]
