"""Entry points of ``gate_sm100_90``: the class's ``attention.gate`` on sm100 devices."""

from __future__ import annotations

from isoexec.ops.attention.gate_sm100_90.spec import ARCH
from isoexec.ops.attention.hetero_gate.binding import side


def sigmoid_gate(o, gate):
    """``rn_bf16(o * sigmoid(gate))`` under the class recipe (bf16 CUDA operands)."""
    return side(ARCH).sigmoid_gate(o, gate)


def build() -> str:
    """Compile (or load from the build cache) this side's extension; no GPU needed. Returns the .so path."""
    return side(ARCH).build().__file__


__all__ = ["build", "sigmoid_gate"]
