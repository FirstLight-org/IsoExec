"""Entry points of ``mlp_sm100_90``: the class's ``mlp.act`` on sm100 devices."""

from __future__ import annotations

from isoexec.ops.mlp.hetero_act.binding import side
from isoexec.ops.mlp.mlp_sm100_90.spec import ARCH


#: ``silu(g) * (u + 0.0)`` under the class recipe (bf16 CUDA operands of one shape): this side's bound entry
#: point itself, not a wrapper around it (one Python frame per call). Importing this builds nothing.
silu_mul = side(ARCH).silu_mul


def build() -> str:
    """Compile (or load from the build cache) this side's extension; no GPU needed. Returns the .so path."""
    return side(ARCH).build().__file__


__all__ = ["build", "silu_mul"]
