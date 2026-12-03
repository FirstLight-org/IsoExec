"""The op-table face of gdn_sm100_90: the implementation identity, the ops it owns and the trainer core
(``ops/gdn/hetero_gdn/hopper_integration.py``: the chunk-form execution's trainer forward and the backward the
Hopper side reuses, over this side's tcgen05 build)."""

from __future__ import annotations

from isoexec.ops.gdn.hetero_gdn.hopper_integration import IMPL, _OWNED, gdn_core  # noqa: F401

__all__ = ["IMPL", "gdn_core"]
