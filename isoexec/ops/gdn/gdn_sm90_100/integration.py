"""The op-table face of gdn_sm90_100: the implementation identity, the ops it owns and the trainer core
(``ops/gdn/hetero_gdn/hopper_integration.py``: the class's forward on this side, the sm90 family's backward)."""

from __future__ import annotations

from isoexec.ops.gdn.hetero_gdn.hopper_integration import IMPL, _OWNED, gdn_core  # noqa: F401

__all__ = ["IMPL", "gdn_core"]
