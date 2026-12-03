"""Torch-facing surface of the Hopper side of the heterogeneous class's GDN core: ``hetero_gdn/hopper.py`` --
the Hopper execution (``kernels/core_sm90`` compiled for sm_90a: decode, stateful prefill, the trainer forward
with saves) and, for the stateless shapes where it is faster, the portable execution (``kernels/core``)."""

from __future__ import annotations

from isoexec.ops.gdn.hetero_gdn.hopper import *  # noqa: F401,F403  (this side's surface, re-exported)
from isoexec.ops.gdn.hetero_gdn.hopper import (  # noqa: F401
    ARCH,
    EXECUTIONS,
    CprState,
    available,
    build_all,
    census,
    choose_decode_split,
    decode,
    extension,
    prefill,
    record_layout,
    trainer_forward,
)
