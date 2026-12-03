"""Torch-facing surface of the Blackwell side of the heterogeneous class's GDN core: ``hetero_gdn/blackwell.py`` --
the chunk-form execution compiled for sm_100a (``kernels/core_sm90`` with the chunk chains on tcgen05; decode,
Gram rows and solve on mma.sync), with the Hopper side's record layout."""

from __future__ import annotations

from isoexec.ops.gdn.hetero_gdn.blackwell import *  # noqa: F401,F403  (this side's surface, re-exported)
from isoexec.ops.gdn.hetero_gdn.blackwell import (  # noqa: F401
    ARCH,
    EXECUTIONS,
    CprState,
    available,
    build_all,
    census,
    decode,
    extension,
    prefill,
    record_layout,
    trainer_forward,
)
