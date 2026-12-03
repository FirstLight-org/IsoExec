"""The Hopper side of the heterogeneous class's GDN core.

Two executions of the one program ``hetero_gdn_cpr_v1`` are built for sm_90a
(``ops/gdn/hetero_recipe.py::EXECUTIONS``): the Hopper execution (``ops_hopper``: the sm90 family's wgmma chunk
form and its decode) and the portable one (``ops``: mma.sync only). On an H100 both reproduce the literal
reference bit for bit.

EVERY call of this side runs the Hopper execution: engine state (the pool's records are its records), decode,
prefill, chunked prefill, the trainer forward with its saves and the stateless forward. There is no per-call
choice of execution. An earlier revision sent many-sequence stateless packs to the portable source; with the
sm90 family's final kernels the Hopper execution is at least as fast in every cell of the measured grid (222
shapes at the 27B TP2/TP4/TP8 rank shapes), so the dispatch was removed. The portable execution stays loaded on
this side only as a WITNESS: the batteries require equal bits from both (``battery.cross_execution``).
"""

from __future__ import annotations

from isoexec.ops.gdn.hetero_gdn import ops as portable
from isoexec.ops.gdn.hetero_gdn import ops_hopper as hop
from isoexec.ops.gdn.hetero_gdn.ops_hopper import (  # noqa: F401 -- this side's surface is the Hopper execution's
    C,
    D,
    NPOS,
    RECORD_BYTES,
    RECORD_FORMAT,
    SCALE,
    CprState,
    choose_decode_split,
    decode,
    extension,
    record_layout,
    trainer_forward,
    tune_decode_split,
)

ARCH = "sm90"
EXECUTIONS = {"hopper": hop, "portable": portable}

prefill = hop.prefill


def census() -> dict:
    """Launch submissions of both executions on this side (a use of either is a use of the class's core)."""
    a, b = hop.census(), portable.census()
    return {key: a[key] + b[key] for key in a}


def build_all() -> dict:
    """Compile and load every GDN extension of this side (no GPU needed); ``{name: shared object}``."""
    from isoexec.ops.gdn.hetero_gdn import _extension

    return _extension.build_all(ARCH)


def available() -> bool:
    """This side's device is the live one and both executions load. Never raises."""
    from isoexec.ops.gdn.hetero_gdn import _extension

    try:
        return _extension.live_arch() == ARCH and extension() is not None and portable.extension() is not None
    except Exception:  # noqa: BLE001 -- unavailability is an answer here
        return False


__all__ = ["ARCH", "C", "CprState", "D", "EXECUTIONS", "NPOS",
           "RECORD_BYTES", "RECORD_FORMAT", "SCALE", "available", "build_all", "census", "choose_decode_split",
           "decode", "extension", "prefill", "record_layout", "trainer_forward",
           "tune_decode_split"]
