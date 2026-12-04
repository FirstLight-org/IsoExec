"""The Blackwell side of the heterogeneous class's GDN core.

EVERY call of this side runs the chunk-form execution compiled for sm_100a: ``kernels/core_sm90`` with the chunk
chains on tcgen05 (``-DGDN_CHAINS_TCGEN05=1``; ``kernels/core_sm90/tc.cuh``) -- prefill, chunked and stateful
prefill, the trainer forward with its saves -- and that source's decode, Gram rows and solve (mma.sync). It is
the Hopper side's source: the same K16 steps in the same order, the same ``recipe.cuh`` numerics and the same
record (format 3), so a state pool means the same bytes on both sides. The Python surface is ``ops_hopper``.

The portable mma.sync source (``ops``, ``kernels/core``) is loaded on this side only as a cross-check: the
batteries require the tcgen05 execution to equal it and the Hopper-written twin bundle
(``gdn_sm100_90/tests``). It is never the deployed path.

Nothing of this side has executed on the host that wrote it (no sm_100a device there): it compiles and loads.
"""

from __future__ import annotations

from isoexec.ops.gdn.hetero_gdn import ops as portable
from isoexec.ops.gdn.hetero_gdn import ops_hopper as chunk
from isoexec.ops.gdn.hetero_gdn.ops_hopper import (  # noqa: F401 -- this side's surface is the chunk-form execution's
    C,
    D,
    NPOS,
    RECORD_BYTES,
    RECORD_FORMAT,
    SCALE,
    CprState,
    census,
    choose_decode_split,
    decode,
    decode_split_table,
    extension,
    prefill,
    record_layout,
    trainer_forward,
)

ARCH = "sm100"
EXECUTIONS = {"tcgen05": chunk, "portable": portable}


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


__all__ = ["ARCH", "C", "CprState", "D", "EXECUTIONS", "NPOS", "RECORD_BYTES", "RECORD_FORMAT", "SCALE", "available",
           "build_all", "census", "choose_decode_split", "decode", "decode_split_table", "extension", "prefill",
           "record_layout", "trainer_forward"]
