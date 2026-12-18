"""The out-of-bound V fill of the last key block is published to the WHOLE warpgroup before its PV WGMMA.

`fill_oob_V` lets every thread of an MMA warpgroup zero its own slice of the tokens past the sequence. The PV
`wgmma.mma_async` then reads the whole half-V tile on behalf of each of the four warps, through the async proxy. So
every thread's zeros need a `fence.proxy.async` by their writer AND an order from that fence to the issue of the
other three warps. The PTX ISA does not give the second: `.sync.aligned` waits for the threads of one warp and only
requires the four warps to execute the same instruction. FlashMLA (and this kernel before the fix) went
fill; fence; MMA and relied on the device converging the warpgroup at the MMA - which an H100 does (nccs_isoexec
alloy/ptx/probes90/wgmma_rendezvous_probe.py: 9600 of 9600 runs), but nothing promises.

This is the source gate: no `fill_oob_V` may reach a PV MMA without a barrier every thread of the warpgroup waits
on, after the fence. The proof that the barrier is what the memory model needs is the PTX replay of the hand-off
built from this file's helpers (nccs_isoexec alloy/ptx/kernels/mla_sm90/fill_oob.py: proved, and the
barrier-removed, fence-removed and fill-removed mutants refused)."""

from __future__ import annotations

import re
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "csrc" / "fwd"
LEAF = (SRC_DIR / "leaf.cuh").read_text()
TRAITS = (SRC_DIR / "traits.h").read_text()
FENCE = "cutlass::arch::fence_view_async_shared();"
PV = "warpgroup_cooperative_pv_gemm_"


def _function(name: str) -> str:
    """The text of `__device__ void <name>(...) { ... }` (to the next top-level template)."""
    i = LEAF.index(f"__forceinline__ __device__ void {name}(")
    return LEAF[i:LEAF.index("\ntemplate<", i)]


def test_the_helper_fills_fences_then_syncs_its_warpgroup():
    body = _function("fill_oob_V_synced")
    order = [body.index("fill_oob_V<T>(sV, valid_window_size, idx_in_warpgroup);"), body.index(FENCE),
             body.index("NamedBarrier::sync(128, barrier);")]
    assert order == sorted(order)


def test_each_mma_warpgroup_has_its_own_fill_barrier():
    ids = dict((m.group(1), int(m.group(2))) for m in re.finditer(r"^\s*(\w+) = (\d+),", TRAITS, re.M))
    assert ids["sVFilledWG0"] != ids["sVFilledWG1"]
    assert len(set(ids.values())) == len(ids)  # no barrier id is shared with another protocol
    assert max(ids.values()) < 8  # CUTLASS reserves 8 of the 16 named barriers
    # a 128-thread barrier shared by two warpgroups could complete on a mix of their threads
    assert re.findall(r"NamedBarriers::sVFilledWG\d", _function("wg0_subroutine")) == ["NamedBarriers::sVFilledWG0"]
    assert set(re.findall(r"NamedBarriers::sVFilledWG\d", _function("wg1_subroutine"))) == {"NamedBarriers::sVFilledWG1"}


def test_no_fill_reaches_a_pv_mma_without_a_warpgroup_barrier():
    """Every fill of a subroutine is either the synced helper, or a bare fill + fence followed, before the next PV
    MMA, by a barrier all 128 threads of the warpgroup wait on."""
    fills = 0
    for sub in ("wg0_subroutine", "wg1_subroutine"):
        body = _function(sub)
        for m in re.finditer(r"fill_oob_V(_synced)?<T>\(", body):
            fills += 1
            if m.group(1):
                continue
            rest = body[m.end():]
            to_mma = rest[:rest.index(PV)]
            assert FENCE in to_mma, f"{sub}: a bare fill_oob_V with no proxy fence before the MMA"
            wait = to_mma.find("NamedBarrier::arrive_and_wait(T::NUM_THREADS,", to_mma.index(FENCE))
            assert wait >= 0, f"{sub}: a bare fill_oob_V whose zeros no barrier orders before the MMA"
    assert fills == 4  # sV0L, sV1L (wg0), sV1R, sV0R (wg1)


def test_no_fill_outside_the_two_subroutines():
    calls = len(re.findall(r"fill_oob_V(?:_synced)?<T>\(", LEAF))
    inside = sum(len(re.findall(r"fill_oob_V(?:_synced)?<T>\(", _function(s))) for s in ("wg0_subroutine", "wg1_subroutine"))
    assert calls == inside + 1  # + the helper's own call
