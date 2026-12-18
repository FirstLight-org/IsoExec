"""Every WGMMA consumer of a cp.async tile in the forward kernel executes a proxy fence after the wait that orders
the copy before it.

Paged K/V and a packed-GQA Q / Qv reach shared memory with cp.async - the generic proxy - and WGMMA reads its
shared operands through the async proxy. Under the PTX memory model's strict reading the mbarrier wait orders the
copy before the consumer but does not make it visible to the async proxy: `fence.proxy.async.shared::cta` does
(fence_cpasync_kv / fence_cpasync_q in mainloop_fwd_sm90_tma_gmma_ws.hpp; compiled out for TMA-loaded tiles).
Upstream FA3 (and CUTLASS's cp.async + WGMMA mainloops) have no fence there.

This is the source gate: no consumer-side wait on a K / V pipeline or on the Q / Qv barrier may be added without its
fence. The proof that the fences are where the memory model needs them is the PTX replay of the decode kernel
(nccs_isoexec alloy/ptx/kernels/gqa_sm90: the strict proxy rule, and the fence-removed mutants rejected)."""

from __future__ import annotations

import re

from isoexec.ops.attention.gqa_sm90._extension import FA3_DIR

SRC = (FA3_DIR / "mainloop_fwd_sm90_tma_gmma_ws.hpp").read_text()
FENCE = "cutlass::arch::fence_view_async_shared();"


def _body(start: str, end: str) -> str:
    i = SRC.index(start)
    return SRC[i:SRC.index(end, i)]


MMA = _body("    mma(Params const& params,", "    mma_pv(Params const& params,")
MMA_PV = _body("    mma_pv(Params const& params,", "    load_kv_new(")


def test_the_fences_are_conditional_on_the_cp_async_load_only():
    assert "auto fence_cpasync_kv = [] { if constexpr (!Use_TMA_KV) { " + FENCE + " } };" in MMA
    assert "auto fence_cpasync_q = [] { if constexpr (!Use_TMA_Q) { " + FENCE + " } };" in MMA


def test_the_kv_consumer_wait_fences():
    lam = MMA[MMA.index("auto consumer_wait = [&](auto& pipeline, auto& smem_pipe_read) {"):]
    lam = lam[:lam.index("};")]
    assert lam.rstrip().endswith("fence_cpasync_kv();"), lam
    # every K / V wait of mma() goes through that lambda ...
    direct = re.findall(r"pipeline_(?:k|v)\.consumer_(?:try_)?wait\(", MMA)
    assert direct == [], direct
    # ... and a warpgroup that skips the wait (the scheduler barrier orders it) fences on its own
    skipped = re.findall(r"if \(!UseSchedulerBarrier \|\| warp_group_idx == 0\) \{ consumer_wait\(pipeline_(k|v), [^)]*\); \}"
                         r"(.*?)flash::gemm", MMA, re.S)
    assert [which for which, _ in skipped] == ["k", "v"]
    assert all("fence_cpasync_kv();" in after for _, after in skipped), skipped


def test_the_pv_only_consumer_fences():
    waits = [m.end() for m in re.finditer(r"pipeline_v\.consumer_wait\(smem_pipe_read[^;]*;", MMA_PV)]
    assert len(waits) == 2
    for end in waits:
        before_gemm = MMA_PV[end:MMA_PV.index("flash::gemm", end)]
        assert "if constexpr (!Use_TMA_KV) { " + FENCE + " }" in before_gemm, before_gemm


def test_every_q_barrier_wait_fences():
    waits = [m.end() for m in re.finditer(r"barrier_Qv?\.wait\(work_idx % 2\);", MMA)]
    assert len(waits) == 6
    rotated = 0
    for end in waits:
        if re.match(r"\s*fence_cpasync_q\(\);", MMA[end:end + 200]):
            continue
        # rotary: the same threads rotate Q in place after the wait, then fence before the QueryRotated sync
        assert re.match(r"\s*rotary\.apply_Q_\w+\(", MMA[end:end + 200]), MMA[end:end + 200]
        assert FENCE in MMA[end:MMA.index("FwdNamedBarriers::QueryRotated", end)]
        rotated += 1
    assert rotated == 2
