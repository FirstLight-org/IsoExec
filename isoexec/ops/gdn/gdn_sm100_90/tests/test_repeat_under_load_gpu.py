"""Repeatability of the Blackwell side's deployed chunk form (tcgen05 chains) while other tcgen05 prefills share the
GPU. GPU-only: skips without an sm100 device.

The chain protocol (``hetero_gdn/kernels/core_sm90/tc.cuh``) carries each warpgroup's completion-barrier phase
from chain to chain; a wait that returned one phase early would read tensor memory before the steps land, which
shows up as bits that change from one launch to the next, most readily when other kernels share the SMs. So on
the 27B per-rank geometries (TP2: hk 8 / hv 24, TP4: hk 4 / hv 12), fresh and continued packs (the continued
ones end in an open chunk), every prefill mode is launched again and again into POISONED outputs and output slots
while a second stream keeps other tcgen05 prefills in flight, and every launch must reproduce the first one bit
for bit: the outputs and every byte of the output records. The first one must equal the portable mma.sync source
(outputs and decoded S), and the input slots must be left as they were.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from isoexec.ops.gdn.hetero_gdn.tests._gate import BLACKWELL, tier  # noqa: E402

pytestmark = BLACKWELL

D = 128
GEOMETRIES = {"tp2": (8, 24), "tp4": (4, 12)}
PACKS = {   # lengths, the input slots' positions (None: fresh)
    "fresh 4x2048": ([2048] * 4, None),
    "cont 1x2048 @6000": ([2048], [6000]),
    "cont ragged4": ([1000, 3000, 37, 4100], [6000, 129, 64, 3]),
}
MODES = ("two_pass", "fused", "prepared")


def _tokens(T, hk, hv, g):
    mixed = torch.randn(T, (2 * hk + hv) * D, device="cuda", generator=g).to(torch.bfloat16)   # vLLM's q|k|v rows
    q, k, v = mixed[:, : hk * D].view(T, hk, D), mixed[:, hk * D: 2 * hk * D].view(T, hk, D), mixed[:, 2 * hk * D:].view(T, hv, D)
    return q, k, v, torch.randn(T, hv, device="cuda", generator=g).to(torch.bfloat16), \
        torch.randn(T, hv, device="cuda", generator=g).to(torch.bfloat16)


def _cu(lens):
    cpu = torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int32)
    return cpu.to("cuda"), cpu


def _pack(mod, hk, hv, lens, prior, seed):
    """Inputs, and a pool whose slots [0, n) hold the records of ``prior`` (made by ``mod``)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    A_log = torch.log(torch.empty(hv, device="cuda").uniform_(1, 16, generator=g))
    dt_bias = torch.randn(hv, device="cuda", generator=g) * 0.5
    x = _tokens(sum(lens), hk, hv, g)
    n = len(lens)
    pool = mod.CprState.allocate(2 * n, hv, "cuda")
    if prior is not None:
        px = _tokens(sum(prior), hk, hv, g)
        pcu, pcpu = _cu(prior)
        mod.prefill(*px, A_log, dt_bias, pcu, state=pool, slot_in=torch.full((n,), -1, device="cuda", dtype=torch.int32),
                    slot_out=torch.arange(n, device="cuda", dtype=torch.int32), cu_seqlens_cpu=pcpu)
    slot_in = (torch.arange(n, device="cuda", dtype=torch.int32) if prior is not None
               else torch.full((n,), -1, device="cuda", dtype=torch.int32))
    return x, A_log, dt_bias, pool, slot_in, torch.arange(n, 2 * n, device="cuda", dtype=torch.int32)


@pytest.mark.parametrize("geometry", sorted(GEOMETRIES))
@pytest.mark.parametrize("pack", sorted(PACKS))
def test_every_launch_reproduces_the_first_under_concurrent_tcgen05_prefills(geometry, pack):
    from isoexec.ops.gdn.gdn_sm100_90 import ops
    from isoexec.ops.gdn.hetero_gdn import ops as portable
    from isoexec.ops.gdn.hetero_gdn import ops_hopper

    hk, hv = GEOMETRIES[geometry]
    lens, prior = PACKS[pack]
    n, T = len(lens), sum(lens)
    cu, cu_cpu = _cu(lens)
    repeats = 128 if tier() == "full" else 16

    # the witness: the portable source on its own pool, from the same inputs and prior tokens
    x, A_log, dt_bias, wpool, slot_in, slot_out = _pack(portable, hk, hv, lens, prior, seed=7)
    want = portable.prefill(*x, A_log, dt_bias, cu, state=wpool, slot_in=slot_in, slot_out=slot_out, cu_seqlens_cpu=cu_cpu)
    want_S = wpool.S[n:]

    # the side load: other tcgen05 prefills (another geometry and pack) on a second stream, never synchronised
    # with the launches under test until each repeat is compared
    side = torch.cuda.Stream()
    sx, sA, sdt, spool, ssin, ssout = _pack(ops, 4, 12, [512] * 16, None, seed=11)
    scu, scpu = _cu([512] * 16)

    x, A_log, dt_bias, pool, slot_in, slot_out = _pack(ops, hk, hv, lens, prior, seed=7)
    inputs = pool.data[:n].clone()
    out = torch.empty(T, hv, D, device="cuda", dtype=torch.bfloat16)
    for mode in MODES:
        first = None
        with ops_hopper._prefill_mode(mode):
            for r in range(repeats + 1):
                out.view(torch.int16).fill_(-0x40)          # 0xFFC0: a NaN no kernel writes
                pool.data[n:] = 0xA5
                if r:
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        for _ in range(2):
                            ops.prefill(*sx, sA, sdt, scu, state=spool, slot_in=ssin, slot_out=ssout, cu_seqlens_cpu=scpu)
                ops.prefill(*x, A_log, dt_bias, cu, state=pool, slot_in=slot_in, slot_out=slot_out, out=out,
                            cu_seqlens_cpu=cu_cpu)
                got = (out.view(torch.int16).clone(), pool.data[n:].clone())
                if first is None:
                    first = got
                    assert torch.equal(got[0], want.view(torch.int16)), f"{mode}: outputs differ from the portable source"
                    assert torch.equal(pool.S[n:].view(torch.int32), want_S.view(torch.int32)), \
                        f"{mode}: S differs from the portable source"
                else:
                    assert torch.equal(got[0], first[0]), f"{mode}: launch {r} outputs differ from launch 0"
                    assert torch.equal(got[1], first[1]), f"{mode}: launch {r} output records differ from launch 0"
                assert torch.equal(pool.data[:n], inputs), f"{mode}: launch {r} changed its input slots"
    torch.cuda.synchronize()
