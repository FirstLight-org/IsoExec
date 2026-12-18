"""Device memory of the engine state (the accounting behind the CPR-vs-native memory table): a pool holds exactly
``(capacity + 1) x hv`` records of ``RECORD_BYTES`` plus the conv windows; binding it (the decode-split
measurement included) never holds more than a pool's worth of transient records; decode allocates nothing but its
output; a prefill's workspace is bounded by the pack's chunks.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.ops.gdn.gdn_cpr_sm90 import build_state_pool, ops
from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import DEV, SM90

pytestmark = SM90
D = 128


@pytest.fixture(autouse=True)
def _engine_env(monkeypatch):
    monkeypatch.setenv("ISOEXEC_GDN_KERNEL", "cpr")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_KERNELS", "1")
    monkeypatch.setenv("ISOEXEC_GDN_CHUNKED_PREFILL", "1")
    for name in ("ISOEXEC_GDN_NATIVE_STATE", "ISOEXEC_GDN_CPR_APC", "ISOEXEC_GDN_CPR_SLEEP"):
        monkeypatch.delenv(name, raising=False)


def _pool(capacity, hk, hv):
    w = torch.zeros((2 * hk + hv) * D, 4, device=DEV, dtype=torch.bfloat16)
    return build_state_pool(max_num_seqs=capacity, chunk_size=64, conv_weight=w, conv_bias=None,
                            A_log=torch.zeros(hv, device=DEV), dt_bias=torch.zeros(hv, device=DEV),
                            num_k_heads=hk, head_k_dim=D, num_v_heads=hv, head_v_dim=D, activation="silu",
                            dtype=torch.bfloat16, device=DEV)


def _pool_bytes(capacity, hk, hv):
    return (capacity + 1) * (hv * ops.RECORD_BYTES + (2 * hk + hv) * D * 3 * 2)


@pytest.mark.parametrize("hk,hv,capacity", [(2, 4, 512), (8, 24, 40)])   # 35B TP8 at 512; 27B TP2 (small capacity)
def test_pool_holds_exactly_its_records_and_binding_is_bounded_by_capacity(monkeypatch, hk, hv, capacity):
    monkeypatch.setenv("ISOEXEC_GDN_CPR_DECODE_TUNE", "1")
    ops._SPLIT_TABLE.pop((torch.cuda.current_device(), hv, hk), None)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    pool = _pool(capacity, hk, hv)
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated() - base
    peak = torch.cuda.max_memory_allocated() - base
    want = _pool_bytes(capacity, hk, hv) + pool.slot2row.numel() * pool.slot2row.element_size()
    # the pool, its slot map, plus a few small index tensors (LRU stamps, null scalar)
    assert want <= held <= want + (4 << 20), (held, want)
    # the decode-split measurement's transient records stay within the pool's own row count
    tune_rows = min(capacity, 512) + 1
    assert peak <= held + tune_rows * hv * ops.RECORD_BYTES + (64 << 20), (peak, held)
    table = ops._SPLIT_TABLE[(torch.cuda.current_device(), hv, hk)]
    assert table[-1][0] <= capacity
    del pool


@pytest.mark.parametrize("hk,hv,capacity", [(2, 4, 512), (8, 24, 40)])
def test_building_a_pool_never_allocates_the_replaced_fp32_state(monkeypatch, hk, hv, capacity):
    # The parent pool's fp32 [rows, Hv, V, K] state (rows x Hv x 64 KiB), allocated and then replaced by the
    # record pool, would be a pool-sized transient per layer, which under vLLM's sleep-mode allocator is never
    # reused by the next layer's larger arena (27B TP2 x 256 seqs: ~15 GiB of holes, an OOM while building the
    # model).
    monkeypatch.setenv("ISOEXEC_GDN_CPR_DECODE_TUNE", "0")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    pools = [_pool(capacity, hk, hv) for _ in range(2)]
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated() - base
    peak = torch.cuda.max_memory_allocated() - base
    fp32_state = (capacity + 1) * hv * D * D * 4
    assert peak - held < min(fp32_state, 32 << 20), (peak, held, fp32_state)
    del pools


def test_decode_allocates_only_its_output():
    hk, hv, n = 2, 4, 256
    st = ops.CprState.allocate(n + 1, hv, DEV)
    g = torch.Generator(device=DEV).manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g, device=DEV).to(torch.bfloat16)
    q, k, v, a, b = r(n, hk, D), r(n, hk, D), r(n, hv, D), r(n, hv), r(n, hv)
    A, dt = torch.zeros(hv, device=DEV), torch.zeros(hv, device=DEV)
    slots = torch.arange(1, n + 1, device=DEV, dtype=torch.int32)
    out = torch.empty(n, hv, D, device=DEV, dtype=torch.bfloat16)
    for split in ops._DECODE_SPLITS:
        ops.decode(q, k, v, a, b, A, dt, st, slots, out=out, split=split)   # warm
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for split in ops._DECODE_SPLITS:
        ops.decode(q, k, v, a, b, A, dt, st, slots, out=out, split=split)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() == base


@pytest.mark.parametrize("mode", ["two_pass", "prepared", "fused"])
def test_prefill_workspace_is_bounded_by_the_packs_chunks(mode):
    """The workspace accounting the memory table uses (prefill.cu's carve): per chunk and head, w/u/M/gates (+ the
    two-pass S^/delta hand-off), plus per-sequence X/P rows when stateful; nothing for the fused mode."""
    hk, hv, lens = 2, 4, [1000, 2048, 777, 3000, 1, 3414]
    T, n, C = sum(lens), len(lens), 64
    g = torch.Generator(device=DEV).manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=g, device=DEV).to(torch.bfloat16)
    q, k, v, a, b = r(T, hk, D), r(T, hk, D), r(T, hv, D), r(T, hv), r(T, hv)
    A, dt = torch.zeros(hv, device=DEV), torch.zeros(hv, device=DEV)
    cu = [0]
    for L in lens:
        cu.append(cu[-1] + L)
    cut, host = torch.tensor(cu, device=DEV, dtype=torch.int32), torch.tensor(cu)
    st = ops.CprState.allocate(n + 1, hv, DEV)
    slots = torch.arange(1, n + 1, device=DEV, dtype=torch.int32)
    out = torch.empty(T, hv, D, device=DEV, dtype=torch.bfloat16)
    chunks = sum((L + C - 1 + C - 1) // C for L in lens)
    tiles = 0 if mode == "fused" else chunks
    bound = tiles * (hv * (2 * C * D * 2 + C * C * 2 + 4 * C * 4) + hk * 2 * C * D * 2)
    bound += 0 if mode == "fused" else n * hv * (C * C * 4 + 16 * C * 4)
    bound += chunks * hv * (D * D * 2 + D * C * 2) if mode == "two_pass" else 0
    bound += (4 * n + 4 * (n + 1) + 8 * chunks) + 64 * D * 2 + 4096   # plan arrays, zero operand, alignment
    with ops._prefill_mode(mode):
        ops.prefill(q, k, v, a, b, A, dt, cut, state=st, slot_in=slots, out=out, cu_seqlens_cpu=host)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        ops.prefill(q, k, v, a, b, A, dt, cut, state=st, slot_in=slots, out=out, cu_seqlens_cpu=host)
        torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - base <= bound, (mode, torch.cuda.max_memory_allocated() - base, bound)


def test_multi_row_capture_writes_each_checkpoint_once_and_into_slab_slots(monkeypatch):
    """Several rows' boundary checkpoints over a stack of layers: written straight into their destinations (no
    stacked copy cloned apart), so the transient is one layer's gathered rows; slab slots receive the same bytes
    as a fresh capture."""
    from isoexec.ops.gdn.gdn_cpr_sm90.engine_state import boundary_bytes, capture_boundaries

    monkeypatch.setenv("ISOEXEC_GDN_CPR_DECODE_TUNE", "0")
    hk, hv, L, n = 2, 4, 6, 5
    layers = [_pool(8, hk, hv) for _ in range(L)]
    for ly in layers:
        ly.ssm_state.random_(0, 255)
        ly.conv_state.normal_()
    rows, pos = [1, 3, 4, 6, 8], [64, 128, 64, 192, 64]
    want = capture_boundaries(layers, rows, pos)
    kb = boundary_bytes()
    per = L * hv * kb + L * layers[0].conv_state[0].numel() * 2
    slab_rec = torch.zeros(n + 2, L, hv, kb, dtype=torch.uint8, device=DEV)
    slab_conv = torch.zeros(n + 2, L, *layers[0].conv_state.shape[1:], dtype=torch.bfloat16, device=DEV)
    slots = [5, 0, 2, 6, 1]
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    got = capture_boundaries(layers, rows, pos, out=[(slab_rec[s], slab_conv[s]) for s in slots])
    torch.cuda.synchronize()
    one_layer = n * (hv * kb + layers[0].conv_state[0].numel() * 2)
    # at most two layers' gathers alive at once (the next is made before the last is dropped); a stacked capture
    # would hold all n checkpoints plus their n clones
    assert torch.cuda.max_memory_allocated() - base <= 2 * one_layer + (1 << 20) < n * per
    for (wr, wc), (gr, gc), s in zip(want, got, slots):
        assert gr.data_ptr() == slab_rec[s].data_ptr()
        assert torch.equal(wr, gr) and torch.equal(wc, gc)
        for j, ly in enumerate(layers):
            assert torch.equal(gr[j], ly.ssm_state[rows[slots.index(s)], :, :kb])


def _boundary_stack(monkeypatch, L, hk, hv, capacity):
    monkeypatch.setenv("ISOEXEC_GDN_CPR_DECODE_TUNE", "0")
    layers = [_pool(capacity, hk, hv) for _ in range(L)]
    for ly in layers:
        ly.ssm_state.random_(0, 255)
        ly.conv_state.normal_()
    return layers


@pytest.mark.parametrize("hits", ["same-prefix", "distinct", "mixed"])
def test_restoring_many_hits_holds_no_second_copy_of_their_checkpoints(monkeypatch, hits):
    """``install`` does not stack every admitted hit's checkpoint whole before scattering it -- a transient of
    requests x checkpoint bytes, outside the store's budget and unbounded in the hit count (+2.4 GiB for 64 hits
    of one prefix on the 27B TP4 stack). Hits of one checkpoint are written from its storage (no transient);
    distinct ones are gathered at most ``INSTALL_TRANSIENT_BYTES`` at a time. Same bytes in the same rows."""
    from isoexec.ops.gdn.gdn_cpr_sm90.engine_state import boundary_bytes, capture_boundaries, install_boundaries
    from isoexec.ops.gdn.shared import record_boundary

    L, hk, hv, n = 6, 2, 4, 16
    layers = _boundary_stack(monkeypatch, L, hk, hv, 2 * n)
    kb = boundary_bytes()
    src = list(range(1, n + 1))
    ckpts = capture_boundaries(layers, src, [64] * n)
    pick = {"same-prefix": [0] * n, "distinct": list(range(n)), "mixed": [0, 1, 0, 2, 3, 0, 4, 4, 5, 6, 7, 0, 8, 9, 9, 10]}[hits]
    dst = list(range(n + 1, 2 * n + 1))
    per_row = hv * kb + layers[0].conv_state[0].numel() * 2            # one layer's slice of one checkpoint
    budget = 3 * per_row + 1000                                        # three rows per gather
    monkeypatch.setattr(record_boundary, "INSTALL_TRANSIENT_BYTES", budget)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    install_boundaries(layers, dst, [64] * n, [ckpts[i] for i in pick])
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    stacked = n * L * per_row                                          # what a whole-checkpoint stack would hold
    slack = 64 << 10                                                   # the row / position index tensors
    assert peak <= (slack if hits == "same-prefix" else budget + slack) < stacked, (hits, peak, budget, stacked)
    assert torch.cuda.memory_allocated() == base
    for ly in layers:
        for d, i in zip(dst, pick):
            assert torch.equal(ly.ssm_state[d, :, :kb], ly.ssm_state[src[i], :, :kb])
            assert torch.equal(ly.conv_state[d], ly.conv_state[src[i]])
            assert ly.records.pos[d].eq(64).all()


def test_capturing_many_rows_into_slab_slots_allocates_nothing(monkeypatch):
    """Each row is copied from the pool straight into its slot: no gathered copy of the step's rows."""
    from isoexec.ops.gdn.gdn_cpr_sm90.engine_state import boundary_bytes, capture_boundaries

    L, hk, hv, n = 6, 2, 4, 16
    layers = _boundary_stack(monkeypatch, L, hk, hv, n)
    kb = boundary_bytes()
    slab_rec = torch.zeros(n, L, hv, kb, dtype=torch.uint8, device=DEV)
    slab_conv = torch.zeros(n, L, *layers[0].conv_state.shape[1:], dtype=torch.bfloat16, device=DEV)
    rows = list(range(1, n + 1))
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    capture_boundaries(layers, rows, [64] * n, out=[(slab_rec[s], slab_conv[s]) for s in range(n)])
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - base <= 64 << 10
    for j, ly in enumerate(layers):
        assert torch.equal(slab_rec[:, j], ly.ssm_state[1:, :, :kb]) and torch.equal(slab_conv[:, j], ly.conv_state[1:])
