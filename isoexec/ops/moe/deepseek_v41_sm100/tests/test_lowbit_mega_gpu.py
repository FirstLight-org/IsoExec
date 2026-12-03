"""Single-GPU bitwise gates of the low-bit MegaMoE (``mega_lowbit``, EP = 1):

* every rounding point equals the CPU reference (``lowbit_reference``; the approximate SiLU instructions are evaluated
  on the device, ``_lowbit_case.DevicePrims``), the output and each slot's unweighted BF16 expert output;
* batch invariance at the real geometry (E = 384, H = 5120, I = 2304, top-6): every T's rows equal the same rows of the
  T = 8192 call (block_m 16 .. 192), top-k slot order, skewed routing, CUDA graph replays;
* each expert's GEMMs equal unmodified DeepGEMM's FP8xFP4 MegaMoE where the precision points coincide (the
  ``deepgemm`` FC1 program, one expert per row, weight 1, no shared expert).
EP = W runs in ``_lowbit_mega_ep_child.py`` (torchrun)."""
from __future__ import annotations

import pytest
import torch

from isoexec.core.arch import live_device_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100",
                                reason="needs a leased SM100 GPU")

from isoexec.ops.moe.deepseek_v41_sm100 import mega_lowbit as ml  # noqa: E402
from isoexec.ops.moe.deepseek_v41_sm100.tests import _lowbit_case as C  # noqa: E402

DEV = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
L = C.LIMIT


def _eq(a, b):
    return torch.equal(C.bits(a.cpu().to(torch.bfloat16)), C.bits(b.cpu().to(torch.bfloat16)))


@pytest.mark.parametrize("program", ["native", "deepgemm"])
def test_matches_cpu_reference(program):
    E, K, H, I = 16, 6, 1024, 512
    ck = C.ckpt(E, H, I, 11, device=DEV)
    p = C.pack(ck)
    ws = ml.Workspace.prepare(None, DEV, E, K, H, I, rows_per_rank=256)
    for T in (1, 8, 33):
        x = C.rows(T, H, 100 + T, device=DEV, scale=2.0)
        ids, w = C.routing(T, E, K, 200 + T, device=DEV)
        y = ml.experts(ws, x, ids, w, p, limit=L, routed_act=program)
        slots = ml.expert_outputs(ws, T)[:K].transpose(0, 1)
        ry, rs = C.reference(x, ids, w, ck, program=program)
        assert _eq(y, ry), (program, T)
        assert _eq(slots, rs), (program, T)


@pytest.fixture(scope="module")
def real():
    E, K, H, I = 384, 6, 5120, 2304
    p = C.pack(C.ckpt(E, H, I, 21, device=DEV))
    torch.cuda.empty_cache()
    ws = ml.Workspace.prepare(None, DEV, E, K, H, I, rows_per_rank=8192)
    x = C.rows(8192, H, 31, device=DEV, scale=2.0)
    ids, w = C.routing(8192, E, K, 32, device=DEV)
    full = ml.experts(ws, x, ids, w, p, limit=L).clone()
    return ws, p, x, ids, w, full


def test_rows_do_not_depend_on_batch(real):
    ws, p, x, ids, w, full = real
    blocks = set()
    for T in sorted(set(range(1, 129)) | {160, 192, 255, 256, 384, 511, 512, 1000, 1024, 2048, 4095, 4096, 8191}):
        assert _eq(ml.experts(ws, x[:T], ids[:T], w[:T], p, limit=L), full[:T]), T
        blocks.add(ws.block_m(T))
    assert len(blocks) >= 4, blocks


def test_slot_order_skew_and_repeats(real):
    ws, p, x, ids, w, full = real
    K = ids.size(1)
    perm = torch.argsort(torch.rand(ids.shape, device=DEV), dim=1)
    assert _eq(ml.experts(ws, x, ids.gather(1, perm).contiguous(), w.gather(1, perm).contiguous(), p, limit=L), full)
    ids0 = torch.arange(K, device=DEV, dtype=torch.int32).expand(ids.size(0), K).contiguous()
    y0 = ml.experts(ws, x, ids0, w, p, limit=L).clone()
    assert _eq(ml.experts(ws, x[:300], ids0[:300], w[:300], p, limit=L), y0[:300])
    for _ in range(3):
        assert _eq(ml.experts(ws, x[:512], ids[:512], w[:512], p, limit=L), full[:512])


def test_graph_replays(real):
    ws, p, x, ids, w, full = real
    xs, gid, gw = x[:256].clone(), ids[:256].clone(), w[:256].clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        ml.experts(ws, xs, gid, gw, p, limit=L)
    torch.cuda.current_stream().wait_stream(s)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        yg = ml.experts(ws, xs, gid, gw, p, limit=L)
    for r in range(4):
        lo = 256 * (r + 1)
        xs.copy_(x[lo:lo + 256])
        gid.copy_(ids[lo:lo + 256])
        gw.copy_(w[lo:lo + 256])
        gr.replay()
        torch.cuda.synchronize()
        assert _eq(yg, full[lo:lo + 256]), r


def test_gemms_equal_unmodified_deepgemm():
    E, K, H, I = 48, 6, 5120, 2304
    dg, io = ml._dg(), ml._io()
    p = C.pack(C.ckpt(E, H, I, 41, device=DEV))
    buf = dg.SymmBuffer(ml._LocalGroup(), E, 4096, K, H, I, num_shared_experts=0, mma_type=ml.MMA_TYPE)
    no_shared_sf = torch.empty((H // 128, 0), dtype=torch.int32, device=DEV).t()     # no shared expert

    def call(x, ids, w, canonical):
        T = x.size(0)
        bm = dg.get_block_m_for_mega_moe(1, E, buf.num_max_tokens_per_rank, T, K, ml.MMA_TYPE)
        io.prep_mxfp8(x, ids, w, K, T, bm, buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights, no_shared_sf,
                      torch.zeros(1, dtype=torch.int64, device=DEV), False)
        y = torch.empty_like(x)
        dg.fp8_fp4_mega_moe(y, p.l1, p.l2, buf, activation_clamp=L, fast_math=False, isoexec_canonical=canonical,
                            isoexec_routed_act=ml.ROUTED_ACTS["deepgemm"])
        return y

    for T in (8, 256, 2048):
        x = C.rows(T, H, 50 + T, device=DEV, scale=2.0)
        g = torch.Generator(device=DEV).manual_seed(T)
        ids = torch.full((T, K), -1, dtype=torch.int32, device=DEV)
        ids[:, 0] = torch.randint(0, E, (T,), generator=g, device=DEV, dtype=torch.int32)
        w = torch.zeros(T, K, device=DEV)
        w[:, 0] = 1.0
        yc = call(x, ids, w, True).clone()
        yu = call(x, ids, w, False)
        assert bool((yc != 0).all()), T
        assert _eq(yc, yu), T


def _same(a, b):
    return a.stride() == b.stride() and (torch.equal(a.view(torch.uint8), b.view(torch.uint8)) if a.element_size() == 1
                                         else torch.equal(a, b))


@pytest.mark.parametrize("E, H, I", [(8, 1024, 512), (2, 5120, 2304)])
def test_weight_sync_writes_what_pack_lays_out(E, H, I):
    """Weight sync in place: another checkpoint's bytes, written expert by expert and leaf by leaf (``RoutedSlot``) with
    the shared expert re-derived (``pack_shared``), leave the operands byte-equal to ``pack`` of that checkpoint at the
    same addresses, and every slot reads back its checkpoint bytes. The slots rewrite every byte of the routed
    operands, which fill their spans (a level-2 sleep discards them whole): garbage written over them first is gone."""
    from isoexec.runtimes.vllm.weights_sleep import dense_ranges
    a, b = C.ckpt(E, H, I, 51, device=DEV), C.ckpt(E, H, I, 52, device=DEV)
    p, want = C.pack(a), C.pack(b)
    operands = lambda q: (*q.l1, *q.l2, *q.sl1, *q.sl2)  # noqa: E731
    addresses = [t.data_ptr() for t in operands(p)]
    for t in (*p.l1, *p.l2):
        assert dense_ranges([t]) == [(t.data_ptr(), t.data_ptr() + t.numel() * t.element_size())]
        t.fill_(0x5A)
    for i in range(E):
        for proj in ("w1", "w3", "w2"):
            rows = slice(0, I) if proj == "w1" else slice(I, 2 * I)
            codes = b["w2"][i] if proj == "w2" else b["w13"][i, rows]
            scale = b["s2"][i] if proj == "w2" else b["s13"][i, rows]
            for leaf, t in (("weight", codes.view(torch.int8)), ("scale", scale.view(torch.float8_e8m0fnu))):
                slot = ml.RoutedSlot(p, i, proj, leaf, t.dtype)
                assert slot.shape == tuple(t.shape)
                slot.write(t)
                assert torch.equal(slot.read().view(torch.uint8), t.view(torch.uint8)), (i, proj, leaf)
    for dst, src in zip((*p.sl1, *p.sl2), ml.pack_shared(b["sw13"], b["ss13"], b["sw2"], b["ss2"])):
        dst.copy_(src)
    assert [t.data_ptr() for t in operands(p)] == addresses
    assert all(_same(x, y) for x, y in zip(operands(p), operands(want)))
