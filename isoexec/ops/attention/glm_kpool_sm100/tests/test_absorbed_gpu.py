"""GPU battery of the absorbed attention -- the one attention program (README section 3). Bitwise unless a tolerance is
named: trainer full sequence == engine prefill == chunked prefill (several chunk sizes) == token-by-token decode at
every position (bf16 latent and FP8 latent cache, shuffled pages); batch composition; TP head split; CUDA-graph
replay; head GEMM schedules; FP8 leaf == bf16 leaf on the dequantization; accuracy against float64."""

from __future__ import annotations

import pytest
import torch

from ._common import padded_mask, requires_sm100, selector_inputs, tally

pytestmark = requires_sm100

from isoexec.ops.attention.glm_kpool_sm100 import absorbed as ab  # noqa: E402
from isoexec.ops.attention.glm_kpool_sm100 import engine as eng  # noqa: E402
from isoexec.ops.attention.glm_kpool_sm100 import ops  # noqa: E402
from isoexec.ops.attention.glm_kpool_sm100 import reference as ref  # noqa: E402

P, TOPK, BAT = 4, 2048, "absorbed"


def _bits(x):
    return x.contiguous().view(torch.int16)


def make(b, t, h=64, seed=0, pads=None, wscale=0.06):
    q_idx, k, gate, ape, w_idx = selector_inputs(b, t, t, seed=seed)
    g = torch.Generator(device="cpu").manual_seed(seed + 1000)
    q = torch.randn(b, t, h, 256, generator=g).to("cuda", torch.bfloat16)
    latent = torch.randn(b, t, 512, generator=g).to("cuda", torch.bfloat16)
    weight = (torch.randn(h * 512, 512, generator=g) * wscale).to("cuda", torch.bfloat16)
    mask = padded_mask(b, t, pads or [(0, 0)] * b)
    return dict(q=q, latent=latent, weight=weight, q_idx=q_idx, k=k, gate=gate, ape=ape, w_idx=w_idx, mask=mask, b=b, t=t, h=h)


def trainer(c, *, fp8=False, rows=None):
    """The trainer's full-sequence launch: every position of every sequence in one call. [B, T, H, 256]."""
    b, t = c["b"], c["t"]
    _, lists = ops.glm_kpool_select(c["q_idx"], c["k"], c["gate"], c["ape"], c["w_idx"], c["mask"], topk=TOPK,
                                    pool_size=P, abs_list_stride=t)
    lat = c["latent"].reshape(b * t, 512)
    if fp8:
        lat = ab.quantize_latent(lat)
    q = c["q"].reshape(b * t, c["h"], 256)
    lists = lists.reshape(b * t, -1)
    if rows is not None:
        q, lists = q.index_select(0, rows).contiguous(), lists.index_select(0, rows).contiguous()
    return ab.abs_forward(q, lat, c["weight"], lists)[0]


def engine_run(c, chunks, *, fp8=False, seed=5, weight=None, heads=None):
    """Each request fed through the paged engine in the given chunk sizes (requests interleaved in one call per
    chunk index). Returns [B, T, H, 256] at the trainer's (left-padded) positions; padded positions zero."""
    b, t, h = c["b"], c["t"], c["h"]
    first, count = ops.mask_extent(c["mask"])
    nblk = (t + 63) // 64
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(b * nblk + 3, generator=g)[:b * nblk].to("cuda", torch.int32)
    bt = perm.view(nblk, b).t().contiguous()                      # interleaved, shuffled pages
    cache = eng.allocate(b * nblk + 3, fp8=fp8)
    hs = slice(None) if heads is None else slice(*heads)
    w = c["weight"] if weight is None else weight
    nh = h if heads is None else heads[1] - heads[0]
    out = torch.zeros(b, t, nh, 256, dtype=torch.bfloat16, device="cuda")
    done = torch.zeros(b, dtype=torch.long, device="cuda")
    ci = 0
    while bool((done < count).any()):
        n = chunks[min(ci, len(chunks) - 1)]
        ci += 1
        req, pos = [], []
        for r in range(b):
            m = int(min(n, int(count[r]) - int(done[r])))
            if m > 0:
                req.append(torch.full((m,), r, device="cuda"))
                pos.append(torch.arange(int(done[r]), int(done[r]) + m, device="cuda"))
        req, pos = torch.cat(req), torch.cat(pos)
        src = first.long()[req] + pos
        o = eng.step(cache, c["ape"], w, bt, req, pos, c["q"][req, src][:, hs].contiguous(), c["q_idx"][req, src],
                     c["w_idx"][req, src], c["latent"][req, src], c["k"][req, src], c["gate"][req, src],
                     (done // P).int())
        out[req, src] = o
        done.scatter_reduce_(0, req, pos + 1, reduce="amax")
    return out


def test_smoke_shapes_and_float64():
    c = make(2, 300, seed=1, pads=[(0, 0), (9, 4)])
    out = trainer(c)
    b, t = c["b"], c["t"]
    _, lists = ops.glm_kpool_select(c["q_idx"], c["k"], c["gate"], c["ape"], c["w_idx"], c["mask"], topk=TOPK,
                                    pool_size=P, abs_list_stride=t)
    want = ref.abs_oracle(c["q"].reshape(b * t, 64, 256), c["latent"].reshape(b * t, 512), c["weight"], lists.reshape(b * t, -1))
    err = float((out.double() - want).abs().max() / want.abs().max())
    tally(BAT, "abs_vs_fp64", out.numel(), int(err > 1e-2))
    assert err <= 1e-2, err
    assert (out.view(b, t, 64, 256)[1, :9] == 0).all() and (out.view(b, t, 64, 256)[1, -4:] == 0).all()


@pytest.mark.parametrize("fp8", [False, True])
def test_trainer_equals_prefill_chunked_decode_every_position(fp8):
    """T = 2200 > 2050 (pools dropped, the 3-slot tail live), left padding on one row; every position, every head."""
    c = make(2, 2200, seed=3, pads=[(0, 0), (37, 0)])
    tr = trainer(c, fp8=fp8).view(2, 2200, 64, 256)
    n = 0
    for name, chunks in (("prefill", [4096]), ("chunk1000", [1000]), ("chunk333", [333]), ("chunk64", [64]),
                         ("chunk7_then_515", [7, 515]), ("decode", [1]), ("prefill2100_then_decode", [2100, 1])):
        e = engine_run(c, chunks, fp8=fp8)
        mism = int((_bits(e) != _bits(tr)).sum())
        tally(BAT, f"trainer_eq_engine_{name}_{'fp8' if fp8 else 'bf16'}", tr.numel(), mism)
        assert mism == 0, (name, mism)
        n += tr.numel()
    assert n


def test_batch_composition_invariance():
    c = make(3, 2150, seed=4, pads=[(0, 0), (11, 0), (0, 70)])
    full = trainer(c)
    b, t = c["b"], c["t"]
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(b * t, generator=g).cuda()
    shuf = trainer(c, rows=perm)
    assert torch.equal(_bits(shuf), _bits(full.index_select(0, perm)))
    n = shuf.numel()
    for rows in (torch.tensor([2149]), torch.tensor([5, 2149 + 2150, 4300 + 1000]), torch.arange(2150, 2150 + 63),
                 torch.arange(0, b * t, 97)):
        rows = rows.cuda()
        part = trainer(c, rows=rows)
        assert torch.equal(_bits(part), _bits(full.index_select(0, rows)))
        n += part.numel()
    # a request alone in the engine == the same request among others
    one = {**c, **{k: c[k][1:2] for k in ("q", "latent", "q_idx", "k", "gate", "w_idx", "mask")}, "b": 1}
    e1 = engine_run(one, [600], seed=9)
    assert torch.equal(_bits(e1[0]), _bits(full.view(b, t, 64, 256)[1]))
    tally(BAT, "batch_composition", n + e1.numel(), 0)


@pytest.mark.parametrize("fp8", [False, True])
def test_tp_head_split_equals_single_rank(fp8):
    """A rank holds 64 / world heads and its rows of kv_b_proj: every rank's heads == the 64-head run, per head."""
    c = make(1, 2120, seed=6)
    full = trainer(c, fp8=fp8).view(1, 2120, 64, 256)
    n = 0
    for world in (2, 4, 8):
        hr = 64 // world
        for rank in (0, world - 1, world // 2):
            w = c["weight"][rank * hr * 512:(rank + 1) * hr * 512].contiguous()
            cr = {**c, "q": c["q"][:, :, rank * hr:(rank + 1) * hr].contiguous(), "weight": w, "h": hr}
            tr = trainer(cr, fp8=fp8).view(1, 2120, hr, 256)
            assert torch.equal(_bits(tr), _bits(full[:, :, rank * hr:(rank + 1) * hr])), (world, rank)
            n += tr.numel()
            if rank == 0:
                e = engine_run(c, [700, 1], fp8=fp8, weight=w, heads=(0, hr)) if world == 4 else None
                if e is not None:
                    assert torch.equal(_bits(e), _bits(full[:, :, :hr]))
                    n += e.numel()
    tally(BAT, f"tp_head_split_{'fp8' if fp8 else 'bf16'}", n, 0)


@pytest.mark.parametrize("fp8", [False, True])
def test_cuda_graph_decode_step_replay(fp8):
    """One captured decode step (append -> pools -> select -> attention) replayed token by token == the trainer."""
    b, t, t0 = 3, 2140, 2040
    c = make(b, t, seed=8)
    tr = trainer(c, fp8=fp8).view(b, t, 64, 256)
    nblk = (t + 63) // 64
    bt = torch.randperm(b * nblk, generator=torch.Generator().manual_seed(2)).to("cuda", torch.int32).view(b, nblk)
    cache = eng.allocate(b * nblk, fp8=fp8)
    req = torch.arange(b, device="cuda")
    # prefill [0, t0) eagerly
    rq = req.repeat_interleave(t0)
    ps = torch.arange(t0, device="cuda").repeat(b)
    eng.step(cache, c["ape"], c["weight"], bt, rq, ps, c["q"][rq, ps], c["q_idx"][rq, ps], c["w_idx"][rq, ps],
             c["latent"][rq, ps], c["k"][rq, ps], c["gate"][rq, ps], torch.zeros(b, dtype=torch.int32, device="cuda"))
    bufs = dict(q=torch.zeros(b, 64, 256, dtype=torch.bfloat16, device="cuda"),
                q_idx=torch.zeros(b, 32, 128, dtype=torch.bfloat16, device="cuda"),
                w_idx=torch.zeros(b, 32, dtype=torch.bfloat16, device="cuda"),
                latent=torch.zeros(b, 512, dtype=torch.bfloat16, device="cuda"),
                k=torch.zeros(b, 128, dtype=torch.bfloat16, device="cuda"),
                gate=torch.zeros(b, 128, dtype=torch.bfloat16, device="cuda"),
                pos=torch.zeros(b, dtype=torch.long, device="cuda"),
                pool_from=torch.zeros(b, dtype=torch.int32, device="cuda"))

    def load(p):
        for name in ("q", "q_idx", "w_idx", "latent", "k", "gate"):
            bufs[name].copy_(c[name][:, p])
        bufs["pos"].fill_(p)
        bufs["pool_from"].fill_(p // P)

    def step():
        return eng.step(cache, c["ape"], c["weight"], bt, req, bufs["pos"], bufs["q"], bufs["q_idx"], bufs["w_idx"],
                        bufs["latent"], bufs["k"], bufs["gate"], bufs["pool_from"])

    load(t0)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        step()                                    # warm-up outside the capture (idempotent: rewrites token t0)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = step()
    n = 0
    for p in range(t0, t):
        load(p)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits(out), _bits(tr[:, p])), p
        n += out.numel()
    tally(BAT, f"cuda_graph_decode_replay_{'fp8' if fp8 else 'bf16'}", n, 0)


def test_head_gemm_schedules_identical():
    g = torch.Generator().manual_seed(11)
    w = (torch.randn(64 * 512, 512, generator=g) * 0.06).to("cuda", torch.bfloat16)
    n = 0
    for r in (1, 3, 129, 700):
        x = torch.randn(r, 64, 256, generator=g).to("cuda", torch.bfloat16)
        x[0, 3] = -0.0
        x[0, 5] = (x[0, 5].float() * 2.0 ** 8).bfloat16()
        y = torch.randn(r, 64, 512, generator=g).to("cuda", torch.bfloat16)
        for args, xx in (((512, 0, 512, False), x), ((512, 256, 256, True), y), ((512, 256, 512, False), x), ((512, 0, 256, True), y)):
            base = ab.head_gemm(xx, w, *args, schedule="mma")
            for nc in (0, 64, 128, 256):
                if args[2] % (nc or 64):
                    continue
                other = ab.head_gemm(xx, w, *args, schedule="tc", nc=nc)
                assert torch.equal(_bits(base), _bits(other)), (r, args, nc)
                n += base.numel()
    tally(BAT, "head_gemm_tc_eq_mma", n, 0)


def test_fp8_quantizer_and_leaf_on_dequantization():
    from isoexec.ops.attention.sparse_sm100.tests import _inputs as inputs

    c = make(1, 2112 + 64, seed=12)
    lat = c["latent"][0].contiguous()
    lat[5] = 0
    lat[6] = (lat[6].float() * 1e-6).bfloat16()
    lat[7, :32] = 448.0
    lat[8, :32] = (lat[8, :32].float() * 2.0 ** 7).bfloat16()
    cache = ab.quantize_latent(lat)
    want = inputs.quantize_v41(lat.view(-1, 64, 512))
    assert torch.equal(cache.view(-1), want.view(-1))
    deq = ab.dequantize_latent(cache)
    assert torch.equal(_bits(deq), _bits(inputs.dequantize_v41(want).reshape(-1, 512)))
    cc = {**c, "latent": deq.view(1, -1, 512)}
    a = trainer(cc)                 # bf16 leaf on the dequantized latent
    b8 = trainer(c | {"latent": lat.view(1, -1, 512)}, fp8=True)
    assert torch.equal(_bits(a), _bits(b8))
    tally(BAT, "fp8_quantizer_and_leaf", cache.numel() + a.numel(), 0)


def test_canon_lists_equal_fused_lists():
    c = make(2, 2300, seed=13, pads=[(0, 0), (21, 5)])
    b, t = 2, 2300
    table, lists = ops.glm_kpool_select(c["q_idx"], c["k"], c["gate"], c["ape"], c["w_idx"], c["mask"], topk=TOPK,
                                        pool_size=P, abs_list_stride=t)
    first, count = ops.mask_extent(c["mask"])
    rb = torch.arange(b, device="cuda").repeat_interleave(t)
    canon = ab.canon_lists(table.reshape(b * t, -1), rb * t, first[rb], (first + count)[rb])
    assert torch.equal(canon, lists.reshape(b * t, -1))
    tally(BAT, "canon_eq_fused_lists", canon.numel(), 0)


def test_generated_schedule_interpreter_bitwise():
    """The schedule the policy generates (qa: one K16 chain from +0; sc: 512 dims on two rails; ol: blocks of 64 list
    positions in one continued chain; O: one K16 chain from +0), executed term by term on the CPU with the device's
    exp2f / division, == the kernels, bit for bit, stage by stage. Rows with 1 pool + tail, a full 2051-member list
    (33 blocks, the last one 3 members) and widely scaled queries (the lazy rescale fires on some heads)."""
    import numpy as np

    from isoexec.ops.attention.sparse_sm100.tests._prims import DevicePrims

    h = 8
    c = make(1, 2100, h=h, seed=14)
    c["q"][0, 2099, 3] = (c["q"][0, 2099, 3].float() * 8).bfloat16()
    c["q"][0, 2099, 5] = (c["q"][0, 2099, 5].float() * 0.01).bfloat16()
    c["q"][0, 2098] = (c["q"][0, 2098].float() * 4).bfloat16()
    _, lists = ops.glm_kpool_select(c["q_idx"], c["k"], c["gate"], c["ape"], c["w_idx"], c["mask"], topk=TOPK,
                                    pool_size=P, abs_list_stride=2100)
    lat = c["latent"][0].contiguous()
    rows = [5, 70, 300, 2098, 2099]
    q = c["q"][0, rows].contiguous()
    out, q_abs, o_lat, _ = ab.abs_forward(q, lat, c["weight"], lists[0, rows].contiguous())
    n = mism = 0
    for i, r in enumerate(rows):
        want, wq, wo = ref.abs_interpreter(q[i], lat, c["weight"], lists[0, r].tolist(), DevicePrims, stages=True)
        for name, got, exp in (("q_abs", q_abs[i], wq), ("o_lat", o_lat[i], wo), ("out", out[i], want)):
            g = got.float().cpu().numpy()
            bad = int((g.view(np.int32) != exp.astype(np.float32).view(np.int32)).sum())
            assert bad == 0, (r, name, bad, g.size)
            n += g.size
    tally(BAT, "generated_schedule_interpreter", n, mism)


@pytest.mark.parametrize("fp8", [False, True])
def test_launch_width_is_execution_only(fp8):
    """A launch cut to the blocks its rows can occupy == the full 2112-slot launch (trailing empty blocks are inert)."""
    c = make(2, 1500, seed=15, pads=[(0, 0), (3, 0)])
    b, t = 2, 1500
    _, lists = ops.glm_kpool_select(c["q_idx"], c["k"], c["gate"], c["ape"], c["w_idx"], c["mask"], topk=TOPK,
                                    pool_size=P, abs_list_stride=t)
    lists = lists.reshape(b * t, -1)
    lat = c["latent"].reshape(b * t, 512)
    lat = ab.quantize_latent(lat) if fp8 else lat
    q = c["q"].reshape(b * t, 64, 256)
    full = ab.abs_forward(q, lat, c["weight"], lists)
    n = 0
    for rows, mm in ((slice(0, 100), 100), (slice(0, 1500), 1500), (slice(1500, 1500 + 700), 700), (slice(0, 3000), 1500),
                     (slice(5, 6), 6), (slice(0, 40), 40)):
        part = ab.abs_forward(q[rows].contiguous(), lat, c["weight"], lists[rows].contiguous(), max_members=mm)
        assert ab.launch_width(mm) < ab.KCAP
        for a, bb in zip(full[:3], part[:3]):
            assert torch.equal(_bits(a[rows]), _bits(bb)), (rows, mm)
        assert torch.equal(full[3][rows].view(torch.int32), part[3].view(torch.int32))
        n += part[0].numel()
    tally(BAT, f"launch_width_{'fp8' if fp8 else 'bf16'}", n, 0)


def test_head_gemm_tc_from_a_thread_without_a_cuda_context():
    """The tcgen05 head GEMM encodes TMA descriptors through the driver API; a thread that has issued no CUDA call
    yet (autograd's device thread at the first backward node) has no current context, and the encode fails there
    with CUDA_ERROR_INVALID_CONTEXT (201) unless the binding binds the primary context itself, as it does."""
    import threading

    g = torch.Generator().manual_seed(21)
    w = (torch.randn(8 * 512, 512, generator=g) * 0.06).to("cuda", torch.bfloat16)
    x = torch.randn(5, 8, 256, generator=g).to("cuda", torch.bfloat16)
    want = ab.head_gemm(x, w, 512, 0, 512, False, schedule="mma")
    box = {}

    def run():
        try:
            box["y"] = ab.head_gemm(x, w, 512, 0, 512, False, schedule="tc")
        except Exception as exc:  # noqa: BLE001
            box["err"] = exc

    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert "err" not in box, box.get("err")
    assert torch.equal(_bits(box["y"]), _bits(want))


@pytest.mark.parametrize("fp8", [False, True])
def test_request_resumed_from_a_cached_prefix(fp8):
    """Prefix caching: a second request whose block table points at another request's blocks for a shared prefix of
    whole blocks (latent, indexer key / gate AND the pooled keys of those blocks), then continues in its own blocks
    with ``pool_from`` = the prefix's pools, == the same request computed from scratch. State is keyed by absolute
    position and the pooled cache is paged with the tokens, so nothing is recomputed for the prefix."""
    t, shared = 2200, 1984                       # 31 whole blocks shared
    c = make(1, t, seed=17)
    tr = trainer(c, fp8=fp8).view(1, t, 64, 256)
    nblk = (t + 63) // 64
    perm = torch.randperm(2 * nblk, generator=torch.Generator().manual_seed(4)).to("cuda", torch.int32)
    bt = perm.view(2, nblk).clone()
    bt[1, :shared // 64] = bt[0, :shared // 64]  # request 1 hits request 0's cached prefix
    cache = eng.allocate(2 * nblk, fp8=fp8)

    def feed(req, lo, hi, pool_from):
        pos = torch.arange(lo, hi, device="cuda")
        rq = torch.full((hi - lo,), req, device="cuda")
        pf = torch.zeros(2, dtype=torch.int32, device="cuda")
        pf[req] = pool_from
        return eng.step(cache, c["ape"], c["weight"], bt, rq, pos, c["q"][0, lo:hi], c["q_idx"][0, lo:hi],
                        c["w_idx"][0, lo:hi], c["latent"][0, lo:hi], c["k"][0, lo:hi], c["gate"][0, lo:hi], pf)

    feed(0, 0, shared, 0)                        # request 0 fills the prefix blocks
    out = feed(1, shared, shared + 100, shared // P)   # request 1: nothing of the prefix is recomputed
    assert torch.equal(_bits(out), _bits(tr[0, shared:shared + 100]))
    n = out.numel()
    for p in range(shared + 100, t):             # ... then decodes
        o = feed(1, p, p + 1, p // P)
        assert torch.equal(_bits(o), _bits(tr[0, p:p + 1])), p
        n += o.numel()
    tally(BAT, f"resume_from_cached_prefix_{'fp8' if fp8 else 'bf16'}", n, 0)


@pytest.mark.parametrize("heads", [8, 16])
def test_live_causal_length_replays_match_all_fixed_width_outputs(heads):
    from isoexec.ops.attention.glm_kpool_sm100 import engine

    n, bound = 9, 2048
    gen = torch.Generator(device="cuda").manual_seed(251)
    lengths = torch.tensor([0, 1, 2, 63, 64, 65, 511, 1536, bound], dtype=torch.int32, device="cuda")
    pages = bound // engine.PAGE
    table = torch.randperm(n * pages, device="cuda", generator=gen).int().reshape(n, pages)
    table[1:, :2] = table[0, :2].clone()
    def inputs(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)
    latent, q, w = inputs(n * bound, 512), inputs(n, heads, 256), inputs(heads * 512, 512)
    def both():
        members = engine.causal_members(table, lengths - 1)
        fixed = ab.abs_forward(q, latent, w, members, max_members=bound)
        live = ab.abs_forward(q, latent, w, members, max_members=bound, member_lengths=lengths)
        return fixed, live
    both()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fixed, live = both()
    for _ in range(4):
        lengths.copy_(lengths.roll(1))
        q.normal_(generator=gen)
        graph.replay()
        for a, b in zip(fixed, live):
            assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def test_sparse_bf16_interleaved_allocator_planes_match_compact_pages():
    from types import SimpleNamespace
    from isoexec.ops.attention.glm_kpool_sm100 import engine

    blocks = 11
    geometry = engine.block_shapes(False)
    used = sum(rows * width * dtype.itemsize for rows, width, dtype in geometry.values())
    buffer = torch.full((blocks, used + 4096), 77, dtype=torch.uint8, device="cuda")
    planes = {}
    offset = 0
    for name, (rows, width, dtype) in geometry.items():
        count = rows * width * dtype.itemsize
        planes[name] = SimpleNamespace(kv_cache=buffer[:, offset:offset + count].view(blocks, 64, 1, count//64))
        offset += count
    interleaved = engine.bind(planes, fp8=False, interleaved=True)
    compact = engine.allocate(blocks)
    for name in planes:
        assert getattr(interleaved,name).data_ptr() == planes[name].kv_cache.data_ptr()
        getattr(compact,name).copy_(getattr(interleaved,name))
    generator = torch.Generator(device="cuda").manual_seed(74412)
    def bf(*dims):
        return torch.randn(dims, device="cuda", generator=generator, dtype=torch.bfloat16)
    lens = [70, 93]
    requests = torch.repeat_interleave(torch.arange(2,device="cuda"), torch.tensor(lens,device="cuda"))
    positions = torch.cat([torch.arange(n,device="cuda") for n in lens])
    tables = torch.tensor([[8,3],[5,1]],device="cuda",dtype=torch.int32)
    r = sum(lens)
    q, q_idx, w_idx = bf(r, 8, 256), bf(r,32,128), bf(r,32)
    latent, k, gate, ape, weight = bf(r,512), bf(r,128), bf(r,128), bf(4,128).float(), bf(8*512,512)
    start = torch.zeros(2,device="cuda",dtype=torch.int32)
    for causal in (True, False):
        results = [engine.step(cache,ape,weight,tables,requests,positions,q,q_idx,w_idx,latent,k,gate,start,
                               short_members=causal) for cache in (compact,interleaved)]
        assert torch.isfinite(results[0]).all()
        assert torch.equal(results[0].view(torch.int16),results[1].view(torch.int16))
        for name in planes:
            assert torch.equal(getattr(compact,name).view(torch.int16),getattr(interleaved,name).view(torch.int16))
        assert (buffer[:,used:] == 77).all()
