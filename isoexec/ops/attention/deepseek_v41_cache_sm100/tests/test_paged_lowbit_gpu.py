"""The low-bit recipe (``ops.LOWBIT_RECIPE``): paged pools ``PagedPools(lowbit=True)`` (FP8 528 B window records, NVFP4
288 B compressed records) with mixed prefill + decode steps == the contiguous full-sequence program
``ops.attention_full(lowbit=True)`` at every token, bitwise (layer output and the leaf's FP8 codes + UE8M0 scales),
under shuffled page assignment; a prefix-cache hit (pages written by an earlier sequence, reused by page id) == the
sequence computed from scratch; TP 1/2/4/8 invariant (paged and contiguous); a CUDA-graph-captured decode step replays
bit-identically. The FP8 wo_a reads the leaf's output pair as it is (== the CPU bit model), its K permutation is the
module's wo_a, and the recipe's RoPE table is native's (vLLM's GPU-built cache)."""
import dataclasses

import pytest
import torch

from isoexec.ops.attention.deepseek_v41_cache_sm100 import ops, paged, tp
from isoexec.ops.attention.deepseek_v41_cache_sm100 import woa_fp8_reference as WR
from isoexec.ops.attention.deepseek_v41_cache_sm100.tests import _harness as h

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
MAXLEN = 1024
HEADS = 64              # the leaf writes wo_a's input in groups of 8 heads: 8 output groups of 8


def _eq(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _setup(nseq, seed=61):
    cfg = h.native_cfg(heads=HEADS, index_topk=448, candidate_blocks=64)
    layers = [h.make_layer(cfg, i, i) for i in range(cfg.num_hidden_layers)]
    g = torch.Generator(device="cuda").manual_seed(seed)
    xs = [torch.randn((nseq, MAXLEN, cfg.hidden_size), generator=g, device="cuda").to(torch.bfloat16)
          for _ in layers]
    return cfg, layers, xs


class _Record:
    """Records the leaf's (codes, scale bytes) of every ``output_projection_lowbit`` call."""

    def __init__(self, monkeypatch):
        self.calls = []
        inner = ops.output_projection_lowbit

        def wrapped(module, out, cfg, rows, *a, **k):
            data, scale = out
            self.calls.append((data.view(torch.uint8).clone(), scale.contiguous().view(torch.uint8).clone()))
            return inner(module, out, cfg, rows, *a, **k)
        monkeypatch.setattr(ops, "output_projection_lowbit", wrapped)

    def take(self):
        c, self.calls = self.calls, []
        return c


def _full(cfg, layers, xs, s, L, x_rows=None):
    """Contiguous low-bit program of sequence ``s``'s first ``L`` tokens (``x_rows``: explicit [L, hid] inputs per layer)."""
    state = {}
    with torch.no_grad():
        return [ops.attention_full(m, (x[s:s + 1, :L] if x_rows is None else x_rows[i][None]).contiguous(), cfg, i,
                                   state, linear_fn=h.native_linear, dequant_fn=h.dequant, lowbit=True)[0]
                for i, (m, x) in enumerate(zip(layers, xs))]


def _tables(nseq, seed):
    g = torch.Generator().manual_seed(seed)
    P = MAXLEN // 64
    win = torch.randperm(nseq * P, generator=g).view(nseq, P).int().cuda()
    comp = {2: torch.randperm(nseq * P, generator=g).view(nseq, P).int().cuda(),
            1: torch.randperm(nseq * P, generator=g).view(nseq, P).int().cuda()}
    return win, comp, P


def _pools(cfg, nseq, P, lowbit=True):
    return paged.PagedPools(cfg, window_pages=nseq * P, comp_pages={2: nseq * P, 1: nseq * P}, state_slots=nseq,
                            max_len=MAXLEN, lowbit=lowbit)


def _step(cfg, layers, xin, pools, plan, win, comp, slots, worlds_shards=None):
    """plan: list of (seq, p0, n); ``xin(i, s, a, c)`` the [c, hid] inputs of layer i. Per layer [N, hid] outputs."""
    p0 = [a for _, a, _ in plan]
    n = [c for _, _, c in plan]
    seqs = [s for s, _, _ in plan]
    sel = torch.tensor(seqs, device="cuda").long()
    batch = paged.PagedBatch.make(p0, n, win[sel], {r: b[sel] for r, b in comp.items()}, [slots[s] for s in seqs],
                                  ratios=(2,))
    outs = []
    if worlds_shards is not None:
        batches = [dataclasses.replace(batch, step={}) for _ in worlds_shards[1]]
    with torch.no_grad():
        for i, m in enumerate(layers):
            xi = torch.cat([xin(i, s, a, c) for s, a, c in plan], 0).contiguous()
            if worlds_shards is None:
                outs.append(paged.attention_paged(m, xi, cfg, i, pools, batch, linear_fn=h.native_linear,
                                                  dequant_fn=h.dequant))
            else:
                shards, rank_pools = worlds_shards
                outs.append(tp.attention_paged_tp(shards[i], xi, cfg, i, rank_pools, batches,
                                                  linear_fn=h.native_linear, dequant_fn=h.dequant))
    return outs


def _from(xs):
    return lambda i, s, a, c: xs[i][s, a:a + c]


SCHEDULE = [[(0, 0, 300), (1, 0, 100)],                       # two prefills
            [(0, 300, 1), (1, 100, 37), (2, 0, 50)],          # decode + chunk + prefill mixed
            [(2, 50, 1), (0, 301, 1), (1, 137, 1)]] + [[(0, 302 + k, 1), (1, 138 + k, 1), (2, 51 + k, 1)]
                                                       for k in range(12)]


def test_paged_mixed_steps_equal_contiguous_full_sequence(monkeypatch):
    cfg, layers, xs = _setup(3)
    win, comp, P = _tables(3, 5)
    pools = _pools(cfg, 3, P)
    assert all(t.shape[-1] == 288 for t in pools.comp.values()) and all(t.shape[-1] == 528 for t in pools.window.values())
    slots = {0: 2, 1: 0, 2: 1}
    lengths = {0: 314, 1: 150, 2: 63}
    rec = _Record(monkeypatch)
    full, codes = {}, {}
    for s, L in lengths.items():
        full[s] = _full(cfg, layers, xs, s, L)
        codes[s] = rec.take()
    tokens = mism = 0
    for plan in SCHEDULE:
        outs = _step(cfg, layers, _from(xs), pools, plan, win, comp, slots)
        got = rec.take()
        assert len(got) == len(outs)
        for i, o in enumerate(outs):
            off = 0
            for s, a, c in plan:
                ok = _eq(o[off:off + c], full[s][i][a:a + c])
                ok &= torch.equal(got[i][0][off:off + c], codes[s][i][0][a:a + c])
                ok &= torch.equal(got[i][1][off:off + c], codes[s][i][1][a:a + c])
                tokens += c
                mism += 0 if ok else 1
                assert ok, (plan, i, s)
                off += c
    print(f"\npaged == contiguous (low-bit): {tokens} token-layer outputs + leaf codes/scales, {mism} mismatches")


@pytest.mark.parametrize("k", [2, 4])
def test_prefix_cache_hit_equals_from_scratch(k):
    """Sequence A (seq 0) prefills 300 tokens; sequence B shares A's first k pages (k*64 tokens, the same inputs) by page
    id -- window and ratio-1 tables: k pages, ratio-2 table: the k/2 pages those tokens fill; the index keys follow the
    compressed tables -- and starts at p0 = k*64 with its own (different) tokens; B's outputs == B from scratch (fresh
    pools, p0 = 0) == the contiguous program of B's tokens."""
    cfg, layers, xs = _setup(3, seed=73)
    win, comp, P = _tables(3, 17)
    p = k * 64
    xb = [torch.cat((x[0, :p], x[1, p:]), 0) for x in xs]          # B: A's prefix, then its own tokens

    def xin(i, s, a, c):
        return xs[i][0, a:a + c] if s == 0 else xb[i][a:a + c]
    win_b, comp_b = win.clone(), {r: t.clone() for r, t in comp.items()}
    win_b[1, :k] = win[0, :k]
    comp_b[1][1, :k] = comp[1][0, :k]
    comp_b[2][1, :k // 2] = comp[2][0, :k // 2]
    pools = _pools(cfg, 3, P)
    slots = {0: 0, 1: 1}
    _step(cfg, layers, xin, pools, [(0, 0, 300)], win, comp, slots)                     # A writes the pages
    hit = [_step(cfg, layers, xin, pools, [(1, p, 100)], win_b, comp_b, slots)]          # B reads A's prefix pages
    hit += [_step(cfg, layers, xin, pools, [(1, p + 100 + d, 1)], win_b, comp_b, slots) for d in range(3)]
    fresh = _pools(cfg, 3, P)
    scratch = [_step(cfg, layers, xin, fresh, [(1, 0, p + 100)], win, comp, slots)]
    scratch += [_step(cfg, layers, xin, fresh, [(1, p + 100 + d, 1)], win, comp, slots) for d in range(3)]
    full = _full(cfg, layers, xs, 0, p + 103, x_rows=[x[:p + 103] for x in xb])
    tokens = 0
    for i in range(len(layers)):
        a = torch.cat([hit[0][i]] + [hit[d][i] for d in (1, 2, 3)], 0)
        b = torch.cat([scratch[0][i][p:]] + [scratch[d][i] for d in (1, 2, 3)], 0)
        assert _eq(a, b), i
        assert _eq(a, full[i][p:p + 103]), i
        tokens += a.shape[0]
    print(f"\nprefix hit k={k}: {tokens} token-layer outputs == from scratch == contiguous, 0 mismatches")


def test_paged_tp_degree_invariance():
    cfg, layers, xs = _setup(3, seed=67)
    win, comp, P = _tables(3, 9)
    slots = {0: 0, 1: 1, 2: 2}
    sched = SCHEDULE[:4]
    ref = None
    tokens = 0
    for world in (1, 2, 4, 8):
        shards = [[tp.shard_layer(m, cfg, r, world) for r in range(world)] for m in layers]
        rank_pools = [_pools(cfg, 3, P) for _ in range(world)]
        got = [_step(cfg, layers, _from(xs), None, plan, win, comp, slots, (shards, rank_pools)) for plan in sched]
        if ref is None:
            ref = got
            continue
        for a, b in zip(got, ref):
            for x, y in zip(a, b):
                assert _eq(x, y), world
                tokens += x.shape[0]
    print(f"\npaged TP 2/4/8 == TP 1 (low-bit): {tokens} token-layer outputs, 0 mismatches")


def test_full_tp_degree_invariance():
    cfg, layers, xs = _setup(1, seed=79)
    ref = None
    for world in (1, 2, 4, 8):
        shards = [[tp.shard_layer(m, cfg, r, world) for r in range(world)] for m in layers]
        states = [{} for _ in range(world)]
        with torch.no_grad():
            got = [tp.attention_full_tp(shards[i], x[:, :300].contiguous(), cfg, i, states, linear_fn=h.native_linear,
                                        dequant_fn=h.dequant, lowbit=True) for i, x in enumerate(xs)]
        if ref is None:
            ref = got
            continue
        for a, b in zip(got, ref):
            assert _eq(a, b), world


def test_paged_decode_step_cuda_graph_replay():
    cfg, layers, xs = _setup(4, seed=71)
    win, comp, P = _tables(4, 13)
    slots = {s: s for s in range(4)}
    pools = _pools(cfg, 4, P)
    lengths = [77, 130, 1, 64]
    _step(cfg, layers, _from(xs), pools, [(s, 0, L) for s, L in enumerate(lengths)], win, comp, slots)
    eager_pools = _pools(cfg, 4, P)
    _step(cfg, layers, _from(xs), eager_pools, [(s, 0, L) for s, L in enumerate(lengths)], win, comp, slots)
    sel = torch.arange(4, device="cuda")
    batch = paged.PagedBatch.make(lengths, [1] * 4, win[sel], {r: b[sel] for r, b in comp.items()}, [0, 1, 2, 3],
                                  ratios=(2,))
    xin = [torch.empty((4, cfg.hidden_size), dtype=torch.bfloat16, device="cuda") for _ in layers]

    def run():
        batch.step = {}
        return [paged.attention_paged(m, xin[i], cfg, i, pools, batch, linear_fn=h.native_linear,
                                      dequant_fn=h.dequant) for i, m in enumerate(layers)]
    for i in range(len(layers)):
        xin[i].copy_(torch.stack([xs[i][s, lengths[s]] for s in range(4)]))
    scratch = _pools(cfg, 4, P)
    for kind in ("window", "comp", "index", "state"):
        for key, t in getattr(scratch, kind).items():
            t.copy_(getattr(pools, kind)[key])
    saved = pools
    pools = scratch
    run()                                   # warm every plan / table / JIT kernel outside capture
    pools = saved
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gout = run()
    for k in range(6):
        cur = [L + k for L in lengths]
        for i in range(len(layers)):
            xin[i].copy_(torch.stack([xs[i][s, cur[s]] for s in range(4)]))
        batch.tok_pos.copy_(torch.tensor(cur, dtype=torch.int32))
        batch.p0.copy_(torch.tensor(cur, dtype=torch.int32))
        graph.replay()
        eager = _step(cfg, layers, _from(xs), eager_pools, [(s, cur[s], 1) for s in range(4)], win, comp, slots)
        for a, b in zip(gout, eager):
            assert _eq(a, b), k


def test_woa_reads_the_leaf_pair_and_the_module_weight(monkeypatch):
    """(a) ``ops.woa_fp8`` on the leaf's own (codes, scales) == ``woa_fp8_reference`` (CPU bit model) on the same
    bytes and the permuted weight: the pair is fp8_einsum's activation as it is. (b) Its BF16 decode is the module's
    wo_a (natural K order h*512 + d) applied to the leaf's output decoded per head, within FP8 rounding: the K
    permutation is right. (c) The layer output is near the BF16 recipe's (a loose sanity bound)."""
    cfg, layers, xs = _setup(1, seed=83)
    rec = _Record(monkeypatch)
    i = 4                                                     # ratio-1 KV + index source
    full = _full(cfg, layers, xs, 0, 200)
    data, sfb = rec.take()[i]
    m = layers[i]
    rows = torch.tensor([0, 1, 57, 128, 199], device="cuda")
    d, s = data[rows].contiguous(), sfb[rows].contiguous()      # [5, 8, 4096] codes, [5, 8, 128] scale bytes
    G = cfg.o_groups
    pair = (d.view(torch.float8_e4m3fn), WR.pack_act_sf(s))
    z, zs = ops.woa_fp8(m, pair, cfg, 5, h.dequant)
    w, wsf = ops.woa_fp8_weight(m, h.dequant, cfg, G)
    rz, rs = WR.woa_fp8_reference(d.view(torch.float8_e4m3fn).cpu(), s.cpu(), w.cpu(),
                                  WR.unpack_mn_major(wsf).cpu())
    assert torch.equal(z.view(torch.uint8).cpu(), rz.view(torch.uint8))
    assert torch.equal(WR.unpack_128x4(zs.cpu(), 5), rs)
    # (b) the leaf output per head in natural order, decoded: (h, 32c + j) <- c*256 + h*32 + j
    o = (d.view(torch.float8_e4m3fn).float().view(5, G, 16, 8, 32)
         * torch.exp2(s.float() - 127).view(5, G, 16, 8)[..., None])
    o = o.permute(0, 1, 3, 2, 4).reshape(5, G, 8 * 512).double()
    wa = m.wo_a.weight.double().view(G, cfg.o_lora_rank, 8 * 512)
    want = torch.einsum("tgk,gnk->tgn", o, wa).reshape(5, -1)
    got = ops.mxfp8_to_bf16(z, zs).double()
    err = h.rel(got, want)
    assert err < 0.1, err
    # (c) whole-layer sanity against the BF16 recipe (different precision: NVFP4 KV, FP8 output and wo_a)
    with torch.no_grad():
        state = {}
        bf16 = [ops.attention_full(mm, x[:, :200].contiguous(), cfg, j, state, linear_fn=h.native_linear,
                                   dequant_fn=h.dequant, recipe=3)[0] for j, (mm, x) in enumerate(zip(layers, xs))]
    errs = [h.rel(a, b) for a, b in zip(full, bf16)]
    print(f"\nwo_a decode vs module wo_a: rel {err:.4f}; low-bit vs BF16 recipe per layer: "
          + " ".join(f"{e:.3f}" for e in errs))
    assert max(errs) < 0.3, errs


def test_native_rope_table_is_vllms():
    """The low-bit recipe's table (``rope_table(native=True)``) == vLLM 0.33's GPU-built ``cos_sin_cache``
    (``build_deepseek_v4_rope``) for window-only and compressed layers at every position below 2^20; without vLLM,
    == ``precompute_freqs_cis`` evaluated on CUDA."""
    from isoexec.ops.attention.deepseek_v41_cache_sm100.reference import rope_frequencies
    from isoexec.ops.attention.deepseek_v41_cache_sm100.tests._config import published_config
    cfg = published_config()
    P = cfg.max_position_embeddings
    try:
        from vllm.models.deepseek_v41.common.rope import build_deepseek_v4_rope
    except Exception:  # noqa: BLE001 -- vLLM absent: the official program on CUDA
        build_deepseek_v4_rope = None
    for ratio in (0, 2, 1):
        cos, sin = ops.rope_table(cfg, ratio, P, "cuda", native=True)
        if build_deepseek_v4_rope is not None:
            import types
            sc = dict(cfg.rope_scaling)
            vcfg = types.SimpleNamespace(rope_parameters=dict(sc, rope_theta=cfg.rope_theta),
                                         compress_rope_theta=cfg.compress_rope_theta, rope_theta=cfg.rope_theta)
            from vllm.config import VllmConfig, set_current_vllm_config
            with set_current_vllm_config(VllmConfig()), torch.device("cuda"):     # as vLLM builds its model
                rope = build_deepseek_v4_rope(vcfg, head_dim=cfg.head_dim, rope_head_dim=cfg.qk_rope_head_dim,
                                              max_position_embeddings=P, compress_ratio=ratio)
            cache = rope.cos_sin_cache.float()
            want_c, want_s = cache[:, :32], cache[:, 32:]
        else:
            sc = cfg.rope_scaling
            with torch.device("cuda"):
                f = (rope_frequencies(64, P, 0, cfg.rope_theta, 1.0, 1.0, 1.0) if ratio == 0 else
                     rope_frequencies(64, P, sc["original_max_position_embeddings"], cfg.compress_rope_theta,
                                      sc["factor"], sc["beta_fast"], sc["beta_slow"]))
            want_c, want_s = f.real, f.imag
        assert cos.shape[0] >= P and want_c.shape == (P, 32)
        bad = int((cos[:P].view(torch.int32) != want_c.contiguous().view(torch.int32)).sum()
                  + (sin[:P].view(torch.int32) != want_s.contiguous().view(torch.int32)).sum())
        assert bad == 0, (ratio, bad)
        # rows do not depend on the table length (the paged and contiguous programs build tables of different lengths)
        sc = cfg.rope_scaling
        with torch.device("cuda"):
            f = (rope_frequencies(64, 1024, 0, cfg.rope_theta, 1.0, 1.0, 1.0) if ratio == 0 else
                 rope_frequencies(64, 1024, sc["original_max_position_embeddings"], cfg.compress_rope_theta,
                                  sc["factor"], sc["beta_fast"], sc["beta_slow"]))
        assert torch.equal(f.real.view(torch.int32), cos[:1024].view(torch.int32))
        assert torch.equal(f.imag.view(torch.int32), sin[:1024].view(torch.int32))
    # the BF16 recipe keeps the CPU table, and it is not the native one
    cpu_c, _ = ops.rope_table(cfg, 2, 1 << 16, "cuda")
    nat_c, _ = ops.rope_table(cfg, 2, 1 << 16, "cuda", native=True)
    assert not torch.equal(cpu_c[:1 << 16], nat_c[:1 << 16])
