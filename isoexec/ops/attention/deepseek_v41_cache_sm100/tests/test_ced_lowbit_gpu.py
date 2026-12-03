"""The CED decoder (``ced.py``) under the low-bit recipe (``ops.LOWBIT_RECIPE``), through the entry points the model
calls: the relations of tests/test_ced_gpu.py, bit for bit.

* trainer: ``entry_projection(lowbit=True)`` + the query side on all rows == ``attention_full(lowbit=True)`` at the
  boundary and after it (outputs, published compressed entries, index keys, top-k), floor None == floor 0;
* engine: ``entry_projection`` + ``decoder_attention_gen`` on ``PagedPools(lowbit=True)`` == ``attention_paged`` on the
  same pools (outputs and pool bytes: NVFP4 compressed records);
* bounded replay: the engine's decoder rows (this package's window lists or the engine's own) == the trainer's
  segment program;
* a recipe that disagrees with the engine's pools is refused."""
from types import SimpleNamespace

import pytest
import torch

from isoexec.ops.attention.deepseek_v41_cache_sm100 import ced, ops, paged
from isoexec.ops.attention.deepseek_v41_cache_sm100.tests import _harness as h
from isoexec.ops.attention.deepseek_v41_cache_sm100.tests import test_ced_gpu as C

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEC = C.DEC
KW = dict(linear_fn=h.native_linear, dequant_fn=h.dequant)
_eq = C._eq


def _setup(B, T, seed=7):
    cfg = h.native_cfg(heads=64, index_topk=192, candidate_blocks=32)
    layers = {i: h.make_layer(cfg, i, i) for i in DEC}
    for m in layers.values():
        m.requires_grad_(False)
    g = torch.Generator(device="cuda").manual_seed(seed)
    xs = {i: torch.randn((B, T, cfg.hidden_size), generator=g, device="cuda").to(torch.bfloat16) for i in DEC}
    return cfg, layers, xs


def _entry(cfg, layers, xs, lengths):
    hp = torch.cat([xs[4][s, :L] for s, L in enumerate(lengths)])
    pos = torch.cat([torch.arange(L) for L in lengths]).cuda()
    main, index_k, window = ced.entry_projection(layers[4], hp, cfg, 4, pos, linear_fn=h.native_linear, lowbit=True)
    cu = [0]
    for L in lengths:
        cu.append(cu[-1] + L)
    return SimpleNamespace(main_kv=main, index_k=index_k, window_kv=window), cu


def _decode(cfg, layers, xs, dkv, rows, layers_run=DEC, step=None, xin=None):
    shared, out = {}, {}
    for i in layers_run:
        x = xs[i][rows.sequence, rows.positions].contiguous() if xin is None else xin[i]
        out[i] = ops.drive(ced.decoder_attention_gen(layers[i], x, cfg, i, rows, dkv, shared, step=step, lowbit=True,
                                                     **KW))
    return out, shared


def _pools(cfg, nseq):
    P = C.MAXLEN // 64
    return paged.PagedPools(cfg, window_pages=nseq * P, comp_pages={1: nseq * P}, state_slots=nseq, max_len=C.MAXLEN,
                            layers=list(DEC), lowbit=True)


def test_trainer_split_equals_boundary_layer_and_floor_zero():
    B, T = 2, 300
    cfg, layers, xs = _setup(B, T)
    with torch.no_grad():
        state, ref = {}, {}
        for i in DEC:
            ref[i] = ops.attention_full(layers[i], xs[i], cfg, i, state, lowbit=True, **KW)
        dkv, cu = _entry(cfg, layers, xs, [T] * B)
        assert _eq(dkv.main_kv, state["compress_kv_native"])
        kc, ksf = state["index_k_native"]
        for b in range(B):
            assert _eq(dkv.index_k[0][b * T:(b + 1) * T], kc[b, :T]) and _eq(dkv.index_k[1][b * T:(b + 1) * T], ksf[b, :T])
        seq, pos = torch.arange(B).repeat_interleave(T), torch.arange(T).repeat(B)
        for floor in (None, torch.zeros(B * T, dtype=torch.int64)):
            out, shared = _decode(cfg, layers, xs, dkv, C._decoder_rows(seq, pos, cu, floor))
            for i in DEC:
                assert _eq(out[i], ref[i].reshape(B * T, -1)), (i, floor is None)
            assert _eq(shared["topk_rows"], state["topk_native"])
    print(f"\nCED trainer split == boundary layer (low-bit): {len(DEC) * B * T * 2} token-layer outputs, 0 mismatches")


def test_engine_split_equals_boundary_layer_and_floor_zero():
    cfg, layers, xs = _setup(3, C.MAXLEN, seed=17)
    win, comp = C._tables(3, 3)
    ref_pools, pools = _pools(cfg, 3), _pools(cfg, 3)
    n = 0
    with torch.no_grad():
        for plan in C.STEPS:
            xin = C._rows_in(xs, plan)
            N = xin[4].shape[0]
            rb = C._batch(plan, win, comp)
            ref = {i: paged.attention_paged(layers[i], xin[i], cfg, i, ref_pools, rb, **KW) for i in DEC}
            batch = C._batch(plan, win, comp)
            step = SimpleNamespace(pools=pools, batch=batch)
            assert ced.entry_projection(layers[4], xin[4], cfg, 4, batch.tok_pos, linear_fn=h.native_linear,
                                        step=step, lowbit=True) is None
            for floor in (None, torch.zeros(N, dtype=torch.int64)):
                rows = C._engine_rows(batch, torch.arange(N, device="cuda"), floor)
                out, _ = _decode(cfg, layers, xs, None, rows, step=step, xin=xin)
                for i in DEC:
                    assert _eq(out[i], ref[i]), (plan, i, floor is None)
                    n += N
            for a, b in zip(C._pool_bytes(pools), C._pool_bytes(ref_pools)):
                assert torch.equal(a, b), plan
        assert pools.comp[4].shape[-1] == 288
        with pytest.raises(ValueError):            # the BF16 recipe on low-bit pools
            ced.entry_projection(layers[4], xin[4], cfg, 4, batch.tok_pos, linear_fn=h.native_linear, step=step)
    print(f"\nCED engine split == attention_paged (low-bit): {n} token-layer outputs, 0 mismatches")


def _replay_engine(cfg, layers, xs, engine_lists):
    win, comp = C._tables(3, 7)
    pools = _pools(cfg, 3)
    start = {s: max(0, P - C.W) for s, P in C.PROMPTS.items()}
    eng = {}
    for plan in C.STEPS:
        xin = C._rows_in(xs, plan)
        N = xin[4].shape[0]
        batch = C._batch(plan, win, comp, engine_lists)
        step = SimpleNamespace(pools=pools, batch=batch)
        ced.entry_projection(layers[4], xin[4], cfg, 4, batch.tok_pos, linear_fn=h.native_linear, step=step,
                             lowbit=True)
        seqs = torch.cat([torch.full((c,), s) for s, a, c in plan])
        poss = torch.cat([torch.arange(a, a + c) for s, a, c in plan])
        s_row = torch.tensor([start[int(s)] for s in seqs])
        keep = torch.nonzero(poss >= s_row).reshape(-1)
        all4, _ = _decode(cfg, layers, xs, None, C._engine_rows(batch, torch.arange(N, device="cuda"), None),
                          layers_run=(4,), step=step, xin=xin)
        if keep.numel() == 0:
            continue
        sel = keep.cuda()
        rows = C._engine_rows(batch, sel, s_row[keep])
        out, _ = _decode(cfg, layers, xs, None, rows, step=step, xin={i: xin[i][sel].contiguous() for i in DEC})
        assert _eq(out[4], all4[4][sel]), plan
        for j, r in enumerate(keep.tolist()):
            eng[(int(seqs[r]), int(poss[r]))] = {i: out[i][j] for i in DEC}
    return eng, start


def test_engine_replay_rows_equal_trainer_segments():
    cfg, layers, xs = _setup(3, C.MAXLEN, seed=19)
    with torch.no_grad():
        eng, start = _replay_engine(cfg, layers, xs, False)
        eng2, _ = _replay_engine(cfg, layers, xs, True)
        ends = {s: max(a + c for t, a, c in sum(C.STEPS, []) if t == s) for s in C.PROMPTS}
        lengths = [ends[s] for s in sorted(C.PROMPTS)]
        dkv, cu = _entry(cfg, layers, xs, lengths)
        seq = torch.cat([torch.full((ends[s] - start[s],), s) for s in sorted(C.PROMPTS)])
        pos = torch.cat([torch.arange(start[s], ends[s]) for s in sorted(C.PROMPTS)])
        flo = torch.tensor([start[int(s)] for s in seq])
        tr, _ = _decode(cfg, layers, xs, dkv, C._decoder_rows(seq, pos, cu, flo))
    assert len(eng) == len(eng2) == seq.numel()
    for r in range(seq.numel()):
        key = (int(seq[r]), int(pos[r]))
        for i in DEC:
            assert _eq(eng[key][i], tr[i][r]) and _eq(eng2[key][i], tr[i][r]), (key, i)
    print(f"\nCED bounded replay engine == trainer (low-bit): {2 * len(DEC) * seq.numel()} token-layer outputs, "
          "0 mismatches")


def test_trainer_backward_deterministic_and_equal_to_boundary_layer():
    """The low-bit recipe under autograd (straight-through: ``ops.attention_lowbit``, row kind 10): the CED split's
    outputs == the unsplit layers'; gradients repeat bit for bit; parameter gradients == the unsplit layers'."""
    B, T = 2, 256
    cfg, layers, xs = _setup(B, T, seed=13)
    for m in layers.values():
        m.requires_grad_(True)
    g = torch.Generator(device="cuda").manual_seed(5)
    dy = {i: torch.randn((B * T, cfg.hidden_size), generator=g, device="cuda").to(torch.bfloat16) for i in (4, 5)}
    seq, pos = torch.arange(B).repeat_interleave(T), torch.arange(T).repeat(B)

    def run(split):
        xg = {i: xs[i].clone().requires_grad_(True) for i in (4, 5)}
        for m in layers.values():
            m.zero_grad(set_to_none=True)
        if split:
            hp = xg[4].reshape(B * T, -1)
            main, index_k, window = ced.entry_projection(layers[4], hp, cfg, 4, torch.arange(T).repeat(B).cuda(),
                                                         linear_fn=h.native_linear, lowbit=True)
            dkv = SimpleNamespace(main_kv=main, index_k=index_k, window_kv=window)
            out, _ = _decode(cfg, layers, xs, dkv, C._decoder_rows(seq, pos, [0, T, 2 * T]), layers_run=(4, 5),
                             xin={i: xg[i].reshape(B * T, -1) for i in (4, 5)})
        else:
            state = {}
            out = {i: ops.attention_full(layers[i], xg[i], cfg, i, state, lowbit=True, **KW).reshape(B * T, -1)
                   for i in (4, 5)}
        sum((out[i].float() * dy[i].float()).sum() for i in (4, 5)).backward()
        grads = [xg[4].grad, xg[5].grad] + [p.grad for i in (4, 5) for p in layers[i].parameters()]
        return [None if t is None else t.clone() for t in grads], {i: o.detach() for i, o in out.items()}

    a, oa = run(True)
    b, _ = run(True)
    c, oc = run(False)
    for i in (4, 5):
        assert _eq(oa[i], oc[i])
    assert all((x is None) == (y is None) for x, y in zip(a, b))
    assert all(x is None or _eq(x, y) for x, y in zip(a, b))           # run to run
    names = ["x4", "x5"] + [f"{i}.{n}" for i in (4, 5) for n, _ in layers[i].named_parameters()]
    diff = [n for n, x, y in zip(names, a, c) if (x is None) != (y is None) or (x is not None and not _eq(x, y))]
    print("\nlow-bit CED trainer backward: gradients differing from the unsplit layers:", diff)
    assert not [n for n in diff if not n.startswith("x")], diff
