"""Head sharding at every parallel degree the RL deployments use (region contract: independent(head), engine ==
trainer, resumable): a rank's value heads computed alone -- at that rank's head count, so with the execution
plan the host chooses for it (prefill mode, decode split, tuned split table, sweep rows) -- are bit for bit the
same heads of the full-model (TP = 1) computation, for the trainer's one call, the engine's chunked prefill
through the record pool and token-by-token decode, and the records left behind.

Degrees: engine TP 1/2/4/8, trainer TP 4 and the trainer's head-wise CP (``collectives.cp_heads``: TP 4 x CP 2
runs 1/8 of the heads per rank, the same cut as degree 8). Shapes: Qwen3.5-35B-A3B (16 key / 32 value heads)
and Qwen3.8-27B (16 / 48). The layer-level test adds the width-4 conv (``conv_sm90``: engine varlen + update
vs the trainer's packed conv) on the rank's channel slice, through ``CprSm90GDN``.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G
from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import DEV, SM90, fresh, ids, make, rows, state_equal

pytestmark = SM90

MODELS = {"35b": (16, 32), "27b": (16, 48)}
DEGREES = (1, 2, 4, 8)
LANES = [300, 77, 129, 64, 1, 191]   # ragged: chunk-aligned, one-token, and both sides of 64 / 128 / 192
CUTS = (1, 63, 64, 65, 200)          # the engine's chunked-prefill split points (absolute positions)
N_DECODE = 70                         # decode steps past a chunk-closing step for every sequence long enough


def _heads(d, hk, hv, deg, r):
    """Rank ``r``'s slice of ``d`` at degree ``deg``: key heads and value heads cut into ``deg`` contiguous blocks
    (Megatron/vLLM column-parallel q/k/v and the per-head A_log/dt_bias)."""
    ks, vs = slice(r * hk // deg, (r + 1) * hk // deg), slice(r * hv // deg, (r + 1) * hv // deg)
    out = {n: d[n][:, ks].contiguous() for n in ("q", "k")}
    out.update({n: d[n][:, vs].contiguous() for n in ("v", "a", "b")})
    out.update(A_log=d["A_log"][vs].contiguous(), dt_bias=d["dt_bias"][vs].contiguous(), cu=d["cu"], cut=d["cut"])
    return out, vs


def _engine_prefill(d, hv, mode_ctx, n_decode):
    """Chunked prefill of every sequence's first ``len - n_decode`` tokens, all sequences packed into each call
    (the engine's mixed chunk), cut at CUTS; returns (outputs scattered into [T, hv, 128], state)."""
    cu, L = d["cu"], len(d["cu"]) - 1
    lens = [cu[i + 1] - cu[i] for i in range(L)]
    stop = [max(1, n - n_decode) if n > n_decode else n for n in lens]
    edges = [sorted({0, s} | {c for c in CUTS if c < s}) for s in stop]
    st = fresh(L + 1, hv)
    out = torch.zeros(cu[-1], hv, 128, device=DEV, dtype=torch.bfloat16)
    for step in range(max(len(e) for e in edges) - 1):
        seqs = [i for i in range(L) if step + 1 < len(edges[i])]
        idx = torch.cat([torch.arange(cu[i] + edges[i][step], cu[i] + edges[i][step + 1]) for i in seqs]).to(DEV)
        qsl = [0]
        for i in seqs:
            qsl.append(qsl[-1] + edges[i][step + 1] - edges[i][step])
        cuts = torch.tensor(qsl, dtype=torch.int32)
        with mode_ctx():
            out[idx] = G.prefill(*rows(d, idx), d["A_log"], d["dt_bias"], cuts.to(DEV), state=st,
                                 slot_in=ids(i + 1 for i in seqs), cu_seqlens_cpu=cuts)
    return out, st, stop, lens


def _decode_rest(d, st, stop, lens, split, out):
    cu = d["cu"]
    for t in range(max(n - s for n, s in zip(lens, stop))):
        live = [i for i in range(len(lens)) if stop[i] + t < lens[i]]
        r = torch.tensor([cu[i] + stop[i] + t for i in live], device=DEV)
        out[r] = G.decode(*rows(d, r), d["A_log"], d["dt_bias"], st, ids(i + 1 for i in live), split=split)
    return out


def _modes():
    import contextlib

    return [("auto", contextlib.nullcontext)] + [(m, (lambda m=m: G._prefill_mode(m))) for m in
                                                 ("two_pass", "fused", "prepared")]


@pytest.mark.parametrize("model", sorted(MODELS))
def test_every_degree_gives_the_full_models_head_bits(model):
    hk, hv = MODELS[model]
    full = make(LANES, hk, hv, seed=51)
    host = torch.tensor(full["cu"], dtype=torch.int64)
    want, _ = G.trainer_forward(*rows(full, slice(None)), full["A_log"], full["dt_bias"], full["cut"],
                                cu_seqlens_cpu=host)
    # The full model's records after the whole sequences: every rank's records must be its slice of these.
    ref_state = fresh(len(LANES) + 1, hv)
    G.prefill(*rows(full, slice(None)), full["A_log"], full["dt_bias"], full["cut"], state=ref_state,
              slot_in=ids(range(1, len(LANES) + 1)), cu_seqlens_cpu=host)
    for deg in DEGREES:
        for r in range(deg):
            d, vs = _heads(full, hk, hv, deg, r)
            lhv = vs.stop - vs.start
            ref_slice = G.CprState(ref_state.data[:, vs].contiguous())
            for name, ctx in _modes():
                with ctx():
                    tr, _ = G.trainer_forward(*rows(d, slice(None)), d["A_log"], d["dt_bias"], d["cut"],
                                              cu_seqlens_cpu=host)
                assert bitwise_equal(tr, want[:, vs]), (model, deg, r, name, "trainer")
                pre, st, stop, lens = _engine_prefill(d, lhv, ctx, N_DECODE)
                done = [i for i in range(len(LANES)) if stop[i] == lens[i]]
                for i in done:
                    a, b = full["cu"][i], full["cu"][i + 1]
                    assert bitwise_equal(pre[a:b], want[a:b, vs]), (model, deg, r, name, "prefill", i)
                splits = (None,) + G._DECODE_SPLITS if name == "auto" else (None,)
                for split in splits:
                    s2 = G.CprState(st.data.clone())
                    got = _decode_rest(d, s2, stop, lens, split, pre.clone())
                    assert bitwise_equal(got, want[:, vs]), (model, deg, r, name, "decode", split)
                    assert state_equal(s2, ref_slice, range(1, len(LANES) + 1)), (model, deg, r, name, split)


@pytest.mark.parametrize("model", sorted(MODELS))
def test_tuned_split_table_per_rank_shape_keeps_bits(model):
    """The pool measures its own decode split table per (hv, hk) at bind (``tune_decode_split``), so ranks of
    different degrees pick different splits for one batch size; the outputs still equal the full model's."""
    hk, hv = MODELS[model]
    full = make([200] * 8, hk, hv, seed=3)
    host = torch.tensor(full["cu"], dtype=torch.int64)
    want, _ = G.trainer_forward(*rows(full, slice(None)), full["A_log"], full["dt_bias"], full["cut"],
                                cu_seqlens_cpu=host)
    for deg in (2, 8):
        d, vs = _heads(full, hk, hv, deg, deg - 1)
        lhv, lhk = vs.stop - vs.start, hk // deg
        before = dict(G._SPLIT_TABLE)
        try:
            G.tune_decode_split(lhv, lhk, trials=1)
            pre, st, stop, lens = _engine_prefill(d, lhv, _modes()[0][1], 80)
            got = _decode_rest(d, st, stop, lens, None, pre)
            assert bitwise_equal(got, want[:, vs]), (model, deg)
        finally:
            G._SPLIT_TABLE.clear()
            G._SPLIT_TABLE.update(before)


@pytest.fixture
def _engine_env(monkeypatch):
    monkeypatch.setenv("ISOEXEC_GDN_KERNEL", "cpr")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_KERNELS", "1")
    monkeypatch.setenv("ISOEXEC_GDN_CHUNKED_PREFILL", "1")
    monkeypatch.setenv("ISOEXEC_GDN_CPR_DECODE_TUNE", "0")
    for name in ("ISOEXEC_GDN_NATIVE_STATE", "ISOEXEC_GDN_CPR_APC", "ISOEXEC_GDN_CPR_SLEEP"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def _conv_sm90_installed():
    """``conv.short`` -> conv_sm90 for the test only. ``install()`` rebinds ``gdn_ops.gdn_native_conv`` and the
    vendored conv entries process-wide; left installed, every later test of the process gets the SM90 conv."""
    from isoexec.ops.gdn.conv_sm90 import integration as conv_integration

    mine = not conv_integration._INSTALLED
    conv_integration.install()
    yield
    if mine:
        conv_integration.uninstall()


@pytest.mark.parametrize("model,deg", [("35b", 8), ("35b", 4), ("27b", 2), ("27b", 4)])
def test_engine_layer_at_its_tp_equals_the_trainer_layer(_engine_env, _conv_sm90_installed, model, deg):
    """conv + core through ``CprSm90GDN`` at the engine's per-rank shape (two chunked-prefill calls, then decode)
    equals the trainer's conv + core on the full model's heads, rank by rank (first and last rank)."""
    from isoexec.ops.gdn.conv_sm90 import ops as conv_ops
    from isoexec.ops.gdn.gdn_cpr_sm90 import build_state_pool

    hk, hv = MODELS[model]
    D = 128
    g = torch.Generator(device=DEV).manual_seed(17)
    lens = [190, 140, 129]
    T = sum(lens)
    rnd = lambda *s: torch.randn(*s, generator=g, device=DEV).to(torch.bfloat16)
    x = rnd(T, (2 * hk + hv) * D)
    a, b = rnd(T, hv), rnd(T, hv)
    w = (torch.randn(x.shape[1], 4, generator=g, device=DEV) * 0.5).to(torch.bfloat16)
    A_log = torch.log(torch.empty(hv, device=DEV).uniform_(1, 16, generator=g))
    dt_bias = torch.randn(hv, device=DEV, generator=g) * 0.5
    cu = [0]
    for n in lens:
        cu.append(cu[-1] + n)
    cut = torch.tensor(cu, device=DEV, dtype=torch.int32)
    # trainer: the full model's layer (TP = 1)
    y = conv_ops.conv(x, w, None, cu_seqlens=cut, activation="silu")
    kd = hk * D
    q, k, v = (y[:, :kd].view(T, hk, D), y[:, kd:2 * kd].view(T, hk, D), y[:, 2 * kd:].view(T, hv, D))
    want, _ = G.trainer_forward(q, k, v, a, b, A_log, dt_bias, cut, cu_seqlens_cpu=torch.tensor(cu))
    for r in (0, deg - 1):
        ks = slice(r * kd // deg, (r + 1) * kd // deg)
        vcols = slice(2 * kd + r * hv * D // deg, 2 * kd + (r + 1) * hv * D // deg)
        vs = slice(r * hv // deg, (r + 1) * hv // deg)
        cols = torch.cat([torch.arange(kd, device=DEV)[ks], kd + torch.arange(kd, device=DEV)[ks],
                          torch.arange(x.shape[1], device=DEV)[vcols]])
        xr, wr = x[:, cols].contiguous(), w[cols].contiguous()
        pool = build_state_pool(max_num_seqs=8, chunk_size=64, conv_weight=wr, conv_bias=None,
                                A_log=A_log[vs].contiguous(), dt_bias=dt_bias[vs].contiguous(),
                                num_k_heads=hk // deg, head_k_dim=D, num_v_heads=hv // deg, head_v_dim=D,
                                activation="silu", dtype=torch.bfloat16, device=DEV)
        slots_cpu = [5, 2, 7]
        slots = torch.tensor(slots_cpu, device=DEV, dtype=torch.int32)
        got = torch.zeros(T, hv // deg, D, device=DEV, dtype=torch.bfloat16)
        ar, br = a[:, vs].contiguous(), b[:, vs].contiguous()
        n_dec = 66
        firsts = [37, 64, 40]   # first chunk per request (one at a chunk boundary), the second runs to len - n_dec
        for call in range(2):
            spans = [(cu[i] + (0 if call == 0 else firsts[i]),
                      cu[i] + (firsts[i] if call == 0 else lens[i] - n_dec)) for i in range(3)]
            qsl = [0]
            for lo, hi in spans:
                qsl.append(qsl[-1] + hi - lo)
            idx = torch.cat([torch.arange(lo, hi) for lo, hi in spans]).to(DEV)
            got[idx] = pool.prefill(slots, slots_cpu, xr[idx], ar[idx], br[idx], qsl, has_initial_state=[call == 1] * 3)
        for t in range(n_dec):
            idx = torch.tensor([cu[i] + lens[i] - n_dec + t for i in range(3)], device=DEV)
            got[idx] = pool.decode(slots, xr[idx].clone(), ar[idx], br[idx])
        torch.cuda.synchronize()
        assert bitwise_equal(got, want[:, vs]), (model, deg, r)
