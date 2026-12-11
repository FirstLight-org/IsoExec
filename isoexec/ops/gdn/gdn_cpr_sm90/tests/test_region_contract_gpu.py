"""The Alloy region contract of the GDN core on SM90 (kernels/section51_h100/CONTRACT.md), at the RL per-rank
head shapes, across the execution choices the host makes (decode split, the small-grid programmatic launch,
prefill mode):

* resumable(sequence position): the trainer's one call == engine chunked prefill cut at several chunk
  boundaries == decode token by token (chunk-closing steps included); the record left behind (fp32 state bits,
  open-chunk rows, position) is the single call's.
* independent(request, head): a request's bits do not depend on its batchmates or lane; a head's bits do not
  depend on other heads' inputs.
* dtypes: bf16 outputs, the exact fp32 state code (record format 3).
* repeat-run bitwise.
* the bound reduction schedule == schedule_policy's (spec.REDUCERS).
"""

from __future__ import annotations

import pytest
import torch

from isoexec.ops import schedule_policy as policy
from isoexec.ops._testing import bitwise_equal
from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G
from isoexec.ops.gdn.gdn_cpr_sm90 import spec
from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import DEV, SM90, fresh, ids, make, rows, state_equal

pytestmark = SM90

# per-rank (key heads, value heads): 35B / 9B at engine TP 8, 27B at TP 2
SHAPES = [(2, 4), (8, 24)]
CUTS = [1, 63, 64, 65, 128, 200]   # chunk boundaries and both sides of them


def test_bound_schedule_is_the_policy():
    for name, seg in spec.REDUCERS.items():
        assert (seg.S, seg.G, seg.merge) == spec.BOUND[name], name
    assert spec.REDUCER_LANES == spec.BOUND_LANES == policy.lanes()
    assert G.C == spec.CHUNK == spec.REDUCERS["token_recurrence"].S
    assert G.D == spec.HEAD_DIM


def _pieces(L, cuts):
    edges = [0] + [c for c in cuts if 0 < c < L] + [L]
    return list(zip(edges[:-1], edges[1:]))


@pytest.mark.parametrize("hk,hv", SHAPES)
@pytest.mark.parametrize("mode", ["two_pass", "fused", "prepared"])
def test_resumable_trainer_chunked_prefill_decode(hk, hv, mode):
    L = 230
    d = make([L], hk, hv, seed=7)
    with G._prefill_mode(mode):
        out_tr, _ = G.trainer_forward(*rows(d, slice(None)), d["A_log"], d["dt_bias"], d["cut"])
        one = fresh(2, hv)
        out_one = G.prefill(*rows(d, slice(None)), d["A_log"], d["dt_bias"], d["cut"], state=one, slot_in=ids([1]))
        assert out_one.dtype == torch.bfloat16 and bitwise_equal(out_tr, out_one)
        # engine chunked prefill, cut at chunk boundaries and next to them
        ch = fresh(2, hv)
        outs = []
        for a, b in _pieces(L, CUTS):
            sl = slice(a, b)
            cu = torch.tensor([0, b - a], device=DEV, dtype=torch.int32)
            outs.append(G.prefill(*rows(d, sl), d["A_log"], d["dt_bias"], cu, state=ch, slot_in=ids([1]),
                                  cu_seqlens_cpu=cu.cpu()))
        assert bitwise_equal(torch.cat(outs), out_one)
        assert state_equal(ch, one, [1])
    # decode every token after a prefix (each split; the chunk-closing steps at 63, 127, 191)
    for split in G._DECODE_SPLITS:
        st = fresh(2, hv)
        G.prefill(*rows(d, slice(0, 1)), d["A_log"], d["dt_bias"], torch.tensor([0, 1], device=DEV, dtype=torch.int32),
                  state=st, slot_in=ids([1]))
        dec = [G.decode(*rows(d, slice(t, t + 1)), d["A_log"], d["dt_bias"], st, ids([1]), split=split) for t in range(1, L)]
        assert bitwise_equal(torch.cat(dec), out_one[1:]), split
        assert state_equal(st, one, [1]), split
        assert st.S.dtype == torch.float32


@pytest.mark.parametrize("hk,hv", SHAPES)
@pytest.mark.parametrize("batch", [8, 100])   # 100 x hv heads: past the programmatic-launch gate at hv = 4
def test_decode_request_independent_of_batch_and_lane(hk, hv, batch):
    """Lane 0's request alone == the same request at lane `batch // 3` of a batch with ragged phases."""
    g = torch.Generator(device=DEV).manual_seed(3)
    steps = 140
    lens = [steps + 64] + [int(x) for x in torch.randint(1, 200, (batch - 1,), generator=torch.Generator().manual_seed(5))]
    d = make(lens, hk, hv, seed=11)
    cu = d["cu"]
    lane = batch // 3
    order = list(range(1, batch))
    order.insert(lane, 0)
    for split in (None, 1, 4):
        solo, many = fresh(2, hv), fresh(batch + 1, hv)
        # prefixes: request 0 gets 10 tokens; the others a ragged prefix of their own
        pre = [10] + [max(1, l - 64) for l in lens[1:]]
        for n in range(batch):
            sl = slice(cu[n], cu[n] + pre[n])
            G.prefill(*rows(d, sl), d["A_log"], d["dt_bias"], torch.tensor([0, pre[n]], device=DEV, dtype=torch.int32),
                      state=many, slot_in=ids([n + 1]))
        G.prefill(*rows(d, slice(0, 10)), d["A_log"], d["dt_bias"], torch.tensor([0, 10], device=DEV, dtype=torch.int32),
                  state=solo, slot_in=ids([1]))
        for t in range(steps):
            idx = [cu[n] + pre[n] + t if pre[n] + t < lens[n] else cu[0] for n in order]
            slots = [n + 1 if pre[n] + t < lens[n] else -1 for n in order]
            r = torch.tensor(idx, device=DEV)
            ob = G.decode(*rows(d, r), d["A_log"], d["dt_bias"], many, ids(slots), split=split)
            r0 = torch.tensor([cu[0] + 10 + t], device=DEV)
            oa = G.decode(*rows(d, r0), d["A_log"], d["dt_bias"], solo, ids([1]), split=split)
            assert bitwise_equal(ob[lane:lane + 1], oa), (split, t)
        assert state_equal(many, solo, [1], [1])


@pytest.mark.parametrize("hk,hv", SHAPES)
def test_head_independent_of_other_heads(hk, hv):
    """A value head's outputs and record do not depend on any other head's inputs (prefill and decode)."""
    d = make([150, 90], hk, hv, seed=21)
    e = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in d.items()}
    h, hq = hv - 1, (hv - 1) // (hv // hk)
    g = torch.Generator(device=DEV).manual_seed(9)
    for name in ("v", "a", "b"):
        x = e[name]
        noise = torch.randn(x.shape, device=DEV, generator=g).to(x.dtype)
        mask = torch.ones_like(x, dtype=torch.bool)
        mask[:, h] = False
        e[name] = torch.where(mask, noise, x)
    for name in ("q", "k"):
        x = e[name]
        noise = torch.randn(x.shape, device=DEV, generator=g).to(x.dtype)
        mask = torch.ones_like(x, dtype=torch.bool)
        mask[:, hq] = False
        e[name] = torch.where(mask, noise, x)
    res = []
    for src in (d, e):
        st = fresh(3, hv)
        o = G.prefill(*rows(src, slice(None)), src["A_log"], src["dt_bias"], src["cut"], state=st, slot_in=ids([1, 2]))
        r = torch.tensor([0, 150], device=DEV)
        od = G.decode(*rows(src, r), src["A_log"], src["dt_bias"], st, ids([1, 2]))
        res.append((o[:, h], od[:, h], st.data[1:, h]))
    for x, y in zip(*res):
        assert bitwise_equal(x, y)


@pytest.mark.parametrize("hk,hv", SHAPES)
def test_repeat_runs_are_bitwise(hk, hv):
    lens = [300, 64, 17, 129]
    d = make(lens, hk, hv, seed=31)
    results = []
    for _ in range(2):
        st = fresh(len(lens) + 1, hv)
        o = G.prefill(*rows(d, slice(None)), d["A_log"], d["dt_bias"], d["cut"], state=st,
                      slot_in=ids(range(1, len(lens) + 1)), cu_seqlens_cpu=torch.tensor(d["cu"]))
        r = torch.tensor([c for c in d["cu"][:-1]], device=DEV)
        outs = [G.decode(*rows(d, r), d["A_log"], d["dt_bias"], st, ids(range(1, len(lens) + 1))) for _ in range(70)]
        results.append(torch.cat([o.flatten().view(torch.uint8), torch.stack(outs).flatten().view(torch.uint8), st.data.flatten()]))
    assert bitwise_equal(results[0], results[1])
