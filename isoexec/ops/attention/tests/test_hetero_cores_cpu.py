"""The heterogeneous class's GQA cores map variable-length calls onto dense rectangles (``hetero_attn/plan.py``,
``hetero_attn/cores.py``). This checks the mapping itself on the CPU with a stand-in for the kernels: an exact
(float64) dense bottom-right-causal attention that, like the vendored kernels, knows nothing about sequences.

What a wrong mapping would break: a query row attending the wrong keys (a wrong row offset), reading another
sequence's keys or a garbage cache row (a wrong gather), or landing in another row of ``out`` (a wrong scatter).
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from isoexec.ops.attention.hetero_attn import cores  # noqa: E402
from isoexec.ops.attention.hetero_attn import plan as planner  # noqa: E402

D = 128


class _DenseSide:
    """``binding.Side.attention``'s contract in float64: one rectangle, key j valid for row i iff
    ``j <= i + Sk - Sq``; K/V rows are used as given (so a padded row that were visible would show)."""

    arch = "cpu"

    def __init__(self):
        self.calls = []

    def attention(self, q, k, v, *, scale, impl="auto", out=None, lse=None, **_):
        B, Sq, Hq, _d = q.shape
        Sk, Hk = k.shape[1], k.shape[2]
        self.calls.append((B, Sq, Sk))
        rep = Hq // Hk
        qd = q.double().permute(0, 2, 1, 3)
        kd = k.double().repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
        vd = v.double().repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
        s = torch.matmul(qd, kd.transpose(-1, -2)) * scale
        visible = torch.arange(Sk)[None, :] <= torch.arange(Sq)[:, None] + (Sk - Sq)
        s = s.masked_fill(~visible, float("-inf"))
        o = torch.matmul(torch.softmax(s, dim=-1), vd).permute(0, 2, 1, 3).to(torch.bfloat16)
        ls = torch.logsumexp(s, dim=-1).float()
        if out is not None:
            out.copy_(o)
            o = out
        return o, ls


def _sequences(lens, Hq, Hk, seed):
    g = torch.Generator().manual_seed(seed)
    T = int(sum(lens))
    q = torch.randn((T, Hq, D), generator=g).to(torch.bfloat16)
    k = torch.randn((T, Hk, D), generator=g).to(torch.bfloat16)
    v = torch.randn((T, Hk, D), generator=g).to(torch.bfloat16)
    cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32)
    return q, k, v, cu


def _alone(q, k, v, lens, scale):
    """Every sequence as its own square rectangle: the rows any grouping must reproduce."""
    side, outs, lses, at = _DenseSide(), [], [], 0
    for L in lens:
        o, ls = side.attention(q[at:at + L][None], k[at:at + L][None], v[at:at + L][None], scale=scale)
        outs.append(o[0])
        lses.append(ls[0].t())
        at += L
    return torch.cat(outs), torch.cat(lses)


def _close(got, want):
    return torch.allclose(got.float(), want.float(), rtol=0, atol=2e-2)


LENS = [1, 2, 37, 128, 129, 5, 300, 64, 1, 200]
SCALE = D ** -0.5


@pytest.mark.parametrize("call_cost", [0, planner.CALL_COST, 1 << 62], ids=["alone", "default", "one_rectangle"])
def test_packed_rows_are_each_sequences_own(monkeypatch, call_cost):
    monkeypatch.setattr(planner, "CALL_COST", call_cost)
    q, k, v, cu = _sequences(LENS, 8, 2, 0)
    want, want_lse = _alone(q, k, v, LENS, SCALE)
    side = _DenseSide()
    out, lse = cores.packed_fwd(side, q, k, v, cu, SCALE)
    assert _close(out, want) and torch.allclose(lse, want_lse, atol=1e-4)
    if call_cost == 0:      # a launch is free: sequences share a rectangle only when that costs no dropped row
        assert len(side.calls) >= len(set(LENS)) and all(B == 1 or Sq == Sk == 1 for B, Sq, Sk in side.calls)
    if call_cost == 1 << 62:
        assert side.calls == [(len(LENS), max(LENS), max(LENS))]


def _paged(k, v, lens, page, seed):
    """Shuffled blocks; garbage in unused blocks and block tails; -1 past a sequence's blocks."""
    Hk = k.shape[1]
    nblk = [-(-L // page) for L in lens]
    total = sum(nblk) + 3
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(total, generator=g).tolist()
    kc = (torch.randn((total, page, Hk, D), generator=g) * 50).to(torch.bfloat16)
    vc = (torch.randn((total, page, Hk, D), generator=g) * 50).to(torch.bfloat16)
    table = torch.full((len(lens), max(nblk)), -1, dtype=torch.int32, device="cpu")
    at = used = 0
    for b, L in enumerate(lens):
        blocks = order[used:used + nblk[b]]
        used += nblk[b]
        table[b, :nblk[b]] = torch.tensor(blocks, dtype=torch.int32)
        for j in range(L):
            kc[blocks[j // page], j % page] = k[at + j]
            vc[blocks[j // page], j % page] = v[at + j]
        at += L
    return kc, vc, table


@pytest.mark.parametrize("page", [16, 7])
@pytest.mark.parametrize("call_cost", [0, planner.CALL_COST, 1 << 62], ids=["alone", "default", "one_rectangle"])
def test_paged_prefill_continuation_and_decode_rows(monkeypatch, page, call_cost):
    monkeypatch.setattr(planner, "CALL_COST", call_cost)
    q, k, v, cu = _sequences(LENS, 8, 2, 1)
    want, _ = _alone(q, k, v, LENS, SCALE)
    kc, vc, table = _paged(k, v, LENS, page, seed=page)
    starts = np.concatenate([[0], np.cumsum(LENS)])
    k_lens = torch.tensor(LENS, dtype=torch.int32)
    cases = {
        "prefill": list(LENS),
        "decode": [1] * len(LENS),
        "continuation": [L - L // 3 for L in LENS],
        "mixed": [(L if b % 3 == 0 else (L - L // 2 if b % 3 == 1 else 1)) for b, L in enumerate(LENS)],
        "some_sequences_idle": [(0 if b % 4 == 1 else min(L, 3)) for b, L in enumerate(LENS)],
    }
    for name, q_lens in cases.items():
        idx = torch.cat([torch.arange(starts[b + 1] - q_lens[b], starts[b + 1]) for b in range(len(LENS))])
        cu_q = torch.tensor(np.concatenate([[0], np.cumsum(q_lens)]), dtype=torch.int32)
        out = torch.full((len(idx), 8, D), float("nan"), dtype=torch.bfloat16)
        cores.paged_fwd(_DenseSide(), q[idx], kc, vc, cu_q, k_lens, table, SCALE, out=out)
        assert _close(out, want[idx]), (name, page, call_cost)
    # decode at an earlier position of each sequence (the cache holds more than seqused_k says)
    pos = [max(1, L // 2) for L in LENS]
    idx = torch.tensor([int(starts[b]) + pos[b] - 1 for b in range(len(LENS))])
    out = torch.empty((len(idx), 8, D), dtype=torch.bfloat16)
    cores.paged_fwd(_DenseSide(), q[idx], kc, vc, torch.arange(len(LENS) + 1, dtype=torch.int32),
                    torch.tensor(pos, dtype=torch.int32), table, SCALE, out=out)
    assert _close(out, want[idx])


def test_the_plan_gives_every_query_row_its_own_border():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(1, 12))
        k = rng.integers(1, 400, n)
        qn = np.array([int(rng.integers(0, kk + 1)) for kk in k])
        for cost in (0, planner.CALL_COST, 1 << 62):
            saved = planner.CALL_COST
            planner.CALL_COST = cost
            try:
                rects = planner.plan(qn, k, ratio=4, max_cells=int(rng.integers(64, 4000)))
            finally:
                planner.CALL_COST = saved
            planner.check(rects, qn, k)


def test_a_bounded_staging_buffer_splits_rectangles(monkeypatch):
    monkeypatch.setattr(planner, "CALL_COST", 1 << 62)
    monkeypatch.setattr(cores, "MAX_DENSE_BYTES", 2 * D * 2 * 600)      # 600 K rows of [Hk=2, D] per rectangle
    q, k, v, cu = _sequences(LENS, 8, 2, 2)
    want, _ = _alone(q, k, v, LENS, SCALE)
    side = _DenseSide()
    out, _ = cores.packed_fwd(side, q, k, v, cu, SCALE, want_lse=False)
    assert _close(out, want)
    assert len(side.calls) > 1 and all(B * Sk <= 600 or B == 1 for B, _sq, Sk in side.calls)


def test_geometry_outside_the_recipe_is_refused_by_the_cores():
    from isoexec.ops.attention.hetero_attn.binding import UnsupportedAttention

    cu = torch.tensor([0, 4], dtype=torch.int32)
    for hq, hk, d in ((24, 4, 256), (24, 4, 128), (8, 2, 64)):
        q, k = torch.zeros((4, hq, d), dtype=torch.bfloat16), torch.zeros((4, hk, d), dtype=torch.bfloat16)
        with pytest.raises(UnsupportedAttention):
            cores.packed_fwd(_DenseSide(), q, k, k, cu, d ** -0.5)
