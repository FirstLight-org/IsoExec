"""GPU battery of the native GLM pooled selector (README section 2): accuracy, the generated score schedule bit for
bit against the CPU interpreter, the declared top-k order, and the execution relations (decode == prefill == chunked
prefill, batch and padding invariance, CUDA-graph decode)."""

from __future__ import annotations

import pytest
import torch

from ._common import padded_mask, requires_sm100, selector_inputs, tally

pytestmark = requires_sm100

from isoexec.ops.attention.glm_kpool_sm100 import ops  # noqa: E402
from isoexec.ops.attention.glm_kpool_sm100 import reference as ref  # noqa: E402

P = 4
BAT = "selector"


def _stages(q, k, gate, ape, w, mask, topk, cfg=None):
    first, count = ops.mask_extent(mask)
    pooled = ops.pool_keys(k, gate, ape, first, count, P)
    scores = ops.pool_scores(q, w, pooled, first, count, k.shape[1], P, cfg=cfg)
    table = ops.topk_table(scores, first, count, k.shape[1], P, topk)
    return pooled, scores, table


def _bf16_ulps(a, b):
    ai = a.view(torch.int16).int()
    bi = b.view(torch.int16).int()
    ai = torch.where(ai < 0, -32768 - ai, ai)
    bi = torch.where(bi < 0, -32768 - bi, bi)
    return (ai - bi).abs()


CASES = [
    # (B, T, pads, topk)
    (2, 37, [(0, 0), (5, 3)], 16),
    (3, 300, [(0, 0), (17, 0), (0, 41)], 64),
    (2, 1100, [(0, 0), (130, 7)], 2048),
    (1, 4100, [(0, 0)], 2048),
    (2, 2600, [(3, 0), (0, 0)], 512),
]


@pytest.mark.parametrize("b,t,pads,topk", CASES)
def test_pool_vs_float64_oracle(b, t, pads, topk):
    """|kernel - fp64 equation| within what flipping each bf16 rounding decision can move it."""
    q, k, gate, ape, w = selector_inputs(b, t, t, seed=t)
    mask = padded_mask(b, t, pads)
    pooled, _, _ = _stages(q, k, gate, ape, w, mask, topk)
    want = ref.pool_oracle(k, gate, ape, mask, P)
    bound = ref.pool_error_bound(k, gate, ape, mask, P)
    first, count = ops.mask_extent(mask)
    over, same, n = 0, 0, 0
    for r in range(b):
        npool = int(count[r]) // P
        err = (pooled[r, :npool].double() - want[r, :npool].double()).abs()
        over += int((err > bound[r, :npool]).sum())
        same += int((err == 0).sum())
        n += err.numel()
    tally(BAT, "pool_vs_fp64_boundary_oracle", n, over)
    assert over == 0 and same >= 0.999 * n, (over, same, n)


@pytest.mark.parametrize("b,t,pads,topk", CASES)
def test_pool_vs_recipe_emulation(b, t, pads, topk):
    """The declared fp32 program re-stated in torch: bit-equal up to expf-vs-torch.exp ulps."""
    q, k, gate, ape, w = selector_inputs(b, t, t, seed=t + 11)
    mask = padded_mask(b, t, pads)
    pooled, _, _ = _stages(q, k, gate, ape, w, mask, topk)
    want = ref.pool_emulation(k, gate, ape, mask, P)
    first, count = ops.mask_extent(mask)
    diff, n = 0, 0
    for r in range(b):
        npool = int(count[r]) // P
        diff += int((pooled[r, :npool].view(torch.int16) != want[r, :npool].view(torch.int16)).sum())
        n += npool * 128
    tally(BAT, "pool_vs_recipe_emulation", n, int(diff > n // 10000))
    assert diff <= n // 10000, (diff, n)


@pytest.mark.parametrize("b,t,pads,topk", CASES)
def test_score_vs_float64(b, t, pads, topk):
    q, k, gate, ape, w = selector_inputs(b, t, t, seed=t + 1)
    mask = padded_mask(b, t, pads)
    pooled, scores, _ = _stages(q, k, gate, ape, w, mask, topk)
    want, nc, valid = ref.score_oracle(q, w, pooled, mask, t, P)
    # error bound: relative to sum_h |w_h| relu|dot| (the magnitude of the fp32 sum's terms)
    mag = torch.einsum("bth,bthp->btp", w.double().abs() * 32 ** -0.5,
                       (torch.einsum("bthd,bpd->bthp", q.double(), pooled.double()).abs() * 128 ** -0.5))
    n = 0
    worst = 0.0
    for r in range(b):
        for i in range(t):
            m = int(nc[r, i])
            if m == 0:
                continue
            err = (scores[r, i, :m].double() - want[r, i, :m]).abs() / mag[r, i, :m].clamp_min(1e-30)
            worst = max(worst, float(err.max()))
            n += m
    tally(BAT, "score_vs_fp64", n, int(worst > 2e-6))
    assert worst <= 2e-6, worst


@pytest.mark.parametrize("b,t,pads,topk", CASES)
def test_topk_stage_bitwise(b, t, pads, topk):
    q, k, gate, ape, w = selector_inputs(b, t, t, seed=t + 2)
    mask = padded_mask(b, t, pads)
    _, scores, table = _stages(q, k, gate, ape, w, mask, topk)
    want = ref.table_from_scores(scores.cpu(), mask.cpu(), t, t, P, topk)
    mism = int((table.cpu() != want).any(-1).sum())
    tally(BAT, "topk_stage_vs_declared_order", b * t, mism)
    assert mism == 0


def test_topk_ties_and_zero_signs():
    """All-equal scores (zero weights): the lowest pool ids win, in ascending order; -0 == +0."""
    b, t, topk = 2, 200, 16
    q, k, gate, ape, w = selector_inputs(b, t, t, seed=3)
    w = torch.zeros_like(w)
    w[1] = -0.0
    mask = padded_mask(b, t, [(0, 0), (9, 0)])
    _, scores, table = _stages(q, k, gate, ape, w, mask, topk)
    want = ref.table_from_scores(scores.cpu(), mask.cpu(), t, t, P, topk)
    assert torch.equal(table.cpu(), want)
    f = 9
    row = table[1, 150, :topk].tolist()
    assert row == [f + j for j in range(topk)]
    tally(BAT, "tie_policy_lowest_pool", 2 * t, 0)


def test_nan_scores_rank_highest():
    b, t, topk = 1, 120, 8
    q, k, gate, ape, w = selector_inputs(b, t, t, seed=4)
    scores = torch.randn(b, t, t // P, device="cuda")
    scores[0, :, 5] = float("nan")
    first, count = ops.mask_extent(torch.ones(b, t, dtype=torch.bool, device="cuda"))
    table = ops.topk_table(scores, first, count, t, P, topk)
    want = ref.table_from_scores(scores.cpu(), torch.ones(b, t, dtype=torch.bool), t, t, P, topk)
    assert torch.equal(table.cpu(), want)
    assert table[0, 100, :P].tolist() == [20, 21, 22, 23]
    tally(BAT, "nan_highest", t, 0)


@pytest.mark.parametrize("b,t,pads,topk", CASES[:3])
def test_score_configs_bit_identical(b, t, pads, topk):
    q, k, gate, ape, w = selector_inputs(b, t, t, seed=t + 5)
    mask = padded_mask(b, t, pads)
    first, count = ops.mask_extent(mask)
    _, base, _ = _stages(q, k, gate, ape, w, mask, topk, cfg=0)
    _, nc, _ = ref.score_oracle(q, w, ops.pool_keys(k, gate, ape, first, count, P), mask, t, P)
    j = torch.arange(base.shape[-1], device="cuda")
    live = j[None, None] < nc[..., None]
    for cfg in (1, 2, 3):
        _, other, _ = _stages(q, k, gate, ape, w, mask, topk, cfg=cfg)
        assert torch.equal(base[live].view(torch.int32), other[live].view(torch.int32)), cfg
    tally(BAT, "score_execution_configs", int(live.sum()) * 2, 0)


def test_repeat_bitwise():
    b, t, topk = 2, 3000, 2048
    q, k, gate, ape, w = selector_inputs(b, t, t, seed=6)
    mask = padded_mask(b, t, [(0, 0), (77, 11)])
    first = ops.glm_kpool_select(q, k, gate, ape, w, mask, topk=topk, pool_size=P)
    for _ in range(5):
        assert torch.equal(first, ops.glm_kpool_select(q, k, gate, ape, w, mask, topk=topk, pool_size=P))
    tally(BAT, "repeat", 5 * b * t, 0)


def test_batch_invariance_and_left_padding_shift():
    """A row computed alone, inside a batch, and left-padded by s gives the same table (+s)."""
    t, topk = 2100, 2048
    q, k, gate, ape, w = selector_inputs(3, t, t, seed=7)
    mask = padded_mask(3, t, [(0, 0), (0, 0), (0, 0)])
    batch = ops.glm_kpool_select(q, k, gate, ape, w, mask, topk=topk, pool_size=P)
    checks = 0
    for r in range(3):
        alone = ops.glm_kpool_select(q[r:r + 1], k[r:r + 1], gate[r:r + 1], ape, w[r:r + 1],
                                     mask[r:r + 1], topk=topk, pool_size=P)
        assert torch.equal(alone[0], batch[r])
        checks += t
    s = 37
    def lpad(x):
        return torch.cat((torch.randn_like(x[:, :s].float()).to(x.dtype), x), dim=1)
    m2 = torch.ones(1, t + s, dtype=torch.bool, device="cuda")
    m2[0, :s] = False
    shifted = ops.glm_kpool_select(lpad(q[1:2]), lpad(k[1:2]), lpad(gate[1:2]), ape, lpad(w[1:2]), m2,
                                   topk=topk, pool_size=P)
    sh = shifted[0, s:]
    assert (shifted[0, :s] == -1).all()
    assert torch.equal(torch.where(sh >= 0, sh - s, sh), batch[1])
    # right padding / longer batch partners never change a row
    long = torch.cat((k[0:1], k[0:1, :100]), dim=1)
    m3 = torch.ones(1, t + 100, dtype=torch.bool, device="cuda")
    m3[0, t:] = False
    def rpad(x):
        return torch.cat((x, x[:, :100]), dim=1)
    right = ops.glm_kpool_select(rpad(q[0:1]), long, rpad(gate[0:1]), ape, rpad(w[0:1]), m3, topk=topk,
                                 pool_size=P)
    assert torch.equal(right[0, :t], batch[0]) and (right[0, t:] == -1).all()
    tally(BAT, "batch_and_padding_invariance", checks + 2 * t, 0)


def test_decode_rows_equal_prefill_rows():
    b, t, topk = 2, 2500, 2048
    q, k, gate, ape, w = selector_inputs(b, t, t, seed=8)
    mask = padded_mask(b, t, [(0, 0), (40, 0)])
    full = ops.glm_kpool_select(q, k, gate, ape, w, mask, topk=topk, pool_size=P)
    n = 0
    for pos in (40, 41, 43, 44, 300, 2047, 2048, 2091, 2499):
        dec = ops.glm_kpool_select(q[:, pos:pos + 1], k[:, :pos + 1], gate[:, :pos + 1], ape,
                                   w[:, pos:pos + 1], mask[:, :pos + 1], topk=topk, pool_size=P)
        assert torch.equal(dec[:, 0], full[:, pos]), pos
        n += b
    tally(BAT, "decode_equals_prefill", n, 0)


def test_all_padding_rows_and_short_rows():
    b, t, topk = 3, 50, 16
    q, k, gate, ape, w = selector_inputs(b, t, t, seed=9)
    mask = padded_mask(b, t, [(0, 0), (50, 0), (48, 0)])
    table = ops.glm_kpool_select(q, k, gate, ape, w, mask, topk=topk, pool_size=P)
    assert (table[1] == -1).all()
    assert (table[2, :48] == -1).all()
    assert table[2, 48].tolist() == [-1] * topk + [48, -1, -1]
    assert table[2, 49].tolist() == [-1] * topk + [48, 49, -1]
    assert table[0, 2].tolist() == [-1] * topk + [0, 1, 2]
    assert table[0, 3].tolist() == [0, 1, 2, 3] + [-1] * (topk - 4) + [-1, -1, -1]
    tally(BAT, "padding_edges", b * t, 0)


def test_chunked_prefill_tables_equal_full_prefill():
    b, t, topk = 2, 2300, 2048
    q, k, gate, ape, w = selector_inputs(b, t, t, seed=13)
    mask = padded_mask(b, t, [(0, 0), (51, 0)])
    full = ops.glm_kpool_select(q, k, gate, ape, w, mask, topk=topk, pool_size=P)
    for c0, c1 in ((0, 700), (700, 2100), (2100, 2300)):
        part = ops.glm_kpool_select(q[:, c0:c1], k[:, :c1], gate[:, :c1], ape, w[:, c0:c1], mask[:, :c1],
                                    topk=topk, pool_size=P)
        assert torch.equal(part, full[:, c0:c1]), (c0, c1)
    tally(BAT, "chunked_prefill_equals_prefill", b * t, 0)


def test_device_kv_len_cuda_graph_decode_equals_eager():
    """CUDA-graph decode: one graph captured over capacity buffers with a device key count (``kv_len``), replayed at
    every step, == the eager host-length selection bit for bit (rows at different lengths, left padding)."""
    b, L = 3, 2600
    q, k, gate, ape, w = selector_inputs(b, L, L, seed=31)
    first = torch.tensor([0, 17, 5], dtype=torch.int32, device="cuda")
    end = torch.tensor([L, L - 300, L - 41], dtype=torch.int32, device="cuda")       # each row's last key + 1
    pooled = ops.pool_keys(k, gate, ape, first, end - first, P)                     # the decode cache (capacity)
    q_buf = torch.zeros_like(q[:, :1])
    w_buf = torch.zeros_like(w[:, :1])
    kv_len = torch.zeros(b, dtype=torch.int32, device="cuda")
    count = torch.zeros(b, dtype=torch.int32, device="cuda")

    def step():
        return ops.glm_kpool_select(q_buf, k, gate, ape, w_buf, topk=2048, pool_size=P, first=first, count=count,
                                    pooled=pooled, kv_len=kv_len)

    def load(s):                                     # row r decodes position end[r] - 1 - s
        pos = (end - 1 - s).long()
        q_buf.copy_(q[torch.arange(b), pos].unsqueeze(1))
        w_buf.copy_(w[torch.arange(b), pos].unsqueeze(1))
        kv_len.copy_((pos + 1).int())
        count.copy_((pos + 1 - first.long()).int())
        return pos

    load(0)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        step()                                       # warm up (allocations, attributes) outside the capture
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = step()
    n = 0
    for st in (0, 1, 2, 3, 97, 600):
        pos = load(st)
        graph.replay()
        torch.cuda.synchronize()
        for r in range(b):
            p = int(pos[r])
            want = ops.glm_kpool_select(q[r:r + 1, p:p + 1], k[r:r + 1, :p + 1], gate[r:r + 1, :p + 1], ape,
                                        w[r:r + 1, p:p + 1], topk=2048, pool_size=P, first=first[r:r + 1],
                                        count=(torch.tensor([p + 1], device="cuda") - first[r:r + 1]).int())
            assert torch.equal(out[r:r + 1], want), (st, r)
            n += want.numel()
    tally(BAT, "cuda_graph_kv_len_equals_eager", n, 0)


def test_score_schedule_bitwise_vs_cpu_interpreter():
    """The generated schedule (idot: one K16 chain from +0; iscore: ONE segment of 32 heads on 8 lanes, adjacent
    tree, + 0) executed on the CPU == the score kernel, bit for bit, including adversarial terms (-0 weights, exact
    cancellation, wide magnitudes) that separate it from a two-segment sum."""
    import numpy as np

    b, t, topk = 2, 420, 64
    q, k, gate, ape, w = selector_inputs(b, t, t, seed=17)
    w[0, 5] = -0.0
    w[0, 7, ::2] = -w[0, 7, 1::2]
    q[1, 9] = (q[1, 9].float() * 2.0 ** 6).bfloat16()
    w[1, 11, :8] = (w[1, 11, :8].float() * 2.0 ** 9).bfloat16()
    mask = padded_mask(b, t, [(0, 0), (13, 2)])
    pooled, scores, _ = _stages(q, k, gate, ape, w, mask, topk)
    first, count = ops.mask_extent(mask)
    n = mism = 0
    for r in range(b):
        f, c = int(first[r]), int(count[r])
        for i in (f, f + 3, f + 4, f + 5, f + 7, f + 9, f + 11, f + 130, f + 250, f + 333, f + c - 1):
            nc = (i - f + 1) // P
            if nc == 0:
                continue
            want = ref.score_interpreter(q[r, i], w[r, i], pooled[r, :nc])
            got = scores[r, i, :nc].cpu().numpy()
            mism += int((want.view(np.int32) != got.view(np.int32)).sum())
            n += nc
    tally(BAT, "score_schedule_vs_cpu_interpreter", n, mism)
    assert n > 500 and mism == 0, (n, mism)


def test_head_sum_is_one_segment_of_32_on_8_lanes():
    """Structure probe through the kernel: with dots made exact powers of two (q = e_0 * 2^a_h, pooled key = e_0),
    the score is a pure function of the 32 terms; terms chosen so that the policy's order and a two-segment order
    (two halves of 16 heads) round differently."""
    import numpy as np

    t = 8
    q = torch.zeros(1, t, 32, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(1, t, 128, device="cuda", dtype=torch.bfloat16)
    gate = torch.zeros_like(k)
    ape = torch.zeros(P, 128, device="cuda", dtype=torch.bfloat16)
    k[..., 0] = 1.0
    g = torch.Generator().manual_seed(5)
    expo = torch.randint(-12, 13, (t, 32), generator=g).float()
    q[0, :, :, 0] = (2.0 ** expo).to("cuda", torch.bfloat16)
    w = torch.randn(1, t, 32, generator=g).to("cuda", torch.bfloat16)
    mask = torch.ones(1, t, dtype=torch.bool, device="cuda")
    pooled, scores, _ = _stages(q, k, gate, ape, w, mask, 4)
    diff_old = n = 0
    for i in (3, 7):
        want = ref.score_interpreter(q[0, i], w[0, i], pooled[0, :(i + 1) // P])
        got = scores[0, i, :(i + 1) // P].cpu().numpy()
        assert (want.view(np.int32) == got.view(np.int32)).all()
        # the two-segment order: two 16-head halves, each 8 lanes of pairs + tree, then half0 + half1
        hs, ds = np.float32(32 ** -0.5), np.float32(128 ** -0.5)
        dot = (q[0, i, :, 0].float() * pooled[0, 0, 0].float()).cpu().numpy()
        v = ((w[0, i].float().cpu().numpy() * hs).astype(np.float32) * np.maximum(dot * ds, 0).astype(np.float32)).astype(np.float32)
        old = (ref.head_sum_lanes(v[:16]) + ref.head_sum_lanes(v[16:])).astype(np.float32)
        diff_old += int(old.view(np.int32) != got[0].view(np.int32))
        n += 1
    assert diff_old >= 1          # the probe separates the two programs
    tally(BAT, "head_sum_structure", n, 0)


def test_incremental_pooled_cache_equals_full():
    """Pools appended as tokens arrive (decode / chunked prefill) == the pools of the whole sequence, and the selector
    on the cache == the selector from scratch."""
    b, t, topk = 2, 2400, 2048
    q, k, gate, ape, w = selector_inputs(b, t, t, seed=21)
    mask = padded_mask(b, t, [(0, 0), (30, 0)])
    first, count = ops.mask_extent(mask)
    full = ops.pool_keys(k, gate, ape, first, count, P)
    cache = torch.zeros_like(full)
    done = torch.zeros(b, dtype=torch.int32, device="cuda")
    for upto in (31, 34, 35, 200, 201, 202, 203, 204, 1999, 2400):
        cnt = (torch.full((b,), upto, device="cuda") - first).clamp(min=0).int().minimum(count)
        ops.pool_update(cache, k, gate, ape, first, cnt, done, P)
        done = cnt // P
    n = 0
    for r in range(b):
        m = int(count[r]) // P
        assert torch.equal(cache[r, :m].view(torch.int16), full[r, :m].view(torch.int16))
        n += m * 128
    a = ops.glm_kpool_select(q, k, gate, ape, w, mask, topk=topk, pool_size=P)
    c = ops.glm_kpool_select(q, k, gate, ape, w, mask, topk=topk, pool_size=P, pooled=cache)
    assert torch.equal(a, c)
    tally(BAT, "incremental_pooled_cache_equals_full", n + a.numel(), 0)


def test_fused_lists_are_the_members_ascending():
    """The top-k kernel's member lists == the table's members sorted ascending (pools dropped at T > 2050), padded
    with -1 to the policy's capacity, as latent rows ``b * stride + position``."""
    from isoexec.ops.attention.glm_kpool_sm100.schedule import KCAP

    b, t, topk = 2, 2700, 2048
    q, k, gate, ape, w = selector_inputs(b, t, t, seed=23)
    mask = padded_mask(b, t, [(0, 0), (45, 6)])
    table, lists = ops.glm_kpool_select(q, k, gate, ape, w, mask, topk=topk, pool_size=P, abs_list_stride=t)
    assert lists.shape == (b, t, KCAP) and KCAP == 2112
    tb = table.long()
    key = torch.where(tb >= 0, tb, torch.full_like(tb, 1 << 40)).sort(-1).values
    want = torch.where(key < (1 << 40), key + (torch.arange(b, device="cuda") * t)[:, None, None], torch.full_like(key, -1))
    assert torch.equal(lists[..., :table.shape[-1]].long(), want) and (lists[..., table.shape[-1]:] == -1).all()
    dropped = int(((table >= 0).sum(-1) == 2048 + (torch.arange(t, device="cuda")[None] - ops.mask_extent(mask)[0][:, None] + 1) % P).sum())
    assert dropped > 1000          # rows whose top-k really dropped pools
    tally(BAT, "fused_lists_equal_sorted_members", lists.numel(), 0)



def test_short_paged_members_match_emitted_abs_order():
    from isoexec.ops.attention.glm_kpool_sm100 import engine

    counts = torch.tensor([0, 1, 3, 4, 63, 64, 65, 511, 512, 2047, 2048], device="cuda", dtype=torch.int32)
    b, pages = len(counts), 32
    cache = engine.allocate(b * pages)
    gen = torch.Generator(device="cuda").manual_seed(137)
    cache.pooled.normal_(generator=gen)
    layout = torch.randperm(b * (pages + 1), device="cuda", generator=gen).int().view(b, pages + 1) % (b * pages)
    table = layout[:, :pages]
    table[1:, 0] = table[0, 0].clone()   # shared prefix, non-contiguous row pitch
    q = torch.randn(b, 1, 32, 128, device="cuda", generator=gen, dtype=torch.bfloat16)
    w = torch.randn(b, 1, 32, device="cuda", generator=gen, dtype=torch.bfloat16)
    for kind in ("random", "ties", "nan"):
        if kind == "ties":
            q.zero_()
        if kind == "nan":
            q.fill_(float("nan"))
        _, ordered = engine.select(q, w, cache, table, counts)
        assert torch.equal(ordered[:, 0], engine.causal_members(table, counts - 1))
    with pytest.raises(RuntimeError, match="causal ABS members"):
        engine.causal_members(layout, counts - 1)
