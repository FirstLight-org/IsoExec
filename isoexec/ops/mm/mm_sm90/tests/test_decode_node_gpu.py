"""The row-parallel producer at decode / small M on Hopper (pik.gemm.ti_gemm -> mm_sm90 leaf_node, FP32 leaves).

Region contract of the row-parallel linear (recipe policy_segtree, d_max = 8): BF16 operands, FP32 accumulation,
FP32 partials, the adjacent FP32 tree, one BF16 rounding at the root. Checked here at the RL row-parallel sites:

* divisible(k): every TP degree 1/2/4/8 (each rank's producer node, then the remaining tree levels) gives the
  bits of the oracle (``reference.segtree`` with the Triton chain leaf) -- so engine TP == trainer TP;
* independent(m): a row's bits do not depend on M or on the other rows (row alone, and inside batches of
  several sizes, odd ones included);
* repeat-run bitwise, and a static schedule where the sm90 decode-node plan serves (no run-time race);
* bound schedule == ``schedule_policy`` (via ``segments.schedule``): 8 leaves of K / 8, G = 1, tree merge.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from isoexec.core.arch import live_device_arch  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or live_device_arch() != "sm90", reason="needs an sm90 (H100) device"
)

D_MAX = 8

# (N, K_full) of the row-parallel sites. Qwen3.5-35B-A3B / Qwen3-30B-A3B: o_proj and GDN out_proj (2048, 4096),
# shared-expert fc2 (2048, 512). Qwen3.8-27B: o_proj / GDN out_proj (5120, 6144), down_proj (5120, 17408).
# Qwen3.5-9B: o_proj / GDN out_proj (4096, 4096), down_proj (4096, 12288). Legacy (4096, 14336).
SITES = [(2048, 4096), (2048, 512), (5120, 6144), (5120, 17408), (4096, 4096), (4096, 12288), (4096, 14336)]
MS = (1, 3, 17, 64, 100, 128, 129, 256, 384, 512, 1000)
SEED = 51


def _bits(t):
    return t.view({torch.bfloat16: torch.int16, torch.float32: torch.int32}[t.dtype])


@pytest.fixture(scope="module")
def pik():
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik
    from isoexec.ops.mm.mm_sm90 import ops

    ops.require_sm90()
    return ensure_pik()


def _operands(M, N, K):
    g = torch.Generator(device="cuda").manual_seed(SEED)
    x = torch.randn(M, K, generator=g, device="cuda").bfloat16()
    w = (torch.randn(N, K, generator=g, device="cuda")
         * torch.exp(torch.randn(N, K, generator=g, device="cuda") * 2) * 0.02).bfloat16()
    x[0] = 0  # an all-zero row (signed zeros through the chains and the tree)
    return x, w


def _tp_result(pik, x, w, K, tp):
    """Every rank's producer node (pik.gemm.ti_gemm, FP32 wire plane), then the remaining tree levels across
    ranks (the fixed adjacent FP32 tree of the owner all-reduce), rounded once to BF16."""
    from isoexec.ops.collectives.pik import gemm as pg
    from isoexec.ops.mm.mm_sm90 import reference as R

    plan = pik.ReductionPlan(num_leaves=D_MAX, leaf_dtype=torch.float32)
    k = K // tp
    nodes = []
    for r in range(tp):
        out = torch.full((x.shape[0], w.shape[0]), float("nan"), dtype=torch.float32, device="cuda")
        pg.ti_gemm(x[:, r * k:(r + 1) * k].contiguous(), w[:, r * k:(r + 1) * k].contiguous(), plan=plan,
                   tp_size=tp, tp_rank=r, k_full=K, out=out)
        nodes.append(out)
    return R.tree(nodes).to(torch.bfloat16), nodes[0]


@pytest.fixture
def no_timing(monkeypatch):
    """Records every shape whose schedule was raced (admitted + timed) at run time. Inside the static region
    (pik.gemm._sm90_decode_node) none may be: the schedule there is a function of the shape."""
    from isoexec.ops.collectives.pik import gemm as pg

    raced = []
    admit = pg._admit_schedules

    def _record(x, w, out, leaf_k, m_leaves, cands, leaf_dtype):
        raced.append((x.shape[0], leaf_k, m_leaves))
        if pg._sm90_decode_node(x.shape[0], m_leaves, leaf_k, leaf_dtype, out.dtype):
            raise AssertionError(f"a static-region shape was raced: M={x.shape[0]} leaf_k={leaf_k} m={m_leaves}")
        return admit(x, w, out, leaf_k, m_leaves, cands, leaf_dtype)

    monkeypatch.setattr(pg, "_admit_schedules", _record)
    monkeypatch.setattr(pg, "_SCHED_CACHE", {})
    pg._raced = raced
    return pg


@pytest.mark.parametrize("N,K", SITES)
def test_every_tp_equals_the_oracle_at_every_decode_M(pik, no_timing, N, K):
    from isoexec.ops.mm.mm_sm90 import reference as R
    from isoexec.ops.mm.mm_sm90 import ops

    x, w = _operands(max(MS), N, K)
    oracle = R.segtree(x, w, D_MAX, leaf=R.chain_leaf_triton)  # bf16 root
    for tp in (2, 4, 8):
        for M in MS:
            got, rank0 = _tp_result(pik, x[:M], w, K, tp)
            assert torch.equal(_bits(got), _bits(oracle[:M])), (N, K, tp, M)
            # inside the static region the schedule is the sm90 producer's plan, not a raced one
            if no_timing._sm90_decode_node(M, D_MAX // tp, K // D_MAX, torch.float32, torch.float32):
                assert all(v == "sm90seg" for k, v in no_timing._SCHED_CACHE.items()
                           if k[0] == 1 << max(0, (M - 1).bit_length()) and k[2] == K // D_MAX), M
            # repeat-run bitwise
            again, rank0b = _tp_result(pik, x[:M], w, K, tp)
            assert torch.equal(_bits(again), _bits(got)) and torch.equal(_bits(rank0b), _bits(rank0)), (tp, M)
    # TP 1 (one device, the whole tree local): its fp32 node rounds to the same bits
    whole = torch.empty((max(MS), N), dtype=torch.float32, device="cuda")
    ops.leaf_node(x, w, K // D_MAX, whole, leaf_dtype=torch.float32)
    assert torch.equal(_bits(whole.to(torch.bfloat16)), _bits(oracle))


@pytest.mark.parametrize("N,K", [(2048, 4096), (5120, 6144), (5120, 17408)])
def test_rank_node_is_batch_invariant(pik, no_timing, N, K):
    """independent(m): rank 0's node for a row is the same alone, and inside batches of every decode size."""
    from isoexec.ops.collectives.pik import gemm as pg

    plan = pik.ReductionPlan(num_leaves=D_MAX, leaf_dtype=torch.float32)
    x, w = _operands(max(MS), N, K)
    probe = x[1:2]
    for tp in (2, 4, 8):
        k = K // tp
        ws = w[:, :k].contiguous()
        alone = torch.empty((1, N), dtype=torch.float32, device="cuda")
        pg.ti_gemm(probe[:, :k].contiguous(), ws, plan=plan, tp_size=tp, k_full=K, out=alone)
        for M in MS[1:]:
            g = torch.Generator(device="cuda").manual_seed(SEED + M)
            batch = torch.randn(M, K, generator=g, device="cuda").bfloat16()
            row = M // 2
            batch[row] = probe[0]
            out = torch.empty((M, N), dtype=torch.float32, device="cuda")
            pg.ti_gemm(batch[:, :k].contiguous(), ws, plan=plan, tp_size=tp, k_full=K, out=out)
            assert torch.equal(_bits(out[row:row + 1]), _bits(alone)), (tp, M)


@pytest.mark.parametrize("N,K", SITES)
def test_bound_schedule_is_the_policy(N, K):
    """The leaves every plan walks are the policy's segments: 8 shards (d_max) of K / 8, G = 1, a tree."""
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik
    from isoexec.ops.collectives import tp_tree
    from isoexec.ops.mm.mm_sm90 import segments as seg

    pik = ensure_pik()
    pol = seg.schedule(K, D_MAX, N)
    plan = tp_tree.site_plan(pik.ReductionPlan(num_leaves=D_MAX, leaf_dtype=torch.float32), K, N)
    assert (pol.G, pol.merge) == (1, "tree")
    assert plan.num_leaves == pol.G * D_MAX and plan.leaf_k(K) == pol.S == K // D_MAX


def test_decode_node_plans_are_static_and_legal():
    """Every M in the decode range gets a legal FP32 node plan, a pure function of the shape (no timing); a rank
    that owns one leaf writes it in one launch (no workspace + copy)."""
    from isoexec.ops.mm.mm_sm90 import ops

    for N, K in SITES:
        for tp in (2, 4, 8):
            kl, m = K // tp, D_MAX // tp
            for M in list(range(1, 257)) + list(range(272, 1025, 16)):
                name = ops.choose_node_config(M, N, m, kl, torch.float32)
                assert ops._node_plan_ok(name, m, torch.float32, kl // m), (N, K, tp, M, name)
                assert name == ops.choose_node_config(M, N, m, kl, torch.float32)
                if m == 1:
                    assert ":" not in name, (N, K, tp, M, name)


def test_pair_plan_is_the_tree(pik):
    """The pair plan (two folded halves + the top add) gives the oracle's node at every m it serves."""
    from isoexec.ops.mm.mm_sm90 import reference as R
    from isoexec.ops.mm.mm_sm90 import ops, segments as seg

    N, K = 5120, 6144
    for tp in (1, 2):
        kl, m = K // tp, D_MAX // tp
        x, w = _operands(129, N, kl)
        lk = kl // m
        node = R.tree([R.chain_leaf_triton(x[:, j * lk:(j + 1) * lk], w[:, j * lk:(j + 1) * lk]) for j in range(m)])
        for name in seg._CONFIGS:
            plan = ops.PAIR_PREFIX + name
            if not ops._node_plan_ok(plan, m, torch.float32, lk):
                continue
            for M in (1, 64, 129):
                out = torch.full((M, N), float("nan"), dtype=torch.float32, device="cuda")
                ops.leaf_node(x[:M], w, lk, out, leaf_dtype=torch.float32, config=plan)
                assert torch.equal(_bits(out), _bits(node[:M])), (tp, plan, M)


@pytest.mark.parametrize("plan", ["co_128x128_t2_f32", "ws_64x128_t2_f32", "pair:co_128x128_t1_f32",
                                  "co_128x192_t1_f32", "co_128x96_t2_f32", "sw_64x96_s6_t3_f32",
                                  "split:co_128x128_f32"])
def test_padded_token_plans_are_bitwise(plan):
    """``pad:<plan>`` (token rows rounded up to the tile in a scratch copy; the TMA extent covers them) gives
    <plan>'s bits row for row, and leaves rows of x untouched."""
    from isoexec.ops.mm.mm_sm90 import ops, segments as seg

    torch.manual_seed(SEED)
    N, K = 5120, 3072
    c = seg._CONFIGS[ops._base_config(plan)]
    m = 2 if c.levels == 1 and not plan.startswith("pair:") else 4
    w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
    for M in (1, 70, 200, 280, 300):
        x = torch.randn(M, K, device="cuda").to(torch.bfloat16)
        x0 = x.clone()
        ref = torch.empty(M, N, device="cuda")
        ops.leaf_node(x, w, K // m, ref, leaf_dtype=torch.float32, config=plan)
        got = torch.full((M, N), float("nan"), device="cuda")
        ops.leaf_node(x, w, K // m, got, leaf_dtype=torch.float32, config="pad:" + plan)
        assert torch.equal(_bits(got), _bits(ref)), (plan, M)
        assert torch.equal(_bits(x), _bits(x0))
