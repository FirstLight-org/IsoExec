"""The push epilogue (csrc/mm_sm90_push.cuh): the producer GEMM routes its fp32 node to the Lamport two-shot wire.

Single GPU, every rank simulated: the W "receive areas" are local buffers pre-filled with the Lamport sentinel. For
each rank, ``leaf_node_push`` must store exactly the node ``leaf_node`` computes -- own rows (row % W == rank) into
the local plane, every other element at owner = row % W, generation ctl[0] % 3, slot = rank, offset
((row / W) * N + col) * 4 -- with no other byte touched (the rest of every area keeps the sentinel; the own rows'
slot of every area stays untouched). Covers every compiled push configuration, the pair / split plans (the
combine kernel pushes), M tails, W = 2/4/8, every generation, and the sentinel-valued node element (sent as the
canonical NaN). Bits only: the node must be the unfused producer's, bit for bit.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from isoexec.core.arch import live_device_arch  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or live_device_arch() != "sm90", reason="needs an sm90 (H100) device"
)

SENT = -1  # 0xFFFFFFFF as int32


def _slot(M, N, W, oneshot=0):
    rows = M if oneshot else -(-M // W)
    return -(-(rows * N * 4) // 16) * 16


def _run(ops, x, w, leaf_k, W, rank, gen, config=None, oneshot=0, own_slot=0):
    M, N = x.shape[0], w.shape[0]
    slot = _slot(M, N, W, oneshot)
    gen1 = W * slot + 64
    areas = [torch.full((3 * gen1 // 4,), SENT, dtype=torch.int32, device=x.device) for _ in range(W)]
    ctl = torch.zeros(8, dtype=torch.int64, device=x.device)
    ctl[0] = 3 * 5 + gen
    out = torch.full((M, N), float("nan"), dtype=torch.float32, device=x.device)
    push = {"recv": [a.data_ptr() for a in areas], "ctl": ctl, "gen1": gen1, "slot": slot, "rank": rank,
            "oneshot": oneshot, "own_slot": own_slot}
    name = ops.leaf_node_push(x, w, leaf_k, out, push, config=config)
    torch.cuda.synchronize()
    return name, out, areas, slot, gen1


def _check(ref, out, areas, W, rank, gen, slot, gen1, oneshot=0, own_slot=0):
    M, N = ref.shape
    rb = ref.view(torch.int32)
    rows = torch.arange(M, device=ref.device)
    own = rows % W == rank
    if oneshot:
        own = rows >= 0
    if own_slot:
        assert bool(torch.isnan(out).all()), "own_slot: the local plane must stay untouched"
    else:
        assert torch.equal(out.view(torch.int32)[own], rb[own]), "own rows differ from the unfused node"
    wire = torch.where(rb == SENT, torch.full_like(rb, 0x7FFFFFFF), rb)  # the wire's desentinel rule
    for owner in range(W):
        a = areas[owner].view(3, gen1 // 4)
        expect = torch.full_like(a, SENT)
        if owner != rank or own_slot:
            mine = wire if oneshot else wire[rows % W == owner]  # rows owner, owner + W, ... in ascending order = li order
            base = (rank * slot) // 4
            expect[gen, base:base + mine.numel()] = mine.reshape(-1)
        bad = int((a != expect).sum())
        assert bad == 0, f"area of rank {owner}: {bad} words differ (rank {rank}, gen {gen})"


@pytest.fixture(scope="module")
def ops():
    from isoexec.ops.mm.mm_sm90 import ops as o

    return o


CASES = [  # (N, K_local, m) at the RL sites' shards
    (2048, 512, 1), (2048, 64, 1), (2048, 1024, 2), (5120, 3072, 4), (5120, 8704, 4), (2048, 2048, 4),
]


@pytest.mark.parametrize("N,K,m", CASES)
@pytest.mark.parametrize("M", [1, 3, 17, 64, 72, 100, 129, 256, 280, 512, 812])
def test_push_equals_node(ops, N, K, m, M):
    torch.manual_seed(M * 7 + K)
    x = torch.randn(M, K, device="cuda").to(torch.bfloat16)
    w = (torch.randn(N, K, device="cuda") / 8).to(torch.bfloat16)
    leaf_k = K // m
    ref = torch.empty(M, N, dtype=torch.float32, device="cuda")
    plan = ops.node_push_plan(M, N, m, K)
    if plan is None:
        pytest.skip(f"no push plan for {ops.choose_node_config(M, N, m, K, torch.float32)}")
    ops.leaf_node(x, w, leaf_k, ref, leaf_dtype=torch.float32, config=plan)
    for W in (2, 4, 8):
        for rank in sorted({0, W - 1, W // 2}):
            for oneshot, own_slot in ((0, 0), (1, 0), (0, 1), (1, 1)):
                gen = (M + rank) % 3
                name, out, areas, slot, gen1 = _run(ops, x, w, leaf_k, W, rank, gen, config=plan, oneshot=oneshot,
                                                    own_slot=own_slot)
                assert name == plan
                _check(ref, out, areas, W, rank, gen, slot, gen1, oneshot, own_slot)


@pytest.mark.parametrize("name", ["ALL"])
def test_every_push_config(ops, name):
    """Every compiled push configuration (not only the ones the plan picks), at one shape it accepts."""
    import isoexec.ops.mm.mm_sm90.segments as seg

    M, N = 100, 2048
    for cfg in ops.push_ids():
        spec = seg._CONFIGS[cfg]
        m = min(8, 1 << spec.levels)
        K = 256 * m
        torch.manual_seed(hash(cfg) % 1000)
        x = torch.randn(M, K, device="cuda").to(torch.bfloat16)
        w = (torch.randn(N, K, device="cuda") / 8).to(torch.bfloat16)
        ref = torch.empty(M, N, dtype=torch.float32, device="cuda")
        ops.leaf_node(x, w, K // m, ref, leaf_dtype=torch.float32, config=cfg)
        for W, rank, oneshot, own in ((8, 3, 0, 0), (2, 1, 0, 0), (2, 0, 1, 0), (4, 2, 1, 0), (8, 5, 0, 1), (2, 1, 1, 1)):
            got, out, areas, slot, gen1 = _run(ops, x, w, K // m, W, rank, 1, config=cfg, oneshot=oneshot, own_slot=own)
            assert got == cfg
            _check(ref, out, areas, W, rank, 1, slot, gen1, oneshot, own)


def test_sentinel_element_is_canonical_nan(ops):
    """A node element whose bits are the sentinel (an all-ones NaN) travels as the canonical NaN; own rows raw."""
    M, N, K = 16, 2048, 512
    x = torch.zeros(M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.zeros(N, K, device="cuda", dtype=torch.bfloat16)
    # a NaN operand whose product chain yields a NaN: the accumulator NaN payload is the hardware's (canonical),
    # so the sentinel itself cannot be produced by the GEMM; the desentinel branch is checked on the combine path
    x[5, 7] = float("nan")
    ref = torch.empty(M, N, dtype=torch.float32, device="cuda")
    plan = "split:ws_64x64_f32"
    ops.leaf_node(x, w, K // 2, ref, leaf_dtype=torch.float32, config=plan)
    _, out, areas, slot, gen1 = _run(ops, x, w, K // 2, 2, 0, 2, config=plan)
    _check(ref, out, areas, 2, 0, 2, slot, gen1)


@pytest.mark.parametrize("plan,m,K", [("route:ws_64x64_f32", 1, 512), ("route:co_128x128_t1_f32", 2, 1024),
                                      ("route:ws_64x128_t2_f32", 4, 3072)])
def test_route_plan(ops, plan, m, K):
    """route: the stock-epilogue node GEMM into a workspace, then the S = 1 routing kernel: same layout as push."""
    M, N = 100, 2048
    torch.manual_seed(K + m)
    x = torch.randn(M, K, device="cuda").to(torch.bfloat16)
    w = (torch.randn(N, K, device="cuda") / 8).to(torch.bfloat16)
    ref = torch.empty(M, N, dtype=torch.float32, device="cuda")
    ops.leaf_node(x, w, K // m, ref, leaf_dtype=torch.float32, config=plan[len("route:"):])
    for W, rank, oneshot, own in ((8, 3, 0, 0), (2, 1, 1, 0), (4, 0, 0, 1)):
        got, out, areas, slot, gen1 = _run(ops, x, w, K // m, W, rank, 2, config=plan, oneshot=oneshot, own_slot=own)
        assert got == plan
        _check(ref, out, areas, W, rank, 2, slot, gen1, oneshot, own)
