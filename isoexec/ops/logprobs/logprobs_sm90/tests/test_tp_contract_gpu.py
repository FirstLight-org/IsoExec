"""SM90 log-softmax contract battery through the production entry points (SM90, one GPU).

* oracle: a plain-torch evaluation of the recipe written from spec.py / the logprobs.cu comment (8 leaves of V/8
  columns; 256 lanes over 8-column strips, lane q % 256, the online (m, s) fold in column order; lane maxima by a
  first-wins `>` chain; lane sums s_l * expf(m_l - M_g) chained ascending; fp64 merge over the leaves, adjacent tree;
  fp32 (v - M) - RN32(log w)). Engine full rows, the V2 token gather and the trainer sampled path equal it bitwise.
* divisible(v): the trainer adapter (integration.sampled_logprobs -> ops._SampledFn -> sampled_local /
  sampled_merge) runs at TP 1/2/4/8 with every rank a thread holding its contiguous vocabulary shard and a
  thread-group standing in for the process group (all_gather in rank order, all_reduce SUM in rank order). Every
  rank returns the world-1 bits; the engine check observer (full_logprobs_for_check_sharded) returns the world-1
  full row's columns of its shard; the backward's dx shard equals the world-1 dx columns.
* independent(r): the SkyRL chunked scorer (chunk 1024) == one call == every row alone; repeat-run bitwise.
* production shapes: V 248320 at T 64 / 2055 / 20480 rows (the trainer microbatch, TP 4 and 8 shards) and the
  engine decode rows 64 / 512; bf16 logits equal their widened fp32 copy.

Run: ``CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=. $PY -m pytest -q isoexec/ops/logprobs/logprobs_sm90/tests/test_tp_contract_gpu.py``
"""

from __future__ import annotations

import threading

import pytest
import torch
import torch.distributed as dist

from isoexec.ops._testing import bitwise_equal

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                                reason="needs an SM90 device")

DEV = "cuda"
V = 248320
NINF = float("-inf")


# ----------------------------------------------------------------------------------------------- the oracle
def oracle_leaf_states(x: torch.Tensor, leaves: int = 8, strip: int = 8, lanes: int = 256):
    """(M_g, S_g) fp32 [rows, leaves] of fp32 rows x [rows, V], by the recipe's statements."""
    rows, Vx = x.shape
    L = Vx // leaves
    strips = L // strip
    steps = -(-strips // lanes)
    pad = steps * lanes - strips
    xs = x.reshape(rows, leaves, strips, strip)
    if pad:  # padding strips are never visited: mark them and keep the lane's state
        xs = torch.cat([xs, torch.full((rows, leaves, pad, strip), float("nan"), device=x.device)], dim=2)
    xs = xs.reshape(rows, leaves, steps, lanes, strip)  # strip q = step * lanes + lane
    live = (torch.arange(steps * lanes, device=x.device) < strips).reshape(steps, lanes)
    m = torch.full((rows, leaves, lanes), NINF, device=x.device)
    s = torch.zeros((rows, leaves, lanes), device=x.device)
    one = torch.ones((), device=x.device)
    for k in range(steps):
        for j in range(strip):
            v = xs[:, :, k, :, j]
            gt = v > m
            other = (~gt) & (v != NINF)
            s_gt = torch.mul(s, torch.exp(m - v)).add(one)  # __fmul_rn then __fadd_rn: two rounded ops
            s_ot = s + torch.exp(v - m)
            use = live[k][None, None, :]
            s = torch.where(use & gt, s_gt, torch.where(use & other, s_ot, s))
            m = torch.where(use & gt, v, m)
    M = torch.full((rows, leaves), NINF, device=x.device)
    for lane in range(lanes):
        M = torch.where(m[:, :, lane] > M, m[:, :, lane], M)
    absent = (m == NINF) & (s == 0)
    part = torch.where(absent, torch.zeros_like(s), torch.mul(s, torch.exp(m - M[:, :, None])))
    S = part[:, :, 0]
    for lane in range(1, lanes):
        S = S + part[:, :, lane]
    return M, S


def oracle_merge(Mg: torch.Tensor, Sg: torch.Tensor):
    """(M fp32, L32 fp32, lse fp64) per row from the 8 leaf states (merge_leaves)."""
    G = Mg.shape[1]
    M = torch.full(Mg.shape[:1], NINF, device=Mg.device)
    for g in range(G):
        M = torch.where(Mg[:, g] > M, Mg[:, g], M)
    nan = torch.full_like(Mg, float("nan"), dtype=torch.float64)
    w = torch.where(Mg == NINF, torch.where(Sg == 0, torch.zeros_like(nan), nan),
                    Sg.double() * torch.exp(Mg.double() - M.double()[:, None]))
    w = list(w.unbind(1))
    step = 1
    while step < G:
        for g in range(0, G - step, 2 * step):
            w[g] = w[g] + w[g + step]
        step *= 2
    ls = torch.where(M == NINF, torch.full_like(w[0], float("nan")), torch.log(w[0]))
    return M, ls.float(), M.double() + ls


def oracle_logprobs(x: torch.Tensor, cols: torch.Tensor):
    """fp32 (v - M) - L32 at cols [rows, K]."""
    M, L32, _ = oracle_merge(*oracle_leaf_states(x))
    v = x.gather(1, cols)
    return (v - M[:, None]) - L32[:, None]


# ---------------------------------------------------------------------------------- a thread process group
class ThreadGroup:
    """World `n` of threads on one GPU: rank by thread, collectives in rank order behind a barrier."""

    def __init__(self, n: int):
        self.n = n
        self.local = threading.local()
        self.barrier = threading.Barrier(n)
        self.slots: list = [None] * n

    def exchange(self, t: torch.Tensor):
        r = self.local.rank
        torch.cuda.current_stream().synchronize()
        self.slots[r] = t
        self.barrier.wait()
        got = list(self.slots)
        self.barrier.wait()
        return got


_ORIG = {n: getattr(dist, n) for n in ("get_world_size", "get_rank", "all_gather", "all_reduce",
                                         "all_gather_into_tensor")}


@pytest.fixture(autouse=True)
def thread_dist():
    def get_world_size(group=None):
        return group.n if isinstance(group, ThreadGroup) else _ORIG["get_world_size"](group)

    def get_rank(group=None):
        return group.local.rank if isinstance(group, ThreadGroup) else _ORIG["get_rank"](group)

    def all_gather(tensor_list, tensor, group=None, async_op=False):
        if not isinstance(group, ThreadGroup):
            return _ORIG["all_gather"](tensor_list, tensor, group=group, async_op=async_op)
        for dst, src in zip(tensor_list, group.exchange(tensor), strict=True):
            dst.copy_(src)

    def all_gather_into_tensor(out, tensor, group=None, async_op=False):
        if not isinstance(group, ThreadGroup):
            return _ORIG["all_gather_into_tensor"](out, tensor, group=group, async_op=async_op)
        out.copy_(torch.cat([p.reshape(-1) for p in group.exchange(tensor)]).reshape(out.shape))

    def all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
        if not isinstance(group, ThreadGroup):
            return _ORIG["all_reduce"](tensor, op=op, group=group, async_op=async_op)
        assert op == dist.ReduceOp.SUM
        parts = group.exchange(tensor.clone())
        acc = parts[0].clone()
        for p in parts[1:]:
            acc = acc + p
        tensor.copy_(acc)

    patched = dict(get_world_size=get_world_size, get_rank=get_rank, all_gather=all_gather, all_reduce=all_reduce,
                   all_gather_into_tensor=all_gather_into_tensor)
    for k, f in patched.items():
        setattr(dist, k, f)
    yield
    for k, f in _ORIG.items():
        setattr(dist, k, f)


def run_ranks(world: int, fn):
    """fn(rank, group) on `world` threads; returns the per-rank results in rank order."""
    group = ThreadGroup(world)
    out, err = [None] * world, []

    def body(r):
        group.local.rank = r
        try:
            out[r] = fn(r, group)
            torch.cuda.current_stream().synchronize()
        except BaseException as e:  # surface in the main thread
            err.append(e)
            group.barrier.abort()

    ts = [threading.Thread(target=body, args=(r,)) for r in range(world)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if err:
        raise err[0]
    return out


def logits(rows: int, vocab: int = V, seed: int = 51):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = (torch.randn(rows, vocab, device=DEV, generator=g) * 3).to(torch.bfloat16).float()
    if rows > 5:
        x[1, : vocab // 8] = NINF  # a whole leaf masked: an absent leaf on one rank
        x[2, 7] = 80.0  # a dominant column
        x[3, vocab // 8 - 1] = x[3, vocab // 8]  # tie across a leaf boundary
        x[4, :] = 0.0
        x[4, 5] = -0.0  # signed zeros
    t = torch.randint(0, vocab, (rows,), device=DEV, generator=g)
    return x, t


# ------------------------------------------------------------------------------------------------- tests
def lp():
    from isoexec.ops.logprobs.logprobs_sm90 import integration, ops

    return integration, ops


@pytest.mark.parametrize("rows", [64, 512])
def test_engine_paths_equal_oracle(rows):
    integration, ops = lp()
    x, t = logits(rows)
    ids = torch.stack([t, (t * 7 + 3) % V, torch.zeros_like(t), torch.full_like(t, V - 1)], dim=1)
    want = oracle_logprobs(x, ids)
    full = integration.full_logprobs(x, src_dtype=x.dtype, reference=lambda: None, temperature=None)
    tok = integration.token_logprobs(x, ids, src_dtype=x.dtype, reference=lambda: None, temperature=None)
    assert bitwise_equal(full.gather(1, ids), want)
    assert bitwise_equal(tok, want)
    assert bitwise_equal(integration.token_logprobs(x, ids, temperature=torch.ones(1, device=DEV)), want)
    assert bitwise_equal(ops.token_logprobs(x.to(torch.bfloat16), ids), want)  # bf16 widens exactly
    for r in (0, rows // 2, rows - 1):  # batch invariance
        assert bitwise_equal(ops.token_logprobs(x[r:r + 1].clone(), ids[r:r + 1]), tok[r:r + 1])
    assert bitwise_equal(integration.token_logprobs(x, ids), tok)  # repeat


@pytest.mark.parametrize("rows", [64, 2055, 20480])
def test_trainer_divisible_vocab_tp_1_2_4_8(rows):
    integration, ops = lp()
    x, t = logits(rows)
    t[rows // 3] = -1  # an invalid target scores 0
    want = oracle_logprobs(x, t.clamp(min=0)[:, None])[:, 0]
    want = torch.where(t >= 0, want, torch.zeros_like(want))
    one = ops.sampled_logprobs(x, t)
    assert bitwise_equal(one, want)
    tok = ops.token_logprobs(x, t.clamp(min=0)[:, None])[:, 0]
    assert bitwise_equal(torch.where(t >= 0, tok, torch.zeros_like(tok)), one)  # engine == trainer
    for world in (1, 2, 4, 8):
        w = V // world

        def rank(r, group, world=world, w=w):
            shard = x[:, r * w:(r + 1) * w].contiguous()
            return integration.sampled_logprobs(shard, t, vocab_start_index=r * w, vocab_end_index=(r + 1) * w,
                                                group=group if world > 1 else None)

        for r, got in enumerate(run_ranks(world, rank)):
            assert bitwise_equal(got, one), (rows, world, r)


@pytest.mark.parametrize("world", [2, 4, 8])
def test_check_observer_and_backward_shards(world):
    integration, ops = lp()
    rows = 64
    x, t = logits(rows)
    full = ops.full_logprobs(x)
    xg = x.clone().requires_grad_(True)
    gout = torch.randn(rows, device=DEV)
    dx = torch.autograd.grad(ops.sampled_logprobs(xg, t), xg, gout)[0]
    w = V // world

    def rank(r, group):
        shard = x[:, r * w:(r + 1) * w].contiguous()
        obs = integration.full_logprobs_for_check_sharded(shard, vocab_start_index=r * w,
                                                          vocab_end_index=(r + 1) * w, group=group)
        sg = shard.clone().requires_grad_(True)
        out = integration.sampled_logprobs(sg, t, vocab_start_index=r * w, vocab_end_index=(r + 1) * w, group=group)
        return obs, torch.autograd.grad(out, sg, gout)[0]

    for r, (obs, g) in enumerate(run_ranks(world, rank)):
        assert bitwise_equal(obs, full[:, r * w:(r + 1) * w]), (world, r)
        assert bitwise_equal(g, dx[:, r * w:(r + 1) * w]), (world, r)


def test_skyrl_chunked_scorer_and_table_seam():
    from isoexec.integrations.skyrl.scoring import target_logprobs
    from isoexec.ops.table import OpTable

    integration, ops = lp()
    rows = 2055
    x, t = logits(rows)
    bound = OpTable(mode="production").bind("logprobs.log_softmax", site="test.lm_head.log_softmax")
    whole = ops.sampled_logprobs(x, t)
    w = V // 4

    def rank(r, group):
        shard = x[:, r * w:(r + 1) * w].contiguous()
        fn = lambda lg, tg, temp: bound.fn(lg, tg, temp, group=group)  # noqa: E731  (global targets)
        return target_logprobs(fn, shard.unsqueeze(0), t.unsqueeze(0), chunk_size=1024).squeeze(0)

    for r, got in enumerate(run_ranks(4, rank)):
        assert bitwise_equal(got, whole), r
    assert bitwise_equal(target_logprobs(lambda lg, tg, temp: bound.fn(lg, tg, temp), x.unsqueeze(0),
                                         t.unsqueeze(0), chunk_size=1024).squeeze(0), whole)


def test_oracle_is_sensitive():
    """The oracle tells the recipe from a neighbour: summing the lanes in descending order, or folding the leaves
    with a right chain instead of the adjacent tree, changes some row's bits."""
    _, ops = lp()
    x, t = logits(512)
    Mg, Sg = oracle_leaf_states(x)
    m, s = ops.leaf_states(x)
    assert bitwise_equal(Mg, m) and bitwise_equal(Sg, s)
    # descending lane chain
    rows, leaves, L = x.shape[0], 8, V // 8
    xs = x.reshape(rows, leaves, L)
    rev = torch.cat([xs[:, :, :8], xs[:, :, 8:].flip(-1)], -1).reshape(rows, V)  # same values, other lane order
    assert not bitwise_equal(oracle_leaf_states(rev)[1], Sg)
    # right chain over leaves instead of the adjacent tree
    M, L32, lse = oracle_merge(Mg, Sg)
    w = Sg.double() * torch.exp(Mg.double() - M.double()[:, None])
    acc = w[:, 0]
    for g in range(1, 8):
        acc = acc + w[:, g]
    # (the fp32 L32 rarely sees the fp64 association order; the fp64 lse the backward saves does)
    assert not bitwise_equal(M.double() + torch.log(acc), lse)
    _, _, lse_kernel = oracle_merge(m, s)
    assert bitwise_equal(lse_kernel, lse)
