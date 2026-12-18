"""Bitwise gate of the GLM FP8 MoE on the block-scaled chain kernel (``ue8m0.moe``, ``ep.ep_moe_forward``) on small
synthetic experts: the grouped one-call expert program against the independently structured reference, token tiles,
the Triton execution of the glue, batch composition, CUDA graph replay, and expert parallelism (ranks multiplexed on
one GPU through ep_fixed_order's SimComm) against EP = 1 with uneven ownership, scrambled ownership and empty ranks.
The release-weight check is examples/check_glm53_fp8_moe_ue8m0.py (NCCL on distinct cards there)."""
from types import SimpleNamespace

import pytest
import torch

from isoexec.core.arch import live_device_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100",
                                reason="needs a leased SM100 GPU")

from isoexec.ops.moe import ep_fixed_order as epf  # noqa: E402
from isoexec.ops.moe.glm_checkpoint_sm100 import ep  # noqa: E402
from isoexec.ops.moe.glm_checkpoint_sm100 import ue8m0 as moe  # noqa: E402

E, H, I, TOP_K, T = 12, 512, 256, 4, 40
PLAN = SimpleNamespace(top_k=TOP_K, experts=E)


@pytest.fixture(scope="module")
def world():
    g = torch.Generator().manual_seed(7)

    def weight(n, k):
        return ((torch.randn(n, k, generator=g).clamp(-3, 3) / 0.02).to(torch.float8_e4m3fn).cuda(),
                (torch.rand(n // 128, k // 128, generator=g) * 0.01 + 1e-3).cuda())
    ck = {e: (weight(I, H), weight(I, H), weight(H, I)) for e in range(E + 1)}
    router = torch.randn(E, H, generator=g).to(torch.bfloat16).cuda()
    bias = torch.zeros(E).cuda()
    x = torch.randn(T, H, dtype=torch.bfloat16, generator=g).cuda()
    every = moe.PackedExperts.pack(lambda e: ck[e], range(E + 1))
    want, ids = moe.reference_moe(x, router, bias, lambda e: ck[e], ck[E], PLAN)
    assert ids.unique().numel() == E
    return SimpleNamespace(ck=ck, router=router, bias=bias, x=x, every=every, want=want, g=g)


def _same(got, want):
    assert got.shape == want.shape and got.dtype == want.dtype == torch.bfloat16
    assert int((got.view(torch.int16) != want.view(torch.int16)).sum()) == 0
    assert bool(torch.isfinite(got).all()) and int(torch.count_nonzero(got)) > 0


def test_compact_experts_match_individual_expert_projections(world):
    from isoexec.ops.moe.glm_checkpoint_sm100 import replicated
    from isoexec.ops.moe.router_sm100.ops import GROUPED, route_fused

    ids, scores = route_fused(world.x, world.router, routing=GROUPED, expert_bias=world.bias,
                              top_k=TOP_K, routed_scale=2.5)
    _same(replicated.forward_routed(world.x, ids, scores, world.every), world.want)


@pytest.mark.parametrize("alignment", [None, 16, 32, 64, 128])
@pytest.mark.parametrize("glue", ["native", "triton"])
def test_forward_equals_reference(world, alignment, glue):
    for padding in (False, True):
        _same(moe.moe(world.x, world.router, world.bias, world.every, PLAN, alignment=alignment, glue=glue,
                      ensure_zero_padding=padding), world.want)


@pytest.mark.parametrize("segments", [(2, 2), (4, 2)])
def test_expert_segments_equal_reference(world, segments):
    want, _ = moe.reference_moe(world.x, world.router, world.bias, lambda e: world.ck[e], world.ck[E], PLAN, segments=segments)
    _same(moe.moe(world.x, world.router, world.bias, world.every, PLAN, segments=segments), want)


def test_batch_composition(world):
    _same(moe.moe(world.x[:9].contiguous(), world.router, world.bias, world.every, PLAN), world.want[:9])
    _same(moe.moe(world.x[23:24].contiguous(), world.router, world.bias, world.every, PLAN), world.want[23:24])
    other = torch.randn(T, H, dtype=torch.bfloat16, generator=world.g).cuda()
    other[5:14] = world.x[:9]
    _same(moe.moe(other, world.router, world.bias, world.every, PLAN)[5:14], world.want[:9])


def test_cuda_graph_replay(world):
    buf = world.x.clone()
    moe.moe(buf, world.router, world.bias, world.every, PLAN)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = moe.moe(buf, world.router, world.bias, world.every, PLAN)
    other = torch.randn(T, H, dtype=torch.bfloat16, generator=world.g).cuda()
    for batch in (other, world.x):
        buf.copy_(batch)
        graph.replay()
        _same(out, moe.moe(batch, world.router, world.bias, world.every, PLAN))


@pytest.mark.parametrize("size,cuts,scrambled", [(2, [0, 13, T], False), (3, [0, 20, 20, T], False), (4, [0, 1, 9, 30, T], True),
                                                 (5, [0, 1, 5, 5, T - 2, T], False), (16, None, False)])
def test_expert_parallel_equals_single_rank(world, size, cuts, scrambled):
    emap = epf.ExpertMap.permuted(E, size, seed=3) if scrambled else ep.contiguous_map(E, size)
    packs = [world.every.select(emap.local_experts(r)) for r in range(size)]
    if cuts is None:                                           # more ranks than experts: some own none; some hold no token
        cuts = [min(T, r * 4) for r in range(size)] + [T]
    outs = epf.run_sim(size, lambda comm: ep.ep_moe_forward(
        world.x[cuts[comm.rank]:cuts[comm.rank + 1]].contiguous(), world.router, world.bias, packs[comm.rank], PLAN,
        emap=emap, comm=comm))
    _same(torch.cat(outs), world.want)


def _masters(world):
    gate_up, down = world.every.dequantized()                  # masters initialised to the forward's operands (BF16)
    return gate_up.clone(), down.clone()


def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def test_requantization_of_masters_is_the_shared_function(world):
    from isoexec.ops.mm.glm_fp8_sm100 import ue8m0 as mm
    for e in (0, E):
        (gw, gs), _, (dw, ds) = world.ck[e]
        master = gw.float() * gs.repeat_interleave(128, 0).repeat_interleave(128, 1)        # dequantized checkpoint, FP32
        a, b = mm.requantize(gw, gs), mm.requantize_master(master)
        assert torch.equal(a.codes.view(torch.uint8), b.codes.view(torch.uint8)) and torch.equal(a.exponents, b.exponents)
        assert torch.equal(a.scales, b.scales)
    g = torch.Generator().manual_seed(4)
    gate_up = (torch.randn(3, 2 * I, H, generator=g) * 0.05).bfloat16().cuda()
    down = (torch.randn(3, H, I, generator=g) * 0.05).bfloat16().cuda()
    one, two = moe.PackedExperts.from_masters(gate_up, down, range(3)), moe.PackedExperts.from_masters(gate_up.clone(), down.clone(), range(3))
    assert torch.equal(one.gate_up.codes.view(torch.uint8), two.gate_up.codes.view(torch.uint8))
    assert torch.equal(one.down.scales, two.down.scales)
    err = _rel(one.dequantized()[0], gate_up)
    assert err < 0.05, err                                     # the FP8 grid of the master


def test_expert_backward_agrees_with_float64_and_is_batch_invariant(world):
    from isoexec.ops.mm.glm_fp8_sm100 import ue8m0 as mm
    g = torch.Generator().manual_seed(21)
    n = 30
    lids = torch.randint(0, E + 1, (n,), generator=g).cuda()
    rows = torch.randn(n, H, dtype=torch.bfloat16, generator=g).cuda()
    droot = (torch.randn(n, H, generator=g) * torch.logspace(-7, 1, n)[:, None]).cuda()
    dx, d_gu, d_dn = moe.expert_rows_backward(rows, lids, droot, world.every)
    again = moe.expert_rows_backward(rows, lids, droot, world.every)
    assert all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip((dx, d_gu, d_dn), again))      # repeat run
    keep = torch.tensor([3, 17, 4], device="cuda")
    part, _, _ = moe.expert_rows_backward(rows[keep].contiguous(), lids[keep], droot[keep].contiguous(), world.every,
                                          alignment=32, weight_grads=False)
    assert torch.equal(part.view(torch.int32), dx[keep].view(torch.int32))                                          # batch composition
    # float64 straight-through reference on the forward's dequantized operands
    gate_up_q, down_q = (w.double() for w in world.every.dequantized())
    xq = mm.dequantize_rows(*mm.quantize(rows)).double()
    want_dx = torch.zeros(n, H, dtype=torch.float64, device="cuda")
    want_gu, want_dn = torch.zeros_like(gate_up_q), torch.zeros_like(down_q)
    dr = droot.bfloat16().double()
    for i in range(n):
        e = int(lids[i])
        gu = gate_up_q[e] @ xq[i]
        gate, up = gu[:I], gu[I:]
        gc, uc = gate.clamp(max=10.0), up.clamp(-10.0, 10.0)
        sig = torch.sigmoid(gc)
        hq = mm.dequantize_rows(*moe.swiglu_quantize(gu.float()[None])).double()[0]
        dh = down_q[e].T @ dr[i]
        d_gate_up_row = torch.cat([dh * uc * sig * (1 + gc * (1 - sig)) * (gate <= 10), dh * gc * sig * (up.abs() <= 10)])
        want_dx[i] = gate_up_q[e].T @ d_gate_up_row
        want_gu[e] += torch.outer(d_gate_up_row, xq[i])
        want_dn[e] += torch.outer(dr[i], hq)
    # the per-expert execution (one mm_sm100/general launch per expert): the same gradients to rounding
    slow = moe.expert_rows_backward(rows, lids, droot, world.every, grouped=False)
    used_ids = lids.unique()
    agreement = {"dx": _rel(dx, slow[0]), "gate_up": _rel(d_gu[used_ids], slow[1][used_ids]), "down": _rel(d_dn[used_ids], slow[2][used_ids]),
                 "bitwise": [bool(torch.equal(a.view(torch.int32), b.view(torch.int32))) for a, b in zip((dx, d_gu, d_dn), slow)]}
    print("grouped vs per-expert backward:", agreement)
    assert max(agreement["dx"], agreement["gate_up"], agreement["down"]) < 1e-4
    unused = torch.tensor([e for e in range(E + 1) if e not in set(used_ids.tolist())], device="cuda")
    assert unused.numel() == 0 or (not d_gu[unused].any() and not d_dn[unused].any())                     # no rows: zero gradients
    # weight gradients stored in BF16 by the kernel: the bits of casting the FP32 gradients
    dx16, gu16, dn16 = moe.expert_rows_backward(rows, lids, droot, world.every, grad_dtype=torch.bfloat16)
    assert torch.equal(dx16.view(torch.int32), dx.view(torch.int32))
    assert torch.equal(gu16.view(torch.int16), d_gu.bfloat16().view(torch.int16))
    assert torch.equal(dn16.view(torch.int16), d_dn.bfloat16().view(torch.int16))
    row_errors = [_rel(dx[i], want_dx[i]) for i in range(n)]
    used = lids.unique()
    errors = {"dx": max(row_errors), "gate_up": _rel(d_gu[used], want_gu[used]), "down": _rel(d_dn[used], want_dn[used])}
    print("expert backward vs float64 straight-through:", {k: round(v, 5) for k, v in errors.items()})
    assert max(errors.values()) < 3e-2, errors


def test_training_forward_bits_and_expert_parallel_gradients(world):
    dout = torch.randn(T, H, generator=world.g).cuda()
    gate_up, down = _masters(world)
    local = moe.PackedExperts.from_masters(gate_up, down, range(E + 1))
    x = world.x.float().requires_grad_()
    rw = world.router.float().requires_grad_()
    gu_p, dn_p = gate_up.clone().requires_grad_(), down.clone().requires_grad_()
    y = ep.ep_moe_train(x.bfloat16(), rw.bfloat16(), world.bias, gu_p, dn_p, local, PLAN)
    _same(y.detach(), world.want)                              # masters = the forward's operands: the forward's bits
    (y.float() * dout).sum().backward()
    for grad in (x.grad, rw.grad, gu_p.grad, dn_p.grad):
        assert bool(torch.isfinite(grad).all()) and int(torch.count_nonzero(grad)) > 0
    size, cuts = 3, [0, 11, 11, T]
    emap = ep.contiguous_map(E, size)

    def rank(comm):
        ids = emap.local_experts(comm.rank)
        gu_r, dn_r = gate_up[ids].clone().requires_grad_(), down[ids].clone().requires_grad_()
        pack = moe.PackedExperts.from_masters(gu_r.detach(), dn_r.detach(), ids)
        xs = world.x[cuts[comm.rank]:cuts[comm.rank + 1]].float().requires_grad_()
        rws = world.router.float().requires_grad_()
        ys = ep.ep_moe_train(xs.bfloat16(), rws.bfloat16(), world.bias, gu_r, dn_r, pack, PLAN, emap=emap, comm=comm)
        (ys.float() * dout[cuts[comm.rank]:cuts[comm.rank + 1]]).sum().backward()
        return ys.detach(), xs.grad, rws.grad, gu_r.grad, dn_r.grad, ids
    outs = epf.run_sim(size, rank)
    _same(torch.cat([o[0] for o in outs]), world.want)
    assert torch.equal(torch.cat([o[1] for o in outs]).view(torch.int32), x.grad.view(torch.int32))      # dx: EP-invariant bits
    assert _rel(outs[0][2], rw.grad) < 1e-2                                                              # router: fixed-order sum
    for _, _, _, gu_g, dn_g, ids in outs:
        owned = ids[:-1]                                                                                 # owned experts: single-rank bits
        assert torch.equal(gu_g[:-1].view(torch.int16), gu_p.grad[owned].view(torch.int16))
        assert torch.equal(dn_g[:-1].view(torch.int16), dn_p.grad[owned].view(torch.int16))
        assert _rel(gu_g[-1], gu_p.grad[E]) < 1e-2 and _rel(dn_g[-1], dn_p.grad[E]) < 1e-2               # shared at home: summed


def test_size_class_exchange_equals_single_rank(world):
    """Every capacity that holds the counts, the exact boundary, and the overflow to the full capacity."""
    size = 3
    per = T // size                                             # the same token bucket on every rank
    x = world.x[:per * size]
    want = world.want[:per * size]
    emap = ep.contiguous_map(E, size)
    packs = [world.every.select(emap.local_experts(r)) for r in range(size)]
    full = per * TOP_K

    def run(ladder):
        return epf.run_sim(size, lambda comm: ep.ep_moe_forward_classes(
            x[comm.rank * per:(comm.rank + 1) * per].contiguous(), world.router, world.bias, packs[comm.rank], PLAN,
            emap=emap, comm=comm, ladder=ladder))
    outs = run(None)
    largest = outs[0][2]
    assert len({o[1] for o in outs}) == 1 and len({o[2] for o in outs}) == 1          # the same class on every rank
    _same(torch.cat([o[0] for o in outs]), want)
    exact = epf.run_sim(size, lambda comm: ep.ep_moe_forward(
        x[comm.rank * per:(comm.rank + 1) * per].contiguous(), world.router, world.bias, packs[comm.rank], PLAN,
        emap=emap, comm=comm))
    _same(torch.cat(exact), want)
    for ladder, expect in (((largest, full), largest),                                   # exactly on the boundary
                           ((largest - 1, largest + 1, full), largest + 1),              # one below does not fit
                           ((largest + 5, full), largest + 5),
                           ((1, largest - 1, full), full),                               # overflow: the fallback
                           ((full,), full)):
        outs = run(ladder)
        assert {o[1] for o in outs} == {expect}
        _same(torch.cat([o[0] for o in outs]), want)
    assert ep.capacity_ladder(64, 8, 64)[-1] == 512 and ep.capacity_ladder(512, 8, 8)[0] == 640


def test_size_class_forward_is_capturable(world):
    """No host synchronisation inside: the fixed-capacity forward replays from a captured graph (one rank)."""
    from isoexec.ops.moe.router_sm100.ops import GROUPED, route_fused
    emap, comm = ep.contiguous_map(E, 1), ep.SelfComm()
    ids, scores = route_fused(world.x, world.router, routing=GROUPED, top_k=TOP_K, expert_bias=world.bias, routed_scale=2.5)
    capacity = T * TOP_K
    xb, ib, sb = world.x.clone(), ids.clone(), scores.clone()
    ep.ep_moe_forward_capacity(xb, ib, sb, world.every, PLAN, emap=emap, comm=comm, capacity=capacity)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = ep.ep_moe_forward_capacity(xb, ib, sb, world.every, PLAN, emap=emap, comm=comm, capacity=capacity)
    other = torch.randn(T, H, dtype=torch.bfloat16, generator=world.g).cuda()
    for batch in (other, world.x):
        i2, s2 = route_fused(batch, world.router, routing=GROUPED, top_k=TOP_K, expert_bias=world.bias, routed_scale=2.5)
        xb.copy_(batch); ib.copy_(i2); sb.copy_(s2)
        graph.replay()
        _same(out, moe.moe(batch, world.router, world.bias, world.every, PLAN))


def test_weight_gradient_bits_do_not_depend_on_the_launch_bucket(world):
    """The k-grouped launch configuration is a function of a bucket on a fixed ladder; it never enters a value."""
    from isoexec.ops.mm.glm_fp8_sm100 import ue8m0 as mm
    dg = mm._dg()
    groups = E + 1
    g = torch.Generator().manual_seed(31)
    buckets = []
    for n in (13, 14):                                          # the two sides of the 128 / 256 boundary for 13 experts
        capacity = -(-(n + min(groups, n) * (moe.BACKWARD_TILE - 1)) // moe.BACKWARD_TILE) * moe.BACKWARD_TILE
        buckets.append(dg.glm_bf16_wgrad_bucket(capacity, groups))
        lids = torch.randint(0, groups, (n,), generator=g).cuda()
        rows = torch.randn(n, H, dtype=torch.bfloat16, generator=g).cuda()
        droot = torch.randn(n, H, generator=g).cuda()
        fast = moe.expert_rows_backward(rows, lids, droot, world.every)
        slow = moe.expert_rows_backward(rows, lids, droot, world.every, grouped=False)
        assert all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(fast, slow))
    assert buckets == [128, 256]
    ladder = dg.glm_bf16_wgrad_buckets()
    assert ladder == [128 * 2 ** j for j in range(11)] and dg.glm_bf16_wgrad_bucket(10 ** 9, 1) == ladder[-1]
    a = torch.zeros(256, 256, dtype=torch.bfloat16)
    b = torch.zeros(256, 384, dtype=torch.bfloat16)
    a[:70], b[:70] = torch.randn(70, 256, generator=g).bfloat16(), torch.randn(70, 384, generator=g).bfloat16()
    a[128:131], b[128:131] = torch.randn(3, 256, generator=g).bfloat16(), torch.randn(3, 384, generator=g).bfloat16()
    a, b = a.cuda(), b.cuda()
    layout = torch.tensor([70, 131, 256], dtype=torch.int32).cuda()
    for dtype, view in ((torch.float32, torch.int32), (torch.bfloat16, torch.int16)):
        outs = []
        for bucket in ladder:
            out = torch.empty((3, 256, 384), dtype=dtype, device="cuda")
            dg.glm_bf16_grouped_wgrad(a, b, out, layout, bucket)
            outs.append(out)
        assert all(torch.equal(o.view(view), outs[0].view(view)) for o in outs)
