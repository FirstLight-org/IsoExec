"""The after-FC2 routing weight fused into the FC2 epilogue is bitwise the eager composition.

The eager definition (and the training autograd forward, ``ops/moe/autograd.py``) is
``(fc2(h).to(dtype) * probs[:, None].to(dtype)).float()``. Every FC2 kernel family (small, striped,
leaf pipeline, row/wide, single K64 leaf, generic grouped) must reproduce it bit for bit, so the
engine (no grad, fused) and the trainer (grad, eager) keep identical bits per token.
"""

import pytest
import torch

from isoexec.ops.moe.carriers import RoutingResult
from isoexec.ops.moe.moe_sm90 import integration, ops

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="SM90 only")


def bits(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


def plan_for(rows, experts, seed):
    g = torch.Generator().manual_seed(seed)
    cuts = torch.randint(0, rows + 1, (experts - 1,), generator=g).sort().values
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), cuts, torch.tensor([rows])]).to(torch.int32).cuda()
    return ops.make_plan(offsets, rows)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("leaves,leaf_k", [(1, 64), (8, 64), (2, 96), (4, 128), (8, 192), (2, 80), (8, 96)])
@pytest.mark.parametrize("rows_per_expert", [3, 40, 150])  # small (<=16/E), mid, wide (>64/E) kernel families
def test_fc2_epilogue_weight_bitwise(dtype, leaves, leaf_k, rows_per_expert):
    torch.manual_seed(5)
    E, N = 8, 2048 if leaf_k == 64 else 384
    rows = E * rows_per_expert
    h = (torch.randn(rows, leaves * leaf_k, device="cuda") * 0.5).to(dtype)
    w = (torch.randn(E, N, leaves * leaf_k, device="cuda") * 0.05).to(dtype)
    p = torch.rand(rows, device="cuda")
    p[::7] = 0.0
    p[1::11] = 1.0
    plan = plan_for(rows, E, rows_per_expert + leaves)
    eager = (ops.fc2(h, w, plan, leaves=leaves).to(dtype) * p[:, None].to(dtype)).float()
    fused = ops.fc2(h, w, plan, leaves=leaves, probs=p)
    bits(fused, eager)
    # Shape invariance: row 0 alone (its expert only) gives the same bits as inside the batch.
    e0 = int((plan.offsets[1:] > 0).nonzero()[0])
    offs = (torch.arange(E + 1, device="cuda") > e0).to(torch.int32)
    alone = ops.fc2(h[:1].contiguous(), w, ops.make_plan(offs, 1), leaves=leaves, probs=p[:1].contiguous())
    bits(alone, fused[:1])


@pytest.mark.parametrize("routes", [64 * 8, 512 * 8, 10240 * 8])
@pytest.mark.parametrize("inter", [64, 512])
def test_expert_mlp_after_fc2_engine_equals_trainer(routes, inter):
    """Engine (no grad: fused epilogue) == trainer (grad: autograd forward, eager weight), per row."""
    torch.manual_seed(11)
    E, H, k = 256 if inter == 64 else 32, 2048, 8 if inter == 64 else 1
    T = routes // k
    x = (torch.randn(T, H, device="cuda") * 0.5).bfloat16()
    gate_up = (torch.randn(E, 2 * inter, H, device="cuda") * 0.02).bfloat16()
    down = (torch.randn(E, H, inter, device="cuda") * 0.02).bfloat16()
    scores = torch.randn(T, E, device="cuda")
    probs, ids = scores.softmax(-1).topk(k, dim=1)
    probs = (probs / probs.sum(1, keepdim=True)).float()
    routing = RoutingResult(ids.to(torch.int32), probs, None)
    leaves = 1 if inter == 64 else 8
    with torch.no_grad():
        engine = integration.expert_mlp(x, routing, gate_up, down, n_leaves=leaves, weight_after_fc2=True)
        deferred = integration.expert_mlp(x, routing, gate_up, down, n_leaves=leaves, weight_after_fc2=True,
                                          defer_weight_after_fc2=True)
    # The deferred rows are unweighted; weight them eagerly by their own permuted probabilities.
    pp = torch.empty(engine.rows.size(0), device="cuda")
    # combine_rows walks each token's routes in ascending expert ID (integration/expert_parallel).
    pp[engine.combine_rows.flatten().long()] = probs.gather(1, ids.argsort(dim=1)).flatten()
    eager = (deferred.rows.to(torch.bfloat16) * pp[:, None].to(torch.bfloat16)).float()
    bits(engine.rows, eager)
    xg, gug, dng = x.clone().requires_grad_(), gate_up.clone().requires_grad_(), down.clone().requires_grad_()
    trainer = integration.expert_mlp(xg, RoutingResult(routing.indices, probs.clone().requires_grad_(), None),
                                     gug, dng, n_leaves=leaves, weight_after_fc2=True)
    bits(_by_route(trainer), _by_route(engine))


def _by_route(out):
    """Rows reordered to (token, slot) order so different permutations compare per route."""
    return out.rows.detach()[out.combine_rows.flatten().long()]


def test_repeat_run_bitwise():
    torch.manual_seed(3)
    E, rows = 32, 4096
    h = torch.randn(rows, 512, device="cuda").bfloat16()
    w = (torch.randn(E, 2048, 512, device="cuda") * 0.05).bfloat16()
    p = torch.rand(rows, device="cuda")
    plan = plan_for(rows, E, 1)
    first = ops.fc2(h, w, plan, leaves=8, probs=p)
    for _ in range(3):
        bits(ops.fc2(h, w, plan, leaves=8, probs=p), first)


@pytest.mark.parametrize("T", [1, 33, 512, 2048, 2049, 4096, 10240])
@pytest.mark.parametrize("skew", [False, True])
def test_gathered_fc1_equals_permuted_path(T, skew, monkeypatch):
    """The engine's gathered FC1 (16/64-row plans, and 128-row plans served as two 64-row CTAs) has the bits
    of the permuted path (route_to_permuted_rows + fc1_glu) per route, and a token alone == in the batch."""
    torch.manual_seed(T + skew)
    E, H, k, inter = 256, 2048, 8, 64
    x = (torch.randn(T, H, device="cuda") * 0.5).bfloat16()
    gate_up = (torch.randn(E, 2 * inter, H, device="cuda") * 0.02).bfloat16()
    down = (torch.randn(E, H, inter, device="cuda") * 0.02).bfloat16()
    scores = torch.randn(T, E, device="cuda")
    if skew:  # a few hot experts: many 128-row tiles for some, empty experts for others
        scores[:, :8] += 4.0
    probs, ids = scores.softmax(-1).topk(k, dim=1)
    probs = (probs / probs.sum(1, keepdim=True)).float()
    routing = RoutingResult(ids.to(torch.int32), probs, None)
    out = {}
    with torch.no_grad():
        for gather in (True, False):
            monkeypatch.setattr(integration, "_AFTER_FC2_GATHER", gather)
            out[gather] = integration.expert_mlp(x, routing, gate_up, down, n_leaves=1, weight_after_fc2=True)
        alone = integration.expert_mlp(x[:1], RoutingResult(routing.indices[:1], probs[:1], None), gate_up, down,
                                       n_leaves=1, weight_after_fc2=True)
    bits(_by_route(out[True]), _by_route(out[False]))
    bits(_by_route(alone), _by_route(out[True])[:k])
