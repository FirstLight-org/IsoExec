"""Bound MoE reduction schedules equal isoexec/ops/schedule_policy.py at every supported degree."""

import pytest

from isoexec.ops import schedule_policy
from isoexec.ops.moe.moe_sm90 import spec


@pytest.mark.parametrize("intermediate", [512, 768, 1408, 2048])
@pytest.mark.parametrize("d_max", [1, 2, 4, 8])
@pytest.mark.parametrize("degree", [1, 2, 4, 8])
def test_fc2_bound_schedule_equals_policy(intermediate, d_max, degree):
    """ETP ``degree`` ranks each bind leaves // degree leaves of their I / degree shard
    (nn/moe.py _install_expert_parallel); EP keeps whole experts and binds all leaves."""
    if degree > d_max or intermediate % d_max:
        pytest.skip("not a supported placement")
    policy = spec.fc2_policy(intermediate, d_max)
    bound = spec.fc2_bound(intermediate // degree, d_max // degree)
    assert (bound["S"], bound["G"]) == (policy.S, policy.G) and policy.merge == "tree"
    assert bound["leaves"] * degree == d_max  # every shard covered once, adjacent tree over d_max shards


@pytest.mark.parametrize("intermediate", [512, 768, 1408, 2048])
@pytest.mark.parametrize("d_max", [1, 2, 4, 8])
@pytest.mark.parametrize("degree", [1, 2, 4, 8])
def test_fc1_dgrad_bound_schedule_equals_policy(intermediate, d_max, degree):
    """FC1's input gradient (K = 2I) at ETP ``degree``: each rank binds leaves // degree shards of gate_l + up_l,
    the cross-rank tree finishes the adjacent tree over d_max shards (autograd._fc1_dgrad)."""
    if degree > d_max or intermediate % d_max:
        pytest.skip("not a supported placement")
    policy = spec.dgrad_policy(intermediate, d_max)
    bound = spec.dgrad_bound(intermediate // degree, d_max // degree)
    assert (bound["S"], bound["G"]) == (policy.S, policy.G) and policy.merge == "tree"
    assert bound["leaves"] * degree == d_max
    assert {k: v for k, v in spec.DGRAD_REDUCER.items() if k != "shard"} == spec.FC2_REDUCER


def test_fc1_dgrad_leaf_major_order():
    """The leaf-major reorder puts gate rows then up rows of each leaf into one contiguous K segment, the weight's
    K order matches the gradient's, and the product is unchanged (exact small integers)."""
    import torch

    from isoexec.ops.moe.moe_sm90.ops import leaf_major_operands

    I, leaves, H, E, R = 16, 4, 3, 2, 5
    w = I // leaves
    di = torch.arange(2 * I).repeat(R, 1)
    gu = torch.arange(2 * I).view(1, 2 * I, 1).expand(E, 2 * I, H).contiguous()
    lm, wl = leaf_major_operands(di, gu, leaves)
    for leaf in range(leaves):
        seg = lm[0, leaf * 2 * w:(leaf + 1) * 2 * w].tolist()
        assert seg == list(range(leaf * w, (leaf + 1) * w)) + list(range(I + leaf * w, I + (leaf + 1) * w))
    assert torch.equal(wl[0, 0], lm[0]) and wl.shape == (E, H, 2 * I)
    g = torch.Generator().manual_seed(0)
    di = torch.randint(-3, 4, (R, 2 * I), generator=g).double()
    gu = torch.randint(-3, 4, (E, 2 * I, H), generator=g).double()
    lm, wl = leaf_major_operands(di, gu, leaves)
    for e in range(E):
        assert torch.equal(lm @ wl[e].T, di @ gu[e])


def test_ksum_is_rule2_chain_in_ascending_expert_order():
    s = spec.ksum_policy()
    assert (s.S, s.G, s.merge) == (1, None, "chain")
    assert spec.KSUM_REDUCER["order"] == spec.SM90_COMBINE_ORDER == "ascending_expert_then_slot"


def test_router_normaliser_is_rule2_chain_in_ascending_expert_id():
    """Both sides' normaliser is renorm_selected's id-ordered chain; the old selection-order tree is not."""
    import torch

    from isoexec.ops.moe.eager import renorm_selected

    s = spec.ksum_policy()
    assert (s.S, s.G, s.merge) == (1, None, "chain")
    assert spec.ROUTER_NORM_REDUCER == {"rule": 2, "order": "ascending_expert", "accumulator": "fp32"}
    g = torch.Generator().manual_seed(5)
    logits = torch.randn(2048, 256, generator=g) * 3
    vals, idx = torch.topk(logits, 8, dim=1, sorted=True)
    ex = torch.exp(vals - vals.amax(-1, keepdim=True))
    want = []
    for r in range(vals.size(0)):
        acc = None
        for j in sorted(range(8), key=lambda j: int(idx[r, j])):
            acc = ex[r, j] if acc is None else acc + ex[r, j]
        want.append(ex[r] / acc)
    got = renorm_selected(vals, idx)
    assert torch.equal(got, torch.stack(want))
    tree = ex / ex.sum(-1, keepdim=True)  # the previous normaliser: a mutant this test must see
    assert not torch.equal(got, tree)


def test_policy_version_pinned():
    assert schedule_policy.VERSION == "7.4"
