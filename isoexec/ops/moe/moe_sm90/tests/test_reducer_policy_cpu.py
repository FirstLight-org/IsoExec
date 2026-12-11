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


def test_ksum_is_rule2_chain_in_ascending_expert_order():
    s = spec.ksum_policy()
    assert (s.S, s.G, s.merge) == (1, None, "chain")
    assert spec.KSUM_REDUCER["order"] == spec.SM90_COMBINE_ORDER == "ascending_expert_then_slot"


def test_policy_version_pinned():
    assert schedule_policy.VERSION == "7.4"
