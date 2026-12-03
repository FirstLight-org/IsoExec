"""Policy 7.4 and the V4.1 dense FP8 deployment declaration (CPU)."""
import pytest

from isoexec.ops import schedule_policy as policy
from isoexec.ops.attention.deepseek_v41_cache_sm100 import spec as attn_spec
from isoexec.ops.mm.deepseek_fp8_sm100 import deployment as dep


def test_policy_rules():
    assert policy.VERSION == dep.POLICY_VERSION == "7.4"
    assert policy.no_merge(64) == policy.Segments(64, None, "continued")
    assert policy.selected() == policy.Segments(1, None, "chain")
    # rule 3 without hardware specification or target batch: one segment of the whole (block-rounded) shard
    assert policy.reduce(5120, b=128) == policy.Segments(5120, 1, "tree")
    assert policy.reduce(1000, b=128) == policy.Segments(1024, 1, "tree")
    assert policy.reduce(5120, b=128, min_segment=640, p=None) == policy.Segments(5120, 1, "tree")
    # with p: G = pow2floor(min(p, max_segments, n // min_segment))
    assert policy.reduce(5120, b=128, min_segment=640, p=6) == policy.Segments(1280, 4, "tree")
    assert policy.reduce(5120, b=128, min_segment=640, p=16, max_segments=8) == policy.Segments(640, 8, "tree")
    assert policy.workers(148, None) == 1 and policy.workers(148, 37) == 4
    with pytest.raises(ValueError):
        policy.reduce(5120, b=128, min_segment=100, p=4)


def test_tp_leaves_is_the_attention_programs():
    assert dep.TP_LEAVES == attn_spec.TP_LEAVES == dep.RELEASE.d_max


@pytest.mark.parametrize("name,n,k", [("layers.0.attn.wq_a|wkv", 1792, 5120), ("layers.0.attn.wq_b", 32768, 1280),
                                      ("layers.0.attn.indexer.wq_b", 4096, 1280),
                                      ("layers.0.ffn.shared_experts.w1|w3", 4608, 5120),
                                      ("layers.0.ffn.shared_experts.w2", 5120, 2304), ("layers.1.engram.wkv", 25600, 6144)])
def test_local_projections_are_one_chain(name, n, k):
    s = dep.projection_schedule(dep.RELEASE, name, n, k)
    assert (s.segment_length, s.segments, s.max_tp) == (k, 1, 1)


def test_wo_b_is_eight_fixed_segments_at_every_tp():
    s = dep.projection_schedule(dep.RELEASE, "layers.7.attn.wo_b", 5120, 8192)
    assert (s.segment_length, s.segments, s.max_tp) == (1024, 8, 8)
    assert [s.local_segments(t) for t in (1, 2, 4, 8)] == [8, 4, 2, 1]
    with pytest.raises(ValueError):
        s.local_segments(3)
    assert s.manifest_hash != dep.projection_schedule(dep.RELEASE, "layers.0.attn.wq_b", 5120, 8192).manifest_hash


def test_a_declared_target_batch_is_refused_until_its_hardware_specification_exists():
    with pytest.raises(NotImplementedError):
        dep.projection_schedule(dep.RELEASE.with_target_batch(64), "attn.wq_b", 32768, 1280)


def test_k_must_be_whole_blocks_per_shard():
    with pytest.raises(ValueError):
        dep.projection_schedule(dep.RELEASE, "attn.wo_b", 5120, 8192 + 64)
