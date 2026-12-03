"""CPU: the heterogeneous GQA's segment span is the schedule policy's output at ONE reducer specification.

``isoexec.ops.schedule_policy`` is the one place a segment count or length comes from. For the class
(``sm90_100`` on Hopper, ``sm100_90`` on Blackwell) there is one more requirement: the two sides must cut every
row in the same places, so the specification cannot be per architecture. This file fails when

* the bound span (what every call hands the kernels) differs from rule 3 recomputed here;
* the specification reads anything of the device the process happens to run on (the SM count is the
  deployment's minimum, 132, on both sides);
* the kernels' merge is not the policy's adjacent tree;
* a declared target batch, or the SEG = 8192 test binding, does not move the digest the two sides compare.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import subprocess
import sys

import pytest

from isoexec.ops import schedule_policy
from isoexec.ops.attention import hetero_recipe as recipe
from isoexec.ops.attention import target_batch
from isoexec.ops.attention.gqa_sm100 import reference as sm100_reference

BATCHES = (None, 1, 2, 3, 4, 8, 16, 24, 32, 33, 64, 66, 128, 256, 512, 4096)


def _rule3(n: int, b: int, min_segment: int, p: int, max_segments: int) -> tuple[int, int]:
    """Rule 3 written out independently of schedule_policy: (G, S)."""
    g = max(1, min(p, max_segments, n // min_segment))
    g = 1 << (g.bit_length() - 1)
    return g, b * -(-n // (b * g))


def _workers(batch: int | None, kv_heads: int) -> int:
    return 1 if batch is None else max(1, 132 // (batch * kv_heads))


def test_one_specification_for_both_devices():
    assert recipe.DEVICE_SMS == {"sm90": 132, "sm100": 148}          # H100, B200
    assert recipe.SMS == 132 == min(recipe.DEVICE_SMS.values())      # the deployment's minimum over its devices
    assert recipe.SMS < target_batch.DEVICE_SMS                      # (the B200-only families divide 148)
    assert (recipe.SOFTMAX_SHORTEST_SEGMENT, recipe.SOFTMAX_SEGMENT_CAP, recipe.SMS_PER_ITEM) == (512, 16, 1)
    assert schedule_policy.lanes(recipe.SOFTMAX_LANES) == 8
    for d in recipe.HEAD_DIMS:                                       # min_segment is whole tiles at every head dim
        assert recipe.SOFTMAX_SHORTEST_SEGMENT % recipe.key_tile(d) == 0
    # nothing in the recipe module asks which device it is on: no torch, no arch argument in the schedule
    tree = ast.parse(inspect.getsource(recipe))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert "torch" not in imported
    for fn in (recipe.schedule_for, recipe.segment_span, recipe.bind_schedule, recipe.occupancy):
        assert not {"arch", "device", "sms"} & set(inspect.signature(fn).parameters), fn.__name__


def test_both_sides_bind_the_same_span():
    from isoexec.ops.attention.gqa_sm90_100 import spec as hopper
    from isoexec.ops.attention.gqa_sm100_90 import spec as blackwell

    assert hopper.HEAD_DIMS == blackwell.HEAD_DIMS == recipe.HEAD_DIMS
    for d in recipe.HEAD_DIMS:
        assert hopper.segment_span(d) == blackwell.segment_span(d) == recipe.segment_span(d)
    assert hopper.schedule() == blackwell.schedule() == recipe.schedule()


@pytest.mark.parametrize("d", recipe.HEAD_DIMS)
@pytest.mark.parametrize("batch", BATCHES)
def test_the_span_is_the_policys(d, batch):
    got = recipe.schedule_for(d, target_batch=batch)
    occupied = None if batch is None else recipe.occupancy(recipe.MODEL_KV_HEADS, batch)
    want = schedule_policy.reduce(recipe.LONGEST_CONTEXT, b=recipe.key_tile(d),
                                  min_segment=recipe.SOFTMAX_SHORTEST_SEGMENT,
                                  p=schedule_policy.workers(recipe.SMS, occupied),
                                  max_segments=recipe.SOFTMAX_SEGMENT_CAP)
    assert got == want and got.merge == "tree"
    g, s = _rule3(10240, recipe.key_tile(d), 512, _workers(batch, 2), 16)
    assert (got.G, got.S) == (g, s)
    assert got.S % recipe.key_tile(d) == 0 and got.S * got.G >= recipe.LONGEST_CONTEXT
    assert got.S in recipe.policy_spans(d) or batch not in (None, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


def test_spans_per_target_batch():
    """The table STATUS / RECIPE 2.9 state (model kv heads 2, 132 SMs, min_segment 512, at most 16 segments)."""
    want = {None: 10240, 1: 640, 2: 640, 4: 640, 8: 1280, 16: 2560, 32: 5120, 64: 10240, 512: 10240}
    for d in recipe.HEAD_DIMS:
        assert {b: recipe.schedule_for(d, target_batch=b).S for b in want} == want
        assert recipe.policy_spans(d) == (640, 1280, 2560, 5120, 10240)
    # the deployment recipe (one TP8 engine, max_num_seqs 512 -> ISOEXEC_TARGET_BATCH=512) and no declaration
    # both schedule for throughput: one segment per 10240 keys
    assert recipe.schedule_for(256, target_batch=512).G == 1


def test_the_bound_span_is_the_policy_at_the_launch_declaration():
    declared = target_batch.declared()
    assert recipe.TARGET_BATCH == declared
    for d in recipe.HEAD_DIMS:
        assert recipe.segment_span(d) == recipe.schedule_for(d).S == recipe.schedule_for(d, target_batch=declared).S
    assert recipe.schedule()["seg_keys"] == {str(d): recipe.segment_span(d) for d in recipe.HEAD_DIMS}
    assert recipe.schedule()["policy"] == schedule_policy.VERSION
    assert recipe.constants()["schedule"] == recipe.schedule()        # in the digest the two sides compare
    assert recipe.record()["seg_keys"] == recipe.schedule()["seg_keys"]


@pytest.mark.parametrize("declare,span", [("", 10240), ("512", 10240), ("16", 2560), ("1", 640)])
def test_a_declared_target_batch_binds_its_span_and_moves_the_digest(declare, span):
    code = ("import json; from isoexec.ops.attention import hetero_recipe as r; "
            "print(json.dumps([r.TARGET_BATCH, r.segment_span(128), r.segment_span(256), r.digest(), r.numerics_record()]))")
    out = {}
    for value in ("", declare):
        env = {**os.environ, "ISOEXEC_TARGET_BATCH": value, "CUDA_VISIBLE_DEVICES": ""}
        out[value] = json.loads(subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True,
                                               text=True).stdout.strip().splitlines()[-1])
    tb, s128, s256, digest, numerics = out[declare]
    assert tb == (int(declare) if declare else None) and s128 == s256 == span
    assert (digest == out[""][3]) == (declare == "")       # a party that declared another batch is refused
    assert numerics == out[""][4]                          # ... while the hash bundles stay comparable per span


def test_upstreams_span_is_a_test_binding():
    """SEG = 8192 (upstream's policy 2; the committed B200 bundle) stays reachable, and cannot pass for the
    deployment's schedule: the digest and the record change while it is bound."""
    before = (recipe.digest(), recipe.record(), {d: recipe.segment_span(d) for d in recipe.HEAD_DIMS})
    assert recipe.SEG_KEYS == 8192 and recipe.SEG_KEYS not in recipe.policy_spans()
    with recipe.bound_span(recipe.SEG_KEYS):
        assert all(recipe.segment_span(d) == 8192 for d in recipe.HEAD_DIMS)
        assert recipe.digest() != before[0] and recipe.record() != before[1]
        assert recipe.record()["seg_keys"] == {"128": 8192, "256": 8192}
    assert (recipe.digest(), recipe.record(), {d: recipe.segment_span(d) for d in recipe.HEAD_DIMS}) == before
    with pytest.raises(recipe.RecipeError):
        with recipe.bound_span(8192 + 64):                 # not whole 128-key tiles at head dim 128
            pass
    assert recipe.digest() == before[0]


def _counter_tree(n: int) -> list[tuple[int, int, int]]:
    """``SegTreeCounter`` (v2/kernels/attention/common/hetero_segtree.cuh) transcribed: push leaves in ascending
    order, merge equal-sized neighbours, fold the remaining blocks right to left. -> merges as
    (left first leaf, right first leaf, left size)."""
    stack: list[tuple[int, int]] = []          # (first leaf, size)
    merges = []
    for leaf in range(n):
        stack.append((leaf, 1))
        while len(stack) >= 2 and stack[-1][1] == stack[-2][1]:
            (a, sa), (b, sb) = stack[-2], stack[-1]
            merges.append((a, b, sa))
            stack[-2:] = [(a, sa + sb)]
    while len(stack) >= 2:
        (a, sa), (b, sb) = stack[-2], stack[-1]
        merges.append((a, b, sa))
        stack[-2:] = [(a, sa + sb)]
    return merges


def _expr(merges, n):
    node = {i: str(i) for i in range(n)}
    for left, right, _ in merges:
        node[left] = f"({node[left]}+{node.pop(right)})"
    assert list(node) == [0] or n == 0
    return node.get(0, "")


@pytest.mark.parametrize("n", list(range(1, 41)) + [63, 64, 65, 127, 129])
def test_the_kernels_merge_is_the_policys_adjacent_tree(n):
    """Rule 3: "adjacent tree". The recipe's SEG tree (RECIPE 2.6; the counter every kernel and the combine use)
    is the level tree -- pairs (0,1), (2,3), ..., an unpaired node carried up, lower index left -- which is the
    tree ``gqa_sm100`` runs for the same rule. Same parenthesization, for every segment count (never a fold)."""
    assert _expr(_counter_tree(n), n) == _expr(sm100_reference.tree_merges(n), n)
    if n == 5:
        assert _expr(_counter_tree(n), n) == "(((0+1)+(2+3))+4)"
    if n == 7:
        assert _expr(_counter_tree(n), n) == "(((0+1)+(2+3))+((4+5)+6))"


def test_the_counter_in_the_tree_is_the_one_transcribed_here():
    text = (recipe.TREE_V2 / "kernels/attention/common/hetero_segtree.cuh").read_text()
    upstream = (recipe.TREE / "kernels/attention/common/hetero_segtree.cuh").read_text()
    assert text == upstream                                   # the merge is upstream's, untouched
    for line in ("while (top >= 2 && size[top - 1] == size[top - 2]) {", "merge(stk[top - 2], stk[top - 1]);",
                 "size[top - 2] += size[top - 1];"):
        assert line in text, line


def test_segments_follow_the_data_past_the_declared_context():
    span = recipe.segment_span(128)
    assert [recipe.segment_count(b, span) for b in (0, 1, span, span + 1, 2 * span, 2 * span + 1)] == [0, 1, 1, 2, 2, 3]


def test_the_twin_bundle_holds_every_policy_span():
    from isoexec.ops.attention.hetero_attn import corpus

    assert corpus.bundle_spans() == (640, 1280, 2560, 5120, 8192, 10240)
    bundle = corpus.twin_bundle()
    if bundle is None:
        pytest.skip("no H100 twin bundle committed")
    assert bundle["recipe"] == recipe.numerics_record(), "rewrite the twin bundle on Hopper (corpus.py --write)"
    assert sorted(int(s) for s in bundle["spans"]) == list(corpus.bundle_spans())
    ids = [s[0] for s in corpus.SCENARIOS]
    for span, records in bundle["spans"].items():
        assert sorted(records) == sorted(ids), span
        for sid, rec in records.items():
            assert rec["decode_equals_packed_rows"] is True, (span, sid)
    # rows that cross a segment boundary hash differently per span; rows that do not, identically
    short, long = "h4x4", "h8x2_policy_spans"
    assert len({bundle["spans"][s][long]["packed_out"] for s in bundle["spans"]}) == len(bundle["spans"])
    assert len({bundle["spans"][s][short]["packed_out"] for s in ("10240", "8192")}) == 2   # 8200 keys: 1 vs 2 segments
