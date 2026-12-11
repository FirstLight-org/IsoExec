"""CPU: the kernel's schedule (segment span and lanes) is the schedule policy's output on the deployed shapes.

``isoexec.ops.schedule_policy`` is the one place a segment count, segment length or lane count comes from. This
module fails when

* ``fwd.segment_span`` / ``fwd.bound_lanes`` (what the trainer op, the resolution and every kernel call receive)
  differ from rule 3 and the lane rule recomputed here from this reducer's SM90 specification and spec.py's
  declarations, with no target batch, with the RL deployment's 512 and with smaller declarations;
* the trainer op or the resolution accepts another span, or the plan runs another lane count;
* a segment table, its digest or a literal span comes back.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from isoexec.ops import schedule_policy
from isoexec.ops.attention.mla_sm90 import fwd, spec

PACKAGE = Path(fwd.__file__).parent

# spec.py as declared, whatever the GPU tests of the session bind (conftest.py)
pytestmark = pytest.mark.usefixtures("declared_spec")

#: target batch (None: none declared) -> (G, S) at the declared longest context 10240, DeepSeek-V3's 128 heads,
#: b = the 128-key lane block (one lane).
DEPLOYED = {None: (1, 10240), 512: (1, 10240), 128: (1, 10240), 64: (1, 10240), 32: (2, 5120), 16: (4, 2560),
            1: (8, 1280)}


def _workers(batch, heads):
    """p written out independently of schedule_policy: 1 with no target batch, else the SMs free per output."""
    return 1 if batch is None else max(1, 132 // (batch * -(-heads // 64)))


def _rule3(n, b, min_segment, p, max_segments):
    g = max(1, min(p, max_segments, n // min_segment))
    while g & (g - 1):
        g &= g - 1
    return g, b * -(-n // (b * g))


@pytest.fixture
def declare(monkeypatch):
    def _declare(batch, longest=10240):
        monkeypatch.setattr(spec, "TARGET_BATCH", batch)
        monkeypatch.setattr(spec, "LONGEST_CONTEXT", longest)
        return fwd.bind_schedule()

    _declare(None)
    yield _declare
    monkeypatch.undo()
    fwd.bind_schedule()


def test_reducer_specification(declare):
    assert spec.PAGE == fwd.M_BLOCK == 64 and spec.PAIR == 128
    assert spec.LANE_BLOCK == spec.PAIR and fwd.bound_lane_pairs() == 1
    assert fwd.segment_span() % spec.LANE_BLOCK == 0 and fwd.segment_span() >= spec.LANE_BLOCK * fwd.bound_lanes()
    assert spec.DEVICE_SMS == 132
    assert spec.SOFTMAX_SHORTEST_SEGMENT % spec.PAIR == 0
    assert spec.LANE_ACCUMULATORS is None and fwd.lanes() == schedule_policy.lanes(spec.LANE_ACCUMULATORS) == 1
    assert spec.MAX_SEGMENTS * fwd.lanes() == fwd.MAX_TREE_LEAVES
    assert (spec.LONGEST_CONTEXT, spec.MODEL_HEADS) == (10240, 128)
    assert fwd.occupancy(128, 512) == 1024 and fwd.occupancy(16, 3) == 3 and fwd.occupancy(65, 3) == 6


@pytest.mark.parametrize("batch", list(DEPLOYED), ids=lambda b: f"target_{b}")
def test_the_bound_schedule_is_the_policys(batch, declare):
    bound = declare(batch)
    g, s = _rule3(10240, spec.LANE_BLOCK, spec.SOFTMAX_SHORTEST_SEGMENT, _workers(batch, 128), spec.MAX_SEGMENTS)
    got = fwd.schedule_for(10240)
    occupied = None if batch is None else fwd.occupancy(spec.MODEL_HEADS, batch)
    want = schedule_policy.reduce(10240, b=spec.LANE_BLOCK, min_segment=spec.SOFTMAX_SHORTEST_SEGMENT,
                                  p=schedule_policy.workers(spec.DEVICE_SMS, occupied), max_segments=spec.MAX_SEGMENTS)
    assert (got.G, got.S, got.merge) == (g, s, "tree") == (*DEPLOYED[batch], "tree")
    assert got == want
    assert fwd.segment_span() == bound == s
    assert fwd.bound_lanes() == schedule_policy.lanes(spec.LANE_ACCUMULATORS)
    # a rank's head count (128 / TP) does not reach the span
    assert {fwd.seg_tokens_for(h, 10240) for h in (128, 64, 32, 16)} == {s}


@pytest.mark.parametrize("heads", (16, 64, 128))
def test_every_declaration_follows_rule_3(heads):
    for batch in (None, 1, 2, 8, 16, 64, 512, 1024):
        for n in (1024, 1536, 6000, 10240, 32768, 131072):
            g, s = _rule3(n, spec.LANE_BLOCK, spec.SOFTMAX_SHORTEST_SEGMENT, _workers(batch, heads),
                          spec.MAX_SEGMENTS)
            got = fwd.schedule_for(n, target_batch=batch, model_heads=heads)
            assert (got.G, got.S) == (g, s), (heads, batch, n)
            assert s % spec.LANE_BLOCK == 0 and g * s >= n


def test_leaves_are_segments_times_lanes():
    """num_leaves: each segment of S keys is cut into L lanes of 128-key pairs; empty lanes are no leaves."""
    import numpy as np

    S, L = 512, 2
    want = {0: 1, 127: 1, 128: 2, 511: 2, 512: 3, 639: 3, 640: 4, 1023: 4, 1024: 5}
    for p, n in want.items():
        assert fwd.num_leaves(p, S, L) == n, p
    assert fwd.num_leaves(np.array(list(want)), S, L).tolist() == list(want.values())
    assert all(fwd.num_leaves(p, S, 1) == p // S + 1 for p in range(0, 5000, 37))
    # lane blocks of C = 2 pairs: a second leaf from key 256 on
    want = {0: 1, 255: 1, 256: 2, 511: 2, 512: 3, 767: 3, 768: 4}
    assert {p: fwd.num_leaves(p, S, L, 2) for p in want} == want


def test_plan_runs_the_bound_lanes(declare):
    import inspect

    src = inspect.getsource(fwd._check_lanes)
    assert "bound_lanes()" in src
    with pytest.raises(ValueError):
        fwd._check_lanes(spec.LANE_BLOCK * 2, 4)  # a segment shorter than its lanes
    with pytest.raises(ValueError):
        fwd._check_lanes(1024, 3)  # not a power of two


def test_refusals():
    with pytest.raises(ValueError):
        fwd.seg_tokens_for(0, 8192)
    with pytest.raises(ValueError):
        fwd.seg_tokens_for(16, 0)
    with pytest.raises(ValueError):
        fwd.occupancy(16, 0)
    with pytest.raises(ValueError):
        fwd.seg_tokens_for(16, 8192, target_batch=0)


def test_the_sm90_resolution_and_the_op_refuse_another_span(monkeypatch, declare):
    import torch

    from isoexec.ops import _dispatch
    from isoexec.ops._resolve import ResolutionError
    from isoexec.ops.attention import resolve as attention_resolve
    from isoexec.ops.attention.mla_sm90.ops import mla_sm90_attention

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    bound = attention_resolve.resolve("attention.core.mla", site="t", seg_tokens=fwd.segment_span())
    assert bound.impl == "sm90_absorbed_segtree" and dict(bound.inputs) == {"seg_tokens": 10240}
    for seg in (512, 2560, 10240 + 128):
        with pytest.raises(ResolutionError):
            attention_resolve.resolve("attention.core.mla", site="t", seg_tokens=seg)
    declare(16)  # a party launched with another target batch: the model's span no longer resolves
    with pytest.raises(ResolutionError):
        attention_resolve.resolve("attention.core.mla", site="t", seg_tokens=10240)
    declare(None)
    T, H = 4, 2
    args = [torch.zeros(T, H, 8, dtype=torch.bfloat16), torch.zeros(T, H, 64, dtype=torch.bfloat16),
            torch.zeros(T, 512, dtype=torch.bfloat16), torch.zeros(T, 64, dtype=torch.bfloat16),
            torch.zeros(H, 8, 512, dtype=torch.bfloat16), torch.zeros(H, 16, 512, dtype=torch.bfloat16)]
    if torch.cuda.is_available():
        args = [a.cuda() for a in args]
        with pytest.raises(ValueError, match="schedule policy"):
            mla_sm90_attention(*args, seq_lens=[4], scale=.25, seg_tokens=2560)


def test_schedule_record_carries_the_sm90_schedule(declare):
    from isoexec.ops.attention import target_batch

    rec = target_batch.schedule_record()
    assert rec["policy"] == schedule_policy.VERSION
    assert rec["mla_sm90"] == {"target_batch": None, "longest_context": 10240, "model_heads": 128,
                               "seg_tokens": 10240, "lanes": 1, "lane_block": 128}


def test_the_policy_is_evaluated_when_bound_and_never_on_a_call(monkeypatch, declare):
    calls = []
    real = schedule_policy.reduce
    monkeypatch.setattr(schedule_policy, "reduce", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    assert [fwd.segment_span() for _ in range(3)] == [10240] * 3 and not calls
    assert fwd.bind_schedule() == 10240 and len(calls) == 1
    tree = ast.parse((PACKAGE / "fwd.py").read_text())
    for name in ("segment_span", "bound_lanes", "bound_lane_pairs", "mla_sm90_fwd", "mla_sm90_plan", "_run"):
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
        names = {n.attr if isinstance(n, ast.Attribute) else getattr(n, "id", "") for n in ast.walk(fn)}
        assert not names & {"schedule_policy", "schedule_for", "seg_tokens_for", "bind_schedule"}, (name, names)


def test_no_segment_table_or_literal_span():
    text = (PACKAGE / "fwd.py").read_text()
    assert "SEG_TABLE" not in text and "seg_table_digest" not in text
    tree = ast.parse(text)
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
               and n.name in ("schedule_for", "seg_tokens_for", "segment_span", "bind_schedule", "lanes")):
        literals = [n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, int)
                    and not isinstance(n.value, bool) and n.value > 1]
        assert not literals, (fn.name, literals)
