"""CPU checks of the engine-SP execution gate in infer_vllm.py; no GPU or framework imports."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import infer_vllm

BOUND = {"gathers": 81, "scatters": 41, "reduce_scatters": 40}  # Qwen3.5-35B-A3B: 40 mixers, 40 MoE


def stats(*, forwards=0, captured=0, padded_captured=0, bound=True, **override):
    """``sequence_parallel.STATS`` after ``forwards`` eager and ``captured`` captured complete forwards."""
    out = {f"bound_{k}": (v if bound else 0) for k, v in BOUND.items()}
    out.update(forwards=forwards, padded_forwards=0, tokens=0, captured_forwards=captured,
               captured_padded_forwards=padded_captured)
    for kind, per_forward in BOUND.items():
        out[kind] = forwards * per_forward
        out[f"captured_{kind}"] = captured * per_forward
    out.update(override)
    return out


def test_sp_case_passes_with_every_seam_in_eager_and_captured_forwards():
    before = stats(forwards=3, captured=2, padded_captured=2)
    now = stats(forwards=5, captured=2, padded_captured=2)
    report = infer_vllm.sequence_parallel_engagement(now, before, sp=True)
    assert report["eager"]["forwards"] == 2 and report["bound"] == BOUND


@pytest.mark.parametrize("now,reason", [
    (stats(forwards=3, captured=2, padded_captured=2), "eager forward"),  # no prefill under SP
    (stats(forwards=5, captured=2, padded_captured=2, reduce_scatters=5 * 40 - 1), "eager forward"),
    (stats(forwards=5, captured=0), "decode CUDA graph"),  # decode graph captured without SP
    (stats(forwards=5, captured=2, padded_captured=0), "decode CUDA graph"),
    (stats(forwards=5, captured=2, padded_captured=2, captured_gathers=2 * 81 - 1), "decode CUDA graph"),
    (stats(forwards=5, captured=2, padded_captured=2, bound=False), "bound no seams"),
])
def test_sp_case_refuses_missing_evidence(now, reason):
    before = stats(forwards=3, captured=2, padded_captured=2)
    with pytest.raises(RuntimeError, match=reason):
        infer_vllm.sequence_parallel_engagement(now, before, sp=True)


def test_a_case_without_sp_refuses_any_sp_execution():
    zero = stats(bound=False)
    assert infer_vllm.sequence_parallel_engagement(zero, zero, sp=False)["bound"] == dict.fromkeys(BOUND, 0)
    with pytest.raises(RuntimeError, match="without SP"):
        infer_vllm.sequence_parallel_engagement(stats(forwards=1), zero, sp=False)
