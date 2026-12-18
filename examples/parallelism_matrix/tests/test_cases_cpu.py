"""The FirstLight B200 matrix: 27 vLLM + 16 Megatron Enabled layouts, three CP4 evaluations, and the
single-GPU IsoExec-off control."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def cases(monkeypatch):
    monkeypatch.setenv("PM_GPUS_PER_NODE", "8")
    monkeypatch.setenv("PM_MAX_GPUS", "8")
    import cases as module

    return importlib.reload(module)


def _ids(cases, runtime, mode):
    return [c.case_id for c in cases.ordered(cases.CASES) if c.runtime == runtime and c.mode == mode]


def test_counts(cases):
    assert len(_ids(cases, "vllm", "enabled")) == 27
    megatron = _ids(cases, "megatron", "enabled")
    assert len(megatron) == 19
    assert sum("cp4" in i for i in megatron) == 3
    assert _ids(cases, "vllm", "native") == ["vllm-native-base"]
    assert _ids(cases, "megatron", "native") == ["megatron-native-base"]


def test_no_engine_context_or_sequence_parallelism(cases):
    for c in cases.CASES:
        if c.runtime == "vllm":
            assert c.parallel.pcp == c.parallel.dcp == 1 and not c.parallel.sp, c.case_id
            assert c.parallel.ep in (1, c.parallel.tp * c.parallel.dp), c.case_id


def test_single_node_and_runnable(cases):
    for c in cases.CASES:
        assert c.nodes == 1 and c.runnable() and c.active, c.case_id


def test_reference_runs_first(cases):
    first = cases.ordered(cases.CASES)[0]
    assert first.case_id == "vllm-enabled-base"


def test_cp4_requires_the_admission(cases):
    for c in cases.CASES:
        assert ("megatron_cp4_sm100" in c.requires) == (c.parallel.cp == 4), c.case_id
