"""``GLM_CAPTURE_AFTER_OOM`` on the host: a process that has seen an out-of-memory captures no graph (``graphs``
module docstring). The out-of-memory is SIMULATED (``torch.OutOfMemoryError`` raised by a fake); the device calls
of ``graphs`` are the recorders of ``test_exchange_pool_cpu.py``; the process flag is a fresh dictionary per test."""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from isoexec.models.glm5_3_flash import graphs, parallel

from . import conftest
from .test_exchange_pool_cpu import FakeGraph, _rungs, fake_device

OOM = torch.OutOfMemoryError


@pytest.fixture
def device(monkeypatch):
    return fake_device(monkeypatch)


def _oom():
    raise OOM("CUDA out of memory. Tried to allocate 2.00 MiB. GPU 0 has a total capacity of 178.34 GiB (simulated)")


def test_what_counts_as_an_out_of_memory(device):
    assert graphs.is_oom(OOM("CUDA out of memory."))
    assert graphs.is_oom(RuntimeError("CUDA error: out of memory"))
    assert graphs.is_oom(RuntimeError("cudaErrorMemoryAllocation"))
    assert not graphs.is_oom(RuntimeError("CUDA error: unknown error"))
    assert not graphs.is_oom(ValueError("out of memory")) and not graphs.is_oom(None)
    try:
        try:
            _oom()
        except OOM as inner:
            raise KeyError("bookkeeping after the failure") from inner
    except KeyError as outer:
        assert graphs.is_oom(outer)                               # an error raised from an out-of-memory
    assert graphs.oom_seen() is None                              # looking is not recording
    assert graphs.observe(OOM("CUDA out of memory."), "here") and graphs.oom_seen()["where"] == "here"
    graphs.note_oom("later")
    assert graphs.oom_seen()["where"] == "here"                   # the first one is kept
    assert not graphs.is_oom(graphs.CaptureRefused("x"))          # the refusal itself is not a new out-of-memory


def test_every_capture_entry_point_refuses_after_an_out_of_memory(device):
    pool = graphs.SharedPool("r0")
    rungs, _, calls = _rungs(pool, "moe", 8, (16, 32))
    with graphs.capture() as before:                              # a capture before the out-of-memory is fine
        pass
    with pytest.raises(OOM):
        with graphs.oom_watch("a test body"):
            _oom()
    assert graphs.oom_seen()["where"] == "a test body" and "OutOfMemoryError" in graphs.oom_seen()["error"]
    begun = len(FakeGraph.log)
    with pytest.raises(graphs.CaptureRefused, match="GLM_CAPTURE_AFTER_OOM") as refused:
        with graphs.capture():
            raise AssertionError("the body of a refused capture must not run")
    assert refused.value.code == "GLM_CAPTURE_AFTER_OOM" == graphs.OOM_CODE and "a test body" in str(refused.value)
    with pytest.raises(graphs.CaptureRefused, match="GLM_CAPTURE_AFTER_OOM"):
        graphs.Chain().capture_begin()
    with pytest.raises(graphs.CaptureRefused, match="GLM_CAPTURE_AFTER_OOM"):
        graphs.Chain()._begin()
    with pytest.raises(graphs.CaptureRefused, match="GLM_CAPTURE_AFTER_OOM"):
        rungs.capture_all()
    assert calls == [] and pool.records == []                     # not even the eager pass before a capture ran
    assert len(FakeGraph.log) == begun and graphs.enclosing() is None          # nothing was asked of the device
    before.replay()                                               # replaying what was captured earlier is not a capture


def test_an_out_of_memory_inside_a_capture_ends_it_and_no_later_capture_runs(device):
    """29 Nov in one process: the out-of-memory leaves the capture as itself (not masked), the open segment is
    ended, no new segment begins, and the next capture is refused."""
    with pytest.raises(OOM):
        with graphs.capture():
            _oom()
    assert graphs.oom_seen()["where"] == "a step chain being captured"
    assert [kind for kind, _ in FakeGraph.log] == ["begin", "end"] and graphs.enclosing() is None
    with pytest.raises(graphs.CaptureRefused):
        with graphs.capture():
            pass
    assert [kind for kind, _ in FakeGraph.log] == ["begin", "end"]


def test_an_out_of_memory_in_a_host_break_begins_no_new_segment(device):
    """The exchange graphs are captured in a break of the step chain (``graphs.cut(..., at_capture=capture_all)``):
    an out-of-memory in the eager pass before a rung's capture propagates unchanged; the step chain does not begin
    its next segment and the remaining rungs are not captured."""
    pool = graphs.SharedPool("r0")
    seen = []

    def synthetic(capacity):
        seen.append(capacity)
        if capacity == 32:
            _oom()

    rungs = graphs.Rungs((16, 32, 64), lambda c: torch.zeros(8, 4), lambda ladder: (16, 1), synthetic,
                         out=torch.zeros(8, 4), pool=pool, key="moe")
    with pytest.raises(OOM):
        with graphs.capture():
            graphs.cut(rungs.run, at_capture=rungs.capture_all)
    assert seen == [64, 32] and [r["capacity"] for r in pool.records] == [64]
    # step segment 1 (begin, end), the rung of capacity 64 (begin, end); no segment after the failed break
    assert [kind for kind, _ in FakeGraph.log] == ["begin", "end", "begin", "end"]
    assert "capacity 32" in graphs.oom_seen()["where"] and graphs.enclosing() is None
    with pytest.raises(graphs.CaptureRefused):
        rungs.capture_all()
    assert seen == [64, 32]


def test_a_break_that_returns_after_a_peers_out_of_memory_ends_in_the_refusal(device):
    """Multiplexed ranks: another rank's out-of-memory is recorded while this rank's break runs; this rank's break
    returns normally, but its chain must not go on recording."""
    with pytest.raises(graphs.CaptureRefused, match="the next segment"):
        with graphs.capture():
            graphs.cut(lambda: graphs.note_oom("multiplexed rank 1 of 2"))
    assert [kind for kind, _ in FakeGraph.log] == ["begin", "end"] and graphs.enclosing() is None


def test_a_replay_that_runs_out_of_memory_is_recorded(device):
    with graphs.capture() as chain:
        graphs.cut(lambda: None, at_capture=lambda: None)
    chain.items[1] = ("break", _oom)
    with pytest.raises(OOM):
        chain.replay()
    assert graphs.oom_seen()["where"] == "the replay of a step chain"


def test_the_multiplexed_runner_records_a_ranks_out_of_memory(device):
    """``parallel.Multiplex.run`` catches every rank's error to re-raise the first: the catch records it."""
    mux = parallel.Multiplex()
    with pytest.raises(OOM):
        mux.run([lambda: 1, _oom])
    assert graphs.oom_seen()["where"] == "multiplexed rank 1 of 2"
    with pytest.raises(graphs.CaptureRefused):
        with graphs.capture():
            pass


def test_the_test_runner_hook_records_an_out_of_memory_of_any_phase(device):
    """``conftest.pytest_runtest_makereport``: what pytest caught in a test's setup, body or teardown."""
    item = SimpleNamespace(nodeid="tests/test_parallel_gpu.py::test_engine[fp8-4-1]")
    conftest.pytest_runtest_makereport(item, SimpleNamespace(excinfo=None, when="call"))
    conftest.pytest_runtest_makereport(item, SimpleNamespace(excinfo=SimpleNamespace(value=KeyError("x")), when="call"))
    assert graphs.oom_seen() is None
    try:
        _oom()
    except OOM as exc:
        conftest.pytest_runtest_makereport(item, SimpleNamespace(excinfo=SimpleNamespace(value=exc), when="call"))
    assert graphs.oom_seen()["where"] == "pytest tests/test_parallel_gpu.py::test_engine[fp8-4-1] (call)"
    # the NEXT test of the same process (the capture of 29 Nov that ended in ``CUDA error: unknown error``)
    rungs, _, calls = _rungs(graphs.SharedPool("r0"), "moe", 8, (48,))
    with pytest.raises(graphs.CaptureRefused, match="GLM_CAPTURE_AFTER_OOM"):
        with graphs.capture():
            graphs.cut(rungs.run, at_capture=rungs.capture_all)
    assert calls == [] and FakeGraph.log == []


def test_vllms_capture_is_guarded(device, monkeypatch):
    """``guard_vllm_capture`` / ``chains_for_vllm`` wrap ``ModelCudaGraphManager.capture`` (a stand-in class here):
    refused after an out-of-memory; an out-of-memory leaving a capture is recorded."""
    class Manager:
        calls = 0

        def capture(self, model, fail=False):
            Manager.calls += 1
            if fail:
                _oom()
            return torch.cuda.CUDAGraph

    module = types.ModuleType("vllm.v1.worker.gpu.cudagraph_utils")
    module.ModelCudaGraphManager = Manager
    for name in ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(graphs, "_VLLM", {})
    assert graphs.guard_vllm_capture() and graphs.guard_vllm_capture() and graphs.chains_for_vllm()
    assert Manager().capture(None) is graphs.Chain and torch.cuda.CUDAGraph is graphs._CUDAGraph
    with pytest.raises(OOM):
        Manager().capture(None, fail=True)
    assert graphs.oom_seen()["where"].startswith("vLLM's graph capture") and Manager.calls == 2
    with pytest.raises(graphs.CaptureRefused, match="GLM_CAPTURE_AFTER_OOM"):
        Manager().capture(None)
    assert Manager.calls == 2 and torch.cuda.CUDAGraph is graphs._CUDAGraph
