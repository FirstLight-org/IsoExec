"""SM90 keeps main's engine and trainer stack until glm5.3's changes to its execution are checked on an H100; SM100
runs glm5.3's. Forced dispatch arch (or NVML device check): the EP graph refusal, the trainer warm-up, the SM90
extension builds, the load timers, the SkyRL weight stream and the verl schedule acks.
The row-parallel recipe is ``ops/collectives/tests/test_sm90_row_parallel_cpu.py``; the Lamport owner image is
``ops/collectives/tests/test_pik_owner_lamport_cpu.py``."""

from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from isoexec.ops import _dispatch


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    for var in ("ISOEXEC_PIK_LEAVES", "ISOEXEC_PIK_LEAF_DTYPE", "ISOEXEC_LOAD_TIMERS"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def arch(request, monkeypatch):
    monkeypatch.setattr(_dispatch, "ARCH", request.param)
    return request.param


BOTH = pytest.mark.parametrize("arch", ["sm90", "sm100"], indirect=True)


# ------------------------------------------------------------------------------------------------ engine and trainer


@BOTH
def test_ep_graph_refusal(arch, monkeypatch):
    from isoexec.runtimes.vllm import _binding

    class FakeMoE:
        slots = SimpleNamespace(resolved=lambda: {"expert_mlp": SimpleNamespace(fn=lambda *a: None)})

    monkeypatch.setattr(_binding, "MoE", FakeMoE)
    monkeypatch.setattr(_binding, "executed_modules", lambda body, prefix="": iter([("body.l0.mlp", FakeMoE())]))
    if arch == "sm90":
        assert _binding.refuse_uncapturable_expert_parallel(object(), "FULL_AND_PIECEWISE") is None
    else:
        with pytest.raises(ValueError, match="CUDA-graph capturable"):
            _binding.refuse_uncapturable_expert_parallel(object(), "FULL_AND_PIECEWISE")


@BOTH
def test_trainer_batch_invariant_warm(arch, monkeypatch):
    from isoexec.ops.mm import batch_invariant_install, mm_fwd_scope
    from isoexec.runtimes import trainer_installs

    calls = []
    monkeypatch.setattr(batch_invariant_install, "install", lambda: calls.append("install"))
    monkeypatch.setattr(batch_invariant_install, "warm", lambda: calls.append("warm"))
    monkeypatch.setattr(mm_fwd_scope, "install_bmm_scope", lambda: calls.append("bmm"))
    assert trainer_installs.enable_trainer_batch_invariant()
    assert calls == (["install", "bmm"] if arch == "sm90" else ["install", "warm", "bmm"])


def test_sm90_extensions_build_with_torch_load_in_mains_directory(monkeypatch, tmp_path):
    from torch.utils import cpp_extension

    from isoexec.ops import build_cache, prebuilt

    seen = {}
    monkeypatch.setenv("ISOEXEC_DIGEST_SM90_BUILD_DIR", str(tmp_path))
    monkeypatch.setattr(cpp_extension, "load", lambda **kw: seen.update(kw) or "module")
    monkeypatch.setattr(prebuilt, "load_extension", lambda **kw: pytest.fail("SM90 builds bypass the store"))
    from isoexec.ops.digest import _extension

    assert build_cache.build_sm90_extension("digest", _extension.__file__, _extension.SOURCES) == "module"
    assert seen["name"] == "isoexec_digest_sm90_cuda" and seen["build_directory"] == str(tmp_path)


@pytest.mark.parametrize("sm90", [True, False])
@pytest.mark.parametrize("flag", [None, "0", "1"])
def test_load_timers(sm90, flag, monkeypatch):
    from isoexec.core import load_timers, sm90_main

    monkeypatch.setattr(sm90_main, "sm90_device", lambda: sm90)
    if flag is not None:
        monkeypatch.setenv("ISOEXEC_LOAD_TIMERS", flag)
    on = flag != "0" if flag is not None else not sm90     # SM90: main had no timers; others: on by default
    assert load_timers.enabled() is on

    def fn():
        return 1

    wrapped = load_timers.first_call(fn, "probe")
    assert (wrapped is fn) is (sm90 and not on)


def test_nvml_device_check_needs_no_cuda_context():
    from isoexec.core.sm90_main import sm90_device

    initialized = torch.cuda.is_initialized()
    assert isinstance(sm90_device(), bool)
    assert torch.cuda.is_initialized() is initialized


@BOTH
def test_skyrl_weight_stream(arch, monkeypatch):
    pytest.importorskip("vllm.distributed.weight_transfer.base")
    from isoexec.integrations.skyrl import weight_source

    class Stream:
        def __init__(self, module, dtype):
            pass

    monkeypatch.setattr(weight_source, "IsoExecWeightSource", Stream)
    source = weight_source.build_weight_source(object(), torch.bfloat16, "nccl")
    if arch == "sm90":
        assert type(source) is Stream
    else:
        assert isinstance(source, weight_source.LayoutCheckedWeightSource)


def _verl_stubs(monkeypatch):
    """The verl names the ack check's modules import (verl is not needed to read acks)."""
    names = {
        "verl.workers.rollout.vllm_rollout.utils": {"vLLMColocateWorkerExtension": object},
        "verl.trainer.ppo.v1.trainer_base": {"register_trainer": lambda *a, **k: (lambda cls: cls)},
        "verl.trainer.ppo.v1.trainer_sync": {"PPOTrainerSync": object},
    }
    for full, attrs in names.items():
        parts = full.split(".")
        for i in range(1, len(parts) + 1):
            name = ".".join(parts[:i])
            if name not in sys.modules:
                module = ModuleType(name)
                module.__path__ = []
                monkeypatch.setitem(sys.modules, name, module)
        for attr, value in attrs.items():
            monkeypatch.setattr(sys.modules[full], attr, value, raising=False)


@pytest.mark.parametrize("with_schedule", [False, True])
def test_verl_acks_compare_schedules_only_when_engines_record_one(with_schedule, tmp_path, monkeypatch):
    if "verl" not in sys.modules:
        try:
            import verl  # noqa: F401
        except ImportError:
            _verl_stubs(monkeypatch)
    from isoexec.integrations.verl import schedule, trainer
    from isoexec.integrations.verl.worker_extension import ack_directory

    compared = []
    monkeypatch.setattr(schedule, "require_same_schedules", lambda *a: compared.append(a))
    directory = ack_directory(tmp_path, 0)
    directory.mkdir(parents=True)
    for rank in range(2):
        ack = {"replica_rank": 0, "dp_rank": 0, "rank": rank, "version": 0, "runner_class": "R",
               "parameter_sha256": "x"}
        if with_schedule:
            ack["attention_schedule"] = {}
        (directory / f"{rank}.json").write_text(json.dumps(ack))
    assert trainer.verify_acks(tmp_path, 0, 2)["workers"] == 2
    assert len(compared) == (1 if with_schedule else 0)
