"""Host metadata and conservative unit-temperature admission, without SGLang."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from isoexec.runtimes.sglang import sampling
from isoexec.runtimes.sglang.model import SglangModel


class _Metadata:
    """Only the callback protocol; real SGLang integration lives in its own tests."""

    def __init__(self, temperatures):
        self.temperatures = torch.tensor(temperatures, dtype=torch.float32).view(-1, 1)

    def adjusted_from_schedule_batch(self, batch, vocab_size):
        pass

    def adjusted_filter_batch(self, keep_indices, keep_indices_device):
        pass

    def adjusted_merge_batch(self, other):
        pass

    def filter_batch(self, keep_indices, keep_indices_device):
        self.temperatures = self.temperatures[keep_indices_device]
        self.adjusted_filter_batch(keep_indices, keep_indices_device)

    def merge_batch(self, other):
        self.temperatures = torch.cat([self.temperatures, other.temperatures])
        self.adjusted_merge_batch(other)


@pytest.fixture
def metadata():
    cls = type("Metadata", (_Metadata,), {})
    sampling.install_sampling_metadata(cls)
    sampling.install_sampling_metadata(cls)

    def make(temperatures):
        info = cls(temperatures)
        reqs = [SimpleNamespace(sampling_params=SimpleNamespace(temperature=t)) for t in temperatures]
        info.adjusted_from_schedule_batch(SimpleNamespace(reqs=reqs), 7)
        return info

    return make


class _Operations(TorchDispatchMode):
    def __init__(self):
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(str(func))
        return func(*args, **(kwargs or {}))


def test_host_rows_follow_filter_merge_and_reject_stale_tensor(metadata):
    info = metadata([1.0, 0.7, 1.0])
    logits = torch.zeros(3, 7)
    assert not sampling._unit_temperatures(info, logits)
    keep = [2, 0]
    info.filter_batch(keep, torch.tensor(keep))
    assert sampling._unit_temperatures(info, logits[:2])
    other = metadata([1.0])
    info.merge_batch(other)
    assert sampling._unit_temperatures(info, logits)
    info.temperatures = info.temperatures.clone()
    assert not sampling._unit_temperatures(info, logits)


@pytest.mark.parametrize("operation", ["filter", "merge_left", "merge_right"])
def test_unexpected_temperature_replacement_stays_invalid_through_native_updates(metadata, operation):
    info, other = metadata([1.0, 1.0]), metadata([1.0])
    changed = other if operation == "merge_right" else info
    changed.temperatures = torch.full_like(changed.temperatures, 0.5)
    if operation == "filter":
        info.filter_batch([0], torch.tensor([0]))
    else:
        info.merge_batch(other)
    assert not sampling._unit_temperatures(info, torch.zeros(info.temperatures.numel(), 7))


def test_inference_temperatures_without_version_counters_are_not_admitted(metadata):
    with torch.inference_mode():
        info = metadata([1.0, 1.0])
        assert not sampling._unit_temperatures(info, torch.zeros(2, 7))
        info.temperatures[0] = 0.7
        info.filter_batch([0], torch.tensor([0]))
        assert not sampling._unit_temperatures(info, torch.zeros(1, 7))


def test_metadata_missing_drift_shape_and_dtype_fall_back(metadata):
    info = metadata([1.0, 1.0])
    logits = torch.zeros(2, 7)
    assert sampling._unit_temperatures(info, logits)
    assert not sampling._unit_temperatures(info, logits[:1])
    assert not sampling._unit_temperatures(info, logits.bfloat16())
    assert not sampling._unit_temperatures(_Metadata([1.0, 1.0]), logits)
    info.temperatures[0] = 0.7
    assert not sampling._unit_temperatures(info, logits)


def test_unit_predicate_launches_no_tensor_operation_or_device_read(metadata):
    info, logits = metadata([1.0, 1.0]), torch.zeros(2, 7)
    with _Operations() as operations:
        assert sampling._unit_temperatures(info, logits)
    assert operations.names == []


def test_division_probe_covers_signed_zeros_subnormals_and_infinities():
    assert {0, 0x80000000, 1, 0x80000001, 0x7fffff, 0x807fffff,
            0x7f800000, 0xff800000}.issubset(sampling._qualification_bits())
    sampling._qualify_division.cache_clear()
    assert sampling._qualify_division(torch.device("cpu"))


def test_raw_signaling_nan_is_not_a_bitwise_identity():
    # CPU IEEE division quiets this sNaN; retaining its bits would change native behavior.
    raw = torch.tensor([0x7f812345], dtype=torch.int32).view(torch.float32)
    divided = raw.clone().div_(torch.ones_like(raw))
    assert not torch.equal(raw.view(torch.int32), divided.view(torch.int32))
    assert torch.isnan(raw).all() and torch.isnan(divided).all()


@pytest.fixture
def runner(monkeypatch):
    class Sampler(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.use_ascend_backend = False
            self.rl_on_policy_target = None

        def _apply_temperature(self, logits, info):
            logits.div_(info.temperatures)

    sanitize = SimpleNamespace(enabled=True)
    env = ModuleType("sglang.srt.environ")
    env.envs = SimpleNamespace(SGLANG_SANITIZE_NAN_LOGITS=SimpleNamespace(get=lambda: sanitize.enabled))
    sampler_module = ModuleType("sglang.srt.layers.sampler")
    sampler_module.Sampler = Sampler
    metadata_module = ModuleType("sglang.srt.sampling.sampling_batch_info")
    metadata_module.SamplingBatchInfo = type("Metadata", (_Metadata,), {})
    monkeypatch.setitem(sys.modules, env.__name__, env)
    monkeypatch.setitem(sys.modules, sampler_module.__name__, sampler_module)
    monkeypatch.setitem(sys.modules, metadata_module.__name__, metadata_module)
    model = SglangModel.__new__(SglangModel)
    torch.nn.Module.__init__(model)
    monkeypatch.delenv("ISOEXEC_SAMPLER_TEMP_SKIP", raising=False)
    return SimpleNamespace(model=model, sampler=Sampler(), device="cpu", gpu_id=0), sanitize, Sampler


def test_bound_skip_removes_division_and_native_instance_keeps_it(runner, metadata):
    owner, sanitize, sampler_cls = runner
    native = sampler_cls()
    original = native._apply_temperature.__func__
    receipt = sampling.bind_sampler(owner)
    assert receipt["installed"]
    assert sampling.bind_sampler(owner) is receipt
    assert native._apply_temperature.__func__ is original
    info = metadata([1.0, 1.0])
    logits = torch.randn(2, 7)
    with _Operations() as ops:
        owner.sampler._apply_temperature(logits, info)
    assert ops.names == [] and receipt["skipped"] == 1
    sanitize.enabled = False
    with _Operations() as ops:
        owner.sampler._apply_temperature(logits, info)
    assert "aten.div_.Tensor" in ops.names and receipt["fallback"] == 1


@pytest.mark.parametrize("reason", ["native", "unsanitized", "disabled", "missing_hook", "qualification"])
def test_unqualified_instances_keep_original_arithmetic(runner, monkeypatch, reason):
    owner, sanitize, sampler_cls = runner
    if reason == "native":
        owner.model = torch.nn.Module()
    elif reason == "unsanitized":
        sanitize.enabled = False
    elif reason == "disabled":
        monkeypatch.setenv("ISOEXEC_SAMPLER_TEMP_SKIP", "0")
    elif reason == "missing_hook":
        monkeypatch.delattr(sampler_cls, "_apply_temperature")
    else:
        monkeypatch.setattr(sampling, "_qualify_division", lambda device: False)
    before = getattr(owner.sampler, "_apply_temperature", None)
    installed = []
    monkeypatch.setattr(sampling, "install_sampling_metadata", lambda: installed.append(True))
    receipt = sampling.bind_sampler(owner)
    assert not receipt["installed"] and receipt["reason"]
    assert getattr(owner.sampler, "_apply_temperature", None) == before
    assert installed == []
