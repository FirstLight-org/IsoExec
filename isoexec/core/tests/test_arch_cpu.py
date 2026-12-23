"""``live_device_arch`` answers before CUDA is initialized without initializing it: vLLM forks after the plugin asked."""

import torch

from isoexec.core import arch


def _uninitialized(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(arch, "_capability_without_cuda_init", lambda _torch: capability)


def test_live_arch_creates_no_context_before_cuda_is_initialized(monkeypatch):
    def initializes(*args):
        raise AssertionError("torch.cuda.get_device_capability creates a context")

    _uninitialized(monkeypatch, (9, 0))
    monkeypatch.setattr(torch.cuda, "get_device_capability", initializes)
    assert arch.live_device_arch() == "sm90"


def test_live_arch_follows_the_current_device_once_cuda_is_initialized(monkeypatch):
    _uninitialized(monkeypatch, (9, 0))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    assert arch.live_device_arch() == "sm100"


def test_live_arch_asks_torch_when_nvml_has_no_answer(monkeypatch):
    _uninitialized(monkeypatch, None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    assert arch.live_device_arch() == "sm100"
