"""The patched upstream sampler retains tokens, logprobs and RNG state on CPU."""

import pytest
import torch

from isoexec.runtimes.sglang import sampling

from ._sampling_fixtures import compare_native_sampler
from ._sampling_fixtures import native_sampling as _native_sampling

native_sampling = _native_sampling


@pytest.mark.parametrize("temperatures,skipped,fallback", [
    ([1.0, 1.0], 1, 0), ([1.0, 0.7], 0, 1),
    ([0.0, 0.0], 0, 0), ([0.0, 1.0], 1, 0), ([0.0, 0.7], 0, 1),
])
def test_actual_sampler_cpu_tokens_logprobs_and_rng(native_sampling, temperatures, skipped, fallback):
    receipt = compare_native_sampler(native_sampling, temperatures, "cpu")
    assert receipt["skipped"] == skipped and receipt["fallback"] == fallback


@pytest.mark.parametrize("masks,watermark", [(True, False), (False, True)])
def test_actual_sampler_observations_are_preserved(native_sampling, masks, watermark):
    receipt = compare_native_sampler(native_sampling, [1.0, 1.0], "cpu", masks=masks, watermark=watermark)
    assert receipt["skipped"] == 1


def test_actual_metadata_creation_filter_and_merge(native_sampling):
    sampling.install_sampling_metadata(native_sampling.cls)
    info = native_sampling.metadata([1.0, 0.7, 1.0])
    assert not sampling._unit_temperatures(info, torch.zeros(3, 7))
    info.filter_batch([2, 0], torch.tensor([2, 0]))
    assert sampling._unit_temperatures(info, torch.zeros(2, 7))
    other = native_sampling.metadata([1.0])
    info.merge_batch(other)
    assert sampling._unit_temperatures(info, torch.zeros(3, 7))
    info.filter_batch([], torch.tensor([], dtype=torch.long))
    assert not sampling._unit_temperatures(info, torch.zeros(0, 7))


@pytest.mark.parametrize("operation", ["filter", "merge_left", "merge_right"])
def test_actual_metadata_replacement_is_not_readmitted(native_sampling, operation):
    sampling.install_sampling_metadata(native_sampling.cls)
    info, other = native_sampling.metadata([1.0, 1.0]), native_sampling.metadata([1.0])
    changed = other if operation == "merge_right" else info
    changed.temperatures = torch.full_like(changed.temperatures, 0.5)
    if operation == "filter":
        info.filter_batch([0], torch.tensor([0]))
    else:
        info.merge_batch(other)
    assert not sampling._unit_temperatures(info, torch.zeros(info.temperatures.numel(), 7))


def test_actual_unsanitized_sampler_retains_signaling_nan_division(native_sampling, monkeypatch):
    monkeypatch.setenv("SGLANG_SANITIZE_NAN_LOGITS", "0")
    owner = native_sampling.runner(installed=False)
    info = native_sampling.metadata([1.0])
    raw = torch.tensor([[0x7f812345, 1]], dtype=torch.int32).view(torch.float32)
    expected = raw.clone().div_(info.temperatures)
    owner.sampler._apply_temperature(raw, info)
    assert torch.equal(raw.view(torch.int32), expected.view(torch.int32))
    assert owner._isoexec_sampler_temperature_receipt["calls"] == 0
