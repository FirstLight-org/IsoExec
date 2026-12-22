"""CUDA qualification of native sampler composition; no SGLang dependency stubs."""

import pytest
import torch

from isoexec.runtimes.sglang import sampling

from ._sampling_fixtures import compare_native_sampler
from ._sampling_fixtures import native_sampling as _native_sampling

native_sampling = _native_sampling

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="UNWITNESSED: sampler CUDA bits/RNG")


@pytest.mark.parametrize("temperatures,skipped,fallback", [
    ([1.0, 1.0], 1, 0), ([1.0, 0.7], 0, 1),
    ([0.0, 0.0], 0, 0), ([0.0, 1.0], 1, 0), ([0.0, 0.7], 0, 1),
])
def test_actual_sampler_cuda_tokens_logprobs_and_rng(native_sampling, temperatures, skipped, fallback):
    receipt = compare_native_sampler(native_sampling, temperatures, "cuda:0")
    assert receipt["skipped"] == skipped and receipt["fallback"] == fallback


@pytest.mark.parametrize("masks,watermark", [(True, False), (False, True)])
def test_actual_sampler_cuda_observations(native_sampling, masks, watermark):
    receipt = compare_native_sampler(native_sampling, [1.0, 1.0], "cuda:0", masks=masks, watermark=watermark)
    assert receipt["skipped"] == 1


def test_cuda_division_probe_covers_subnormals_signed_zero_and_infinity():
    sampling._qualify_division.cache_clear()
    assert sampling._qualify_division(torch.device("cuda", 0))


def test_actual_unsanitized_cuda_sampler_keeps_native_nan_and_subnormal_bits(native_sampling, monkeypatch):
    monkeypatch.setenv("SGLANG_SANITIZE_NAN_LOGITS", "0")
    owner = native_sampling.runner("cuda:0", installed=False)
    info = native_sampling.metadata([1.0], "cuda:0")
    raw = torch.tensor([[0x7f812345, 1, -2147483647, -2147483648]],
                       dtype=torch.int32, device="cuda:0").view(torch.float32)
    expected = raw.clone().div_(info.temperatures)
    owner.sampler._apply_temperature(raw, info)
    assert torch.equal(raw.view(torch.int32), expected.view(torch.int32))
    assert owner._isoexec_sampler_temperature_receipt["calls"] == 0
