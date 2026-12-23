"""Real SGLang sampler/metadata setup; optional runtime imports are never replaced."""

from types import SimpleNamespace

import pytest
import torch

from isoexec.runtimes.sglang import sampling
from isoexec.runtimes.sglang.model import SglangModel


class _Batch:
    """Weak-referenceable input to native SamplingBatchInfo.from_schedule_batch."""

    def __init__(self, reqs, device):
        self.reqs, self.device = reqs, device


@pytest.fixture
def native_sampling(monkeypatch):
    native = pytest.importorskip("sglang.srt.layers.sampler")
    metadata_module = pytest.importorskip("sglang.srt.sampling.sampling_batch_info")
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.sampling.sampling_params import SamplingParams

    if not hasattr(native.Sampler, "_apply_temperature"):
        pytest.skip("needs SGLang with isoexec/runtimes/sglang/sampler_temperature.patch applied")
    execution = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=False, rl_on_policy_target=None),
        kernel=SimpleNamespace(sampling_backend="pytorch"),
        features=SimpleNamespace(enable_custom_logit_processor=False, enable_watermark=False,
                                 sampling_mask_max_tokens=32),
    )
    # Runtime configuration and distributed setup are the only injected values.
    # Sampler.forward, preprocessing, metadata creation/filter/merge, RNG and
    # OutputLogprobProcessor all execute the actual installed source.
    monkeypatch.setattr(native, "get_exec", lambda: execution)
    monkeypatch.setattr(metadata_module, "get_exec", lambda: execution)
    monkeypatch.setattr(native, "get_parallel", lambda: SimpleNamespace(
        tp_group=SimpleNamespace(device_group=None), attn_cp_size=1))
    monkeypatch.setattr(native, "is_dp_attention_enabled", lambda: False)
    monkeypatch.setenv("SGLANG_SANITIZE_NAN_LOGITS", "1")
    monkeypatch.setenv("SGLANG_ENABLE_NAN_LOGITS_CHECK", "0")
    monkeypatch.setenv("SGLANG_ENABLE_ASYNC_ASSERT", "0")
    monkeypatch.setenv("SGLANG_OPT_USE_GUMBEL_SAMPLE", "0")
    monkeypatch.setenv("ISOEXEC_SAMPLER_TEMP_SKIP", "1")
    monkeypatch.setattr(native, "SYNC_TOKEN_IDS_ACROSS_TP", False)
    monkeypatch.setattr(native, "SGLANG_RETURN_ORIGINAL_LOGPROB", False)
    cls = metadata_module.SamplingBatchInfo
    for name in ("adjusted_from_schedule_batch", "adjusted_filter_batch", "adjusted_merge_batch",
                 "filter_batch", "merge_batch"):
        monkeypatch.setattr(cls, name, getattr(cls, name))  # Restore callbacks after this fixture.

    def metadata(temperatures, device="cpu", *, masks=False):
        reqs = [SimpleNamespace(sampling_params=SamplingParams(
                    temperature=temperature, top_k=3 if masks else -1),
                    custom_logit_processor=None, return_sampling_mask=masks,
                    sampling_logprobs_mode="support" if masks else None)
                for temperature in temperatures]
        batch = _Batch(reqs, device)
        info = cls.from_schedule_batch(batch, vocab_size=7)
        # The orchestrator stores a weak reference to its native batch owner.
        info._test_batch_owner = batch
        return info

    def runner(device="cpu", *, installed=True):
        model = SglangModel.__new__(SglangModel)
        torch.nn.Module.__init__(model)
        owner = SimpleNamespace(model=model, sampler=native.Sampler(), device=str(device), gpu_id=0)
        receipt = sampling.bind_sampler(owner)
        assert receipt["installed"] is installed, receipt
        return owner

    return SimpleNamespace(module=native, cls=cls, metadata=metadata, runner=runner,
                           output=LogitsProcessorOutput, execution=execution)


def assert_same(left, right):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor) and left.dtype == right.dtype and left.shape == right.shape
        assert torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            assert_same(a, b)
    elif left is not None and hasattr(left, "__dataclass_fields__"):
        assert type(left) is type(right)
        for key in left.__dataclass_fields__:
            assert_same(getattr(left, key), getattr(right, key))
    else:
        assert left == right


def compare_native_sampler(runtime, temperatures, device, *, masks=False, watermark=False):
    native = runtime.module.Sampler()
    owner = runtime.runner(device)
    n = len(temperatures)
    source = torch.tensor([[1.25, -2.0, 0.125, 0.0, -0.0, 3.0, -0.75]], device=device).repeat(n, 1)
    # Preserve subnormals and test the real sanitizer on both signs of infinity
    # and an sNaN, rather than assuming raw division is always an identity.
    source[0, :4] = torch.tensor([1, -2147483647, 2139169605, 2139095040],
                                dtype=torch.int32, device=device).view(torch.float32)
    outputs, tokens, states = [], [], []
    for sampler in (native, owner.sampler):
        info = runtime.metadata(temperatures, device, masks=masks)
        output = runtime.output(next_token_logits=source.clone())
        torch.manual_seed(844)
        ids = sampler(output, info, True, [2] * n, [[0, 2]] * n,
                      torch.arange(n, device=device),
                      **({"logprob_logits": source.clone()} if watermark else {}))
        states.append((torch.get_rng_state().clone(),
                       torch.cuda.get_rng_state(device).clone() if str(device).startswith("cuda") else None))
        outputs.append(output)
        tokens.append(ids)
    assert_same(tokens[0], tokens[1])
    for field in ("next_token_logits", "next_token_logprobs", "next_token_top_logprobs_val",
                  "next_token_top_logprobs_idx", "next_token_token_ids_logprobs_val",
                  "next_token_token_ids_logprobs_idx", "sampling_mask_output"):
        assert_same(getattr(outputs[0], field, None), getattr(outputs[1], field, None))
    assert_same(states[0], states[1])
    return owner._isoexec_sampler_temperature_receipt
