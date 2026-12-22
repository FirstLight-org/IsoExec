"""The bound sampler reports the producer's rows; token selection and other rows keep SGLang's path."""

from types import SimpleNamespace

import pytest
import torch

from isoexec.runtimes.sglang import sampler_logprobs


def _rows(logits, temperature=None):
    """A CPU stand-in for ``full_logprobs``: shifted by a constant, so every element differs from SGLang's."""
    scaled = logits.double() if temperature is None else logits.double() / temperature.double()
    return (torch.log_softmax(scaled, dim=-1) - 3.0).float()


def _producer(calls):
    def full_logprobs(logits, *, src_dtype=None, temperature=None):
        calls.append((logits.clone(), temperature))
        return _rows(logits, temperature)

    return full_logprobs


class _Processor:
    def compute_logprobs(self, logprobs, top_logprobs_nums, token_ids_logprobs, batch_next_token_ids):
        self.seen = logprobs
        return logprobs[torch.arange(len(batch_next_token_ids)), batch_next_token_ids]


class _Sampler:
    """The standard path of SGLang's ``Sampler.forward``: in-place division and softmax, then ``log``."""

    def __init__(self):
        self.output_logprob_processor = _Processor()
        self.fail = False

    def forward(self, logits_output, sampling_info, return_logprob, top_logprobs_nums, token_ids_logprobs, positions,
                *, logprob_logits=None):
        logits = logits_output.next_token_logits
        logits.div_(sampling_info.temperatures)
        logits[:] = torch.softmax(logits, dim=-1)
        tokens = logits.argmax(dim=-1)
        if self.fail:
            raise RuntimeError("sampling failed")
        if return_logprob:
            logits_output.next_token_logprobs = self.output_logprob_processor.compute_logprobs(
                torch.log(logits), top_logprobs_nums, token_ids_logprobs, tokens)
        return tokens


def _bits(tensor):
    return tensor.contiguous().view(torch.int32)


def _call(sampler, logits, temperatures, return_logprob=True, **kwargs):
    info = SimpleNamespace(temperatures=torch.tensor(temperatures, dtype=torch.float32).reshape(-1, 1),
                           has_custom_logit_processor=kwargs.pop("custom", False))
    output = SimpleNamespace(next_token_logits=logits.clone(), next_token_logprobs=None)
    n = logits.shape[0]
    tokens = sampler.forward(output, info, return_logprob, [0] * n, [None] * n, torch.arange(n), **kwargs)
    return output, tokens


@pytest.fixture
def logits():
    return torch.randn(3, 16, generator=torch.Generator().manual_seed(7)) * 4


def test_rows_at_the_score_temperature_come_from_the_producer_before_the_division(logits):
    calls, receipt = [], {"calls": 0, "served": 0, "declined": 0}
    sampler = _Sampler()
    native, native_tokens = _call(sampler, logits, [1.0, 0.7, 1.0])
    sampler_logprobs.install(sampler, 1.0, _producer(calls), receipt)
    output, tokens = _call(sampler, logits, [1.0, 0.7, 1.0])

    assert torch.equal(tokens, native_tokens)  # token selection is SGLang's
    assert len(calls) == 1 and calls[0][1] is None
    assert torch.equal(_bits(calls[0][0]), _bits(logits))  # the undivided logits
    rows = _rows(logits)[torch.arange(3), tokens]
    assert torch.equal(_bits(output.next_token_logprobs[[0, 2]]), _bits(rows[[0, 2]]))
    # The row sampled at another temperature keeps SGLang's own value.
    assert torch.equal(_bits(output.next_token_logprobs[1:2]), _bits(native.next_token_logprobs[1:2]))
    assert receipt == {"calls": 1, "served": 1, "declined": 0}


def test_a_scoring_temperature_other_than_one_is_passed_as_an_fp32_tensor(logits):
    calls, receipt = [], {"calls": 0, "served": 0, "declined": 0}
    sampler = _Sampler()
    sampler_logprobs.install(sampler, 0.7, _producer(calls), receipt)
    output, tokens = _call(sampler, logits, [0.7, 1.0, 0.7])
    temperature = calls[0][1]
    assert temperature.dtype == torch.float32 and temperature.ndim == 0
    rows = _rows(logits, temperature)[torch.arange(3), tokens]
    assert torch.equal(_bits(output.next_token_logprobs[[0, 2]]), _bits(rows[[0, 2]]))
    assert not torch.equal(_bits(output.next_token_logprobs[1:2]), _bits(rows[1:2]))


@pytest.mark.parametrize("case", ["no_logprob", "watermark", "custom_processor"])
def test_calls_that_report_another_distribution_never_reach_the_producer(logits, case):
    calls, receipt = [], {"calls": 0, "served": 0, "declined": 0}
    sampler = _Sampler()
    native, _ = _call(sampler, logits, [1.0] * 3)
    sampler_logprobs.install(sampler, 1.0, _producer(calls), receipt)
    kwargs = {"watermark": {"logprob_logits": logits.clone()}, "custom_processor": {"custom": True}}.get(case, {})
    output, _ = _call(sampler, logits, [1.0] * 3, return_logprob=case != "no_logprob", **kwargs)
    assert calls == [] and receipt == {"calls": 0, "served": 0, "declined": 0}
    if case != "no_logprob":
        assert torch.equal(_bits(output.next_token_logprobs), _bits(native.next_token_logprobs))


def test_a_declined_batch_keeps_sglang_logprobs_and_is_counted(logits):
    receipt = {"calls": 0, "served": 0, "declined": 0}
    sampler = _Sampler()
    native, _ = _call(sampler, logits, [1.0] * 3)
    sampler_logprobs.install(sampler, 1.0, lambda logits, **kwargs: None, receipt)
    output, _ = _call(sampler, logits, [1.0] * 3)
    assert torch.equal(_bits(output.next_token_logprobs), _bits(native.next_token_logprobs))
    assert receipt == {"calls": 1, "served": 0, "declined": 1}


def test_rows_of_a_failed_call_are_not_reported_by_the_next_one(logits):
    calls, receipt = [], {"calls": 0, "served": 0, "declined": 0}
    sampler = _Sampler()
    native, _ = _call(sampler, logits, [1.0] * 3)
    sampler_logprobs.install(sampler, 1.0, _producer(calls), receipt)
    sampler.fail = True
    with pytest.raises(RuntimeError, match="sampling failed"):
        _call(sampler, logits, [1.0] * 3)
    # The rows computed for the failed call are gone: a direct processor call reports what it is given.
    direct = sampler.output_logprob_processor.compute_logprobs(
        torch.log(native.next_token_logits), [0] * 3, [None] * 3, torch.zeros(3, dtype=torch.long))
    assert torch.equal(_bits(direct), _bits(torch.log(native.next_token_logits)[:, 0]))


def test_score_rows_declines_layouts_it_cannot_pair_with_temperatures(logits):
    producer = _producer([])
    assert sampler_logprobs.score_rows(None, torch.ones(3, 1), 1.0, producer) is None
    assert sampler_logprobs.score_rows(logits[:0], torch.ones(0, 1), 1.0, producer) is None
    assert sampler_logprobs.score_rows(logits, torch.ones(3), 1.0, producer) is None
    assert sampler_logprobs.score_rows(logits, None, 1.0, producer) is None
    rows, own = sampler_logprobs.score_rows(logits, torch.tensor([[1.0], [0.7], [1.0]]), 1.0, producer)
    assert rows.shape == logits.shape and own.tolist() == [[True], [False], [True]]


@pytest.fixture
def native_sampler(monkeypatch):
    """SGLang's own Sampler, metadata and OutputLogprobProcessor; only runtime configuration is injected."""
    native = pytest.importorskip("sglang.srt.layers.sampler")
    metadata_module = pytest.importorskip("sglang.srt.sampling.sampling_batch_info")
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.sampling.sampling_params import SamplingParams

    execution = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=False, rl_on_policy_target=None),
        kernel=SimpleNamespace(sampling_backend="pytorch"),
        features=SimpleNamespace(enable_custom_logit_processor=False, enable_watermark=False,
                                 sampling_mask_max_tokens=32),
    )
    monkeypatch.setattr(native, "get_exec", lambda: execution)
    monkeypatch.setattr(metadata_module, "get_exec", lambda: execution)
    monkeypatch.setattr(native, "get_parallel", lambda: SimpleNamespace(
        tp_group=SimpleNamespace(device_group=None), attn_cp_size=1))
    monkeypatch.setattr(native, "is_dp_attention_enabled", lambda: False)
    monkeypatch.setenv("SGLANG_SANITIZE_NAN_LOGITS", "1")
    monkeypatch.setenv("SGLANG_ENABLE_NAN_LOGITS_CHECK", "0")
    monkeypatch.setenv("SGLANG_ENABLE_ASYNC_ASSERT", "0")
    monkeypatch.setenv("SGLANG_OPT_USE_GUMBEL_SAMPLE", "0")
    monkeypatch.setattr(native, "SYNC_TOKEN_IDS_ACROSS_TP", False)
    monkeypatch.setattr(native, "SGLANG_RETURN_ORIGINAL_LOGPROB", False)

    class Batch:
        def __init__(self, reqs):
            self.reqs, self.device = reqs, "cpu"

    def run(sampler, logits, temperatures):
        batch = Batch([SimpleNamespace(sampling_params=SamplingParams(temperature=temperature, top_k=-1),
                                       custom_logit_processor=None, return_sampling_mask=False,
                                       sampling_logprobs_mode=None) for temperature in temperatures])
        info = metadata_module.SamplingBatchInfo.from_schedule_batch(batch, vocab_size=logits.shape[1])
        info._test_batch_owner = batch  # the metadata keeps a weak reference to its batch
        output = LogitsProcessorOutput(next_token_logits=logits.clone())
        torch.manual_seed(844)
        n = logits.shape[0]
        tokens = sampler(output, info, True, [0] * n, [None] * n, torch.arange(n))
        return output, tokens

    return SimpleNamespace(module=native, run=run)


@pytest.mark.parametrize("temperatures,own", [
    ([1.0, 0.7, 1.0], [True, False, True]),  # sampled rows
    ([0.0, 0.0, 0.0], [True, True, True]),   # greedy: SGLang normalizes the temperature to 1.0
])
def test_actual_sampler_reports_the_producer_rows(native_sampler, logits, temperatures, own):
    calls, receipt = [], {"calls": 0, "served": 0, "declined": 0}
    native, native_tokens = native_sampler.run(native_sampler.module.Sampler(), logits, temperatures)
    sampler = native_sampler.module.Sampler()
    sampler_logprobs.install(sampler, 1.0, _producer(calls), receipt)
    output, tokens = native_sampler.run(sampler, logits, temperatures)

    assert torch.equal(tokens, native_tokens)
    assert receipt == {"calls": 1, "served": 1, "declined": 0}
    assert torch.equal(_bits(calls[0][0]), _bits(logits))
    expected = torch.where(torch.tensor(own), _rows(logits)[torch.arange(3), tokens], native.next_token_logprobs)
    assert torch.equal(_bits(output.next_token_logprobs), _bits(expected))


def test_binding_probes_the_producer_and_keeps_sglang_logprobs_when_it_declines(native_sampler, monkeypatch, logits):
    from isoexec.runtimes.sglang.model import SglangModel

    def runner():
        model = SglangModel.__new__(SglangModel)
        torch.nn.Module.__init__(model)
        model.score_temperature, model.head = 1.0, SimpleNamespace(vocab=16)
        return SimpleNamespace(model=model, sampler=native_sampler.module.Sampler(), device="cpu", gpu_id=0)

    monkeypatch.setattr(sampler_logprobs, "_full_logprobs", lambda logits, **kwargs: None)
    declined = runner()
    receipt = sampler_logprobs.bind_sampler_logprobs(declined)
    assert receipt["installed"] is False and "does not serve vocabulary 16" in receipt["reason"]
    assert "forward" not in vars(declined.sampler)

    calls = []
    monkeypatch.setattr(sampler_logprobs, "_full_logprobs", _producer(calls))
    owner = runner()
    receipt = sampler_logprobs.bind_sampler_logprobs(owner)
    assert receipt["installed"] is True and sampler_logprobs.bind_sampler_logprobs(owner) is receipt
    assert calls[0][0].shape == (1, 16) and receipt["calls"] == 0  # the probe is not a served request
    output, tokens = native_sampler.run(owner.sampler, logits, [1.0] * 3)
    assert torch.equal(_bits(output.next_token_logprobs), _bits(_rows(logits)[torch.arange(3), tokens]))
    assert receipt["served"] == 1

    for change, reason in ((lambda r: setattr(r, "model", torch.nn.Linear(1, 1)), "model is not SglangModel"),
                           (lambda r: setattr(r.model, "head", None), "this stage holds no LM head"),
                           (lambda r: setattr(r.sampler, "enable_deterministic", True), "deterministic inference")):
        other = runner()
        change(other)
        receipt = sampler_logprobs.bind_sampler_logprobs(other)
        assert receipt["installed"] is False and reason in receipt["reason"]
