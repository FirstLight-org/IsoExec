"""The IsoExec rollout server reads verl's converted model config, not the raw Hydra DictConfig."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.usefixtures("verl")


def test_server_configures_environment_after_verl_converts_configs(monkeypatch):
    from omegaconf import OmegaConf
    from isoexec.integrations.verl._compat import verl_module

    vLLMHttpServer = verl_module("vllm_async_server").vLLMHttpServer

    from isoexec.integrations.verl import rollout

    calls = []

    def base_init(self, config, model_config, *args, **kwargs):
        # verl's own __init__ converts the Hydra DictConfig into the dataclass carrying local_path.
        calls.append("base")
        self.config = SimpleNamespace(calculate_log_probs=True, enable_chunked_prefill=False,
                                      enable_prefix_caching=False, enforce_eager=False,
                                      logprobs_mode="raw_logprobs", dtype="bfloat16", topk_log_probs=0)
        self.model_config = SimpleNamespace(local_path="/models/converted")

    monkeypatch.setattr(vLLMHttpServer, "__init__", base_init)
    monkeypatch.setattr(rollout, "configure_process_environment", lambda path: calls.append(("env", path)))
    monkeypatch.setattr("isoexec.runtimes.vllm.registration.register_plugin", lambda: calls.append("plugin"))
    raw = OmegaConf.create({"path": "Qwen/x"})
    OmegaConf.set_struct(raw, True)  # the struct DictConfig verl hands the actor; it has no local_path
    rollout.IsoExecvLLMHttpServer(OmegaConf.create({}), raw)
    assert calls == ["base", ("env", "/models/converted"), "plugin"]


def test_server_refuses_settings_that_would_change_rows():
    from isoexec.integrations.verl.rollout import validate_rollout_config

    good = dict(calculate_log_probs=True, enable_chunked_prefill=False, enable_prefix_caching=False,
                enforce_eager=False, logprobs_mode="raw_logprobs", dtype="bfloat16", topk_log_probs=0)
    validate_rollout_config(SimpleNamespace(**good))
    with pytest.raises(ValueError, match="logprobs_mode"):
        validate_rollout_config(SimpleNamespace(**{**good, "logprobs_mode": "processed_logprobs"}))


def test_server_admits_chunked_prefill_and_prefix_caching_only_where_the_gdn_state_resumes(monkeypatch):
    from isoexec.integrations.verl.rollout import validate_rollout_config

    on = dict(calculate_log_probs=True, enable_chunked_prefill=True, enable_prefix_caching=True,
              enforce_eager=False, logprobs_mode="raw_logprobs", dtype="bfloat16", topk_log_probs=0)
    for key, value in {"ISOEXEC_GDN_KERNEL": "recurrent", "ISOEXEC_GDN_NATIVE_KERNELS": "1",
                       "ISOEXEC_GDN_NATIVE_STATE": "1"}.items():
        monkeypatch.setenv(key, value)
    validate_rollout_config(SimpleNamespace(**on))
    with pytest.raises(ValueError, match="speculative"):
        validate_rollout_config(SimpleNamespace(**on, mtp=SimpleNamespace(enable=True, enable_rollout=True)))
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_STATE", "0")
    with pytest.raises(ValueError, match="enable_chunked_prefill=False"):
        validate_rollout_config(SimpleNamespace(**on))
    validate_rollout_config(SimpleNamespace(**{**on, "enable_chunked_prefill": False, "enable_prefix_caching": False}))
    # CPR on its private pool resumes both; the server exports the engine flags they need.
    for key, value in {"ISOEXEC_GDN_KERNEL": "cpr", "ISOEXEC_GDN_NATIVE_KERNELS": "1", "ISOEXEC_GDN_NATIVE_STATE": "0",
                       "ISOEXEC_GDN_CHUNKED_PREFILL": "", "ISOEXEC_GDN_CPR_APC": ""}.items():
        monkeypatch.setenv(key, value)
    validate_rollout_config(SimpleNamespace(**on))
    assert os.environ["ISOEXEC_GDN_CPR_APC"] == "shm" and os.environ["ISOEXEC_GDN_CHUNKED_PREFILL"] == "1"
    monkeypatch.setenv("ISOEXEC_GDN_CPR_APC", "0")
    with pytest.raises(ValueError, match="ISOEXEC_GDN_CPR_APC"):
        validate_rollout_config(SimpleNamespace(**on))


def test_registration_sees_the_rollouts_chunked_prefill_and_prefix_caching():
    """verl hands vLLM the rollout config's values with engine_kwargs applied last, so register_native must see
    them in engine_kwargs (else its decision for an unset value would override the rollout's)."""
    from isoexec.integrations.verl.rollout import carry_state_features

    kwargs = {"enable_prefix_caching": False}
    carry_state_features(SimpleNamespace(enable_chunked_prefill=True, enable_prefix_caching=True), kwargs)
    assert kwargs == {"enable_chunked_prefill": True, "enable_prefix_caching": False}


def test_cudagraph_mode_is_the_callers_or_full_and_piecewise():
    import json

    from isoexec.integrations.verl.rollout import CUDAGRAPH_MODE, cudagraph_mode

    assert CUDAGRAPH_MODE == "FULL_AND_PIECEWISE"
    assert cudagraph_mode({}) == CUDAGRAPH_MODE
    assert cudagraph_mode({"compilation_config": {"cudagraph_capture_sizes": [1, 2]}}) == CUDAGRAPH_MODE
    assert cudagraph_mode({"compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"}}) == "FULL_DECODE_ONLY"
    assert cudagraph_mode({"compilation_config": json.dumps({"cudagraph_mode": "NONE"})}) == "NONE"


def test_request_carries_verls_sample_key_as_the_engines_request_key(monkeypatch):
    from isoexec.integrations.verl import full_distribution, rollout

    cls = rollout.IsoExecvLLMHttpServer
    monkeypatch.setattr(full_distribution, "full_rows_enabled", lambda: False)
    params = {"logprobs": 0, "extra_args": {"verl_sample_key": "train:3:p0000000000000007:2"}}
    cls._preprocess_sampling_params(None, params)
    assert params["extra_args"] == {"verl_sample_key": "train:3:p0000000000000007:2",
                                    "isoexec_request_key": "train:3:p0000000000000007:2"}
    # an explicit engine key is the caller's; no key, no change
    params = {"logprobs": 0, "extra_args": {"verl_sample_key": "a", "isoexec_request_key": "b"}}
    cls._preprocess_sampling_params(None, params)
    assert params["extra_args"]["isoexec_request_key"] == "b"
    params = {"logprobs": 0}
    cls._preprocess_sampling_params(None, params)
    assert "extra_args" not in params


def test_full_rows_reach_verl_sampled_extraction_and_the_w0_w1_exchange(tmp_path, monkeypatch):
    """Use verl's generate, including its flat sampled-token reader, with the engine call replaced."""
    import asyncio
    from contextlib import nullcontext
    from typing import Any
    from unittest.mock import AsyncMock

    import numpy as np
    from omegaconf import OmegaConf

    from isoexec.integrations.full_distribution import full_vocabulary_row
    from isoexec.integrations.verl import config, full_distribution as fd, rollout
    from isoexec.integrations.verl._compat import verl_module
    from isoexec.integrations.verl.tests.test_verl_enable_flag_cpu import _compose

    settings = _compose("model_engine=megatron", "isoexec.enable=true", "trainer.total_training_steps=1",
                        "trainer.v1.trainer_mode=isoexec_qualification",
                        "data.train_batch_size=4", "actor_rollout_ref.actor.ppo_mini_batch_size=4")
    config.apply(settings)
    from isoexec.integrations.verl.collector import EvidenceCollector

    collector = EvidenceCollector()
    monkeypatch.setattr(rollout, "collect", lambda method, **kw: getattr(collector, method)(**kw))
    monkeypatch.setenv(fd.FULL_ROWS_ENV, settings.ray_kwargs.ray_init.runtime_env.env_vars[fd.FULL_ROWS_ENV])
    server: Any = object.__new__(rollout.IsoExecvLLMHttpServer)
    server.config = OmegaConf.create(dict(max_model_len=128, prompt_length=64, response_length=64,
                                          full_determinism=False, enable_rollout_routing_replay=False, mtp=None))
    server.model_config = SimpleNamespace(processor=None, lora_rank=0, lora={})
    server._disaggregation_role = None
    server._park_until_admitted = AsyncMock(return_value=None)
    server._dp_rank_for_session = lambda _: None
    native = verl_module("vllm_async_server")
    monkeypatch.setattr(native, "prefix_cache_salt", lambda *_: None)
    monkeypatch.setattr(native.ray, "get_runtime_context", lambda: SimpleNamespace(get_actor_name=lambda: "test"))
    monkeypatch.setattr(native.RLInsightLogger, "trace_state", lambda *a, **kw: nullcontext())

    async def generate(self, prompt, sampling_params, **kwargs):
        assert sampling_params.logprobs == -1
        assert not sampling_params.flat_logprobs and not sampling_params.detokenize
        rows = [full_vocabulary_row(np.array([1, 1, 0]), np.array([-0.4, -0.4, -1.1], dtype=np.float32))]
        return SimpleNamespace(prompt_token_ids=[0], request_id=kwargs["request_id"],
                               outputs=[SimpleNamespace(token_ids=[1], logprobs=rows, finish_reason="stop")])

    monkeypatch.setattr(native.vLLMHttpServer, "_generate_admitted", generate)
    for version in (0, 1):
        server.global_steps = server._isoexec_ready_version = version
        params = {"logprobs": settings.actor_rollout_ref.rollout.calculate_log_probs, "temperature": 1.0}
        output = asyncio.run(server.generate([0], params, f"request{version}"))
        assert output.extra_fields["isoexec_full_rows"]["version"] == version
        rows = collector.read(version=version, prompt_ids=[0], response_ids=[1])
        assert output.log_probs == [float(rows[0, 1])]
        np.testing.assert_array_equal(rows, np.array([[-1.1, -0.4]], dtype=np.float32))


def test_validation_keeps_verls_flat_sampled_logprobs(monkeypatch):
    from isoexec.integrations.verl import full_distribution as fd, rollout

    monkeypatch.setattr(rollout, "collect", lambda method: method == "is_suspended")
    monkeypatch.setenv(fd.FULL_ROWS_ENV, "1")
    params = {"logprobs": 0, "flat_logprobs": True}
    server = object.__new__(rollout.IsoExecvLLMHttpServer)
    server._preprocess_sampling_params(params)
    assert params == {"logprobs": 0, "flat_logprobs": True}
