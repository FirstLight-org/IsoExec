"""Driver checks for IsoExec engine context parallelism and Gumbel sampling."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import cast

import pytest

from isoexec.checks import Refusal
from isoexec.runtimes.vllm.validation import (
    ENGINE_CONTEXT_PARALLEL_REFUSAL,
    context_parallel_refusal,
    engine_kwargs_context_parallel_refusal,
    parallel_config_context_parallel_refusal,
)


@pytest.mark.parametrize(("pcp", "dcp"), [(1, 1), (None, None), (None, 1)])
def test_no_engine_context_parallelism_is_admitted(pcp, dcp):
    assert context_parallel_refusal(pcp, dcp) is None
    assert engine_kwargs_context_parallel_refusal({}) is None
    assert engine_kwargs_context_parallel_refusal(None) is None
    assert engine_kwargs_context_parallel_refusal({"tensor_parallel_size": 4}) is None


@pytest.mark.parametrize(("pcp", "dcp"), [(2, 1), (4, 1), (1, 2), (1, 4), (2, 2)])
def test_prefill_and_decode_context_parallelism_are_refused(pcp, dcp):
    for refusal in (context_parallel_refusal(pcp, dcp),
                    engine_kwargs_context_parallel_refusal({"prefill_context_parallel_size": pcp,
                                                            "decode_context_parallel_size": dcp}),
                    parallel_config_context_parallel_refusal(
                        SimpleNamespace(prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp))):
        assert refusal is not None and refusal.startswith(ENGINE_CONTEXT_PARALLEL_REFUSAL)
        assert f"prefill_context_parallel_size={pcp}" in refusal and f"decode_context_parallel_size={dcp}" in refusal


@pytest.mark.parametrize("key", ["prefill_context_parallel_size", "decode_context_parallel_size"])
def test_register_native_refuses_engine_context_parallelism(key):
    from isoexec.runtimes.vllm.registration import register_native

    # The refusal precedes every use of the source, config or checkpoint.
    with pytest.raises(Refusal, match="engine context parallelism is not supported"):
        register_native(None, {}, checkpoint="/nonexistent", engine_kwargs={key: 2})


@pytest.mark.parametrize("key", ["use_fp64_gumbel", "use-fp64-gumbel"])
def test_register_native_refuses_fp64_gumbel_before_checkpoint_access(key, monkeypatch):
    from isoexec.compiler.source import ModelSource
    from isoexec.runtimes.vllm.registration import register_native

    monkeypatch.setenv("ISOEXEC_FUSED_SAMPLER", "0")
    with pytest.raises(Refusal, match="use_fp64_gumbel=True"):
        register_native(ModelSource("isoexec.models.qwen3"), {}, checkpoint="/nonexistent",
                        engine_kwargs={key: True})


def test_vllm_config_verification_refuses_native_architectures_only(monkeypatch):
    from vllm.config.model import ModelConfig

    from isoexec.runtimes.vllm import validation
    from isoexec.runtimes.vllm.registration import NATIVE_ARCH, NATIVE_DENSE_ARCH

    seen = []
    native_verify = lambda self, parallel_config: seen.append(self.architectures[0])  # noqa: E731
    monkeypatch.setattr(ModelConfig, "verify_with_parallel_config", native_verify)
    validation.install_model_config_checks((NATIVE_ARCH, NATIVE_DENSE_ARCH))
    validation.install_model_config_checks((NATIVE_ARCH, NATIVE_DENSE_ARCH))  # idempotent
    # The original verifier above takes stand-ins for both vLLM config objects.
    verify = cast(Callable[..., None], ModelConfig.verify_with_parallel_config)
    plain = SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1)
    for arch in (NATIVE_ARCH, NATIVE_DENSE_ARCH):
        verify(SimpleNamespace(architectures=[arch], use_fp64_gumbel=False), plain)
        with pytest.raises(Refusal, match="use_fp64_gumbel=True"):
            verify(SimpleNamespace(architectures=[arch], use_fp64_gumbel=True), plain)
        for parallel in (SimpleNamespace(prefill_context_parallel_size=2, decode_context_parallel_size=1),
                         SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=2)):
            with pytest.raises(Refusal, match="use trainer CP with an engine without CP"):
                verify(SimpleNamespace(architectures=[arch]), parallel)
    # Other models keep vLLM's own verification (which decides about their context parallelism).
    verify(SimpleNamespace(architectures=["DeepseekV3ForCausalLM"], use_fp64_gumbel=True),
           SimpleNamespace(prefill_context_parallel_size=2, decode_context_parallel_size=2))
    assert seen == [NATIVE_ARCH, NATIVE_DENSE_ARCH, "DeepseekV3ForCausalLM"]
