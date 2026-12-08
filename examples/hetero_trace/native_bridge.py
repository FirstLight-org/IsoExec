"""Native trainer model: stock Megatron-Bridge ``GPTModel`` for a Qwen3.5 checkpoint, text model only
(from the parallelism-matrix harness).

Stock Megatron-Bridge 0.8 dispatches the released Qwen3.5 checkpoints (``Qwen3_5MoeForConditionalGeneration``,
``Qwen3_5ForConditionalGeneration``) to its vision-language bridge, which builds the vision tower too and
refuses ``text_only=True``. Its own text bridges (``Qwen35MoEBridge`` / ``Qwen35Bridge``) expect a text-only
checkpoint (``model.layers.*``). This adapter, the same 30 lines SkyRL carries in
``skyrl/backends/skyrl_train/workers/megatron/model_bridges.py`` (``_Qwen35LMOnlyBridgeMixin``), feeds the
checkpoint's ``text_config`` to the stock text bridge and re-roots its weight mappings under
``model.language_model.``. It changes no Megatron module and no arithmetic: the model is Megatron-Core's
``GPTModel`` exactly as the stock text bridge builds it; the vision tower and MTP head are not built.

Nothing here imports IsoExec (Native processes block it).
"""

from __future__ import annotations

_SENTINEL = {
    "Qwen3_5MoeForConditionalGeneration": "Qwen3_5MoeTextForCausalLM",
    "Qwen3_5ForConditionalGeneration": "Qwen3_5TextForCausalLM",
}
_REGISTERED = False


def register() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
    from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
    from megatron.bridge.models.conversion.utils import moe_experts_stored_packed
    from megatron.bridge.models.qwen.qwen35_bridge import Qwen35Bridge, Qwen35MoEBridge
    from megatron.core.models.gpt.gpt_model import GPTModel

    class _TextConfigShim:
        def __init__(self, hf_pretrained, text_config):
            object.__setattr__(self, "_orig", hf_pretrained)
            object.__setattr__(self, "config", text_config)

        def __getattr__(self, name):
            return getattr(self._orig, name)

    class _TextOnly:
        def provider_bridge(self, hf_pretrained):
            hf_config = hf_pretrained.config
            text_config = hf_config.get_text_config()
            if not hasattr(text_config, "tie_word_embeddings"):
                text_config.tie_word_embeddings = getattr(hf_config, "tie_word_embeddings", False)
            return super().provider_bridge(_TextConfigShim(hf_pretrained, text_config))

    @MegatronModelBridge.register_bridge(source="Qwen3_5MoeTextForCausalLM", target=GPTModel,
                                         model_type="qwen3_5_moe_text")
    class PmQwen35MoETextBridge(_TextOnly, Qwen35MoEBridge):
        def mapping_registry(self):
            packed = moe_experts_stored_packed(getattr(self, "hf_pretrained", None), "model.language_model.layers.")
            return MegatronMappingRegistry(*self._get_moe_lm_mappings(
                hf_prefix="model.language_model.", megatron_prefix="", experts_packed=packed))

    @MegatronModelBridge.register_bridge(source="Qwen3_5TextForCausalLM", target=GPTModel,
                                         model_type="qwen3_5_text")
    class PmQwen35DenseTextBridge(_TextOnly, Qwen35Bridge):
        def mapping_registry(self):
            return MegatronMappingRegistry(*self._get_dense_lm_mappings(
                hf_prefix="model.language_model.", megatron_prefix=""))

    _REGISTERED = True


def bridge(model_path: str):
    """``(AutoBridge, info)`` dispatched to the stock text ``GPTModel`` bridge."""
    from megatron.bridge import AutoBridge

    register()
    auto = AutoBridge.from_hf_pretrained(model_path)
    archs = list(getattr(auto.hf_pretrained.config, "architectures", []) or [])
    sentinel = next((_SENTINEL[a] for a in archs if a in _SENTINEL), None)
    if sentinel is not None:
        auto.hf_pretrained.config.architectures = [sentinel]
    dispatched = type(auto._model_bridge).__name__
    if sentinel is not None and not dispatched.startswith("PmQwen35"):
        raise RuntimeError(f"Qwen3.5 checkpoint dispatched to {dispatched}, not the text-only adapter")
    return auto, {"architectures": archs, "text_architecture": sentinel, "bridge": dispatched}


def provider(model_path: str, *, tp: int, sp: bool, load_weights: bool):
    """The stock provider at TP ``tp`` (SP ``sp``), finalized; MTP off, no CUDA graphs."""
    auto, info = bridge(model_path)
    p = auto.to_megatron_provider(load_weights=load_weights)
    p.tensor_model_parallel_size = tp
    p.pipeline_model_parallel_size = 1
    p.context_parallel_size = 1
    p.expert_model_parallel_size = 1
    p.expert_tensor_parallel_size = tp
    p.sequence_parallel = sp
    p.mtp_num_layers = None
    if hasattr(p, "mtp_hybrid_override_pattern"):
        p.mtp_hybrid_override_pattern = None
    p.cuda_graph_impl = "none"
    p.gradient_accumulation_fusion = False  # a training-only fusion that needs APEX (not installed); no backward runs
    p.variable_seq_lengths = True   # packed THD
    import torch

    p.pipeline_dtype = torch.bfloat16
    p.recompute_granularity = p.recompute_method = p.recompute_num_layers = None
    # Optional TransformerConfig overrides, e.g. Megatron's opt-in fusions (HT_NATIVE_TC_OVERRIDES, a JSON object);
    # recorded in the build info.
    import json
    import os

    overrides = json.loads(os.environ.get("HT_NATIVE_TC_OVERRIDES") or "{}")
    for key, value in overrides.items():
        if not hasattr(p, key):
            raise AttributeError(f"HT_NATIVE_TC_OVERRIDES: the provider has no field {key!r}")
        setattr(p, key, value)
    p.finalize()
    info["tc_overrides"] = overrides
    info.update({k: _plain(getattr(p, k, None)) for k in (
        "position_embedding_type", "num_layers", "num_moe_experts", "vocab_size", "attention_backend",
        "sequence_parallel", "num_query_groups", "share_embeddings_and_output_weights", "mtp_num_layers")})
    return p, info


def _plain(value):
    return value if isinstance(value, (int, float, bool, str, type(None))) else repr(value)
