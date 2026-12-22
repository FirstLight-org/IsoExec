"""Use SGLang's mamba slot lifecycle without allocating its unused native GDN tensors."""

from __future__ import annotations

from dataclasses import fields

from isoexec.runtimes.engine_ops import BindingError


class _StateParams:
    def __init__(self, native, bytes_per_slot: int):
        self._native = native
        self.mamba_cache_per_req = bytes_per_slot

    def __getattr__(self, name):
        return getattr(self._native, name)


class _StateConfig:
    def __init__(self, native, bytes_per_slot: int, layer_ids: tuple[int, ...]):
        self._native = native
        self.mamba2_cache_params = _StateParams(native.mamba2_cache_params, bytes_per_slot)
        self.isoexec_mamba_layer_ids = layer_ids

    def __getattr__(self, name):
        return getattr(self._native, name)


def configure_state_pool(runner, whole_model_bytes_per_slot: int) -> None:
    """Change this runner's sizing and factory inputs before any mamba tensor is allocated.

    The existing MambaPool still owns slot clear/copy and registered sibling states. Passing zero
    native layer IDs makes its conv/temporal tensors zero-sized while preserving their dtype and
    trailing dimensions, which SGLang's metadata backend reads. The bound GDN pools supply the actual
    state, and SGLang's memory solver charges ``whole_model_bytes_per_slot`` per mamba slot.
    """
    if whole_model_bytes_per_slot <= 0:
        return
    args = runner.server_args
    if not getattr(args, "disable_radix_cache", True) and getattr(args, "mamba_radix_cache_strategy", None) != "extra_buffer":
        raise BindingError("SglangModel GDN radix cache requires extra_buffer")
    refused = ("enable_int8_mamba_checkpoint", "enable_unified_memory", "enable_page_major_kv_layout",
               "enable_linear_replayssm", "enable_linear_replayssm_spec", "enable_hierarchical_cache", "enable_mixed_chunk")
    enabled = [name for name in refused if getattr(args, name, False)]
    if enabled or getattr(args, "speculative_algorithm", None) is not None:
        raise BindingError(f"SglangModel GDN state does not serve these options: {enabled}; speculative decoding must be off")
    if getattr(args, "disaggregation_mode", "null") not in (None, "null"):
        raise BindingError("SglangModel GDN state does not serve PD disaggregation")
    config = runner.kv_cache_configurator
    native = config.mambaish_config
    if native is None:
        raise BindingError("GDN layers require SGLang's mamba pool configuration")
    if getattr(native, "short_conv_layer_ids", ()) or getattr(native, "ngram_context_len", 0):
        raise BindingError("SglangModel GDN state does not serve PLE side states")
    ids = tuple(config._get_mamba_layer_ids_for_req_pool())
    # KVCacheConfigurator uses slots. Override the factory input on a runner-local subclass,
    # retaining all initialized dataclass fields without rerunning __post_init__ or modifying the
    # shared class. In particular, neither arbitrary attributes nor instance methods can be added
    # to the original configurator.
    class StatePoolConfigurator(type(config)):
        __slots__ = ()

        def _get_mamba_layer_ids_for_req_pool(self):
            return []

    replacement = object.__new__(StatePoolConfigurator)
    for field in fields(config):
        if hasattr(config, field.name):
            setattr(replacement, field.name, getattr(config, field.name))
    # Only this configurator sees the bound pools' bytes; the model/native config object is unchanged.
    replacement.mambaish_config = _StateConfig(native, whole_model_bytes_per_slot, ids)
    replacement.extra_mamba_cache_bytes_per_req = 0
    # The pool factory creates empty native buffers from this list. Its scheduler-visible map is
    # restored after allocation, before metadata backends or graph capture are initialized.
    runner.kv_cache_configurator = replacement


def finish_state_pool(runner) -> None:
    """Check that native state allocated zero bytes and restore the stage's layer metadata."""
    ids = getattr(runner.kv_cache_configurator.mambaish_config, "isoexec_mamba_layer_ids", None)
    if ids is None:
        return
    request_pool = runner.req_to_token_pool
    mamba = request_pool.mamba_pool
    native_bytes = mamba.mamba_cache.mem_usage_bytes()
    if native_bytes != 0:
        raise BindingError(f"unused SGLang GDN tensors allocated {native_bytes} bytes; expected zero")
    request_pool.mamba_map = {layer_id: index for index, layer_id in enumerate(ids)}
    mamba.mamba_layer_ids = list(ids)

    def refuse_native_state(*args, **kwargs):
        raise BindingError("SglangModel reads its own GDN rows; SGLang native GDN tensors are not allocated")

    mamba.mamba2_layer_cache = refuse_native_state
    print(f"[ISOEXEC-SGLANG] SGLang native GDN state: layers={len(ids)}, allocated_bytes={native_bytes}", flush=True)
