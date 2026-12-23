"""Keep SGLang's slot lifecycle and charge only CPR bytes for IsoExec GDN state."""

from types import SimpleNamespace
from dataclasses import dataclass

import pytest
import torch

from isoexec.runtimes.engine_ops import BindingError
from isoexec.runtimes.sglang._binding import SlotState
from isoexec.runtimes.sglang._state_pool import configure_state_pool, finish_state_pool


@dataclass(slots=True)
class _Configurator:
    mambaish_config: object
    extra_mamba_cache_bytes_per_req: int

    def _get_mamba_layer_ids_for_req_pool(self):
        return [0, 1]


def _runner(**args):
    params = SimpleNamespace(mamba_cache_per_req=120, layers=[0, 1],
                             shape=SimpleNamespace(conv=[(4, 3)], temporal=(2, 3, 4)),
                             dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32), is_kda=False)
    native = SimpleNamespace(mamba2_cache_params=params)
    config = _Configurator(mambaish_config=native, extra_mamba_cache_bytes_per_req=99)
    return SimpleNamespace(server_args=SimpleNamespace(disable_radix_cache=False,
                           mamba_radix_cache_strategy="extra_buffer", **args), kv_cache_configurator=config), native


def test_sizing_uses_only_cpr_bytes_without_changing_native_config():
    runner, native = _runner()
    configure_state_pool(runner, 400)
    config = runner.kv_cache_configurator
    assert native.mamba2_cache_params.mamba_cache_per_req == 120
    assert config.mambaish_config.mamba2_cache_params.mamba_cache_per_req == 400
    assert config.mambaish_config.mamba2_cache_params.layers == [0, 1]
    assert config.mambaish_config.mamba2_cache_params.shape is native.mamba2_cache_params.shape
    assert config.extra_mamba_cache_bytes_per_req == 0
    assert config._get_mamba_layer_ids_for_req_pool() == []
    assert not hasattr(config, "__dict__")
    assert _Configurator(native, 0)._get_mamba_layer_ids_for_req_pool() == [0, 1]
    runner, native = _runner()
    configure_state_pool(runner, 0)
    assert runner.kv_cache_configurator.mambaish_config is native
    assert runner.kv_cache_configurator._get_mamba_layer_ids_for_req_pool() == [0, 1]


@pytest.mark.parametrize("options", [{"enable_int8_mamba_checkpoint": True},
                                   {"enable_linear_replayssm": True}, {"speculative_algorithm": "EAGLE"}])
def test_unsupported_native_state_consumers_are_refused_before_allocation(options):
    runner, _ = _runner(**options)
    with pytest.raises(BindingError, match="does not serve"):
        configure_state_pool(runner, 400)


def test_empty_sglang_native_buffers_keep_slot_copy_clear_and_host_roundtrip(monkeypatch):
    pytest.importorskip("sglang")
    from sglang.srt.mem_cache import memory_pool
    from sglang.srt.mem_cache import kv_cache_configurator as configurator_module
    from sglang.srt.mem_cache import mamba_checkpoint_pool
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

    monkeypatch.setattr(memory_pool, "_is_cpu", False)
    monkeypatch.setattr(memory_pool, "current_platform", SimpleNamespace(synchronize=lambda: None))
    runner, native = _runner()
    original = object.__new__(KVCacheConfigurator)
    original.mambaish_config = native
    original.extra_mamba_cache_bytes_per_req = 99
    original.layer_info = SimpleNamespace(start_layer=0, end_layer=2)
    original.model_config = SimpleNamespace(context_len=16, num_hidden_layers=2)
    original.device = "cpu"
    original.pp_size, original.attn_dp_size = 1, 1
    original.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    original.hybrid_gdn_config, original.hybrid_kda_config = native, None
    runner.kv_cache_configurator = original
    schedule = SimpleNamespace(max_mamba_cache_size=None, max_running_requests=1,
                               mamba_full_memory_ratio=0.9, disable_overlap_schedule=False)
    execution = SimpleNamespace(features=SimpleNamespace(enable_memory_saver=False), mamba=SimpleNamespace(
        enable_linear_replayssm=False, enable_linear_replayssm_spec=False, linear_replayssm_cache_len=16,
        enable_mamba_extra_buffer=True, enable_mamba_extra_buffer_lazy=False))
    monkeypatch.setattr(configurator_module, "get_schedule", lambda: schedule)
    monkeypatch.setattr(configurator_module, "get_exec", lambda: execution)
    monkeypatch.setattr(configurator_module, "get_memory", lambda: SimpleNamespace(
        disable_radix_cache=False, enable_page_major_kv_layout=False))
    monkeypatch.setattr(configurator_module, "get_spec", lambda: SimpleNamespace(
        speculative_algorithm=None, speculative_eagle_topk=None))
    monkeypatch.setattr(configurator_module, "get_context", lambda: SimpleNamespace(
        override=lambda reason, **kwargs: [setattr(schedule, key, value) for key, value in kwargs.items()]))
    monkeypatch.setattr(configurator_module, "_pd_prefill_skips_mamba_spec_state", lambda: False)
    monkeypatch.setattr(configurator_module, "max_speculative_num_draft_tokens", lambda: None)
    monkeypatch.setattr(KVCacheConfigurator, "fused_entry_bytes", lambda *args: None)
    monkeypatch.setattr(mamba_checkpoint_pool, "maybe_init_int8_mamba_checkpoint_pool", lambda **kwargs: None)
    configure_state_pool(runner, 400)
    config = runner.kv_cache_configurator
    assert isinstance(config, KVCacheConfigurator) and type(config) is not KVCacheConfigurator
    assert not hasattr(config, "__dict__") and original._get_mamba_layer_ids_for_req_pool() == [0, 1]
    available = 0.00001
    remaining = config._handle_max_mamba_cache(available)
    expected_bytes = (schedule.max_mamba_cache_size + 1) * 400
    assert remaining == pytest.approx(available - expected_bytes / 2**30)
    assert schedule.max_mamba_cache_size > 0
    schedule.max_mamba_cache_size = 3
    request_pool = config._build_hybrid_req_pool(max_num_reqs=1, extra_max_context_len=0)
    pool = request_pool.mamba_pool
    assert pool.mamba_cache.mem_usage_bytes() == 0
    assert pool.mamba_cache.conv[0].shape == (0, 4, 4, 3)
    assert pool.mamba_cache.temporal.dtype == torch.float32
    runner.req_to_token_pool = request_pool
    finish_state_pool(runner)
    assert request_pool.mamba_map == {0: 0, 1: 1}
    with pytest.raises(BindingError, match="not allocated"):
        pool.mamba2_layer_cache(0)
    conv, records = torch.arange(8.0).reshape(4, 2), torch.arange(12.0).reshape(4, 3)
    pool.register_slot_state(SlotState([SimpleNamespace(rows=lambda: (conv, records))]))
    pool.copy_from(torch.tensor([1]), torch.tensor([2]))
    assert torch.equal(conv[2], conv[1]) and torch.equal(records[2], records[1])
    saved = pool.get_cpu_copy(torch.tensor([2]))
    pool.clear_slots(torch.tensor([2]))
    assert not conv[2].any() and not records[2].any()
    pool.load_cpu_copy(saved, torch.tensor([3]))
    assert torch.equal(conv[3], conv[1]) and torch.equal(records[3], records[1])
    # A separate Native pool still allocates its original state tensors.
    native_pool = memory_pool.MambaPool(size=3, spec_state_size=3, device="cpu",
                                      cache_params=native.mamba2_cache_params, mamba_layer_ids=[0, 1])
    assert native_pool.mamba_cache.mem_usage_bytes() > 0
