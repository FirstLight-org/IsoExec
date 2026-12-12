"""Sleep/wake reset every CPR layer of the stack, also those whose arena was declined.

Regression: a Qwen3.5-0.8B colocated run got a tagged arena for its first GDN layer and fell back for the
other 17 ("arena declined: allocation carries tag 'weights'"). The hooks reset only the arena layer, so
after wake the first prefill claim gave row 1 in that layer and fresh rows elsewhere, and
assign_prefill_rows raised "the GDN pools of one stack are not lockstepped".
"""
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import torch

from isoexec.ops.gdn.shared import gdn_cpr_sleep as sleep


def _layer(arena: bool):
    rows = 3
    state = torch.full((rows * 8,), 7, dtype=torch.uint8)
    return SimpleNamespace(
        _flat_arena=state if arena else None, ssm_state=state.view(rows, 8),
        conv_state=torch.full((rows, 2), 5.0),
        slot2row=torch.tensor([0, 2, 1]), last_used=torch.tensor([0, 4, 5]), _clock=torch.tensor(5),
        _slot2row={11: 2, 13: 1}, _row2slot={2: 11, 1: 13}, _slot_pending={}, _free=[], _free_set=set(),
        _row_pos={1: 64, 2: 37}, _driver_managed=True,
        _last_used_host=[0, 4, 5], _clock_host=5, _host_lru_valid=False,
    )


class _Worker:
    model_runner = SimpleNamespace(model=torch.nn.Module())

    def sleep(self, level):
        return "slept"

    def wake_up(self, tags):
        return "woken"


def _fake_vllm():
    alloc = SimpleNamespace(wake_up=lambda tags: None, pointer_to_data={})
    cumem = types.ModuleType("vllm.device_allocator.cumem")
    cumem.CuMemAllocator = SimpleNamespace(instance=alloc, wake_up=lambda *a: None)
    gw = types.ModuleType("vllm.v1.worker.gpu_worker")
    gw.Worker = type("Worker", (_Worker,), {})
    worker_pkg = types.ModuleType("vllm.v1.worker")
    worker_pkg.gpu_worker = gw
    mods = {
        "vllm": types.ModuleType("vllm"), "vllm.device_allocator": types.ModuleType("vllm.device_allocator"),
        "vllm.device_allocator.cumem": cumem, "vllm.v1": types.ModuleType("vllm.v1"),
        "vllm.v1.worker": worker_pkg, "vllm.v1.worker.gpu_worker": gw,
    }
    return mods, gw


def test_sleep_and_wake_reset_declined_layers_with_the_arena_layer(monkeypatch):
    monkeypatch.setenv(sleep.FLAG, "1")
    mods, gw = _fake_vllm()
    arena_layer, declined = _layer(True), [_layer(False), _layer(False)]
    store = SimpleNamespace(CPR_APC_STORE=None, cpr_apc_store_invalidate=lambda: None)
    with patch.dict(sys.modules, mods), \
         patch.dict(sys.modules, {"isoexec.ops.gdn.shared.gdn_cpr_state": store}), \
         patch.object(sleep, "_ARENAS", []), patch.object(sleep, "_FALLBACK", []), \
         patch.object(sleep, "_installed", False), patch.object(sleep, "_asleep", False), \
         patch.object(sleep, "_accounted", True), patch.object(sleep, "_backup_checked", True):
        sleep.register_layer(arena_layer, arena_layer._flat_arena, capacity=2)
        for ly in declined:
            sleep.register_fallback_layer(ly)
        w = gw.Worker()
        assert w.sleep(level=2) == "slept"
        for ly in [arena_layer, *declined]:
            assert ly._slot2row == {} and ly._free == [1, 2], "every pool must leave sleep with empty maps"
        assert torch.equal(arena_layer.ssm_state, torch.full_like(arena_layer.ssm_state, 7)), \
            "sleep must not write discarded pages"
        assert w.wake_up(tags=["kv_cache"]) == "woken"
        for ly in [arena_layer, *declined]:
            assert not ly.ssm_state.any(), "every pool wakes freshly built"
        for ly in declined:
            assert not ly.conv_state.any()
        # The same first claim in every layer: what assign_prefill_rows checks.
        assert len({tuple(ly._free) for ly in [arena_layer, *declined]}) == 1


def test_fallback_registration_is_inert_without_the_flag(monkeypatch):
    monkeypatch.delenv(sleep.FLAG, raising=False)
    with patch.object(sleep, "_FALLBACK", []):
        sleep.register_fallback_layer(_layer(False))
        assert sleep._FALLBACK == []
