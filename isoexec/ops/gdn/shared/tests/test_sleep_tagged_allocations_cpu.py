"""Every allocation tagged for discard-at-sleep is mapped back by a staged wake, whoever made it.

vLLM unmaps every allocation whose tag it does not offload at sleep, and ``wake_up(["weights"])`` then
``wake_up(["kv_cache"])`` (verl's staged wake) maps back only those two tags. The CPR hooks re-map the private tag
at the ``kv_cache`` wake, so they must be installed, and re-map, whenever a tagged allocation exists, not only when
a layer holds an arena. A stack whose layers were all declined (small pools: "< 10 MiB (splittable segment)") with
the prefix-cache boundary store's slab tagged would otherwise leave the slab unmapped after the wake, and the next
capture would write into unmapped pages. Covered: only the slab tagged, a tagged allocation next to declined
layers, arena and declined layers mixed, the whole-group wake (``tags=None``, where vLLM maps the tag itself), and
repeated cycles.

The allocator is a stand-in recording what cumem would: each allocation's tag and size, and the tags it is asked
to map back. ``alloc_cpr_arena`` and the hooks are the real ones.
"""
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from isoexec.ops.gdn.shared import gdn_cpr_sleep as sleep
from isoexec.ops.gdn.shared import gdn_cpr_state as cs

HAS_FALLBACK = hasattr(sleep, "register_fallback_layer")   # the declined-layer registry (PR #32)
HAS_SLAB = hasattr(cs, "cpr_apc_allocate_slab")            # the boundary store's slab (PR #20)
BIG = 12 << 20                                             # over kMinLargeAlloc: an arena of its own


class _Worker:
    model_runner = SimpleNamespace(model=torch.nn.Module())

    def sleep(self, level):
        return "slept"

    def wake_up(self, tags):
        return "woken"


class _World:
    """A fake vLLM (cumem allocator + gpu_worker.Worker) with this module's state reset around it."""

    def __init__(self, monkeypatch):
        self.remaps: list = []
        self.alloc = SimpleNamespace(current_tag="weights", pointer_to_data={}, wake_up=self.remaps.append)
        cumem = types.ModuleType("vllm.device_allocator.cumem")
        cumem.CuMemAllocator = SimpleNamespace(instance=self.alloc, wake_up=lambda *a: None)
        self.gw = types.ModuleType("vllm.v1.worker.gpu_worker")
        self.gw.Worker = type("Worker", (_Worker,), {})
        worker_pkg = types.ModuleType("vllm.v1.worker")
        worker_pkg.gpu_worker = self.gw
        mods = {"vllm": types.ModuleType("vllm"), "vllm.device_allocator": types.ModuleType("vllm.device_allocator"),
                "vllm.device_allocator.cumem": cumem, "vllm.v1": types.ModuleType("vllm.v1"),
                "vllm.v1.worker": worker_pkg, "vllm.v1.worker.gpu_worker": self.gw}
        monkeypatch.setenv(sleep.FLAG, "1")
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        zeros = torch.zeros

        def tagged_zeros(*args, **kw):   # cumem records every pool allocation's tag and size by its base pointer
            t = zeros(*args, **kw)
            if t.dtype == torch.uint8 and t.dim() == 1 and t.numel() >= sleep._MIN_LARGE_ALLOC:
                self.alloc.pointer_to_data[t.data_ptr()] = SimpleNamespace(tag=self.alloc.current_tag,
                                                                           handle=(None, t.numel()))
            return t

        monkeypatch.setattr(torch, "zeros", tagged_zeros)
        monkeypatch.setitem(sys.modules, "vllm", mods["vllm"])
        for name, mod in mods.items():
            monkeypatch.setitem(sys.modules, name, mod)
        for name, value in (("_ARENAS", []), ("_TAGGED", []), ("_installed", False), ("_asleep", False),
                            ("_accounted", True), ("_backup_checked", True)):
            # raising=False: a tree without the fix has no _TAGGED; its tests must fail on what the wake does
            monkeypatch.setattr(sleep, name, value, raising=False)
        if HAS_FALLBACK:
            monkeypatch.setattr(sleep, "_FALLBACK", [])
        monkeypatch.setattr(cs, "CPR_APC_STORE", None)

    def tagged(self):
        return [d for d in self.alloc.pointer_to_data.values() if d.tag == sleep.CPR_SLEEP_TAG]

    def hooked(self):
        return getattr(self.gw.Worker.sleep, "_ix_cpr_sleep", False)


@pytest.fixture
def world(monkeypatch):
    return _World(monkeypatch)


def _maps(layer):
    layer.slot2row, layer.last_used, layer._clock = torch.tensor([0, 2, 1]), torch.tensor([0, 4, 5]), torch.tensor(5)
    layer._slot2row, layer._row2slot, layer._slot_pending = {11: 2, 13: 1}, {2: 11, 1: 13}, {}
    layer._free, layer._free_set, layer._row_pos, layer._driver_managed = [], set(), {1: 64, 2: 37}, True
    layer._last_used_host, layer._clock_host, layer._host_lru_valid = [0, 4, 5], 5, False
    return layer


def _declined_layer():
    """A layer whose pool is too small for an arena of its own: the real decline, an ordinary allocation."""
    assert sleep.alloc_cpr_arena([("ssm_state", (3, 8), torch.uint8)], "cpu") is None
    layer = _maps(SimpleNamespace(_flat_arena=None, ssm_state=torch.full((3, 8), 7, dtype=torch.uint8),
                                  conv_state=torch.full((3, 2), 5.0)))
    if HAS_FALLBACK:
        sleep.register_fallback_layer(layer)
    return layer


def _arena_layer():
    arena = sleep.alloc_cpr_arena([("ssm_state", (3, BIG // 3), torch.uint8)], "cpu")
    assert arena is not None
    layer = _maps(SimpleNamespace(_flat_arena=arena["_flat"], ssm_state=arena["ssm_state"],
                                  conv_state=torch.full((3, 2), 5.0)))
    layer.ssm_state.fill_(7)
    sleep.register_layer(layer, layer._flat_arena, capacity=2)
    return layer


class _SlabPool:
    """What ``cpr_apc_allocate_slab`` reads of a pool (27B TP4 record shape, one layer)."""
    capture_writes_out = True
    num_v_heads = 2
    conv_state = torch.empty((3, 512, 3), dtype=torch.bfloat16)
    ssm_state = torch.empty((3, 2, 137984), dtype=torch.uint8)
    boundary_bytes = staticmethod(lambda: 67584)


def _slab(monkeypatch):
    monkeypatch.setenv("ISOEXEC_GDN_CPR_APC", "shm")
    monkeypatch.setenv("ISOEXEC_GDN_CPR_APC_MB", "16")
    assert cs.cpr_apc_allocate_slab([_SlabPool()]) > 0
    return cs.CPR_APC_STORE


def _staged_wake(world, worker):
    before = list(world.remaps)
    assert worker.wake_up(["weights"]) == "woken"
    assert world.remaps == before, "the private tag follows kv_cache: still released through the weight window"
    assert worker.wake_up(["kv_cache"]) == "woken"


@pytest.mark.skipif(not HAS_SLAB, reason="no boundary-store slab in this tree")
def test_only_the_slab_is_tagged_and_a_staged_wake_maps_it_back(world, monkeypatch):
    layers = [_declined_layer() for _ in range(3)]
    store = _slab(monkeypatch)
    assert hasattr(store, "_slab_flat") and len(world.tagged()) == 1 and not sleep._ARENAS
    assert world.hooked(), "the tagged slab alone must install the sleep/wake hooks"
    worker = world.gw.Worker()
    for cycle in (1, 2):
        assert worker.sleep(2) == "slept"
        _staged_wake(world, worker)
        assert world.remaps == [[sleep.CPR_SLEEP_TAG]] * cycle, "exactly one re-map of the private tag per wake"
    if HAS_FALLBACK:
        assert all(ly._slot2row == {} and not ly.ssm_state.any() for ly in layers)


@pytest.mark.skipif(not HAS_SLAB, reason="no boundary-store slab in this tree")
def test_a_whole_group_wake_leaves_the_slab_to_vllm(world, monkeypatch):
    _declined_layer()
    _slab(monkeypatch)
    worker = world.gw.Worker()
    worker.sleep(2)
    assert worker.wake_up(None) == "woken"
    assert world.remaps == [], "tags=None maps every tag inside vLLM; a second map of a mapped handle is an error"
    assert not sleep._asleep
    worker.sleep(2)
    _staged_wake(world, worker)
    assert world.remaps == [[sleep.CPR_SLEEP_TAG]]


def test_a_tagged_allocation_without_any_arena_layer_is_mapped_back(world):
    """The same through the allocator's door alone (what the slab uses), with every layer declined."""
    layers = [_declined_layer(), _declined_layer()]
    other = sleep.alloc_cpr_arena([("rec", (BIG,), torch.uint8)], "cpu")
    assert other is not None and len(world.tagged()) == 1 and not sleep._ARENAS and world.hooked()
    worker = world.gw.Worker()
    worker.sleep(2)
    _staged_wake(world, worker)
    assert world.remaps == [[sleep.CPR_SLEEP_TAG]]
    if HAS_FALLBACK:
        assert len({tuple(ly._free) for ly in layers}) == 1 and all(ly._slot2row == {} for ly in layers)


def test_arena_and_declined_layers_with_another_tagged_allocation_remap_once(world):
    arena, declined = _arena_layer(), _declined_layer()
    assert sleep.alloc_cpr_arena([("rec", (BIG,), torch.uint8)], "cpu") is not None
    assert len(world.tagged()) == 2 and len(sleep._ARENAS) == 1 and sum(sleep._TAGGED) == 2 * BIG
    worker = world.gw.Worker()
    worker.sleep(2)
    assert arena._slot2row == {} and arena.ssm_state.eq(7).all(), "sleep resets maps, never writes discarded pages"
    _staged_wake(world, worker)
    assert world.remaps == [[sleep.CPR_SLEEP_TAG]]
    assert not arena.ssm_state.any() and arena._free == [1, 2]
    if HAS_FALLBACK:
        assert declined._slot2row == {} and declined._free == arena._free and not declined.ssm_state.any()


def test_nothing_tagged_means_no_remap(world):
    _declined_layer()
    assert not world.tagged() and not sleep._TAGGED
    worker = world.gw.Worker()
    worker.sleep(2)
    worker.wake_up(["weights"])
    worker.wake_up(["kv_cache"])
    assert world.remaps == []
    assert world.hooked() == HAS_FALLBACK   # only a declined layer's registration needs the hooks here
