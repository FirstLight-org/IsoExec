"""The CPR tag stays released through a weights-only wake, on vLLM's own allocator code.

SkyRL's colocated loop (and verl's staged wake) runs ``sleep(2)``, ``wake_up(["weights"])``, the weight broadcast,
``wake_up(["kv_cache"])``, generation. The CPR arenas and the boundary store's slab carry a private cumem tag that
is discarded at sleep and is meant to come back with ``kv_cache``. Up to vLLM 0.30 a selective wake mapped back the
tags it named. vLLM 0.33's ``CuMemAllocator.wake_up`` maps back every asleep allocation whose tag is not in
``cumem.DEFERRABLE_TAGS`` (``weights``, ``kv_cache``) at any wake, so the weights-only wake mapped the private tag
back too: 7.08 GiB per GPU resident through ``sync_weights`` on Qwen3.5-35B, the run's peak phase after startup.

These tests run the installed vLLM's ``CuMemAllocator.sleep`` / ``discard`` / ``wake_up`` unmodified on an
allocator table built by hand: only the two calls that touch the device (``create_and_map``,
``unmap_and_release``) are replaced, by a ledger of which allocations hold physical memory. ``alloc_cpr_arena``
and the worker hooks are the real ones; the worker stand-in asks the allocator what ``CuMemBackend`` does.
"""
import sys
import types
from types import SimpleNamespace

import pytest
import torch

cumem = pytest.importorskip("vllm.device_allocator.cumem")

from isoexec.ops.gdn.shared import gdn_cpr_sleep as sleep  # noqa: E402
from isoexec.ops.gdn.shared import gdn_cpr_state as cs  # noqa: E402

TAG = sleep.CPR_SLEEP_TAG
BIG = 12 << 20                       # over kMinLargeAlloc: an arena of its own
WEIGHTS, KV = 64 << 20, 32 << 20     # sizes only: these two allocations are table entries, not memory
SELECTIVE_WAKE_MAPS_UNNAMED_TAGS = hasattr(cumem, "DEFERRABLE_TAGS")   # vLLM >= 0.33


class _Device:
    """Which allocations hold physical memory, as the two device calls of cumem.py change it."""

    def __init__(self):
        self.mapped: set = set()
        self.maps: list = []          # every create_and_map, in order (pointer)

    def create_and_map(self, handle):
        assert handle[2] not in self.mapped, "cuMemMap of a mapped range"
        self.mapped.add(handle[2])
        self.maps.append(handle[2])

    def unmap_and_release(self, handle):
        assert handle[2] in self.mapped, "cuMemUnmap of an unmapped range"
        self.mapped.discard(handle[2])


class _World:
    """The installed vLLM's allocator on a hand-built table, a stand-in worker, this module's state reset."""

    def __init__(self, monkeypatch, worker_signature_moved=False):
        self.device = _Device()
        monkeypatch.setattr(cumem, "create_and_map", self.device.create_and_map)
        monkeypatch.setattr(cumem, "unmap_and_release", self.device.unmap_and_release)
        monkeypatch.setattr(torch.accelerator, "empty_cache", lambda *a: None)
        monkeypatch.setattr(torch.accelerator, "synchronize", lambda *a: None)
        if SELECTIVE_WAKE_MAPS_UNNAMED_TAGS:   # restored at teardown whatever the hooks bind meanwhile
            monkeypatch.setattr(cumem, "DEFERRABLE_TAGS", cumem.DEFERRABLE_TAGS)
        self.alloc = alloc = object.__new__(cumem.CuMemAllocator)
        alloc.pointer_to_data, alloc.current_tag, alloc.allocator_and_pools = {}, "weights", {}
        monkeypatch.setattr(cumem.CuMemAllocator, "instance", alloc)

        class Worker:   # CuMemBackend.suspend / resume, as gpu_worker.Worker.sleep / wake_up reach them
            model_runner = SimpleNamespace(model=torch.nn.Module())

            def sleep(self, level=1):
                offload = ("runtime", "cudagraph")
                alloc.sleep(offload_tags=("weights", *offload) if level == 1 else offload)

            def wake_up(self, tags=None):
                alloc.wake_up(tags)

        if worker_signature_moved:
            Worker.wake_up = lambda self, tags=None, backend=None: alloc.wake_up(tags)
        self.gw = types.ModuleType("vllm.v1.worker.gpu_worker")
        self.gw.Worker = Worker
        worker_pkg = types.ModuleType("vllm.v1.worker")
        worker_pkg.gpu_worker = self.gw
        for name, mod in (("vllm.v1", types.ModuleType("vllm.v1")), ("vllm.v1.worker", worker_pkg),
                          ("vllm.v1.worker.gpu_worker", self.gw)):
            monkeypatch.setitem(sys.modules, name, mod)
        monkeypatch.setenv(sleep.FLAG, "1")
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        zeros = torch.zeros

        def pool_zeros(*args, **kw):   # cumem's malloc callback: a table entry per pool allocation, mapped
            t = zeros(*args, **kw)
            if t.dtype == torch.uint8 and t.dim() == 1 and t.numel() >= sleep._MIN_LARGE_ALLOC:
                self.add(t.data_ptr(), t.numel(), alloc.current_tag)
            return t

        monkeypatch.setattr(torch, "zeros", pool_zeros)
        for name, value in (("_ARENAS", []), ("_TAGGED", []), ("_FALLBACK", []), ("_installed", False),
                            ("_asleep", False), ("_accounted", True), ("_backup_checked", True)):
            monkeypatch.setattr(sleep, name, value)
        monkeypatch.setattr(cs, "CPR_APC_STORE", None)
        self.add(0x10_0000_0000, WEIGHTS, "weights")
        self.add(0x20_0000_0000, KV, "kv_cache")

    def add(self, ptr, nbytes, tag):
        self.alloc.pointer_to_data[ptr] = cumem.AllocationData(handle=(0, nbytes, ptr, 0), tag=tag)
        self.device.mapped.add(ptr)

    def mapped(self, tag) -> int:
        """Bytes of ``tag`` that hold physical memory; the table's ``is_asleep`` must agree with the device."""
        total = 0
        for ptr, data in self.alloc.pointer_to_data.items():
            assert data.is_asleep == (ptr not in self.device.mapped)
            if data.tag == tag and ptr in self.device.mapped:
                total += int(data.handle[1])
        return total

    def arena_layer(self):
        arena = sleep.alloc_cpr_arena([("ssm_state", (3, BIG // 3), torch.uint8)], "cpu")
        assert arena is not None
        layer = SimpleNamespace(_flat_arena=arena["_flat"], ssm_state=arena["ssm_state"],
                                slot2row=torch.tensor([0, 2, 1]), last_used=torch.tensor([0, 4, 5]),
                                _clock=torch.tensor(5), _slot2row={11: 2, 13: 1}, _row2slot={2: 11, 1: 13},
                                _slot_pending={}, _free=[], _free_set=set(), _row_pos={1: 64, 2: 37})
        layer.ssm_state.fill_(7)
        sleep.register_layer(layer, layer._flat_arena, capacity=2)
        return layer

    def slab(self):
        """A second tagged allocation that no layer owns (what the boundary store's slab is)."""
        other = sleep.alloc_cpr_arena([("rec", (BIG,), torch.uint8)], "cpu")
        assert other is not None
        return other


@pytest.fixture
def world(monkeypatch):
    return _World(monkeypatch)


def test_vllm_selective_wake_maps_a_private_tag_unless_it_is_listed_deferrable(world, monkeypatch):
    """The finding itself, with no IsoExec hook: what ``CuMemAllocator.wake_up(["weights"])`` does with an
    asleep allocation whose tag the wake does not name."""
    world.add(0x30_0000_0000, BIG, TAG)
    world.add(0x40_0000_0000, 1 << 20, "runtime")
    world.alloc.sleep(offload_tags=())
    assert not world.device.mapped
    world.alloc.wake_up(["weights"])
    assert world.mapped("weights") == WEIGHTS and world.mapped("kv_cache") == 0
    assert world.mapped("runtime") == (1 << 20 if SELECTIVE_WAKE_MAPS_UNNAMED_TAGS else 0)
    assert world.mapped(TAG) == (BIG if SELECTIVE_WAKE_MAPS_UNNAMED_TAGS else 0)
    if not SELECTIVE_WAKE_MAPS_UNNAMED_TAGS:
        return
    # Listed as deferrable, the same wake leaves it released; a wake that names it, or tags=None, maps it.
    world.alloc.sleep(offload_tags=())
    monkeypatch.setattr(cumem, "DEFERRABLE_TAGS", (*cumem.DEFERRABLE_TAGS, TAG))
    world.alloc.wake_up(["weights"])
    assert world.mapped("weights") == WEIGHTS and world.mapped(TAG) == 0
    world.alloc.wake_up([TAG])
    assert world.mapped(TAG) == BIG and world.mapped("kv_cache") == 0
    world.alloc.sleep(offload_tags=())
    world.alloc.wake_up(None)
    assert world.mapped(TAG) == BIG and world.mapped("kv_cache") == KV


def test_the_tag_stays_released_through_the_weights_wake_and_is_mapped_at_the_kv_cache_wake(world, capfd):
    layer, slab = world.arena_layer(), world.slab()
    tagged = 2 * BIG
    assert world.mapped(TAG) == tagged and world.gw.Worker.sleep._ix_cpr_sleep
    worker = world.gw.Worker()
    for cycle in (1, 2):
        layer._slot2row, layer._row2slot, layer._row_pos = {11: 2}, {2: 11}, {2: 64}
        layer.ssm_state.fill_(7)
        slab["rec"].fill_(9)
        maps = len(world.device.maps)
        worker.sleep(2)
        assert not world.device.mapped and layer._slot2row == {}
        capfd.readouterr()

        worker.wake_up(["weights"])                      # the weight-broadcast window opens
        assert world.mapped("weights") == WEIGHTS
        assert world.mapped(TAG) == 0, "the arenas and the slab are resident through the weight broadcast"
        assert world.mapped("kv_cache") == 0
        assert layer.ssm_state.eq(7).all() and slab["rec"].eq(9).all(), "nothing may write the released pages"
        assert f"HELD: {tagged / 2**30:.3f} GiB" in capfd.readouterr().out

        worker.wake_up(["kv_cache"])                     # before generation
        assert world.mapped(TAG) == tagged and world.mapped("kv_cache") == KV
        assert len(world.device.maps) == maps + 4, "every allocation is mapped exactly once per cycle"
        assert not layer.ssm_state.any() and layer._free == [1, 2] and layer._slot2row == {}
        assert not sleep._asleep
        assert f"RE-MAP: {tagged / 2**30:.3f} GiB of the {tagged / 2**30:.3f} GiB" in capfd.readouterr().out


def test_a_whole_group_wake_maps_the_tag_once_inside_vllm(world):
    layer = world.arena_layer()
    worker = world.gw.Worker()
    worker.sleep(2)
    maps = len(world.device.maps)
    worker.wake_up(None)
    assert world.mapped(TAG) == BIG and world.mapped("weights") == WEIGHTS and world.mapped("kv_cache") == KV
    assert len(world.device.maps) == maps + 3
    assert not layer.ssm_state.any() and not sleep._asleep


def test_a_second_sleep_inside_the_weight_window_keeps_the_tag_released(world):
    """sleep, wake(weights), sleep again (a trainer that skips a generation), then the staged wake."""
    layer = world.arena_layer()
    worker = world.gw.Worker()
    worker.sleep(2)
    worker.wake_up(["weights"])
    worker.sleep(2)
    assert not world.device.mapped
    worker.wake_up(["weights"])
    assert world.mapped(TAG) == 0
    worker.wake_up(["kv_cache"])
    assert world.mapped(TAG) == BIG and not layer.ssm_state.any() and not sleep._asleep


@pytest.mark.parametrize("resleep", [False, True])
def test_a_kv_cache_wake_before_the_weights_leaves_the_restore_to_the_weights_wake(world, monkeypatch, resleep):
    """The row maps the restore resets are weights-pool tensors: while ``weights`` is asleep a write to them is an
    illegal memory access on the device, so the pool may be reset only once both tags are mapped."""
    layer = world.arena_layer()
    reset = sleep._reset_layer

    def checked(ly, zero_arena):
        if zero_arena:
            assert world.mapped("weights") == WEIGHTS, "the row maps were written while their pages are unmapped"
            assert world.mapped(TAG) == BIG
        reset(ly, zero_arena)

    monkeypatch.setattr(sleep, "_reset_layer", checked)
    worker = world.gw.Worker()
    worker.sleep(2)
    worker.wake_up(["kv_cache"])
    assert world.mapped("kv_cache") == KV and world.mapped("weights") == 0
    assert world.mapped(TAG) == 0 and sleep._asleep
    if resleep:   # the earlier kv_cache wake no longer counts
        worker.sleep(2)
        worker.wake_up(["weights"])
        assert world.mapped(TAG) == 0 and sleep._asleep
        worker.wake_up(["kv_cache"])
    else:
        maps = len(world.device.maps)
        worker.wake_up(["weights"])
        assert len(world.device.maps) == maps + 2
    assert world.mapped(TAG) == BIG and not sleep._asleep
    assert not layer.ssm_state.any() and layer._free == [1, 2] and not layer.slot2row.any()


@pytest.mark.skipif(not SELECTIVE_WAKE_MAPS_UNNAMED_TAGS, reason="this vLLM's selective wake maps only named tags")
def test_the_tag_is_deferred_only_when_the_hooks_that_map_it_back_are_installed(monkeypatch, capfd):
    """A deferred tag that no hook maps back would still be unmapped at the first step: with a worker surface
    the hooks refuse, the tag is left to vLLM's own wake."""
    world = _World(monkeypatch, worker_signature_moved=True)
    stock = cumem.DEFERRABLE_TAGS
    world.slab()
    assert "NOT INSTALLED" in capfd.readouterr().out
    assert cumem.DEFERRABLE_TAGS == stock and not getattr(world.gw.Worker.sleep, "_ix_cpr_sleep", False)
    worker = world.gw.Worker()
    worker.sleep(2)
    worker.wake_up(["weights"])
    assert world.mapped(TAG) == BIG, "without the hooks vLLM's own wake must map the tag back"

    hooked = _World(monkeypatch)
    hooked.slab()
    assert cumem.DEFERRABLE_TAGS == (*stock, TAG)
    hooked.slab()                                        # a second tagged allocation: listed once
    assert cumem.DEFERRABLE_TAGS == (*stock, TAG)


@pytest.mark.skipif(not SELECTIVE_WAKE_MAPS_UNNAMED_TAGS, reason="this vLLM's selective wake maps only named tags")
def test_a_wake_that_maps_the_tag_anyway_has_it_released_again(world, monkeypatch, capfd):
    """An allocator that stops reading the list this module extended: the weights wake maps the tag back, the
    hook sees it in cumem's table and discards it again, and the kv_cache wake still maps it exactly once."""
    layer = world.arena_layer()
    monkeypatch.setattr(cumem, "DEFERRABLE_TAGS", ("weights", "kv_cache"))
    worker = world.gw.Worker()
    worker.sleep(2)
    capfd.readouterr()
    worker.wake_up(["weights"])
    assert world.mapped(TAG) == 0 and world.mapped("weights") == WEIGHTS
    out = capfd.readouterr().out
    assert "WARNING" in out and "released again (0.000 GiB still mapped)" in out
    assert layer.ssm_state.eq(7).all()
    worker.wake_up(["kv_cache"])
    assert world.mapped(TAG) == BIG and not layer.ssm_state.any() and not sleep._asleep
