"""Symmetric allocations survive recorded CUDA pointers without retaining eager growth."""

from types import SimpleNamespace

import pytest
import torch

from isoexec.ops.collectives.pik import allreduce


def test_capture_growth_retains_only_recorded_pools_with_geometric_bound(monkeypatch):
    capturing = [False]
    monkeypatch.setattr(allreduce, "_capturing", lambda: capturing[0])
    monkeypatch.setattr(allreduce, "_CAPTURED_POOLS", [])
    registry = {}

    def allocate(n, device, group, dtype):
        return SimpleNamespace(cap=max(n, 16))

    def get(n):
        return allreduce._get_sym_pool(registry, "group", n, "cpu", None, None, allocate)

    eager = get(1)
    recorded = get(17)
    assert allreduce._CAPTURED_POOLS == []
    assert recorded is not eager
    capturing[0] = True
    assert get(17) is recorded
    with pytest.raises(RuntimeError, match="symmetric_pool.cap"):
        get(33)
    assert registry["group"] is recorded
    capturing[0] = False
    larger = get(33)
    assert allreduce._CAPTURED_POOLS == [recorded]
    assert larger.cap == 64
    # Repeated eager growth never accumulates retired eager-only buffers.
    for n in (65, 129, 257, 513):
        larger = get(n)
    assert allreduce._CAPTURED_POOLS == [recorded]
    capturing[0] = True
    assert get(513) is larger
    capturing[0] = False
    largest = get(1025)
    assert allreduce._CAPTURED_POOLS == [recorded, larger]
    assert sum(p.cap for p in allreduce._CAPTURED_POOLS) < largest.cap


def test_gather_last_dim_retains_the_captured_pool_after_eager_growth(monkeypatch):
    class CudaShard(torch.Tensor):
        is_cuda = True

    class Pool:
        def __init__(self, n, device, group, dtype):
            self.cap = n
            self.buffer = torch.empty(n, dtype=dtype, device=device)

        def stage(self):
            return self.buffer, self

        def barrier(self):
            pass

        def get_buffer(self, rank, shape, dtype):
            return self.buffer[:torch.Size(shape).numel()].view(shape)

        def flip(self):
            pass

    group = (0, 1)
    capturing = False
    monkeypatch.setattr(allreduce, "dist", SimpleNamespace(get_world_size=len, get_process_group_ranks=list))
    monkeypatch.setattr(allreduce, "_capturing", lambda: capturing)
    monkeypatch.setattr(allreduce, "p2p_available", lambda group: True)
    monkeypatch.setattr(allreduce._lane, "fence", lambda device: None)
    monkeypatch.setattr(allreduce, "_SymInPool", Pool)
    monkeypatch.setattr(allreduce, "_CAPTURED_POOLS", [])
    monkeypatch.setattr(allreduce, "_SYM_IN", {})

    def gather(width):
        shard = torch.ones(1, width).as_subclass(CudaShard)
        return allreduce.gather_last_dim(shard, group, torch.empty(1, 2 * width))

    assert gather(8)
    recorded, = allreduce._SYM_IN.values()
    capturing = True
    assert not gather(9)
    assert not recorded._captured
    assert gather(8)
    capturing = False
    assert gather(9)
    assert allreduce._CAPTURED_POOLS == [recorded]
