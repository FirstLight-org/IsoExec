"""Every trainer rank must stream the same (name, dtype, shape) list: under CUDA IPC each engine worker unpacks its
own GPU's trainer stream with rank 0's offsets, so a rank-dependent stream would be read shifted, silently."""
from functools import cached_property

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("vllm")

from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource  # noqa: E402

from isoexec.integrations.skyrl.weight_source import LayoutCheckedWeightSource  # noqa: E402


class _Source(WeightSource):
    def __init__(self, names):
        self._names = names

    @cached_property
    def metadata(self):
        return [ParamMeta(n, torch.bfloat16, (2, 2)) for n in self._names]

    def iter_full(self):
        for n in self._names:
            yield n, torch.zeros(2, 2, dtype=torch.bfloat16)


def _world(monkeypatch, digests):
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: len(digests))

    def all_gather_object(out, obj, group=None):
        out[:] = [obj, *digests[1:]]
    monkeypatch.setattr(dist, "all_gather_object", all_gather_object)


def test_equal_layouts_stream_through(monkeypatch):
    source = LayoutCheckedWeightSource(_Source(["a", "b"]))
    _world(monkeypatch, [None, source.layout_digest()])
    assert [n for n, _ in source.iter_full()] == ["a", "b"]


def test_a_rank_with_a_shorter_stream_is_refused(monkeypatch):
    source = LayoutCheckedWeightSource(_Source(["a", "b"]))
    other = LayoutCheckedWeightSource(_Source(["b"])).layout_digest()
    _world(monkeypatch, [None, other])
    with pytest.raises(RuntimeError, match=r"ranks \[1\] differ"):
        next(source.iter_full())
