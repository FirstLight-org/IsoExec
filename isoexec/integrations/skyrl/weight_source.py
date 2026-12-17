"""SkyRL's weight-source entry point; the stream itself is framework-neutral (``isoexec.sync.weight_source``)."""

from __future__ import annotations

from functools import cached_property
from typing import Any

import torch
from vllm.distributed.weight_transfer.base import WeightSource

from isoexec.sync.weight_source import IsoExecWeightSource


class RepeatedWeightSource(WeightSource):
    """``source``'s stream twice in one update round, for an engine that verifies weight updates.

    The engine copies each Parameter on the first pass and compares the bytes it wrote with the second
    (``VllmModel.finish_weight_update``). vLLM's IPC engine sends whatever ``iter_full`` yields in one round;
    SkyRL's NCCL sender ships the names from ``metadata``, so this source is for IPC only.
    """

    def __init__(self, source: WeightSource) -> None:
        self._source = source

    @cached_property
    def metadata(self):
        return self._source.metadata

    def iter_full(self):
        yield from self._source.iter_full()
        yield from self._source.iter_full()


class LayoutCheckedWeightSource(WeightSource):
    """``source`` after every trainer rank agrees on the stream's layout.

    Under colocation SkyRL sends over CUDA IPC: every trainer rank packs its own stream, and the engine worker on
    that rank's GPU unpacks it with rank 0's names, shapes and offsets. A stream one rank builds differently (a
    tensor it skips, another order) is then read at shifted offsets on that GPU, silently, with every name delivered.
    Before each round every rank all-gathers the digest of its ``(name, dtype, shape)`` list and refuses any
    difference, naming the ranks. SkyRL runs ``iter_full`` on every trainer rank under either transport (the NCCL
    engine's non-senders drain it), so the all-gather is entered by all of them."""

    def __init__(self, source: WeightSource) -> None:
        self._source = source

    @cached_property
    def metadata(self):
        return self._source.metadata

    def layout_digest(self) -> str:
        import hashlib

        h = hashlib.sha256()
        for meta in self.metadata:
            h.update(f"{meta.name}|{meta.dtype}|{tuple(meta.shape)}\n".encode())
        return h.hexdigest()

    def iter_full(self):
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            mine = self.layout_digest()
            every: list = [None] * dist.get_world_size()
            dist.all_gather_object(every, mine)
            if len(set(every)) != 1:
                ranks = [r for r, d in enumerate(every) if d != every[0]]
                raise RuntimeError(f"weight stream layout differs across trainer ranks (ranks {ranks} differ from "
                                   f"rank 0): every rank must stream the same (name, dtype, shape) list")
        yield from self._source.iter_full()


def build_weight_source(module: Any, dtype: torch.dtype, backend: str, *, verify: bool = False) -> WeightSource:
    """Select the native transport only after validating its update lifecycle."""
    if backend not in {"nccl", "ipc"}:
        raise ValueError(f"IsoExec supports nccl or ipc weight sync, got {backend!r}")
    if verify and backend != "ipc":
        raise ValueError("IsoExec verifies weight updates over ipc only")
    from isoexec.ops._dispatch import current_arch

    sm90 = current_arch() == "sm90"     # SM90: no layout all-gather, no in-stream check
    checks = {"verify": True} if verify and not sm90 else {}
    source: WeightSource = IsoExecWeightSource(module, dtype, **checks)
    if not sm90:
        source = LayoutCheckedWeightSource(source)
    return RepeatedWeightSource(source) if verify else source


__all__ = ["IsoExecWeightSource", "LayoutCheckedWeightSource", "RepeatedWeightSource", "build_weight_source"]
