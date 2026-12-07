"""Read checkpoint tensors without requiring the whole checkpoint in memory."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

import torch

from isoexec.schema import ShardError


INDEX = "model.safetensors.index.json"


class CheckpointStore:
    """Read a safetensors file/directory or an in-memory mapping of tensors.

    A directory with ``model.safetensors.index.json`` is read as the index says: each indexed key from the file the
    index names (an indexed key missing from its file is refused), and nothing else. A file may then also hold keys the
    index assigns elsewhere or not at all, e.g. a slice that reads one table from a release shard holding more of the
    layer. A directory without an index reads every ``*.safetensors`` in it, and refuses a key two files hold.
    """

    def __init__(self, weights: str | Mapping[str, torch.Tensor]) -> None:
        self._handles: list[Any] = []
        self._by_key: dict[str, Any] = {}
        self._tensors: Mapping[str, torch.Tensor] | None = None
        if isinstance(weights, str):
            from safetensors import safe_open

            indexed = _indexed_files(weights)
            if indexed is not None:
                files = sorted(indexed)
            elif os.path.isdir(weights):
                files = sorted(os.path.join(weights, f) for f in os.listdir(weights) if f.endswith(".safetensors"))
            else:
                files = [weights]
            if not files:
                raise FileNotFoundError(f"no .safetensors under {weights}")
            try:
                for path in files:
                    handle = safe_open(path, "pt", device="cpu")
                    handle.__enter__()
                    self._handles.append(handle)
                    keys = handle.keys()
                    if indexed is not None:
                        held = set(keys)
                        missing = [key for key in indexed[path] if key not in held]
                        if missing:
                            raise ShardError(f"{len(missing)} keys {INDEX} assigns to {path} are not in it, e.g. "
                                             f"{missing[:3]}")
                        keys = indexed[path]
                    for key in keys:
                        if key in self._by_key:
                            raise ShardError(f"HF key {key!r} present in two safetensors files")
                        self._by_key[key] = handle
            except BaseException:
                self.close()
                raise
        else:
            self._tensors = weights

    def keys(self) -> list[str]:
        return sorted(self._by_key) if self._tensors is None else sorted(self._tensors)

    def shape(self, key: str) -> tuple[int, ...]:
        if self._tensors is not None:
            return tuple(self._tensors[key].shape)
        return tuple(self._by_key[key].get_slice(key).get_shape())

    def dtype(self, key: str) -> torch.dtype | str:
        """Read source encoding metadata without materializing tensor values."""
        if self._tensors is not None:
            return self._tensors[key].dtype
        return str(self._by_key[key].get_slice(key).get_dtype())

    def reader(self, key: str) -> Any:
        if self._tensors is not None:
            return self._tensors[key]
        return self._by_key[key].get_slice(key)

    def close(self) -> None:
        for handle in self._handles:
            handle.__exit__(None, None, None)
        self._handles = []


def _indexed_files(weights: str) -> dict[str, list[str]] | None:
    """The keys of each file ``model.safetensors.index.json`` names (file -> keys in index order), or None."""
    index = os.path.join(weights, INDEX)
    if not os.path.isdir(weights) or not os.path.isfile(index):
        return None
    with open(index) as f:
        weight_map = json.load(f)["weight_map"]
    files: dict[str, list[str]] = {}
    for key, name in weight_map.items():
        files.setdefault(os.path.join(weights, name), []).append(key)
    return files
