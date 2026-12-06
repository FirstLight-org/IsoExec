"""Sharded on-disk storage for full-vocabulary FP32 logprob rows.

One row set is a directory::

    <dir>/index.json         {"vocab": V, "positions": N, "shards": [...], "complete": true}
    <dir>/shard-00000.npy    float32 [n0, V], response positions [0, n0)
    <dir>/shard-00001.npy    float32 [n1, V], positions [n0, n0 + n1)

Position p is the distribution that predicts response token p, read after prompt + response[:p].
Each shard entry records its position range, shape and SHA256. ``index.json`` is written last and
only by ``close()``, so a directory without it, or with ``complete`` false, is an incomplete
artifact and every reader refuses it.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

INDEX = "index.json"


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(chunk):
            digest.update(block)
    return digest.hexdigest()


class RowWriter:
    """Append rows in position order and publish the index on ``close()``."""

    def __init__(self, directory: Path, vocab: int, *, shard_rows: int = 256) -> None:
        if vocab <= 0 or shard_rows <= 0:
            raise ValueError("vocab and shard_rows must be positive")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.vocab = vocab
        self.shard_rows = shard_rows
        self._pending: list[np.ndarray] = []
        self._pending_rows = 0
        self._shards: list[dict] = []
        self._positions = 0
        self._closed = False

    def append(self, rows: np.ndarray) -> None:
        """Append ``[n, V]`` float32 rows for the next ``n`` positions. Rows are copied raw."""
        if self._closed:
            raise RuntimeError("writer is closed")
        rows = np.asarray(rows)
        if rows.ndim == 1:
            rows = rows[None, :]
        if rows.dtype != np.float32:
            raise TypeError(f"rows must be float32, got {rows.dtype}")
        if rows.ndim != 2 or rows.shape[1] != self.vocab:
            raise ValueError(f"rows must be [n, {self.vocab}], got {rows.shape}")
        offset = 0
        while offset < rows.shape[0]:
            count = min(self.shard_rows - self._pending_rows, rows.shape[0] - offset)
            self._pending.append(np.array(rows[offset:offset + count], copy=True))
            self._pending_rows += count
            offset += count
            if self._pending_rows == self.shard_rows:
                self._flush(self.shard_rows)

    def _flush(self, count: int) -> None:
        block = np.concatenate(self._pending, axis=0)
        head, tail = block[:count], block[count:]
        self._pending = [tail] if tail.shape[0] else []
        self._pending_rows = tail.shape[0]
        name = f"shard-{len(self._shards):05d}.npy"
        path = self.directory / name
        tmp = path.with_suffix(".npy.tmp")
        with tmp.open("wb") as stream:
            np.save(stream, head, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
        start = self._positions
        self._positions += head.shape[0]
        self._shards.append({"file": name, "start": start, "stop": self._positions,
                             "shape": list(head.shape), "dtype": "float32",
                             "bytes": path.stat().st_size, "sha256": sha256_file(path)})

    def close(self, *, extra: dict | None = None) -> dict:
        if self._closed:
            raise RuntimeError("writer is closed")
        if self._pending_rows:
            self._flush(self._pending_rows)
        index = {"vocab": self.vocab, "positions": self._positions, "shards": self._shards,
                 "complete": True, **(extra or {})}
        tmp = self.directory / (INDEX + ".tmp")
        tmp.write_text(json.dumps(index, indent=2))
        tmp.replace(self.directory / INDEX)
        self._closed = True
        return index


@dataclass(frozen=True)
class RowSet:
    directory: Path
    index: dict

    @property
    def vocab(self) -> int:
        return int(self.index["vocab"])

    @property
    def positions(self) -> int:
        return int(self.index["positions"])


def open_rows(directory: Path, *, verify_hashes: bool = True) -> RowSet:
    """Open a complete row set, checking contiguous coverage and (by default) every shard hash."""
    directory = Path(directory)
    path = directory / INDEX
    if not path.is_file():
        raise ValueError(f"{directory}: no {INDEX}; the row set is incomplete")
    index = json.loads(path.read_text())
    if index.get("complete") is not True:
        raise ValueError(f"{directory}: row set is marked incomplete")
    expected = 0
    for shard in index["shards"]:
        if shard["start"] != expected or shard["stop"] <= shard["start"]:
            raise ValueError(f"{directory}: shard {shard['file']} breaks contiguous coverage")
        if shard["shape"] != [shard["stop"] - shard["start"], index["vocab"]]:
            raise ValueError(f"{directory}: shard {shard['file']} shape {shard['shape']} is wrong")
        file = directory / shard["file"]
        if not file.is_file():
            raise ValueError(f"{directory}: missing {shard['file']}")
        if verify_hashes and sha256_file(file) != shard["sha256"]:
            raise ValueError(f"{directory}: hash mismatch in {shard['file']}")
        expected = shard["stop"]
    if expected != index["positions"]:
        raise ValueError(f"{directory}: shards cover {expected} positions, index says {index['positions']}")
    return RowSet(directory, index)


def iter_rows(rows: RowSet) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(start_position, float32 [n, V])`` per shard, memory-mapped."""
    for shard in rows.index["shards"]:
        array = np.load(rows.directory / shard["file"], mmap_mode="r", allow_pickle=False)
        if array.dtype != np.float32 or tuple(array.shape) != tuple(shard["shape"]):
            raise ValueError(f"{rows.directory}: {shard['file']} is {array.dtype}{array.shape}")
        yield shard["start"], array
