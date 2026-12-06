"""Identity, resource and timing receipts shared by the inference and scoring scripts."""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from typing import Self

PACKAGES = ("torch", "vllm", "megatron-core", "megatron-bridge", "transformer-engine",
            "transformers", "flash-attn-3", "isoexec", "numpy", "ray")


def versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def gpu_inventory() -> list[dict]:
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True,
                              check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    keys = ("index", "name", "uuid", "memory_total_mib", "driver")
    return [dict(zip(keys, (v.strip() for v in line.split(",")))) for line in text.splitlines() if line]


class GpuMemorySampler:
    """Poll nvidia-smi for this node's peak used memory per GPU (covers engine worker processes)."""

    def __init__(self, period: float = 2.0) -> None:
        self.period = period
        self.peak: dict[str, int] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                text = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True, check=True, timeout=10).stdout
                for line in text.splitlines():
                    index, used = (v.strip() for v in line.split(","))
                    self.peak[index] = max(self.peak.get(index, 0), int(used))
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
            self._stop.wait(self.period)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=15)


class Receipt:
    """Accumulate one process's receipt and write it atomically on every update."""

    def __init__(self, path: Path, **fields) -> None:
        self.path = Path(path)
        self.data: dict = {
            "status": "running", "started_at": time.time(), "host": socket.gethostname(),
            "platform": platform.platform(), "python": sys.version, "argv": sys.argv,
            "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
            "source": {"isoexec_sha": os.environ.get("ISOEXEC_SOURCE_SHA"),
                       "harness_sha": os.environ.get("HARNESS_SOURCE_SHA")},
            "versions": versions(), "gpus": gpu_inventory(), "stages": {}, **fields,
        }
        self.write()

    def write(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, default=str))
        tmp.replace(self.path)

    def update(self, **fields) -> None:
        self.data.update(fields)
        self.write()

    @contextmanager
    def stage(self, name: str):
        start = time.time()
        self.data["stages"][name] = {"started_at": start, "status": "running"}
        self.write()
        try:
            yield
        except BaseException as error:
            self.data["stages"][name].update(status="failed", error=repr(error), seconds=time.time() - start)
            self.write()
            raise
        self.data["stages"][name].update(status="ok", seconds=time.time() - start)
        self.write()

    def finish(self, status: str, **fields) -> None:
        self.data.update(status=status, finished_at=time.time(), **fields)
        self.write()


def classify(error: BaseException) -> str:
    """Classify the available exception chain; unknown remote causes stay runtime_error."""
    pending = [error]
    seen: set[int] = set()
    errors: list[BaseException] = []
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        errors.append(item)
        if item.__cause__ is not None:
            pending.append(item.__cause__)
        elif not item.__suppress_context__ and item.__context__ is not None:
            pending.append(item.__context__)
        if isinstance(item, BaseExceptionGroup):
            pending.extend(item.exceptions)

    text = "\n".join(f"{type(item).__name__}: {item}" for item in errors).lower()
    if (any(isinstance(item, MemoryError) or type(item).__name__ == "OutOfMemoryError"
            for item in errors)
            or "out of memory" in text
            or "no available memory for the cache blocks" in text
            or "larger than the available kv cache memory" in text):
        return "oom"
    if (any(isinstance(item, (TimeoutError, subprocess.TimeoutExpired)) for item in errors)
            or "timed out" in text):
        return "timeout"
    return "runtime_error"
