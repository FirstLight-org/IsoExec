"""Run-scoped Ray transport for veRL workers, including vLLM subprocesses."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

NAMESPACE = "isoexec-verl"


def log_receipt(event):
    print("[ISOEXEC-VERL-RECEIPT] " + json.dumps(event, sort_keys=True), flush=True)


class EvidenceCollector:
    def __init__(self, model=None):
        self._model = model
        self.schedules = {}
        self.acks = {}
        self.optimizer = []
        self.comparisons = []
        self.suspended = False
        self._scratch = None

    def model(self, path):
        if not self._model or self._model["path"] != path:
            raise ValueError(f"Worker checkpoint {path!r} differs from actor_rollout_ref.model.path")
        return self._model["source"], self._model["config"]

    def schedule(self, record):
        key = record["rank"], record["pid"]
        if self.schedules.setdefault(key, record) != record:
            raise ValueError(f"Training worker {key} changed its attention schedule")

    def get_schedules(self):
        return list(self.schedules.values())

    def acknowledge(self, ack):
        version = ack["version"]
        key = ack["replica_rank"], ack["dp_rank"], ack["rank"]
        previous = self.acks.setdefault(version, {}).setdefault(key, ack)
        if any(ack.get(field) != previous.get(field) for field in ("attention_schedule", "parameter_sha256")):
            raise ValueError(f"Conflicting weight acknowledgement for {key} at version {version}")

    def get_acks(self, version, replica=None):
        return [ack for key, ack in self.acks.get(version, {}).items()
                if replica is None or key[0] == replica]

    def receipt(self, event):
        if event["event"] == "optimizer_step":
            self.optimizer.append(event)
        elif event["event"] == "compare":
            self.comparisons.append(event)
            if event["first_bad_row"] is not None:
                log_receipt({"event": "mismatch", "version": event["version"], **self._comparison_summary()})
        elif event["event"] == "step_complete":
            self.acks.pop(event["weight_version"] - 1, None)
            self.optimizer.clear()

    def _comparison_summary(self):
        events = self.comparisons
        fields = ("key", "first_bad_row", "first_token", "trainer_u32", "engine_u32", "mismatch_count")
        return {
            "row_slices_compared": sum(e["rows"] for e in events),
            "engine_vocab": sorted({e["engine_vocab"] for e in events}),
            "mismatched_rows": sum(e["mismatched_rows"] for e in events),
            "max_abs_diff": max((e["max_abs_diff"] for e in events), default=None),
            "first_mismatch": next(({k: e[k] for k in fields} for e in events if e["first_bad_row"] is not None), None),
        }

    def updates(self):
        return self.optimizer

    def _rows_root(self):
        # Only qualification needs large FP32 arrays. Spill on the collector's node only.
        if self._scratch is None:
            self._scratch = TemporaryDirectory(prefix="isoexec-rows-")
        return Path(self._scratch.name)

    def publish(self, **kwargs):
        from .full_distribution import write_rows

        return write_rows(self._rows_root(), **kwargs)

    def read(self, **kwargs):
        from .full_distribution import read_rows

        return read_rows(self._rows_root(), **kwargs).copy()

    def finish_rows(self, version):
        from .trainer import verify_coverage

        result = verify_coverage(self._rows_root(), version, self.comparisons)
        result["comparison"] = self._comparison_summary()
        self.comparisons.clear()
        self._scratch.cleanup()
        self._scratch = None
        return result

    def suspend(self, value, version):
        self.suspended = value
        return self._scratch is not None and (self._rows_root() / "rows" / f"v{version}").exists()

    def is_suspended(self):
        return self.suspended


def collector_name():
    import ray

    return f"verl-{ray.get_runtime_context().get_job_id()}"


def start_collector(model):
    import ray

    actor = ray.remote(num_cpus=0, max_restarts=0, max_task_retries=0)(EvidenceCollector)
    return actor.options(name=collector_name(), namespace=NAMESPACE).remote(model)


@lru_cache(maxsize=1)
def _handle(name, pid):
    import ray

    # Spawned vLLM workers inherit the run ID but aren't necessarily Ray actors.
    if not ray.is_initialized():
        ray.init(address="auto", namespace=NAMESPACE)
    return ray.get_actor(name, namespace=NAMESPACE)


def collect(method, *args, actor_name=None, **kwargs):
    import ray

    handle = _handle(actor_name or collector_name(), os.getpid())
    return ray.get(getattr(handle, method).remote(*args, **kwargs), timeout=300)
