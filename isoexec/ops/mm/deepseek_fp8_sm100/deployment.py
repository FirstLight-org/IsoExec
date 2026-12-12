"""Deployment declaration of V4.1's dense FP8 projections and their Policy 7.4 schedules: ``attn.wo_b`` is K-sharded
into ``d_max = 8`` segments merged by the FP32 pair tree; every other projection is one chain over local K (G = 1)."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json

from isoexec.ops import schedule_policy
from isoexec.ops.quant.deepseek_v41_native.spec import REDUCER_FP8

POLICY_VERSION = "7.4"
REDUCER = REDUCER_FP8
BLOCK = 128                      # one packed UE8M0 word per row
TP_LEAVES = 8                    # == attention/deepseek_v41_cache_sm100/spec.py TP_LEAVES


@dataclass(frozen=True)
class Deployment:
    d_max: int = TP_LEAVES
    divisible: tuple = ("attn.wo_b",)        # the row-parallel dense projection
    batch: str = "independent"
    target_batch: object = None              # p absent: G = 1

    def with_target_batch(self, target_batch):
        return replace(self, target_batch=target_batch)

    def declaration(self):
        return {"d_max": self.d_max, "divisible": list(self.divisible), "batch": self.batch,
                "target_batch": self.target_batch, "policy": POLICY_VERSION, "reducer": REDUCER}


RELEASE = Deployment()


@dataclass(frozen=True)
class ProjectionSchedule:
    k: int
    n: int
    segment_length: int
    max_tp: int
    manifest_hash: str

    @property
    def segments(self) -> int:
        return self.k // self.segment_length

    def local_segments(self, tp_degree: int) -> int:
        if type(tp_degree) is not int or tp_degree < 1 or self.max_tp % tp_degree:
            raise ValueError(f"TP {tp_degree} does not own aligned subtrees of {self.max_tp} shards")
        return self.segments // tp_degree


def policy():
    if schedule_policy.VERSION != POLICY_VERSION:
        raise ValueError(f"schedule policy {schedule_policy.VERSION}, expected {POLICY_VERSION}")
    return schedule_policy


def is_divisible(deployment: Deployment, name: str) -> bool:
    return any(name == d or name.endswith("." + d) for d in deployment.divisible)


def projection_schedule(deployment: Deployment, name: str, n: int, k: int) -> ProjectionSchedule:
    """Rule 3 over each shard (whole 128-K blocks, G = 1), then the adjacent-pair tree over the ``d_max`` shards."""
    degree = deployment.d_max if is_divisible(deployment, name) else 1
    if k % degree or (k // degree) % BLOCK:
        raise ValueError(f"{name}: K / d_max = {k}/{degree} is not whole {BLOCK}-K blocks")
    rule = policy()
    if deployment.target_batch is not None:
        raise NotImplementedError("a declared target batch needs the reducer's occupancy and min_segment on SM100")
    seg = rule.reduce(k // degree, b=BLOCK, min_segment=None, p=None)
    if seg.merge != "tree" or seg.G != 1 or seg.S != k // degree:
        raise ValueError("unexpected policy result for a declared-throughput projection")
    key = json.dumps({**deployment.declaration(), "d_max": degree, "name_class": "divisible" if degree > 1 else "local",
                      "N": n, "K": k, "S": seg.S, "G": seg.G}, sort_keys=True)
    return ProjectionSchedule(k, n, seg.S, degree, hashlib.sha256(key.encode()).hexdigest()[:16])
