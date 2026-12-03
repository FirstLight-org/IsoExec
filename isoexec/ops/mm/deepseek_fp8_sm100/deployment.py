"""The deployment declaration of DeepSeek-V4.1's dense FP8 projections and the schedules the policy gives for it.

The release's deployment: the engine and the trainer shard attention by TP over at most ``TP_LEAVES = 8`` ranks
(``attention/deepseek_v41_cache_sm100/spec.py``); ``attn.wo_b`` is the one K-sharded (row-parallel) dense projection,
declared ``d_max = 8``: eight equal K segments of 1024, one per rank at TP 8, 8 / t per rank at TP t, merged by the
adjacent-pair FP32 tree at every TP degree that divides 8, also TP 1 (the GLM ``o_proj`` program). Every other dense
projection (fused ``wq_a | wkv``, ``wq_b``, the indexer's ``wq_b``, the shared expert, Engram ``wkv``) is replicated or
N-sharded, so its K is local: one shard. The release declares no target batch, so p is absent and rule 3 of the
numerical-schedule policy (``isoexec/ops/schedule_policy.py``, version 7.4) gives G = 1 segment per shard: one chain
over K at every M. Nothing here depends on M: tiles, swap-AB and clusters only change which CTA owns which outputs.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json

from isoexec.ops import schedule_policy
from isoexec.ops.quant.deepseek_v41_native.spec import REDUCER_FP8

POLICY_VERSION = "7.4"
REDUCER = REDUCER_FP8
BLOCK = 128                      # exact block b: whole 128-K blocks (one packed UE8M0 word per row)
TP_LEAVES = 8                    # == attention/deepseek_v41_cache_sm100/spec.py TP_LEAVES (checked by the tests)


@dataclass(frozen=True)
class Deployment:
    d_max: int = TP_LEAVES                   # largest TP degree of the K-sharded projections
    divisible: tuple = ("attn.wo_b",)        # the row-parallel dense projection
    batch: str = "independent"
    target_batch: object = None              # none declared: scheduled for throughput (p absent, G = 1)

    def with_target_batch(self, target_batch):
        return replace(self, target_batch=target_batch)

    def declaration(self):
        return {"d_max": self.d_max, "divisible": list(self.divisible), "batch": self.batch,
                "target_batch": self.target_batch, "policy": POLICY_VERSION, "reducer": REDUCER}


RELEASE = Deployment()


@dataclass(frozen=True)
class ProjectionSchedule:
    """One projection's schedule: K, N, the segment length S, the declared shard count and the declaration hash."""
    k: int
    n: int
    segment_length: int
    max_tp: int
    manifest_hash: str

    @property
    def segments(self) -> int:
        """Segments of the whole K (all shards): what one launch evaluates at TP 1."""
        return self.k // self.segment_length

    def local_segments(self, tp_degree: int) -> int:
        """Segments a rank evaluates at TP ``tp_degree`` (its FP32 root then joins the cross-rank tree)."""
        if type(tp_degree) is not int or tp_degree < 1 or self.max_tp % tp_degree:
            raise ValueError(f"TP {tp_degree} does not own aligned subtrees of {self.max_tp} shards")
        return self.segments // tp_degree


def policy():
    """The schedule policy, refused unless it is the version this declaration was written against."""
    if schedule_policy.VERSION != POLICY_VERSION:
        raise ValueError(f"schedule policy {schedule_policy.VERSION}, expected {POLICY_VERSION}")
    return schedule_policy


def is_divisible(deployment: Deployment, name: str) -> bool:
    """Whether the weight ``name`` (e.g. ``layers.3.attn.wo_b``) is K-sharded under the deployment."""
    return any(name == d or name.endswith("." + d) for d in deployment.divisible)


def projection_schedule(deployment: Deployment, name: str, n: int, k: int) -> ProjectionSchedule:
    """The policy's schedule of one projection: rule 3 over each of its shards (whole 128-K blocks), G = 1 without a
    declared target batch, then the adjacent-pair tree over the ``d_max`` shards."""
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
