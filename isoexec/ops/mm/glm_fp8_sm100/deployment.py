"""The deployment declaration of the GLM FP8 ops and the schedules the policy gives for it (one place).

The planned production deployment: 8 nodes x 8 B200 on
InfiniBand; the engine runs TP 8 inside a node (one engine per node, EP 8), the trainer TP 4 and EP up to 64 with
exact routes. So the row-parallel projections (``mlp.down_proj``, ``self_attn.o_proj``) are declared ``d_max = 8``:
eight equal K segments, one per rank at TP 8, two per rank at TP 4, merged by the adjacent-pair tree at every TP
degree. Engine batching ``independent``. Segment lengths and
counts come from the numerical-schedule policy (``isoexec/ops/schedule_policy.py``, version
7.4, rule 3): no target batch is declared, so p is absent, G = 1 segment per shard, and a projection of K positions
is ``d_max`` equal segments merged by the adjacent-pair tree -- at every TP degree that divides ``d_max``, also TP = 1.
Routed and shared experts are local under EP (not K-sharded): one segment; nothing in their schedule depends on the
EP degree or on the owner of an expert.
"""
from dataclasses import dataclass, replace
import hashlib
import json

from isoexec.ops import schedule_policy

from .schedule import ProjectionSchedule

POLICY_VERSION = "7.4"
REDUCER = "mxchain32.e4m3_e4m3.ue8m0"
BLOCK = 128


@dataclass(frozen=True)
class Deployment:
    nodes: int = 8
    gpus_per_node: int = 8
    interconnect: str = "infiniband"
    ep_degrees: tuple = (1, 2, 4, 8, 16, 32, 64)
    d_max: int = 8                                   # largest TP degree of the divisible projections: engine TP 8, trainer TP 4
    divisible: tuple = ("mlp.down_proj", "self_attn.o_proj")     # dense MLP down and attention output projection
    batch: str = "independent"
    target_batch: object = None                      # none declared: scheduled for throughput (p absent, G = 1)

    @property
    def gpus(self):
        return self.nodes * self.gpus_per_node

    def with_d_max(self, d_max):
        return replace(self, d_max=d_max)

    def with_target_batch(self, target_batch):
        """This declaration under the target batch of a shared deployment declaration (None: none declared)."""
        return replace(self, target_batch=target_batch)

    def declaration(self):
        return {"nodes": self.nodes, "gpus_per_node": self.gpus_per_node, "interconnect": self.interconnect,
                "ep_degrees": list(self.ep_degrees), "d_max": self.d_max, "divisible": list(self.divisible),
                "batch": self.batch, "target_batch": self.target_batch, "policy": POLICY_VERSION, "reducer": REDUCER}


PRODUCTION = Deployment()


def policy():
    """The schedule policy, refused unless it is the version this declaration was written against."""
    if schedule_policy.VERSION != POLICY_VERSION:
        raise ValueError(f"schedule policy {schedule_policy.VERSION}, expected {POLICY_VERSION}")
    return schedule_policy


def is_divisible(deployment, name):
    """Whether the weight ``name`` (e.g. ``0.mlp.down_proj``; expert projections are local) is K-sharded."""
    return ".experts." not in name and "shared_experts" not in name and any(name.endswith(d) for d in deployment.divisible)


def shard_misfit(k, d_max):
    """Why K cannot be cut into ``d_max`` shards of whole 128-element scale groups (None when it can)."""
    if k % d_max or (k // d_max) % BLOCK:
        return f"K / d_max = {k}/{d_max} = {k / d_max:g} is not a multiple of {BLOCK}"
    return None


def projection_schedule(deployment, name, n, k, *, d_max=None):
    """The policy's schedule of one projection under the deployment (``d_max`` overrides the declared degree of a
    divisible projection; a projection that is not divisible has one shard)."""
    degree = (deployment.d_max if d_max is None else d_max) if is_divisible(deployment, name) else 1
    problem = shard_misfit(k, degree)
    if problem:
        raise ValueError(f"{name}: {problem}")
    rule = policy()
    # p: workers free for the segments of one output; None without a declared target batch
    segments = rule.reduce(k // degree, b=BLOCK, min_segment=None, p=rule.workers(148, None) if deployment.target_batch else None)
    if segments.merge != "tree" or segments.G != 1 or segments.S != k // degree:
        raise ValueError("unexpected policy result for a declared-throughput projection")
    key = json.dumps({**deployment.declaration(), "d_max": degree, "name_class": "divisible" if degree > 1 else "local",
                      "N": n, "K": k, "S": segments.S, "G": segments.G}, sort_keys=True)
    return ProjectionSchedule(k, n, segments.S, degree, hashlib.sha256(key.encode()).hexdigest()[:16])
