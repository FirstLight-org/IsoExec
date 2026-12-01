"""The deployment declaration of the GLM FP8 ops and the schedules the policy gives for it (one place).

The planned production deployment (SkyRL ``run_dapo_glm5p3_flash_fullft_sync_8node.sh``): 8 nodes x 8 B200 on
InfiniBand; the engine runs TP 8 inside a node (one engine per node, EP 8), the trainer TP 4 and EP up to 64 with
exact routes. So the row-parallel projections (``mlp.down_proj``, ``self_attn.o_proj``) are declared ``d_max = 8``:
eight equal K segments, one per rank at TP 8, two per rank at TP 4, merged by the adjacent-pair tree at every TP
degree. Engine batching ``independent``. Segment lengths and
counts come from the numerical-schedule policy (``isoexec/ops/schedule_policy.py``, version
7.4, rule 3). The target batch is the SHARED deployment declaration's (``models/glm5_3_flash/config.Deployment``:
128 concurrent requests per engine; ``shared_target_batch``, the one source of this policy input -- a model path
that reads a deployment file passes that file's value, ``with_target_batch``). It gives p; no reducer of these ops
registers a shortest segment (``min_segment`` absent), so G = 1 segment per shard whatever p is, and a projection of
K positions is ``d_max`` equal segments merged by the adjacent-pair tree -- at every TP degree that divides
``d_max``, also TP = 1. The target batch therefore changes no segment of a schedule; it is part of the declaration
and so of every schedule's manifest hash.
Routed and shared experts are local under EP (not K-sharded): one segment; nothing in their schedule depends on the
EP degree or on the owner of an expert.
"""
from dataclasses import dataclass, field, replace
import hashlib
import json

from isoexec.ops import schedule_policy

from .schedule import ProjectionSchedule

POLICY_VERSION = "7.4"
REDUCER = "mxchain32.e4m3_e4m3.ue8m0"
BLOCK = 128


def shared_target_batch():
    """The target batch the shared deployment declaration states by default (concurrent requests per engine)."""
    from isoexec.models.glm5_3_flash.config import Deployment as Shared

    return Shared.__dataclass_fields__["target_batch"].default


@dataclass(frozen=True)
class Deployment:
    nodes: int = 8
    gpus_per_node: int = 8
    interconnect: str = "infiniband"
    ep_degrees: tuple = (1, 2, 4, 8, 16, 32, 64)
    d_max: int = 8                                   # largest TP degree of the divisible projections: engine TP 8, trainer TP 4
    divisible: tuple = ("mlp.down_proj", "self_attn.o_proj")     # dense MLP down and attention output projection
    batch: str = "independent"
    target_batch: object = field(default_factory=shared_target_batch)   # the shared declaration's (None: none declared)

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
    # p: workers free for the segments of one output (None without a declared target batch; no occupancy is
    # measured for these reducers, so a declared batch gives the policy's p = 1). No shortest segment is registered
    # (min_segment None): G = 1 for every p.
    segments = rule.reduce(k // degree, b=BLOCK, min_segment=None, p=rule.workers(148, None) if deployment.target_batch else None)
    if segments.merge != "tree" or segments.G != 1 or segments.S != k // degree:
        raise ValueError("unexpected policy result for a declared-throughput projection")
    key = json.dumps({**deployment.declaration(), "d_max": degree, "name_class": "divisible" if degree > 1 else "local",
                      "N": n, "K": k, "S": segments.S, "G": segments.G}, sort_keys=True)
    return ProjectionSchedule(k, n, segments.S, degree, hashlib.sha256(key.encode()).hexdigest()[:16])


def expert_segments(deployment, hidden, inter):
    """Validate the packed MoE combine and derive the local gate/up and down K-segment counts."""
    rule = policy()
    combine = rule.selected()
    if combine != rule.Segments(1, None, "chain"):
        raise ValueError(f"GLM expert combine requires one ordered chain over selected coordinates, got {combine}")
    gate_up = projection_schedule(deployment, "mlp.experts.0.gate_proj", inter, hidden)
    down = projection_schedule(deployment, "mlp.experts.0.down_proj", hidden, inter)
    segments = (gate_up.local_segments(inter, hidden, 1), down.local_segments(hidden, inter, 1))
    if segments != (1, 1):
        raise ValueError(f"GLM checkpoint expert kernels require one K segment per projection, got {segments}")
    return segments
