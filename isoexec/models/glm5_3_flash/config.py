"""GLM-5.3-Flash geometry, the deployment declaration and the program identity.

One deployment file (JSON) describes a run -- single node or 8 nodes x 8 B200 -- and is the only thing that differs
between them. It has an engine placement, a trainer placement and a shared part. The numerical schedule depends on
the model shape and on the shared part (the FP8 kernel's ``d_max``, the target batch), never on either placement or
on the ranks a process happens to see, so a slice run executes the 8-node segments and produces the 8-node schedule
digest for its layers, on both sides.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

LAYER_KDA = "linear_attention"
LAYER_SPARSE = "deepseek_sparse_attention"
TP_DEGREES = (1, 2, 4, 8)          #: attention heads split over TP ranks (64 / tp heads per rank)
LATENT_CACHES = ("bf16", "fp8")
PROJECTIONS = ("bf16_master", "fp8_checkpoint")


class GlmConfigError(ValueError):
    """A configuration this package refuses, by name."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code


@dataclass(frozen=True)
class GlmGeometry:
    hidden: int
    layers: tuple[str, ...]
    heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    index_kpool: int
    rms_norm_eps: float
    n_routed_experts: int
    num_experts_per_tok: int
    hc_mult: int
    vocab_size: int
    mlp_layers: tuple[str, ...] = ()            #: "dense" | "sparse" (MoE) per layer
    hc_eps: float = 1e-6
    hc_sinkhorn_iters: int = 20
    linear_num_heads: int = 64
    linear_head_dim: int = 128
    linear_gate_lower_bound: float = -5.0
    linear_conv_kernel: int = 4
    swiglu_limit: float = 10.0
    routed_scaling_factor: float = 2.5
    intermediate_size: int = 0                  #: dense MLP width (0: not stated by the config)
    moe_intermediate_size: int = 0              #: expert width
    #: a reduced-depth checkpoint (root ``isoexec_subset``, the FL convention of ``deepseek_v4_1_flash``): the
    #: released layer each row was taken from, ascending; () = every row is its own layer. ``renamed`` layout: the
    #: checkpoint keeps the released keys (``layers.{source}``) and the weight conversion maps them to rows.
    sources: tuple[int, ...] = ()
    layout: str = "renamed"
    checkpoint_fp8: bool = True

    @property
    def sparse_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.layers) if kind == LAYER_SPARSE)

    def source(self, row: int) -> int:
        """The released checkpoint's layer id of row ``row``."""
        return self.sources[row] if self.sources else row

    def checkpoint_layer(self, row: int) -> int:
        """The layer id under which THIS checkpoint stores row ``row``'s tensors (``layers.{id}.*``)."""
        return self.source(row) if self.layout == "renamed" else row


def geometry(raw: dict) -> GlmGeometry:
    """From a parsed ``config.json`` (the root or its ``text_config``)."""
    c = raw.get("text_config", raw)
    lin = c.get("linear_attn_config", {})
    quantization = raw.get("quantization_config") or {}
    if quantization and quantization.get("quant_method") != "fp8":
        raise GlmConfigError("GLM_CHECKPOINT_DTYPE", f"unsupported quantization {quantization.get('quant_method')!r}")
    # Text-only geometry from the older release omits the outer checkpoint metadata.
    checkpoint_fp8 = bool(quantization) or "text_config" not in raw
    g = GlmGeometry(
        hidden=c["hidden_size"], layers=tuple(c["layer_types"]), heads=c["num_attention_heads"],
        q_lora_rank=c["q_lora_rank"], kv_lora_rank=c["kv_lora_rank"], qk_nope_head_dim=c["qk_nope_head_dim"],
        qk_rope_head_dim=c.get("qk_rope_head_dim", 0), v_head_dim=c["v_head_dim"], index_n_heads=c["index_n_heads"],
        index_head_dim=c["index_head_dim"], index_topk=c["index_topk"], index_kpool=c["index_kpool"],
        rms_norm_eps=c["rms_norm_eps"], n_routed_experts=c["n_routed_experts"],
        num_experts_per_tok=c["num_experts_per_tok"], hc_mult=c.get("hc_mult", 1), vocab_size=c["vocab_size"],
        mlp_layers=tuple(c.get("mlp_layer_types", ())), hc_eps=c.get("hc_eps", 1e-6),
        hc_sinkhorn_iters=c.get("hc_sinkhorn_iters", 20), linear_num_heads=lin.get("num_heads", 64),
        linear_head_dim=lin.get("head_dim", 128), linear_gate_lower_bound=lin.get("gate_lower_bound", -5.0),
        linear_conv_kernel=lin.get("short_conv_kernel_size", 4), swiglu_limit=c.get("swiglu_limit", 10.0),
        routed_scaling_factor=c.get("routed_scaling_factor", 2.5),
        intermediate_size=c.get("intermediate_size", 0), moe_intermediate_size=c.get("moe_intermediate_size", 0),
        checkpoint_fp8=checkpoint_fp8,
        **_subset(raw.get("isoexec_subset"), len(c["layer_types"])))
    validate(g)
    return g


_SUBSET_FIELDS = {"layer_sources", "layout", "source"}


def _subset(subset, rows: int) -> dict:
    """``isoexec_subset`` of a reduced-depth checkpoint -> the geometry's ``sources`` / ``layout`` (named refusals)."""
    if subset is None:
        return {}
    subset = dict(subset)
    unknown = sorted(set(subset) - _SUBSET_FIELDS)
    if unknown:
        raise GlmConfigError("GLM_SUBSET", f"isoexec_subset has unknown fields {unknown}")
    sources = tuple(int(i) for i in subset.get("layer_sources", ()))
    if len(sources) != rows or list(sources) != sorted(set(sources)) or (sources and sources[0] < 0):
        raise GlmConfigError("GLM_SUBSET", f"isoexec_subset.layer_sources {list(sources)} must name one ascending "
                                           f"released layer per row ({rows} rows)")
    layout = subset.get("layout", "renamed")
    if layout not in ("renamed", "physical"):
        raise GlmConfigError("GLM_SUBSET", f"isoexec_subset.layout must be 'renamed' or 'physical', got {layout!r}")
    return {"sources": sources, "layout": layout}


def validate(g: GlmGeometry) -> None:
    from isoexec.ops.attention.glm_kpool_sm100 import spec

    want = dict(heads=spec.H, kv_lora_rank=spec.D_LAT, qk_nope_head_dim=spec.D_HEAD, v_head_dim=spec.D_HEAD,
                qk_rope_head_dim=0, index_n_heads=spec.H_IDX, index_head_dim=spec.D_IDX, index_topk=spec.TOPK,
                index_kpool=spec.POOL)
    for name, value in want.items():
        if getattr(g, name) != value:
            raise GlmConfigError("GLM_GEOMETRY", f"{name} = {getattr(g, name)}; the SM100 kernels are built for {value}")
    body = dict(hc_mult=4, linear_head_dim=128, linear_conv_kernel=4, swiglu_limit=10.0, routed_scaling_factor=2.5)
    for name, value in body.items():
        if getattr(g, name) != value:
            raise GlmConfigError("GLM_GEOMETRY", f"{name} = {getattr(g, name)}; the layer bodies are built for {value}")
    if g.mlp_layers and (len(g.mlp_layers) != len(g.layers) or set(g.mlp_layers) - {"dense", "sparse"}):
        raise GlmConfigError("GLM_LAYER_TYPE", f"mlp_layer_types {sorted(set(g.mlp_layers))} / {len(g.mlp_layers)} layers")
    unknown = sorted(set(g.layers) - {LAYER_KDA, LAYER_SPARSE})
    if unknown:
        raise GlmConfigError("GLM_LAYER_TYPE", f"unknown layer types {unknown}")


@dataclass(frozen=True)
class EnginePlacement:
    """Where the rollout engines run (placement: never part of the identity). ``count`` engines, ``per_node`` of them
    using each node. Each engine spans an equal number of hosts with whole TP groups on each.
    With expert parallelism, all TP and DP ranks of one engine own the experts together."""
    count: int = 1
    per_node: int = 1
    tp: int = 1
    ep: int = 1
    dp: int = 1
    sequence_parallel: bool = False

    side = "engine"


@dataclass(frozen=True)
class TrainerPlacement:
    """Where the trainer runs (placement: never part of the identity): ``tp * dp`` ranks = every GPU of the
    deployment; the EP group is ``ep / tp`` whole TP groups (EP 64 x ETP 1 over TP 4 x DP 16 on 8 x 8), whole experts
    per rank (``etp = 1``)."""
    tp: int = 1
    ep: int = 1
    dp: int = 1
    etp: int = 1
    sequence_parallel: bool = False

    side = "trainer"


#: The SHARED part of a declaration: what a trainer and an engine must agree on. ``config.program_identity`` covers
#: these (with the model and the generated schedules) and nothing of the two placements.
SHARED_FIELDS = ("target_batch", "latent_cache", "pooled_keys", "projection")
_SIDES = {"engine": EnginePlacement, "trainer": TrainerPlacement}
_OLD_KEYS = ("tp", "ep", "dp", "tp_max", "ep_max")


@dataclass(frozen=True)
class Deployment:
    """What a run declares, in three parts.

    * ``engine`` / ``trainer``: each side's own placement (TP, EP, DP, sequence parallel; engine count). An engine at
      TP 8 / EP 8 beside a trainer at TP 4 / EP 64 is one declaration.
    * shared (``SHARED_FIELDS``): the policy inputs -- ``target_batch`` (concurrent requests per engine) and the
      row-parallel degree ``d_max``, which is NOT a field: it is read from the FP8 kernel's declaration
      (``kernel_lane_declaration()["d_max"]``) -- the latent cache, the pooled keys and the projection binding.
    * run switches (``prefix_caching`` ... ``rendezvous_timeout_s``): neither placement nor identity. Three of them
      bound the rows of one kernel launch -- ``max_num_batched_tokens`` and ``max_num_seqs`` on the engine,
      ``trainer_max_tokens`` on the trainer -- and so the row range the prebuilt store must cover
      (``prebuilt_sweep.bounds``).

    File form: ``{"name", "nodes", "gpus_per_node", "engine": {...}, "trainer": {...}, "shared": {...}, switches}``."""
    name: str = "single-card"
    nodes: int = 1
    gpus_per_node: int = 1
    engine: EnginePlacement = EnginePlacement()
    trainer: TrainerPlacement = TrainerPlacement()
    target_batch: int | None = 128    #: concurrent requests per engine the schedules are declared for (policy input)
    latent_cache: str = "bf16"        #: both SkyRL recipes set kv_cache_dtype=bfloat16; "fp8" is the switch
    pooled_keys: str = "bf16"         #: indexer pooled keys as the region declares; switch point for an FP8 selector
    projection: str = "fp8_checkpoint"
    kda_state_cache: str | None = None   #: engine KDA storage (``kda_state_cache``); None: the deployment's default
    prefix_caching: bool = True
    chunked_prefill: bool = True
    cuda_graphs: bool = True
    piecewise_graphs: bool = False
    max_num_batched_tokens: int = 8192   #: engine: tokens of one step (the prefill chunk)
    max_num_seqs: int = 512              #: engine: seats (rows of a decode step; the recipe's 512)
    trainer_max_tokens: int = 8192       #: trainer: tokens of one microbatch (the rows of one launch)
    rendezvous_timeout_s: int = 120
    extra: dict = field(default_factory=dict)

    @staticmethod
    def parse(raw: dict) -> "Deployment":
        old = [k for k in _OLD_KEYS if k in raw]
        if old:
            raise GlmConfigError("GLM_DEPLOYMENT_FORMAT", f"top-level {old}: the declaration is split -- 'engine' and "
                                 f"'trainer' each declare tp / ep / dp, and d_max is the FP8 kernel's")
        raw = dict(raw)
        kw = {}
        for side, cls in _SIDES.items():
            given = raw.pop(side, {})
            unknown = sorted(set(given) - set(cls.__dataclass_fields__))
            if unknown:
                raise GlmConfigError("GLM_DEPLOYMENT_FORMAT", f"{side}: unknown keys {unknown}")
            kw[side] = cls(**given)
        shared = raw.pop("shared", {})
        unknown = sorted(set(shared) - set(SHARED_FIELDS))
        if unknown:
            raise GlmConfigError("GLM_DEPLOYMENT_FORMAT", f"shared: unknown keys {unknown} (shared part: {SHARED_FIELDS})")
        misplaced = sorted(set(raw) & set(SHARED_FIELDS))
        if misplaced:
            raise GlmConfigError("GLM_DEPLOYMENT_FORMAT", f"{misplaced} belong to the 'shared' part")
        known = set(Deployment.__dataclass_fields__) - {"engine", "trainer", "extra", *SHARED_FIELDS}
        extra = {k: v for k, v in raw.items() if k not in known}
        return Deployment(**{k: v for k, v in raw.items() if k in known}, **kw, **shared, extra=extra)

    @staticmethod
    def load(path) -> "Deployment":
        return Deployment.parse(json.loads(Path(path).read_text()))

    @property
    def ranks(self) -> int:
        return self.nodes * self.gpus_per_node

    @property
    def engine_hosts(self) -> int:
        """Host count per engine of an admitted deployment with even placement."""
        return self.nodes * self.engine.per_node // self.engine.count

    def side(self, side: str):
        """The placement of ``"engine"`` or ``"trainer"``."""
        if side not in _SIDES:
            raise GlmConfigError("GLM_DEPLOYMENT_SIDE", f"{side!r}; one of {tuple(_SIDES)}")
        return getattr(self, side)

    def shared(self) -> dict:
        """The shared part as it enters the identity: the declared policy inputs and bindings."""
        return {name: getattr(self, name) for name in SHARED_FIELDS} | {"d_max": kernel_lane_declaration()["d_max"]}


#: Environment variable naming the deployment file (JSON) of this process; unset: ``Deployment()`` (TP 1 / EP 1 on
#: both sides). The runtimes construct the model from the HF config alone, so the declaration reaches both this way.
DEPLOYMENT_ENV = "ISOEXEC_GLM53_DEPLOYMENT"


def deployment_from_env(geom: GlmGeometry | None = None) -> Deployment:
    import os

    path = os.environ.get(DEPLOYMENT_ENV, "").strip()
    if path:
        return Deployment.load(path)
    return Deployment(projection="bf16_master") if geom is not None and not geom.checkpoint_fp8 else Deployment()


def expert_ownership(experts: int, ep: int) -> tuple[tuple[int, int], ...]:
    """Contiguous expert ranges ``[lo, hi)`` per EP rank: the FP8 kernel's ``ep.contiguous_map`` (expert e is owned
    by rank ``floor(e * ep / experts)``), the ONE ownership map of both sides. Sizes differ by at most one (288
    experts over 64 ranks: 5, 4, 5, 4, ...; over 8 ranks: 36 each). Ownership is placement: an expert's arithmetic
    does not depend on the rank that holds it; an engine at EP 8 and a trainer at EP 64 own different ranges, so
    expert tensors are named by their GLOBAL id wherever they cross ranks or sides."""
    if not 1 <= ep <= experts:
        raise GlmConfigError("GLM_EP_DEGREE", f"ep = {ep} for {experts} experts")
    from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map

    emap = contiguous_map(experts, ep)
    out = []
    for rank in range(ep):
        ids = [e for e in emap.local_experts(rank) if e < experts]          # without the shared expert's id
        if ids != list(range(ids[0], ids[-1] + 1)):
            raise GlmConfigError("GLM_EP_DEGREE", f"rank {rank} of {ep}: ownership {ids[:6]} is not one range")
        out.append((ids[0], ids[-1] + 1))
    return tuple(out)


def _admit_tp(g: GlmGeometry, d: Deployment, side: str, tp: int, declared: dict) -> None:
    if tp not in TP_DEGREES:
        raise GlmConfigError("GLM_TP_DEGREE", f"{side} tp = {tp}; admitted: {TP_DEGREES} (heads per rank 64 / tp)")
    if tp > d.gpus_per_node:
        raise GlmConfigError("GLM_TP_ACROSS_NODES", f"{side} tp = {tp} > {d.gpus_per_node} GPUs per node: a TP group "
                             f"stays inside a host")
    if tp > declared["d_max"]:
        raise GlmConfigError("GLM_TP_ABOVE_PROJECTION_SCHEDULE",
                             f"{side} tp = {tp}, but the FP8 projection schedule of the FP8 kernel package "
                             f"(ops/mm/glm_fp8_sm100/deployment.PRODUCTION) is declared for d_max = {declared['d_max']}: "
                             f"its divisible projections {declared['divisible']} have no K-shard schedule at this degree")
    if declared["d_max"] % tp:
        raise GlmConfigError("GLM_TP_DEGREE", f"{side} tp = {tp} does not divide the declared d_max = {declared['d_max']}")


def admit_engine(g: GlmGeometry, d: Deployment, declared: dict | None = None) -> None:
    e = d.engine
    _admit_tp(g, d, "engine", e.tp, declared or kernel_lane_declaration())
    expert_ownership(g.n_routed_experts, e.ep)
    if e.ep not in (1, e.tp * e.dp):
        raise GlmConfigError("GLM_ENGINE_EP_GROUP", f"engine ep = {e.ep} at tp = {e.tp}, dp = {e.dp}: "
                             "vLLM's expert group covers all TP x DP ranks of this engine")
    if e.sequence_parallel:
        raise GlmConfigError("GLM_ENGINE_SP", "an engine has no sequence-parallel form")
    if min(d.nodes, e.count, e.per_node, e.dp) < 1 or d.nodes * e.per_node % e.count or e.per_node > e.count:
        raise GlmConfigError("GLM_ENGINE_COUNT", f"{e.count} engines, {e.per_node} per node, on {d.nodes} nodes")
    hosts = d.engine_hosts
    if e.dp % hosts or e.per_node * e.tp * (e.dp // hosts) > d.gpus_per_node:
        raise GlmConfigError("GLM_ENGINE_FIT", f"{e.per_node} engines per node, each with {e.dp} TP{e.tp} "
                             f"replicas on {hosts} hosts of {d.gpus_per_node} GPUs")


def admit_trainer(g: GlmGeometry, d: Deployment, declared: dict | None = None) -> None:
    t = d.trainer
    _admit_tp(g, d, "trainer", t.tp, declared or kernel_lane_declaration())
    expert_ownership(g.n_routed_experts, t.ep)
    if t.etp != 1:
        raise GlmConfigError("GLM_TRAINER_ETP", f"trainer etp = {t.etp}: a rank holds whole experts (etp = 1)")
    if t.dp < 1 or t.tp * t.dp != d.ranks:
        raise GlmConfigError("GLM_TRAINER_RANKS", f"trainer tp {t.tp} x dp {t.dp} != {d.ranks} ranks "
                             f"({d.nodes} x {d.gpus_per_node}; no pipeline or context parallelism)")
    if t.ep > 1 and (t.ep % t.tp or d.ranks % t.ep):
        raise GlmConfigError("GLM_TRAINER_EP_GROUP", f"trainer ep = {t.ep} at tp = {t.tp} on {d.ranks} ranks: the EP "
                             f"group is whole TP groups (ep a multiple of tp) and the ranks split into EP groups")
    if t.sequence_parallel:
        admit_trainer_sp(g, d)


def admit_trainer_sp(g: GlmGeometry, d: Deployment) -> None:
    """Where the hosted layers serve the trainer's sequence parallelism (``layers.GlmBlock(sp=True)``): the residual
    streams hold each TP rank's token chunk, mHC and the norms run on it, the attention and the dense MLP gather the
    normed rows and keep their own rows of the TP reduction, and the MoE's home rows are the chunk. It needs

    * TP > 1 (the chunks are over the TP group);
    * the BF16 checkpoint lane (``bf16.Bf16CheckpointProjections``: its row-parallel sites have the scattered form of
      the same tree; the FP8 lane's ``tp_merge`` has none);
    * EP > 1 (a multiple of TP, ``GLM_TRAINER_EP_GROUP``): the experts, the router and the shared expert then sum
      every rank's rows through the EP exchange and the per-step EP sum; at EP 1 they would see one chunk."""
    t = d.trainer
    if t.tp < 2:
        raise GlmConfigError("GLM_TRAINER_SP", f"trainer sequence_parallel at tp = {t.tp}: the token chunks are over "
                             f"a TP group of at least two ranks")
    if g.checkpoint_fp8 or d.projection != "bf16_master":
        raise GlmConfigError("GLM_TRAINER_SP", f"trainer sequence_parallel with projection {d.projection!r} on "
                             f"{'an FP8' if g.checkpoint_fp8 else 'a BF16'} checkpoint: only the BF16 checkpoint lane "
                             f"(bf16_master) has the scattered row-parallel tree")
    if t.ep < 2:
        raise GlmConfigError("GLM_TRAINER_SP", f"trainer sequence_parallel at ep = {t.ep}: the MoE layers need EP > 1 "
                             f"(the EP exchange sums every rank's rows into the experts, the router and the shared "
                             f"expert)")


KDA_STATE_CACHES = ("token_paged", "mamba_align")


def kda_state_cache(g: GlmGeometry, d: Deployment) -> str:
    """Where an engine keeps each request's KDA state. Both forms execute the same recurrence.

    ``mamba_align``: vLLM's native Mamba manager owns one live record per request and layer, plus the
    aligned prompt checkpoints prefix caching can reuse (evictable, never reserved for a running request).
    ``token_paged``: a complete record in every 64-token block. The default is ``mamba_align`` wherever it is
    served (the BF16 release with a BF16 latent prefix cache), else ``token_paged``."""
    if d.kda_state_cache is not None:
        return d.kda_state_cache
    return "mamba_align" if not g.checkpoint_fp8 and d.latent_cache == "bf16" and d.prefix_caching else "token_paged"


def admit(g: GlmGeometry, d: Deployment) -> None:
    """Refuse, by name, a deployment this package does not execute: the shared part, then each side's placement."""
    if d.kda_state_cache not in (None, *KDA_STATE_CACHES):
        raise GlmConfigError("GLM_KDA_CACHE", f"unknown KDA storage {d.kda_state_cache!r}; one of {KDA_STATE_CACHES}")
    if d.kda_state_cache == "mamba_align" and (g.checkpoint_fp8 or d.latent_cache != "bf16" or not d.prefix_caching):
        raise GlmConfigError("GLM_KDA_CACHE", "mamba_align requires the BF16 release and BF16 prefix caching")
    if d.latent_cache not in LATENT_CACHES:
        raise GlmConfigError("GLM_LATENT_CACHE", f"{d.latent_cache!r}; one of {LATENT_CACHES}")
    if d.pooled_keys != "bf16":
        raise GlmConfigError("GLM_POOLED_KEYS", f"{d.pooled_keys!r}: only the bf16 pooled-key selector is implemented")
    if d.projection not in PROJECTIONS:
        raise GlmConfigError("GLM_PROJECTION", f"{d.projection!r}; one of {PROJECTIONS}")
    if not g.checkpoint_fp8 and d.projection == "fp8_checkpoint":
        raise GlmConfigError("GLM_CHECKPOINT_DTYPE", "FP8 projection requires an FP8 checkpoint; this release is BF16")
    if d.target_batch is not None and (type(d.target_batch) is not int or d.target_batch < 1):
        raise GlmConfigError("GLM_TARGET_BATCH", f"{d.target_batch!r}: concurrent requests per engine, or null")
    declared = kernel_lane_declaration()
    admit_engine(g, d, declared)
    admit_trainer(g, d, declared)
    parallel = max(d.engine.tp, d.engine.ep, d.trainer.tp, d.trainer.ep) > 1
    if g.checkpoint_fp8 and parallel and d.projection != "fp8_checkpoint":
        raise GlmConfigError("GLM_PROJECTION_PARALLEL", f"projection {d.projection!r} runs at TP 1 / EP 1 only: the K "
                             f"shards and the EP exchange are the fp8_checkpoint kernels'")


def kernel_lane_deployment(d: "Deployment | None" = None):
    """The FP8 projection / MoE lane's deployment declaration (their ``deployment.PRODUCTION``) under the target batch
    of the shared declaration ``d`` (None: the shared declaration's default, which is what ``PRODUCTION`` states).
    One source for the target batch: the shared part of the deployment file."""
    from isoexec.ops.mm.glm_fp8_sm100 import deployment as dep

    return dep.PRODUCTION if d is None else dep.PRODUCTION.with_target_batch(d.target_batch)


def kernel_lane_declaration(d: "Deployment | None" = None) -> dict:
    """What the FP8 projection / MoE lane declares its schedules for, verbatim (``kernel_lane_deployment``)."""
    return kernel_lane_deployment(d).declaration()


def projection_identity(g: GlmGeometry, d: Deployment) -> dict:
    """The model identity includes the FP8 kernel declaration and its maximum tensor-parallel degree. Under
    ``fp8_checkpoint`` it also includes the schedule hashes of the projection classes whose shape the geometry fixes (the divisible
    attention output projection, a local projection) and the MoE expert program's segment counts."""
    out = {"declaration": kernel_lane_declaration(d)}
    if not g.checkpoint_fp8 and d.projection == "bf16_master":
        from isoexec.ops.mm.mm_sm100 import segments

        from isoexec.ops.residual.mhc_sm100 import policy_split

        out["bf16_mhc_split"] = policy_split.declaration(g.hidden, segments.Region(24, d.target_batch))
        out["bf16_gemm"] = {**segments.schedule_inputs(), "target_batch": d.target_batch,
                            "row_parallel": "policy_segtree", "d_max": out["declaration"]["d_max"]}
        out["bf16_expert_combine"] = "bf16_down_fp32_weighted_ascending_shared_last"
        out["bf16_expert_backward"] = "fp32_routed_dx_ascending_shared_router_then_bf16"
        out["bf16_router_wgrad"] = "fp32_rank_order_then_bf16"
    if d.projection == "fp8_checkpoint":
        from isoexec.ops.mm.glm_fp8_sm100 import deployment as dep

        lane = kernel_lane_deployment(d)
        shapes = {"self_attn.o_proj": (g.hidden, g.heads * g.v_head_dim), "self_attn.q_a_proj": (g.q_lora_rank, g.hidden),
                  "self_attn.q_b_proj": (g.heads * g.qk_nope_head_dim, g.q_lora_rank),
                  "self_attn.kv_a_proj_with_mqa": (g.kv_lora_rank, g.hidden)}
        out["schedules"] = {}
        for name, (n, k) in shapes.items():
            s = dep.projection_schedule(lane, name, n, k)
            out["schedules"][name] = {"N": n, "K": k, "segment": s.segment_length, "max_tp": s.max_tp,
                                      "hash": s.manifest_hash}
        out["moe"] = {"forward": "moe.glm_checkpoint_sm100.ue8m0", "segments": [1, 1], "experts": "local",
                      "routing": "grouped", "routed_scale": g.routed_scaling_factor, "top_k": g.num_experts_per_tok}
    return out


def kda_identity() -> dict:
    """The KDA program's manifest (reducer, anchored chunk schedule, sources and flags of the builds) and the leaf count
    of its row-parallel o_proj tree."""
    from isoexec.ops.kda import schedule as kda_schedule
    from isoexec.ops.kda.glm_sm100 import spec as kda_spec
    from isoexec.ops.mm.mm_sm100.segments import row_parallel_leaves

    m = kda_schedule.manifest()
    return {"manifest": m, "manifest_hash": kda_schedule.manifest_hash(m), "recipe": kda_spec.RECIPE_VERSION,
            "chunk": kda_spec.CHUNK_LENGTH, "o_proj_leaves": row_parallel_leaves(8 * kda_spec.HEAD_DIM, max(TP_DEGREES))}


def program_identity(g: GlmGeometry, d: Deployment) -> dict:
    """What a trainer and an engine must agree on before a weight update is applied or a rollout is scored: the
    recipes, the generated schedules and the shared part of the declaration (``Deployment.shared()``: the policy
    inputs ``target_batch`` and the FP8 kernel's ``d_max``, latent cache, pooled keys, projection binding). The two
    placements (``Deployment.engine`` / ``.trainer``: tp, ep, dp, engines) and the node counts are NOT part of it: an
    engine at TP 8 / EP 8 and a trainer at TP 4 / EP 64 of one declaration produce the same digest."""
    from isoexec.ops import schedule_policy
    from isoexec.ops.attention.glm_kpool_sm100 import schedule, spec

    body = {
        "model": "glm5_3_flash",
        "policy": schedule_policy.VERSION,
        "layers": list(g.layers),
        "attention": {"select": spec.IMPL_SELECT,
                      "abs": spec.IMPL_ATTN_ABS_FP8 if d.latent_cache == "fp8" else spec.IMPL_ATTN_ABS,
                      "schedule": schedule.generate(g.index_kpool, g.index_topk, g.index_n_heads, g.index_head_dim,
                                                    g.qk_nope_head_dim, g.kv_lora_rank),
                      "program_tag": None},
        "latent_cache": d.latent_cache,
        "pooled_keys": d.pooled_keys,
        "projection": d.projection,
        "projection_schedule": projection_identity(g, d),
        "kda": kda_identity(),
        "declared": {"d_max": kernel_lane_declaration()["d_max"], "target_batch": d.target_batch},
    }
    body["digest"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
    return body


def layer_identity(g: GlmGeometry, d: Deployment, layers) -> str:
    """The identity digest restricted to a set of source layers (a slice): equal to the full model's for the same
    layer kinds, because nothing in a layer's schedule depends on the depth."""
    ident = program_identity(g, d)
    kinds = sorted({g.layers[i] for i in layers})
    body = {k: v for k, v in ident.items() if k not in ("layers", "digest")} | {"kinds": kinds}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


__all__ = ["DEPLOYMENT_ENV", "Deployment", "EnginePlacement", "SHARED_FIELDS", "TrainerPlacement", "admit_engine",
           "kernel_lane_deployment",
           "admit_trainer", "GlmConfigError", "deployment_from_env", "GlmGeometry", "LAYER_KDA", "LAYER_SPARSE", "admit", "expert_ownership",
           "geometry", "kda_identity", "kernel_lane_declaration", "layer_identity", "program_identity",
           "projection_identity", "validate", "asdict"]
