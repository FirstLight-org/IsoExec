"""GLM-5.3-Flash as an IsoExec model package: the architecture class the two runtimes build
(``Glm5NextForConditionalGeneration``, loaded by ``compiler/source.py:ModelSource``) and its components.

The arithmetic is not here. Every component hosts the plain-class bodies of ``layers.py`` / ``attention.py`` /
``model.py`` over its own registered Parameters:

    embed   GlmEmbed       ``layers.embed``                              ids [T] -> streams [T, 4, hidden]
    layers  GlmLayer x L   ``layers.GlmBlock.forward_train`` / ``.engine_step``   (placement-bound, opaque to capture)
    norm    GlmFinal       ``layers.hyperhead`` + GLM RMSNorm            streams -> hidden rows [T, hidden]
    head    isoexec.nn.LMHead (BF16 logits, widened to FP32 at the boundary)

Parameters keep the checkpoint's leaf names under holders without a ``forward``. ``weight.py`` loads BF16
projections directly. For an FP8 checkpoint it also prepares engine operands and trainable BF16 masters. ``GlmLayer`` builds the body's ``BlockWeights`` over those
Parameters after allocation, so the trainer, the engine and the oracle (``model.GlmModel``) run the same functions on
the same tensors.

The deployment declaration (the shared part: projection binding, latent cache, policy inputs; and the two sides'
placements) is read from the file named by ``ISOEXEC_GLM53_DEPLOYMENT`` at construction. Without that file,
the default single-rank deployment selects the checkpoint's projection format. A component is admitted against the placement of ITS side (``Deployment.engine`` /
``.trainer``).

Tensor parallelism (declared shard axes; the sharder gives a rank its slice): a rank holds the rows of its
``heads / tp`` attention heads of ``q_b_proj`` and ``kv_b_proj`` (``col``), its K shard of the row-parallel
projections, the sparse layer's ``o_proj`` and the dense ``mlp.down_proj`` (``row``), the rows of its
``width / tp`` features of the dense ``mlp.gate_proj`` / ``up_proj`` (``col``), and of a KDA layer its
``heads / tp`` heads (``KdaHolder``); everything else is whole on every rank. Expert parallelism: a rank holds the routed experts ``ep.contiguous_map`` gives it (``narrow_held``; the
parameters keep their global names ``experts.{e}``), the router and the shared expert on every rank. The transports
(``parallel.py``) are built from ``Placement.tp`` / ``.ep`` when the body is built.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import torch
from torch import nn
from transformers import PretrainedConfig

import isoexec.nn as inn
from isoexec.compiler.capture.component_capture import register_capture_component
from isoexec.nn.component import Component, PlacementError
from isoexec.schema import Placement, ShardAxis, TensorPlanMetadata, col, replicated, row
from isoexec.schema.token_layout import TokenLayoutContract, TokenLayoutEffect

from . import config as gcfg
from . import profile
from .config import LAYER_KDA, GlmConfigError

MODEL_TYPE = "glm5_next"
#: Debug-layout switch (off by default; the recipe trains the routed experts), as V4.1's
#: ``ISOEXEC_DS_FREEZE_ROUTED_EXPERTS``: ``1`` freezes every routed expert (``mlp.experts.*``; the shared expert and the
#: router stay trainable). It changes the trained set, not the forward: recorded beside the program identity
#: (``program_recorded()["trained_set"]``), never compared. Every trainer rank must use the same value.
FREEZE_ROUTED_EXPERTS_ENV = "ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS"


#: ``1``: every layer prints a digest of its FP8 operand bytes at the load and after every refresh
#: (``GlmLayer.report_operands``), on both sides.
OPERAND_DIGEST_ENV = "ISOEXEC_GLM53_OPERAND_DIGEST"


def routed_experts_frozen() -> bool:
    import os

    value = os.environ.get(FREEZE_ROUTED_EXPERTS_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{FREEZE_ROUTED_EXPERTS_ENV} must be 0 or 1, got {value!r}")
    return value == "1"
KDA_PROJ = ("q_proj", "k_proj", "v_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj", "b_proj", "o_proj")
SPARSE_FP8 = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj")
MLP_PROJ = ("gate_proj", "up_proj", "down_proj")


class Glm5NextConfig(PretrainedConfig):
    """Root config as stored: ``text_config`` (the executed tower), ``vision_config`` and ``quantization_config``.
    The vision tower and the MTP rows are not built (``weight.ignored_checkpoint_patterns``)."""

    model_type = MODEL_TYPE

    def __init__(self, text_config: dict | None = None, vision_config: dict | None = None, **kwargs: Any) -> None:
        self.text_config = dict(text_config or {})
        self.vision_config = dict(vision_config or {})
        super().__init__(**kwargs)


def geometry_of(hf_config) -> gcfg.GlmGeometry:
    """``GlmGeometry`` from the HF config object or its dict (root or text tower)."""
    raw = hf_config if isinstance(hf_config, Mapping) else hf_config.to_dict()
    geom = gcfg.geometry(raw)
    if not geom.mlp_layers:
        raise GlmConfigError("GLM_LAYER_TYPE", "config has no mlp_layer_types")
    return geom


# ----------------------------------------------------------------------------------------------- holders
def _p(shape, dtype, device):
    return nn.Parameter(torch.empty(shape, dtype=dtype, device=device), requires_grad=False)


class Holder(nn.Module):
    """Parameters with declared shard axes and no execution of their own (an opaque capture component may not contain
    executable children). Replicated unless a holder states an axis."""

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        return {name: replicated() for name, p in self._parameters.items() if p is not None}

    def tensor_plan_metadata(self) -> Mapping[str, TensorPlanMetadata]:
        return {name: TensorPlanMetadata() for name in self.tensor_axes()}


class Proj(Holder):
    """One projection ``weight [N, K]`` BF16: the checkpoint's own tensor, or the master of an FP8 tensor (its
    code * block multiplier rounded to BF16, ``weight.DecodeFp8``).

    ``fp8`` (an FP8 tensor of the checkpoint): the forward's operand is registered beside the master -- ``codes``
    (the E4M3 bytes ``[N, K]``) and ``exponents`` (the UE8M0 bytes per 128 x 128 block, ``[N / 128, K / 128]``).
    Loaded as ``ue8m0.requantize`` of the checkpoint's own codes (the released weight); rewritten by the TRAINER
    with ``ue8m0.requantize_master`` of the master once the master has been updated
    (``seams.Fp8CheckpointProjections.refresh``); streamed with every weight update, so an engine runs the bytes it
    received and never requantizes. Not trainable; sharded like the master (the requantization is block-local: the
    operand of a shard is the shard of the operand).

    Storage: RAW BYTES typed BF16 -- ``codes`` is registered as ``[N, K / 2]`` and ``exponents`` as ``[N / 128,
    K / 256]`` (two bytes per element, ``raw_bytes`` gives the uint8 view). The framework's parameter inventory
    (``isoexec.nn.inspect``) admits bf16 / fp16 / fp32 only, and only Parameters are sharded, streamed and
    verified by the runtimes; the bytes are only ever copied, sliced and gathered, never computed on. Every such
    BF16 value is finite (an E4M3 code is never 0x7f / 0xff, a UE8M0 byte of a real scale neither).
    ``seams.STAND_INS["operand.raw_bytes_as_bf16"]``."""

    def __init__(self, n: int, k: int, *, device="meta", expert_id: int | None = None,
                 num_experts: int | None = None, axis: ShardAxis | None = None, fp8: bool = False) -> None:
        super().__init__()
        self.weight = _p((n, k), torch.bfloat16, device)
        self.fp8 = fp8
        if fp8:
            if n % 128 or k % 256:
                raise GlmConfigError("GLM_GEOMETRY", f"FP8 projection [{n}, {k}]: whole 128 x 128 blocks, an even "
                                                     f"number of them along K")
            self.codes = _p((n, k // 2), torch.bfloat16, device)
            self.exponents = _p((n // 128, k // 256), torch.bfloat16, device)
        self.out_features, self.in_features = n, k          # of the whole projection (a rank may hold a shard)
        self.expert_id, self.num_experts = expert_id, num_experts
        self._axis = axis
        #: roles of this holder that only the trainer holds and the weight stream therefore skips (set at
        #: placement: the master of an FP8 tensor under ``fp8_checkpoint``)
        self.trainer_only_roles: tuple = ()

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        return {name: self._axis or replicated() for name in self._parameters}

    @property
    def master(self):
        """The BF16 master Parameter; None on a side that holds none (``drop_master``)."""
        return self._parameters.get("weight")

    def drop_master(self) -> int:
        """An engine under ``fp8_checkpoint`` holds NO master of an FP8 tensor: its forward runs the
        registered operand, the weight stream delivers operands, and it never requantizes. Removes the ``weight``
        Parameter (before allocation, like an expert another EP rank owns: the loader and the weight stream skip
        the name). Idempotent; returns the Parameters removed."""
        if not self.fp8 or "weight" not in self._parameters:
            return 0
        del self._parameters["weight"]
        return 1

    @property
    def k_shards(self) -> int:
        """How many K shards the held tensor is one of (1: whole)."""
        if self.master is None:
            return self.in_features // (2 * self.codes.shape[1])       # raw bytes typed BF16: [N, K / 2]
        return self.in_features // self.master.shape[1]

    def operand(self):
        """``(codes, exponents)``: the registered operand of an FP8 projection (None otherwise)."""
        return (self.codes, self.exponents) if self.fp8 else None

    def tensor_plan_metadata(self) -> Mapping[str, TensorPlanMetadata]:
        if self.expert_id is None:
            return {name: TensorPlanMetadata() for name in self._parameters}
        return {name: TensorPlanMetadata(kind="expert", expert_id=self.expert_id, num_experts=self.num_experts)
                for name in self._parameters}


def raw_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """The uint8 view ``[.., 2 n]`` of a registered operand tensor (raw bytes typed BF16, ``Proj``)."""
    return tensor.detach().view(torch.uint8)


class Vec(Holder):
    def __init__(self, n: int, *, bias: bool = False, dtype=torch.bfloat16, device="meta") -> None:
        super().__init__()
        self.weight = _p((n,), dtype, device)
        if bias:
            self.bias = _p((n,), dtype, device)


class Taps(Holder):
    """Causal convolution taps FP32 ``[channels, kernel]`` (the checkpoint's BF16 ``[channels, 1, kernel]`` widened
    exactly, ``weight.SqueezeTaps``); depthwise, head-major channels: a TP rank holds its heads' rows."""

    def __init__(self, channels: int, kernel: int, *, device="meta") -> None:
        super().__init__()
        self.weight = _p((channels, kernel), torch.float32, device)

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        return {"weight": col()}


class KdaHolder(Holder):
    """A KDA layer's tensors. Heads are independent in every stage (``ops/kda/glm_sm100/engine``), head-major
    rows / columns, so under TP a rank holds its ``heads / tp`` heads: the rows of q / k / v / f_b / g_b / b, of
    the convolution taps, of ``dt_bias`` and ``A_log`` (``col``), and its columns of the row-parallel o_proj
    (``row``: its ``8 / tp`` aligned leaves of the fixed tree). f_a, g_a and the output norm are whole."""

    def __init__(self, g: gcfg.GlmGeometry, device) -> None:
        super().__init__()
        hk, h = g.linear_num_heads * g.linear_head_dim, g.hidden
        for name in ("q_proj", "k_proj", "v_proj"):
            setattr(self, name, Proj(hk, h, device=device, axis=col()))
        self.f_a_proj, self.g_a_proj = Proj(g.linear_head_dim, h, device=device), Proj(g.linear_head_dim, h, device=device)
        self.f_b_proj, self.g_b_proj = (Proj(hk, g.linear_head_dim, device=device, axis=col()),
                                        Proj(hk, g.linear_head_dim, device=device, axis=col()))
        self.b_proj = Proj(g.linear_num_heads, h, device=device, axis=col())
        self.o_proj = Proj(h, hk, device=device, axis=row())
        for name in "qkv":
            setattr(self, f"{name}_conv1d", Taps(hk, g.linear_conv_kernel, device=device))
        self.A_log = _p((g.linear_num_heads,), torch.float32, device)
        self.dt_bias = _p((hk,), torch.float32, device)
        self.o_norm = Vec(g.linear_head_dim, device=device)

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        return {"A_log": col(), "dt_bias": col()}

    def weights(self):
        from .layers import KdaWeights

        return KdaWeights(**{n: getattr(self, n).weight for n in KDA_PROJ},
                          **{f"{n}_conv": getattr(self, f"{n}_conv1d").weight for n in "qkv"},
                          A_log=self.A_log, dt_bias=self.dt_bias, o_norm=self.o_norm.weight)


class IndexerHolder(Holder):
    """The frozen selector's tensors (upstream's no-grad indexer)."""

    def __init__(self, g: gcfg.GlmGeometry, device) -> None:
        super().__init__()
        self.wq_b = Proj(g.index_n_heads * g.index_head_dim, g.q_lora_rank, device=device)
        self.wk = Proj(g.index_head_dim, g.hidden, device=device)
        self.weights_proj = Proj(g.index_n_heads, g.hidden, device=device)
        self.k_norm = Vec(g.index_head_dim, bias=True, device=device)
        self.index_kpool_compress_ape = _p((g.index_kpool, g.index_head_dim), torch.bfloat16, device)
        self.index_kpool_compress_gate = _p((g.index_head_dim, g.hidden), torch.bfloat16, device)


class SparseHolder(Holder):
    def __init__(self, g: gcfg.GlmGeometry, device) -> None:
        super().__init__()
        self.q_a_proj = Proj(g.q_lora_rank, g.hidden, device=device, fp8=g.checkpoint_fp8)
        # head-major rows / columns: a TP rank's contiguous slice is its heads
        self.q_b_proj = Proj(g.heads * g.qk_nope_head_dim, g.q_lora_rank, device=device, axis=col(), fp8=g.checkpoint_fp8)
        self.kv_a_proj_with_mqa = Proj(g.kv_lora_rank, g.hidden, device=device, fp8=g.checkpoint_fp8)
        self.o_proj = Proj(g.hidden, g.heads * g.v_head_dim, device=device, axis=row(), fp8=g.checkpoint_fp8)
        self.kv_b_proj = Proj(g.heads * (g.qk_nope_head_dim + g.v_head_dim), g.kv_lora_rank, device=device, axis=col())
        self.q_a_layernorm, self.kv_a_layernorm = Vec(g.q_lora_rank, device=device), Vec(g.kv_lora_rank, device=device)
        self.indexer = IndexerHolder(g, device)

    def weights(self, prefix: str):
        from .attention import SparseAttentionWeights
        from .seams import ProjWeight

        def proj(holder, name):
            return ProjWeight(holder.master, name=f"{prefix}.{name}", fp8=holder.fp8, shards=holder.k_shards,
                              operand=holder.operand())
        i = self.indexer
        projections = {name: proj(getattr(self, name), name) for name in SPARSE_FP8}
        return SparseAttentionWeights(
            **projections,
            kv_b_proj=self.kv_b_proj.weight, q_a_norm=self.q_a_layernorm.weight, kv_a_norm=self.kv_a_layernorm.weight,
            wq_b=proj(i.wq_b, "indexer.wq_b"), wk=proj(i.wk, "indexer.wk"),
            weights_proj=proj(i.weights_proj, "indexer.weights_proj"), k_norm_weight=i.k_norm.weight,
            k_norm_bias=i.k_norm.bias, ape=i.index_kpool_compress_ape,
            gate=ProjWeight(i.index_kpool_compress_gate, name=f"{prefix}.indexer.index_kpool_compress_gate"))


class MlpHolder(Holder):
    """The clamped SwiGLU MLP's three projections (dense layer, routed expert or the shared expert).
    ``row_parallel`` (the dense layers): gate / up are column-parallel over TP (a rank holds the weight rows of its
    ``width / tp`` output features) and ``down_proj`` is K-sharded (the same features); an expert is whole on its
    rank."""

    def __init__(self, hidden: int, width: int, *, device="meta", expert_id: int | None = None,
                 num_experts: int | None = None, row_parallel: bool = False, fp8: bool = True) -> None:
        super().__init__()
        kw = dict(device=device, expert_id=expert_id, num_experts=num_experts, fp8=fp8)
        features = col() if row_parallel else None
        self.gate_proj, self.up_proj = Proj(width, hidden, axis=features, **kw), Proj(width, hidden, axis=features, **kw)
        self.down_proj = Proj(hidden, width, axis=row() if row_parallel else None, **kw)

    def weights(self, prefix: str):
        from .seams import MlpWeights, ProjWeight

        def projection(name):
            holder = getattr(self, name)
            return ProjWeight(holder.master, name=f"{prefix}.{name}", fp8=holder.fp8,
                              shards=holder.k_shards, operand=holder.operand())

        return MlpWeights(*(projection(name) for name in MLP_PROJ))


class RouterHolder(Holder):
    def __init__(self, g: gcfg.GlmGeometry, device) -> None:
        super().__init__()
        self.weight = _p((g.n_routed_experts, g.hidden), torch.bfloat16, device)
        self.e_score_correction_bias = _p((g.n_routed_experts,), torch.float32, device)


class MoeHolder(Holder):
    def __init__(self, g: gcfg.GlmGeometry, device) -> None:
        super().__init__()
        e, w = g.n_routed_experts, g.moe_intermediate_size
        self.gate = RouterHolder(g, device)
        # under their GLOBAL ids (``experts.{e}``): EP keeps a rank's contiguous range of them (``narrow``)
        self.experts = nn.ModuleDict({str(i): MlpHolder(g.hidden, w, device=device, fp8=g.checkpoint_fp8, expert_id=i, num_experts=e)
                                      for i in range(e)})
        self.shared_experts = MlpHolder(g.hidden, w, device=device, fp8=g.checkpoint_fp8)
        self.top_k = g.num_experts_per_tok
        self.num_experts = e          # global routed experts (the weight stream names every one, ``sync/weight_source``)

    def held_experts(self) -> tuple[int, ...]:
        """Global ids of the routed experts this rank holds, ascending."""
        return tuple(sorted(int(key) for key in self.experts._modules))

    def narrow(self, keep) -> int:
        """Drop every routed expert whose global id is not in ``keep``. Idempotent. Returns the number removed."""
        keep = {int(e) for e in keep}
        gone = [key for key in self.experts._modules if int(key) not in keep]
        for key in gone:
            del self.experts._modules[key]
        return len(gone)

    def mark_ep_summed(self, group=None, *, per_step: bool = False) -> None:
        """EP > 1 on the trainer: the router's and the shared expert's gradients are summed over the EP group in rank
        order (every rank the same bits) -- once per step by the trainer's finalizer (``ep_step_sum``, over
        ``group``) or, where it does not run, in every microbatch's backward (``bf16_training._Home``) -- so
        Megatron must not reduce them over the ranks of that group again: they are reduced as expert tensors
        (``allreduce = False``: over the expert data-parallel group, the replicas of the EP group). They stay whole
        on every EP rank (``ep_replicated``: the weight stream sends them as they are, not as EP-held experts).
        ``per_step``: register them for the finalizer's sum -- only for a binding whose backward honours the
        deferral (``bf16_training._Home``); the FP8 lane's ``ep_moe_train`` sums them in every backward."""
        from isoexec.ops.collectives import ep_marks, ep_step_sum

        ep_marks.mark_replicated(self, (*self.gate.named_parameters(prefix="gate"),
                                        *self.shared_experts.named_parameters(prefix="shared_experts")),
                                 {ep_step_sum.GROUP_ATTR: group} if per_step and group is not None else None)

    def weights(self, prefix: str):
        from .seams import MoeWeights

        held = self.held_experts()
        experts = [self.experts[str(i)].weights(f"{prefix}.experts.{i}") for i in held]
        experts.append(self.shared_experts.weights(f"{prefix}.shared_experts"))
        return MoeWeights(self.gate.weight, self.gate.e_score_correction_bias, experts, self.top_k,
                          ids=(*held, self.num_experts))


# -------------------------------------------------------------------------------------------- components
class _Member:
    """What every placed member of the model states: the deployment and the forward program's identity."""

    geom: gcfg.GlmGeometry
    deployment: gcfg.Deployment

    def program_identity(self) -> dict:
        """``config.program_identity``: streamed with every weight update, compared by the engine."""
        return gcfg.program_identity(self.geom, self.deployment)

    def program_recorded(self) -> dict:
        """Recorded beside the identity, never compared: this run's degrees and its open stand-ins."""
        from .seams import STAND_INS

        from dataclasses import asdict

        d = self.deployment
        return {"deployment": d.name, "engine": asdict(d.engine), "trainer": asdict(d.trainer),
                "stand_ins": sorted(STAND_INS),
                "trained_set": "actor_routed_experts_frozen" if routed_experts_frozen() else "actor"}


def admit_placement(geom: gcfg.GlmGeometry, deployment: gcfg.Deployment, placement: Placement, site: str) -> None:
    """Refuse, by name, a placement this package's runtime hosting does not execute: the deployment's own admission,
    the runtime's degrees against the ones the deployment declares for THIS side, and what the hosted bodies do not
    serve (pipeline and context parallelism; sequence parallelism on an engine, or on a trainer whose deployment
    does not declare it -- ``config.admit_trainer`` states where the trainer serves it)."""
    gcfg.admit(geom, deployment)
    declared = deployment.side(placement.side)
    got = {"tp": placement.tp.size, "ep": placement.ep.size, "dp": placement.dp.size}
    for axis, size in got.items():
        if size != getattr(declared, axis):
            raise GlmConfigError("GLM_DEPLOYMENT_PLACEMENT",
                                 f"{site}: the runtime places the {placement.side} at {axis} = {size}, the deployment "
                                 f"{deployment.name!r} declares {placement.side} {axis} = {getattr(declared, axis)}")
    if placement.pp.size > 1 or placement.cp.size > 1:
        raise GlmConfigError("GLM_RUNTIME_PP_CP", f"{site}: pp = {placement.pp.size}, cp = {placement.cp.size}: "
                             f"pipeline and context parallelism are not admitted")
    if placement.sp != declared.sequence_parallel:
        raise GlmConfigError("GLM_DEPLOYMENT_PLACEMENT",
                             f"{site}: the runtime places the {placement.side} with sp = {placement.sp}, the "
                             f"deployment {deployment.name!r} declares {placement.side} sequence_parallel = "
                             f"{declared.sequence_parallel}")


def packed_rows(seq, tokens: int, device):
    """``model.Packed`` of a packed row: each sequence of ``seq.cu_seqlens`` from its position 0, right-padded to the
    longest (the layout ``GlmModel.forward_train`` runs). ``seq`` None: one sequence."""
    from .model import Packed

    if seq is None:
        bounds = [0, tokens]
    else:
        cu = seq.cu_seqlens_cpu if seq.cu_seqlens_cpu is not None else seq.cu_seqlens
        bounds = [int(v) for v in cu.tolist()]
    if bounds[0] != 0 or bounds[-1] != tokens or any(b <= a for a, b in zip(bounds, bounds[1:])):
        raise ValueError(f"packed sequence boundaries {bounds[:4]}...{bounds[-1]} do not split {tokens} tokens")
    lens = torch.tensor([b - a for a, b in zip(bounds, bounds[1:])])
    mask = torch.arange(int(lens.max()))[None, :] < lens[:, None]
    return Packed(mask.to(device))


class GlmEmbed(_Member, Component):
    """``input_ids [T]`` -> the residual streams bf16 ``[T, hc_mult, hidden]`` (``layers.embed``). Under sequence
    parallelism the native SP pass scatters its output once to this rank's chunk (``NATIVE_LAYOUT``)."""

    NATIVE_LAYOUT = TokenLayoutContract(TokenLayoutEffect.EMBEDDING)

    def __init__(self, geom: gcfg.GlmGeometry, deployment: gcfg.Deployment, *, device="meta") -> None:
        super().__init__()
        self.geom, self.deployment = geom, deployment
        self.weight = _p((geom.vocab_size, geom.hidden), torch.bfloat16, device)

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        return {"weight": replicated()}

    def facts(self) -> Mapping[str, Any]:
        g = self.geom
        return {"kind": "glm53_embed", "vocab": g.vocab_size, "hidden": g.hidden, "streams": g.hc_mult}

    def _place(self, placement: Placement) -> None:
        admit_placement(self.geom, self.deployment, placement, self.require_placed("_place"))
        self.weight.requires_grad_(placement.side == "trainer")

    def forward(self, input_ids, seq=None):
        from .layers import embed

        ids = input_ids.reshape(-1).to(self.weight.device)
        if not profile.ON:
            return embed(self.weight, ids, self.geom.hc_mult)
        with profile.scope(self.placement, None, "embedding"):
            return embed(self.weight, ids, self.geom.hc_mult)

    def abstract_output(self, input_ids, seq=None):
        g = self.geom
        return torch.empty((input_ids.shape[-1], g.hc_mult, g.hidden), dtype=torch.bfloat16, device=input_ids.device)


class GlmLayer(_Member, Component):
    """Decoder layer ``index``: the mHC boundaries, the norms, KDA or pooled sparse attention, the dense MLP or the
    MoE -- ``layers.GlmBlock`` over this component's Parameters. Trainer: packed whole sequences. Engine: rows of
    prefill chunks and decode tokens against per-request state (``engine.LayerState``)."""

    PLACEMENT_BOUND = True
    #: under the trainer's sequence parallelism the streams in and out are this rank's token chunk (``GlmBlock(sp)``)
    NATIVE_LAYOUT = TokenLayoutContract(TokenLayoutEffect.DECODER)
    #: the row-wise tensors (mHC mixers, the two norms) whose gradient is a per-chunk partial under SP
    SEQUENCE_PARTIAL = ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
                        "input_layernorm.weight", "post_attention_layernorm.weight")
    #: ``narrow_held`` is called before allocation at EVERY EP degree (``runtimes/vllm/_binding.narrow_held_experts``):
    #: besides the experts other EP ranks own it drops what a side does not hold at all (an engine's FP8 masters)
    NARROW_ALWAYS = True
    NO_CONTEXT_PARALLEL = "the KDA recurrence and the pooled selector read the whole request; no CP form is stated"

    def __init__(self, geom: gcfg.GlmGeometry, deployment: gcfg.Deployment, index: int, *, device="meta") -> None:
        super().__init__()
        self.geom, self.deployment, self.index = geom, deployment, index
        self.is_kda = geom.layers[index] == LAYER_KDA
        self.is_dense = geom.mlp_layers[index] == "dense"
        mix = (2 + geom.hc_mult) * geom.hc_mult
        for part in ("attn", "ffn"):
            setattr(self, f"hc_{part}_fn", _p((mix, geom.hc_mult * geom.hidden), torch.bfloat16, device))
            setattr(self, f"hc_{part}_base", _p((mix,), torch.float32, device))
            setattr(self, f"hc_{part}_scale", _p((3,), torch.float32, device))
        self.input_layernorm = Vec(geom.hidden, device=device)
        self.post_attention_layernorm = Vec(geom.hidden, device=device)
        if self.is_kda:
            self.kda = KdaHolder(geom, device)
        else:
            self.sparse = SparseHolder(geom, device)
        self.mlp = (MlpHolder(geom.hidden, geom.intermediate_size, device=device, row_parallel=True, fp8=geom.checkpoint_fp8)
                    if self.is_dense else MoeHolder(geom, device))
        self._body = None             # (GlmBlock, the Parameter it was built over) after allocation
        self.engine_state = None      # engine.LayerState (bind_engine_state)

    # ---- declaration
    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        return {name: replicated() for name in self._parameters}

    def checkpoint_prefix(self) -> str:
        return f"model.language_model.layers.{self.geom.checkpoint_layer(self.index)}"

    def facts(self) -> Mapping[str, Any]:
        g, d = self.geom, self.deployment
        return {"kind": "glm53_layer", "layer": self.index, "attention": g.layers[self.index],
                "mlp": g.mlp_layers[self.index], "hidden": g.hidden, "heads": g.heads, "head_dim": g.qk_nope_head_dim,
                "experts": g.n_routed_experts, "top_k": g.num_experts_per_tok, "intermediate": g.moe_intermediate_size,
                "dense_intermediate": g.intermediate_size, "streams": g.hc_mult, "rms_eps": g.rms_norm_eps,
                "hc_eps": g.hc_eps, "hc_iterations": g.hc_sinkhorn_iters, "kda_heads": g.linear_num_heads,
                "kda_head_dim": g.linear_head_dim, "index_topk": g.index_topk, "index_kpool": g.index_kpool,
                "latent_cache": d.latent_cache, "pooled_keys": d.pooled_keys, "projection": d.projection,
                "routed_scale": g.routed_scaling_factor, "swiglu_limit": g.swiglu_limit}

    def sequence_partial_parameters(self) -> tuple[str, ...]:
        """Under SP the mHC split / merge and the two norms run on this rank's chunk: their tensors' gradients are
        partials over the chunk (Megatron's finalize sums them over TP). Everything else reads every row (the
        gathered attention and dense-MLP input) or is summed by its own exchange (the MoE's EP sums)."""
        return self.SEQUENCE_PARTIAL

    def sequence_parallel(self) -> bool:
        """Whether this layer runs the trainer's sequence-parallel form (``GlmBlock(sp=True)``)."""
        p = self.placement
        return p is not None and p.side == "trainer" and p.sp and p.tp.size > 1

    # ---- placement
    def narrow_held(self, placement: Placement, *, site: str) -> int:
        """Keep the routed experts this EP rank owns (``ep.contiguous_map``: global expert e is owned by rank
        ``floor(e R / E)``: consecutive ids, counts differing by at most one); the router and the shared expert stay
        on every rank. Idempotent; called before allocation. Returns the number removed."""
        from . import parallel

        removed = 0
        if not (self.is_dense or placement.ep.size == 1):
            gcfg.expert_ownership(self.geom.n_routed_experts, placement.ep.size)
            removed = self.mlp.narrow(parallel.owned_experts(self.geom.n_routed_experts, placement.ep.size,
                                                             placement.ep.rank))
        return removed + self.drop_engine_masters(placement)

    def holds_masters(self, placement: Placement | None) -> bool:
        """Whether this side holds the BF16 masters of the FP8 tensors: the trainer always (it alone requantizes);
        an engine only under ``bf16_master`` (that binding runs the masters)."""
        return placement is None or placement.side != "engine" or self.deployment.projection != "fp8_checkpoint"

    def fp8_projections(self) -> list:
        """``(path, Proj)`` of every FP8 projection this rank holds."""
        return [(name, m) for name, m in self.named_modules() if isinstance(m, Proj) and m.fp8]

    def drop_engine_masters(self, placement: Placement) -> int:
        """remove the master of every FP8 projection on an engine (``Proj.drop_master``). After the
        experts were narrowed, before allocation. Idempotent. Returns the Parameters removed."""
        if self.holds_masters(placement):
            return 0
        return sum(proj.drop_master() for _, proj in self.fp8_projections())

    def fp8_masters(self) -> int:
        """FP8 projections of this rank that still hold a master (0 on an engine under ``fp8_checkpoint``)."""
        return sum(proj.master is not None for _, proj in self.fp8_projections())

    def _place(self, placement: Placement) -> None:
        site = self.require_placed("_place")
        admit_placement(self.geom, self.deployment, placement, site)
        self.narrow_held(placement, site=site)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        if placement.side == "trainer":
            frozen = routed_experts_frozen()
            for name, tensor in self.weights().trainable().items():
                tensor.requires_grad_(not (frozen and name.startswith("mlp.experts.")))
            if placement.ep.size > 1 and not self.is_dense:
                from . import prebuilt_sweep

                self.mlp.mark_ep_summed(placement.ep.group,
                                        per_step=prebuilt_sweep.bf16_checkpoint(self.geom, self.deployment))
            if self.deployment.projection == "fp8_checkpoint":
                # the weight stream carries the operands; an engine holds no FP8 master, so none is streamed
                # (``sync/weight_source``: a role its holder names in ``trainer_only_roles`` is not streamed)
                for _, proj in self.fp8_projections():
                    proj.trainer_only_roles = ("weight",)
            # The first layer placed in the process launches every row class of the trainer's derived DeepGEMM and
            # Triton kernels once (rank-local), at TP > 1 the TP group's sums and the attention output's TP merge, and
            # at EP > 1 the EP group's sum of replicated gradients (collective), so none compiles in a training step;
            # ``ISOEXEC_DG_JIT_SEAL=train`` then refuses any later compile, naming the kernel.
            from isoexec.ops import prebuilt_env

            from . import prebuilt_sweep

            trainer = replace(self.deployment.trainer, tp=placement.tp.size, ep=placement.ep.size)
            dep = replace(self.deployment, trainer=trainer)
            prebuilt_sweep.warm_trainer(self.geom, dep)
            if placement.tp.size > 1:
                prebuilt_sweep.warm_trainer_tp(placement.tp.group, width=self.geom.hidden, rows=dep.trainer_max_tokens,
                                               sp=placement.sp)
            if placement.ep.size > 1:
                prebuilt_sweep.warm_trainer_ep(placement.ep.group, width=self.geom.hidden, rows=dep.trainer_max_tokens)
            prebuilt_env.seal("train")
        self._body = None

    def transports(self):
        """``(tp, ep)``: this rank's TP transport and ``parallel.EpGroup`` (None at degree 1), over the groups of the
        recorded placement (NCCL for a ``torch.distributed`` group; a multiplexed transport is used as it is)."""
        from . import parallel

        placement = self.placement
        if placement is None:
            return None, None
        tp = parallel.tp_transport(placement.tp)
        ep = None if self.is_dense else parallel.EpGroup.of(self.geom.n_routed_experts,
                                                           parallel.ep_transport(placement.ep))
        if ep is not None and placement.side == "engine" and placement.dp.size > 1:
            ep.rollout_token_limit = self.deployment.max_num_batched_tokens
        return tp, ep

    def weights(self):
        """``layers.BlockWeights`` over this component's Parameters (no copy)."""
        from .layers import BlockWeights, MhcWeights

        prefix = self.checkpoint_prefix()
        attn = self.kda.weights() if self.is_kda else self.sparse.weights(f"{prefix}.self_attn")
        return BlockWeights(MhcWeights(self.hc_attn_fn, self.hc_attn_base, self.hc_attn_scale),
                            MhcWeights(self.hc_ffn_fn, self.hc_ffn_base, self.hc_ffn_scale),
                            self.input_layernorm.weight, self.post_attention_layernorm.weight, attn,
                            self.mlp.weights(f"{prefix}.mlp"))

    def body(self):
        """The layer body (``layers.GlmBlock``) over the allocated Parameters; rebuilt when they were replaced."""
        from .layers import GlmBlock
        from .seams import projections

        anchor = self.hc_attn_fn
        if anchor.is_meta:
            raise PlacementError(f"{self.site}: the layer body needs allocated parameters")
        if self._body is None or self._body[1] is not anchor:
            tp, ep = self.transports()
            block = GlmBlock(self.geom, self.index, self.weights(), projections(self.deployment, geom=self.geom, placement=self.placement),
                             latent_cache=self.deployment.latent_cache, tp=tp, ep=ep, sp=self.sequence_parallel())
            # the loaded operands as they are (the released codes); a side that derives (not an engine) records
            # the masters' state, the baseline of "this tensor's master was updated"
            block.adopt(digest=self.placement is None or self.placement.side != "engine")
            self._body = (block, anchor)
            self._refreshes = 0
            self.report_operands("load")
        return self._body[0]

    def _audit_shards(self):
        """Group the local operand bytes into pieces with the same names and boundaries on both sides."""
        from collections import defaultdict
        from math import lcm

        from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map

        groups = defaultdict(list)
        trainer, engine = self.deployment.trainer, self.deployment.engine
        columns = lcm(trainer.tp, engine.tp)
        owners = contiguous_map(self.geom.n_routed_experts, lcm(trainer.ep, engine.ep)).owner
        tp = self.placement.tp
        prefix = self.checkpoint_prefix() + "."
        for name, tensor in sorted(self.operand_bytes().items()):
            relative = name.removeprefix(prefix)
            if relative.startswith("mlp.experts."):
                expert = int(relative.split(".")[2])
                owner = owners[expert]
                groups[f"ep{owner}"].append((name, tensor))
            elif relative.startswith("mlp.shared_experts."):
                groups["replicated"].append((name, tensor))
            else:
                module, role = relative.rsplit(".", 1)
                module = module.replace("self_attn.", "sparse.", 1)
                axis = self.get_submodule(module).tensor_axes()[role]
                if axis.kind == "replicated":
                    groups["replicated"].append((name, tensor))
                    continue
                if axis.kind not in ("col", "row") or axis.stride != 1 or axis.segments:
                    raise ValueError(f"unsupported FP8 operand audit layout for {name}: {axis}")
                count = columns // tp.size
                if tensor.size(axis.dim) % count:
                    raise ValueError(f"{name} cannot be split into {count} whole audit shards")
                for i, part in enumerate(tensor.chunk(count, dim=axis.dim)):
                    groups[f"tp{tp.rank * count + i}"].append((name, part))
        return groups

    def report_operands(self, event: str) -> None:
        """With ``ISOEXEC_GLM53_OPERAND_DIGEST=1``: one line per layer stating a digest of the FP8 operand bytes this
        side's forward reads (codes and block exponents of every projection and of the expert pack, by name), at
        the load and after every refresh. A trainer and an engine print the same digest exactly when they run the
        same operand bytes: the run's check that every synced update left the engine on the trainer's codes
        (``examples/check_glm53_operands.py`` reads the lines)."""
        import os

        if os.environ.get(OPERAND_DIGEST_ENV, "0") != "1" or self._body is None:
            return
        body = self._body[0]
        tensors = getattr(body.p, "operand_tensors", None)
        if tensors is None:
            return
        import hashlib

        from isoexec.ops.digest.ops import digest_terms

        if self.placement is not None and max(self.deployment.engine.tp, self.deployment.trainer.tp,
                                               self.deployment.engine.ep, self.deployment.trainer.ep) > 1:
            import json

            groups = self._audit_shards()
            items = [(group, name, value) for group, entries in groups.items() for name, value in entries]
            terms = digest_terms([value for _, _, value in items])
            hashes = {group: hashlib.sha256() for group in groups}
            for (group, name, value), term in zip(items, terms):
                hashes[group].update(repr((name, tuple(value.shape), term)).encode())
            record = {"side": self.placement.side, "tp_rank": self.placement.tp.rank,
                      "ep_rank": self.placement.ep.rank, "layer": self.index, "layers": len(self.geom.layers),
                      "tp": self.placement.tp.size, "ep": self.placement.ep.size,
                      "event": event, "count": self._refreshes, "masters": self.fp8_masters(),
                      "groups": {key: h.hexdigest() for key, h in hashes.items()}}
            print("[GLM53-SHARDS] " + json.dumps(record, separators=(",", ":")), flush=True)
            return

        items = sorted((name, t) for name, t in tensors(body.projection_weights()).items() if not name.endswith(".scales"))
        terms = digest_terms([t for _, t in items])
        digest = hashlib.sha256(repr([(name, tuple(t.shape), term) for (name, t), term in zip(items, terms)]).encode())
        side = "trainer" if self.placement is None else self.placement.side
        rank = (0, 0) if self.placement is None else (self.placement.tp.rank, self.placement.ep.rank)
        print(f"[GLM53-OPERANDS] side={side} tp_rank={rank[0]} ep_rank={rank[1]} layer={self.index} event={event} "
              f"count={getattr(self, '_refreshes', 0)} tensors={len(items)} bytes={sum(t.numel() for _, t in items)} "
              f"digest={digest.hexdigest()[:24]} masters={self.fp8_masters()} "
              f"refresh={getattr(body.p, 'last_refresh', {})}", flush=True)

    def operand_bytes(self) -> dict:
        """``{name: uint8 view}`` of every FP8 operand tensor this side's forward reads (codes and block exponents
        of each projection, the expert pack's ``gate_up`` / ``down`` stacks), named by the checkpoint path: what
        ``compare_operands`` compares between a trainer and an engine after a weight sync. Expert stacks are
        returned per GLOBAL expert id (``...experts.{e}.gate_up.codes``), so sides at different EP degrees
        compare what they both hold."""
        body = self.body()
        tensors = getattr(body.p, "operand_tensors", None)
        if tensors is None:
            return {}
        out = {}
        prefix = self.checkpoint_prefix()
        for name, t in tensors(body.projection_weights()).items():
            if name.endswith(".scales"):
                continue
            if not name.startswith("moe."):
                out[name] = t.detach().contiguous().view(torch.uint8)
                continue
            role = name[len("moe."):]                                  # gate_up.codes | down.exponents | ...
            ids = body.w.ffn.ids
            for i, e in enumerate(ids):
                tag = "shared_experts" if e == body.w.ffn.count else f"experts.{e}"
                out[f"{prefix}.mlp.{tag}.{role}"] = t[i].detach().contiguous().view(torch.uint8)
        return out

    def refresh_derived_weights(self) -> int:
        """After an in-place weight update -- the trainer's optimizer step (``finish_native_optimizer_step``) and the
        engine's ``finish_weight_update`` both end here: re-derive what the body derived from the weights. KDA's
        concatenated projections are rewritten in place (of this rank's heads); under ``fp8_checkpoint`` every FP8 operand
        of the TRAINER is re-derived from its master by ``requantize_master`` into the storage the forward reads and
        into its registered operand (``seams.Fp8CheckpointProjections.refresh(derive=True)``); an ENGINE holds no
        FP8 master and copies the registered operands the update delivered into that storage
        (``derive=False``; a request to derive there is ``seams.EngineRequantizeRefused``). Returns the entries
        refreshed."""
        if self._body is None:
            return 0
        # the trainer derives (a tensor whose master was updated gets ``requantize_master`` of it, into the
        # registered operand that the weight stream carries); an engine runs what the update wrote and derives nothing
        derive = self.placement is None or self.placement.side != "engine"
        block = self._body[0]
        pair = getattr(block.attn, "qkv_a", None)
        if not derive and pair is not None:
            pair.refresh(self.sparse.q_a_proj.weight, self.sparse.kv_a_proj_with_mqa.weight)
        experts = getattr(block.p, "persistent", None)
        if experts is not None:
            # Resolve the live named Parameters at the transaction boundary, including replacement objects.
            experts.refresh(self.mlp.weights(f"{self.checkpoint_prefix()}.mlp"))
        if profile.ON:
            with profile.scope(self.placement, self.index, "requantize"):
                count = self._body[0].refresh(derive=derive)
        else:
            count = self._body[0].refresh(derive=derive)
        self._refreshes = getattr(self, "_refreshes", 0) + 1
        self.report_operands("refresh")
        return count

    def stale_derived_weights(self) -> list[str]:
        """Held FP8 operands whose master was written since they were derived (a write that bypassed the refresh).
        Engine only: the trainer's optimizer writes through the data-parallel buffers, which no version counter
        records."""
        if self._body is None or self.placement is None or self.placement.side != "engine":
            return []
        return self._body[0].stale()

    # ---- engine
    def bind_engine_state(self, *, vllm_config: Any, layer_prefix: str) -> None:
        from . import engine as glm_engine

        if self.placement is None or self.placement.side != "engine":
            raise PlacementError(f"{layer_prefix}: engine state binds an engine-placed layer")
        self.engine_state = glm_engine.bind_layer_state(self, vllm_config, layer_prefix)
        scheduler = vllm_config.scheduler_config
        self.engine_token_capacity = max(scheduler.max_num_batched_tokens, scheduler.max_num_seqs)
        # The pooled persistent workspace serves serialized invocations on a worker. Overlapping
        # microbatches require separate scratch regions, and keep the normal grouped exchange.
        self.engine_overlaps_microbatches = vllm_config.parallel_config.use_ubatching

    def engine_parameter_banks(self, *, overlapping_microbatches: bool = False):
        """Group named weights that are consumed together in the BF16 engine."""
        if self.geom.checkpoint_fp8:
            return ()
        qkv = () if self.is_kda else ((self.sparse.q_a_proj.weight, self.sparse.kv_a_proj_with_mqa.weight),)
        if self.is_dense or overlapping_microbatches:
            return qkv
        experts = [self.mlp.experts[str(i)] for i in self.mlp.held_experts()] + [self.mlp.shared_experts]
        gate_up = [proj.weight for expert in experts for proj in (expert.gate_proj, expert.up_proj)]
        return (*qkv, gate_up, [expert.down_proj.weight for expert in experts])

    def prepare_engine_execution(self) -> None:
        """Build weight-backed engine views inside vLLM's weight allocation scope before profiling or capture. The
        first layer prepared in the process also launches every row class of the engine's derived DeepGEMM kernels
        once (``prebuilt_sweep.warm_engine``: rank-local, the same order on every rank), so none compiles while
        serving."""
        from . import prebuilt_sweep

        rows = getattr(self, "engine_token_capacity", None) or prebuilt_sweep.bounds(self.deployment)["engine"]
        if self.placement is not None:                 # the running engine's own placement over the declared one
            engine = replace(self.deployment.engine, tp=self.placement.tp.size, ep=self.placement.ep.size)
            prebuilt_sweep.warm_engine(self.geom, replace(self.deployment, engine=engine), rows=rows)
        if self.deployment.projection == "fp8_checkpoint":
            already_prepared = self._body is not None
            block = self.body()
            if already_prepared:
                block.refresh(derive=False)

        elif (not self.is_dense and not self.geom.checkpoint_fp8
              and not getattr(self, "engine_overlaps_microbatches", False)):
            block = self.body()
            live = self.mlp.weights(f"{self.checkpoint_prefix()}.mlp") if block.p.persistent is not None else block.w.ffn
            capacity = getattr(self, "engine_token_capacity", self.deployment.max_num_batched_tokens)
            block.p.prepare_engine_experts(live, block.tp, block.ep, capacity)

    def zero_engine_caches(self) -> int:
        from . import engine as glm_engine

        return glm_engine.zero_layer_state(self.engine_state)

    # ---- forward
    def forward(self, x, seq=None):
        from . import engine as glm_engine

        return glm_engine.run(self, self._forward_impl, (x,), {"seq": seq})

    def _forward_impl(self, x, seq=None):
        if not profile.ON:
            return self._forward_body(x, seq)
        with profile.scope(self.placement, self.index, "other"):
            out = self._forward_body(x, seq)
        if torch.is_grad_enabled():
            profile.backward_marks(self.index, x, out)
        return out

    def _forward_body(self, x, seq=None):
        if self.placement is not None and self.placement.side == "engine":
            from . import engine as glm_engine

            return glm_engine.layer_step(self, x, seq)
        # Under sequence parallelism ``x`` is this rank's chunk; ``seq`` describes every packed row.
        tokens = x.shape[0] * (self.placement.tp.size if self.sequence_parallel() else 1)
        return self.body().forward_train(x, packed_rows(seq, tokens, x.device))

    def abstract_output(self, x, seq=None):
        return torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)


class GlmFinal(_Member, Component):
    """Stream mean and the final GLM RMSNorm: streams ``[T, hc_mult, hidden]`` -> hidden rows bf16 ``[T, hidden]``.
    Row-wise: under sequence parallelism it maps this rank's chunk to its chunk (the head gathers), and the norm
    weight's gradient is a per-chunk partial."""

    NATIVE_LAYOUT = TokenLayoutContract(TokenLayoutEffect.PRESERVE)
    SEQUENCE_GRADIENT_REDUCTION = True

    def __init__(self, geom: gcfg.GlmGeometry, deployment: gcfg.Deployment, *, device="meta") -> None:
        super().__init__()
        self.geom, self.deployment = geom, deployment
        self.weight = _p((geom.hidden,), torch.bfloat16, device)

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        return {"weight": replicated()}

    def facts(self) -> Mapping[str, Any]:
        return {"kind": "glm53_final", "hidden": self.geom.hidden, "streams": self.geom.hc_mult,
                "rms_eps": self.geom.rms_norm_eps, "mean": "fp32_left_to_right"}

    def _place(self, placement: Placement) -> None:
        admit_placement(self.geom, self.deployment, placement, self.require_placed("_place"))
        self.weight.requires_grad_(placement.side == "trainer")

    def forward(self, x):
        from .layers import hyperhead, rms

        if not profile.ON:
            return rms(hyperhead(x), self.weight, self.geom.rms_norm_eps)
        with profile.scope(self.placement, None, "final"):
            return rms(hyperhead(x), self.weight, self.geom.rms_norm_eps)

    def abstract_output(self, x):
        return torch.empty((x.shape[0], x.shape[-1]), dtype=torch.bfloat16, device=x.device)


register_capture_component(GlmEmbed, sequence_context=True)
register_capture_component(GlmLayer, sequence_context=True)
register_capture_component(GlmFinal)


class Glm5NextForConditionalGeneration(_Member, nn.Module):
    """The text tower over packed tokens: ``input_ids [T]`` -> FP32 logits ``[T, vocab]`` (the BF16 head GEMM widened
    exactly). The vision tower and MTP are excluded by declaration."""

    def __init__(self, hf_config, *, device: str | torch.device = "meta",
                 deployment: gcfg.Deployment | None = None) -> None:
        super().__init__()
        self.config = hf_config
        geom = self.geom = geometry_of(hf_config)
        self.deployment = deployment = gcfg.deployment_from_env(geom) if deployment is None else deployment
        gcfg.admit(geom, deployment)
        self.embed = GlmEmbed(geom, deployment, device=device)
        self.layers = nn.ModuleList(GlmLayer(geom, deployment, i, device=device) for i in range(len(geom.layers)))
        self.norm = GlmFinal(geom, deployment, device=device)
        self.head = inn.LMHead(vocab=geom.vocab_size, hidden=geom.hidden, logits_dtype="bf16", device=device)

    def members(self) -> list:
        return [self.embed, *self.layers, self.norm]

    def pipeline_layers(self):
        return list(self.layers)

    def forward(self, input_ids: torch.Tensor, seq=None) -> torch.Tensor:
        x = self.embed(input_ids, seq=seq)
        for layer in self.layers:
            x = layer(x, seq=seq)
        return self.head(self.norm(x))

    # ---- engine (vLLM)
    @staticmethod
    def engine_prefix_cache_key():
        # Every state at a 64-token boundary is causal. The shared model-owned
        # block-key hook also includes the version of the weights in the hash.
        return lambda prompt_len, start, end: None

    def engine_mamba_state_layout(self, tp):
        if gcfg.kda_state_cache(self.geom, self.deployment) != "mamba_align":
            return None
        from isoexec.ops.kda.glm_sm100.vllm_cache import native_state_shapes

        return {"shapes": native_state_shapes(self.geom.linear_num_heads // tp),
                "dtypes": ["bfloat16", "uint8"], "hash_block_size": 64, "checkpoint_owner": "vllm"}

    @staticmethod
    def engine_settings() -> dict:
        from . import engine as glm_engine

        return glm_engine.engine_settings()

    # ---- trainer (Megatron)
    @staticmethod
    def bind_trainer_state(module: nn.Module, checkpoint_path: str) -> dict:
        """After the trainer's weights load: nothing host-side to bind; reports the bodies built."""
        layers = [m for m in module.modules() if isinstance(m, GlmLayer)]
        for layer in layers:
            layer.body()                  # built here: adopts the loaded operands and the masters' state
        return {"layers": len(layers), "checkpoint": checkpoint_path}

    def refresh_derived_weights(self) -> int:
        return sum(layer.refresh_derived_weights() for layer in self.layers)


CONFIG_CLASS = Glm5NextConfig

def compare_operands(trainer_layers, engine_layers) -> dict:
    """The byte-equality check "engine operands == trainer operands after a sync", over layers of one
    process (the tests; a colocated run): every operand tensor BOTH sides hold (``GlmLayer.operand_bytes``; under
    TP the same shard, under different EP degrees the experts both hold) is compared byte for byte. Returns
    ``{"tensors", "bytes", "differ", "first", "only_trainer", "only_engine", "engine_masters"}``; raises nothing
    (the caller decides). Across processes the same check is the digest lines of ``report_operands`` read by
    ``examples/check_glm53_operands.py``."""
    out = {"tensors": 0, "bytes": 0, "differ": 0, "first": None, "only_trainer": 0, "only_engine": 0,
           "engine_masters": sum(layer.fp8_masters() for layer in engine_layers)}
    for a, b in zip(trainer_layers, engine_layers, strict=True):
        mine, theirs = a.operand_bytes(), b.operand_bytes()
        out["only_trainer"] += len(set(mine) - set(theirs))
        out["only_engine"] += len(set(theirs) - set(mine))
        for name in sorted(set(mine) & set(theirs)):
            x, y = mine[name], theirs[name]
            if x.shape != y.shape:
                bad = max(x.numel(), y.numel())
            else:
                bad = int((x != y.to(x.device)).sum())
            out["tensors"] += 1
            out["bytes"] += x.numel()
            out["differ"] += bad
            if bad and out["first"] is None:
                out["first"] = name
    return out


__all__ = ["CONFIG_CLASS", "Glm5NextConfig", "Glm5NextForConditionalGeneration", "GlmEmbed", "GlmFinal", "GlmLayer",
           "admit_placement", "compare_operands", "geometry_of", "packed_rows"]
