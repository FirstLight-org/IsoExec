"""Projection and MoE bindings for the GLM-5.3-Flash model (
``ops/mm/glm_fp8_sm100``, ``ops/moe/glm_checkpoint_sm100``). The model path calls only what is declared here.

    Projections.linear(x, weight, tp=None)        ``F.linear`` without a bias over the last axis
    Projections.linear_heads(x, weight, tp)       the same for this TP rank's OUTPUT rows (attention heads)
    Projections.mlp(x, weights, tp=None)          the clamped SwiGLU MLP (dense layers):
                                                  down(silu(min(gate x, 10)) * clamp(up x))
    Projections.moe(x, weights, ep=None, tp=None) router + routed experts + shared expert + combine
    Projections.implementation        the id that enters ``config.program_identity`` through ``Deployment.projection``

Every entry is row-invariant (a row's bits do not depend on the other rows of the launch) and differentiable in x and
the weights' BF16 masters.

Bindings:
* ``Bf16MasterProjections`` (``projection = "bf16_master"``) runs the shared BF16 GEMM providers for forward
  and backward. The official BF16 checkpoint supplies these weights directly. GLM applies the routing weight
  after the expert down projection.
* ``Fp8CheckpointProjections`` (``projection = "fp8_checkpoint"``) -- the FP8 kernel's training contract
  (``mm.glm_fp8_sm100.ue8m0``, ``moe.glm_checkpoint_sm100.ue8m0``; reducer ``mxchain32.e4m3_e4m3.ue8m0``) with
  load-time checkpoint codes: the trainer holds BF16 masters; the forward on both sides runs FP8 operands that are
  the RELEASED codes (``requantize`` of the checkpoint's own codes and multipliers) until a tensor's master is
  updated, and ``requantize_master`` of the master from then on (the trainer's ``refresh`` after an optimizer step,
  for exactly the tensors whose master changed); an engine runs the operand bytes the weight stream delivers and
  never requantizes. The backward is straight-through at BF16-operand / FP32-accumulation precision with dx and
  dW (``project_train`` / ``project_backward``, ``expert_rows_backward``). Schedules come from their deployment
  declaration (``deployment.projection_schedule``). Weight gradients are deterministic per batch, not
  batch-invariant.

    Projections.adopt(weights)                hold the loaded operands; record the masters' state (the baseline)
    Projections.refresh(weights, derive)      after the masters changed: the trainer derives, an engine receives
    Projections.stale(weights)                held operands whose master was written since (version counters)

Tensor and expert parallelism (``fp8_checkpoint`` only; transports: ``parallel.py``, NCCL or multiplexed):

* a row-parallel projection (``ProjWeight.shards = tp``: the sparse layer's ``o_proj``, the dense ``mlp.down_proj``) is
  held as this rank's K shard; its operand is the shard of the whole operand (both requantizations are
  block-local: the bytes of ``Ue8m0Weight.k_shard(rank, tp)``), the rank runs its ``d_max / tp`` segments
  (``project(..., tp_degree=tp)``) and the FP32 roots are merged in rank order by the adjacent-pair tree
  (``tp.merge`` = the FP8 kernel's ``tp_merge``), one rounding to BF16 after the merge. Backward: the merge is a sum
  of per-rank addends (the incoming gradient goes to every rank's root unchanged), then ``project_backward`` on the
  shard: this rank's K slice of dX and of dW (the bits of the slice of the TP 1 gradients).
* an output-row shard (``linear_heads``: ``q_b_proj`` rows of this rank's heads) leaves a per-rank partial dX: the
  FP32 partials are summed over the TP group in rank order before the one rounding.
* dense MLP: gate / up are column-parallel (a rank holds the weight rows of its ``I / tp`` output features -- an
  output element is a chain over K of its own weight row, so the rank's FP32 roots are the slice of the whole
  projection's; ``requantize_master`` is block-local, so the operand of the row shard is the slice of the whole
  operand), the activation is element-wise, and the rank's features ARE its K shard of the row-parallel down.
  Nothing of the activation crosses ranks. Backward: dh, d_down, d_gate, d_up are the rank's slices; dx is a sum
  over all output features, so the ranks' FP32 partials (``dx_gate + dx_up``) are summed in rank order before the
  one rounding (deterministic per placement; TP 1 runs one chain over all features).
* MoE at EP 1 under TP > 1, without autograd (engine steps): every TP rank holds every expert; the rows are
  computed ONCE, each on its home rank (``parallel.engine_home``), and gathered as bytes. With autograd every rank
  runs all rows (a rank needs the complete gradient of every expert it holds).
* MoE at EP > 1: ``ep.ep_moe_train`` (autograd) / ``ep.ep_moe_forward`` (no autograd, ``_ep_forward``) over the
  ranks' home rows (``parallel.train_home`` / ``engine_home``); ownership is ``ep.contiguous_map`` only, the shared
  expert is computed at home. EP = 1 with autograd is ``ep.ep_moe_train`` on one rank.

``STAND_INS`` is the one list of everything on the model path that is not the final thing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os

import torch
from torch.nn import functional as F

GLM_FP8_BLOCK = (128, 128)
SWIGLU_LIMIT = 10.0
ROUTED_SCALE = 2.5

#: Implementation notes included in the model facts.
STAND_INS = {
    "projection.bf16_master": "The BF16 binding decodes checkpoint weights at load. Shipped deployments use fp8_checkpoint.",
    "operand.raw_bytes_as_bf16": "The runtimes transport FP8 codes and exponents as raw bytes in BF16 parameters. The compute operand has its own stable storage.",
    "engine.no_fp8_masters": "Engines hold operand bytes. Trainers retain the masters and requantize changed weights.",
    "engine.ep1_expert_memory": "At EP 1, every TP rank holds every expert. Check preflight memory before choosing this placement.",
    "mlp.fp8_dense_composition": "Dense MLP composes the FP8 projections with clamped SwiGLU and merges K-sharded output roots.",
    "mlp.bf16_activation": "The BF16 binding evaluates SwiGLU with PyTorch.",
    "moe.engine_exchange_graphs": "Each rank captures its capacity ladder in a shared CUDA graph pool. Preflight estimates pool memory from the declaration.",
    "moe.ep_backward_small_rows": "With fewer than 16 home rows, the expert input gradient can differ across EP placements. The forward is tested independently.",
    "trainer.per_placement_bound": "KDA gate, time-bias, convolution and mHC gradients can exceed the BF16 quantization bound across placements.",
    "head.dgrad_cublas": "The head input gradient uses a cuBLAS BF16 GEMM and can depend on batch shape.",
    "tests.cell_budget": "Multiplexed GPU tests estimate peak allocations from the checkpoint and placement before allocating.",
    "moe.router_backward_dtype": "The FP32 router weight gradient is rounded to its BF16 parameter dtype.",
    "tp.replicated_compute": "TP replicates the indexer, selector, token-wise input projections, mHC boundaries and norms.",
    "parallel.nccl_unexercised": "Logical-rank tests simulate transport. The multi-rank preflight and SkyRL run exercise NCCL.",
    "head.tp": "The runtime LM head applies vocabulary parallelism over its TP group.",
    "kda.projections": "KDA uses BF16 weights and the KDA operator package.",
    "head.hyperhead": "The four-stream mean uses a left-to-right FP32 sum followed by a BF16 rounding.",
    "embedding.backward": "The embedding gradient accumulates contributions per token ID in packed order.",
    "mhc.autograd": "The model supplies autograd bindings for the mHC split and merge kernels.",
    "logprobs.bf16_logits": "The head returns BF16 logits which are widened to FP32 for log probabilities.",
    "runtime.pp_cp_sp": "The placement check admits TP and EP. PP, CP and SP are currently refused.",
    "engine.private_pools": "The model stores state indexed by vLLM block IDs in separate buffers. Budget for the additional cache storage.",
    "engine.graphs_over_nccl": "Multi-rank decode graphs capture fixed-split NCCL exchanges and select a capacity for each MoE layer.",
    "engine.prefix_caching": "Resuming pooled selector and recurrent KDA state from a shared prefix requires model-specific boundary support.",
}


class EngineRequantizeRefused(RuntimeError):
    """``GLM_ENGINE_REQUANTIZE``: something asked a side that holds NO master of an FP8 tensor (an engine) to derive that tensor's operand from a master, to record a master's state, or to differentiate through it.
    An engine runs the operand bytes the load and the weight stream delivered; the trainer alone holds masters and
    requantizes."""

    code = "GLM_ENGINE_REQUANTIZE"

    def __init__(self, name: str, asked: str):
        super().__init__(f"{self.code}: {name or 'an FP8 projection'} has no master on this side (an engine holds the "
                         f"operand bytes only); refused: {asked}")
        self.name, self.asked = name, asked


@dataclass
class ProjWeight:
    """A projection weight as the checkpoint stores it. ``codes`` / ``scale`` (E4M3 [N, K], FP32 multipliers per
    128 x 128 block) for an FP8 tensor, ``master`` the BF16 weight (the checkpoint's own for BF16 tensors, the exact
    decode otherwise). ``master`` None: an FP8 tensor on a side that holds no masters (an engine under
    ``fp8_checkpoint``) -- the registered operand is then all there is, and every request to derive
    from a master is refused by name (``EngineRequantizeRefused``)."""
    master: torch.Tensor | None
    codes: torch.Tensor | None = None
    scale: torch.Tensor | None = None
    name: str = ""
    fp8: bool = False            #: an FP8 tensor of the checkpoint (``fp8_checkpoint`` runs its requantized master)
    cache: dict = field(default_factory=dict, repr=False)
    shards: int = 1              #: > 1: ``master`` is this rank's K shard of a row-parallel projection (TP degree)
    #: the REGISTERED operand of an FP8 tensor (hosted model): ``(codes, exponents)``, the E4M3 bytes ``[N, K]`` and
    #: the UE8M0 bytes ``[N / 128, K / 128]`` as raw bytes typed BF16 (``runtime.Proj``) -- loaded as ``requantize``
    #: of the checkpoint's own codes, rewritten by the trainer once the master was updated, streamed with every
    #: weight update. None: the in-process model, whose operand starts from ``codes`` / ``scale`` (the checkpoint's).
    operand: tuple | None = None

    def __post_init__(self):
        if self.master is None and (not self.fp8 or self.operand is None):
            raise ValueError(f"{self.name}: a weight without a master is an FP8 tensor with a registered operand")

    @property
    def shape(self) -> tuple:
        """``(N, K)`` of the tensor this side holds (a shard under TP), with or without a master."""
        if self.master is not None:
            return tuple(self.master.shape)
        codes = self.operand[0]                       # raw bytes typed BF16: [N, K / 2]
        return (int(codes.shape[0]), 2 * int(codes.shape[1]))

    @property
    def trained(self) -> bool:
        """Whether autograd reaches this weight's master (never on a side without one)."""
        return self.master is not None and self.master.requires_grad

    def version(self):
        """The write counter a held operand is checked against (``stale``): the master's; without a master the
        registered operand's own (an engine: a weight update that bypassed the refresh)."""
        if self.master is not None:
            return self.master._version
        return tuple(p._version for p in self.operand)

    @staticmethod
    def from_checkpoint(weight, scale=None, name=""):
        if weight.dtype == torch.bfloat16:
            return ProjWeight(weight.contiguous(), name=name)
        from isoexec.core.checkpoint_quant import decode_checkpoint_weight

        master = decode_checkpoint_weight(weight, scale, "glm_fp8").to(torch.bfloat16)
        return ProjWeight(master, weight, scale, name, fp8=True)


@dataclass
class MlpWeights:
    gate: ProjWeight
    up: ProjWeight
    down: ProjWeight

    def trainable(self):
        """The masters (none on a side that holds none)."""
        named = {"gate_proj": self.gate.master, "up_proj": self.up.master, "down_proj": self.down.master}
        return {k: v for k, v in named.items() if v is not None}


@dataclass
class MoeWeights:
    """Router (BF16 [E, hidden], FP32 bias [E]) and the experts this rank holds: ``experts[i]`` is global expert
    ``ids[i]`` (ascending), the shared expert (id E) last. ``ids`` None: every expert (EP = 1)."""
    router: torch.Tensor
    bias: torch.Tensor
    experts: list            # MlpWeights of the held experts, the shared expert last
    top_k: int
    cache: dict = field(default_factory=dict, repr=False)
    ids: tuple | None = None

    def __post_init__(self):
        if self.ids is None:
            self.ids = tuple(range(len(self.experts)))
        self.ids = tuple(int(i) for i in self.ids)
        if len(self.ids) != len(self.experts) or list(self.ids) != sorted(set(self.ids)) or self.ids[-1] != self.count:
            raise ValueError("held experts: ascending global ids, the shared expert (id E) last")

    @property
    def count(self):
        """Routed experts of the MODEL (the router's rows), whatever this rank holds."""
        return self.router.shape[0]

    def trainable(self):
        out = {"gate.weight": self.router}
        for i, e in zip(self.ids, self.experts):
            tag = "shared_experts" if i == self.count else f"experts.{i}"
            for k, v in e.trainable().items():
                out[f"{tag}.{k}"] = v
        return out


# ------------------------------------------------------------------------------------------- router (both bindings)
def route_forward(x, router, bias, top_k, *, return_logits=False):
    from isoexec.ops.moe.router_sm100 import ops as r

    return r.route(x, router, routing=r.GROUPED, top_k=top_k, expert_bias=bias,
                         routed_scale=ROUTED_SCALE, return_logits=return_logits)


def route_backward(dw, x, router, bias, logits, top_k):
    """The router's BF16 input derivative and FP32 parameter derivative before any EP reduction."""
    from isoexec.ops.moe.router_sm100 import ops as r

    dx, dr, _, _ = r.route_backward(dw.float().contiguous(), x, router, logits, routing=r.GROUPED,
                                    top_k=top_k, expert_bias=bias, routed_scale=ROUTED_SCALE)
    return dx, dr


class _Route(torch.autograd.Function):
    """``router_sm100`` forward (ids ascending, FP32 route weights) with its native backward."""

    @staticmethod
    def forward(ctx, x, router, bias, top_k):
        ids, w, logits = route_forward(x.detach(), router.detach(), bias, top_k, return_logits=True)
        ctx.save_for_backward(x, router, bias, logits)
        ctx.top_k = top_k
        ctx.mark_non_differentiable(ids)
        return ids, w

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, _, dw):
        x, router, bias, logits = ctx.saved_tensors
        dx, dr = route_backward(dw, x, router, bias, logits, ctx.top_k)
        return dx, dr.to(router.dtype), None, None


def route(x, w: MoeWeights):
    """``(ids int32 [T, top_k] ascending expert ids, weights fp32 [T, top_k])``."""
    if torch.is_grad_enabled() and (x.requires_grad or w.router.requires_grad):
        return _Route.apply(x, w.router, w.bias, w.top_k)
    return route_forward(x, w.router, w.bias, w.top_k)



# --------------------------------------------------------------------------------------------- bf16_master binding
class Bf16MasterProjections:
    implementation = "bf16_master"
    backward = "bf16_provider_chain"

    def refresh(self, weights, derive: bool = True) -> int:
        """Nothing is derived from the masters under this binding."""
        return 0

    def stale(self, weights) -> list:
        return []

    @staticmethod
    def _single(*groups):
        if any(g is not None for g in groups):
            raise NotImplementedError("bf16_master runs at TP 1 / EP 1 (config.admit: GLM_PROJECTION_PARALLEL)")

    def linear(self, x, weight: ProjWeight, tp=None):
        from isoexec.models.deepseek_v4_1_flash.providers import install_projection_gemm
        from isoexec.ops.mm.deepgemm_sm100 import bf16

        self._single(tp)
        if weight.master is None:
            raise EngineRequantizeRefused(weight.name, "the bf16_master binding (it runs the masters)")
        install_projection_gemm()
        return bf16.linear(x, weight.master)

    def linear_heads(self, x, weight: ProjWeight, tp):
        return self.linear(x, weight, tp)

    @staticmethod
    def _swiglu(g, u):
        """bf16(silu(min(g, 10)) * clamp(u, -10, 10)), FP32 element-wise."""
        return (F.silu(g.float().clamp_max(SWIGLU_LIMIT)) * u.float().clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)).to(g.dtype)

    def mlp(self, x, w: MlpWeights, tp=None):
        self._single(tp)
        return self.linear(self._swiglu(self.linear(x, w.gate), self.linear(x, w.up)), w.down)

    def moe(self, x, w: MoeWeights, ep=None, tp=None, decode=False):
        self._single(ep, tp)
        return self._moe(x, w)

    def _moe(self, x, w: MoeWeights):
        """Routed experts on their own rows; at the token: one FP32 chain over its routed experts in ascending expert
        id, ``acc = acc + root * weight``, then the shared expert's root, one rounding to BF16."""
        ids, scores = route(x, w)
        t, k = ids.shape
        flat = ids.long().reshape(-1)
        order = torch.argsort(flat, stable=True)          # expert-major; inside an expert: token order
        experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
        token = order // k
        outs, off = [], 0
        for e, c in zip(experts.tolist(), counts.tolist()):
            outs.append(self.mlp(x.index_select(0, token[off:off + c]), w.experts[e]))
            off += c
        roots = torch.cat(outs)                           # [T * k, hidden] BF16, expert-major
        where = torch.empty_like(order)
        where[order] = torch.arange(order.numel(), device=order.device)
        where = where.view(t, k)
        acc = torch.zeros(t, x.shape[1], dtype=torch.float32, device=x.device)
        for slot in range(k):                             # slot order == ascending expert id per token
            acc = acc + roots.index_select(0, where[:, slot]).float() * scores[:, slot:slot + 1]
        return (acc + self.mlp(x, w.experts[w.count]).float()).to(x.dtype)


# ------------------------------------------------------------------------------------------ fp8_checkpoint binding
def _swiglu_backward(gu, dh, inter):
    """Gradient of ``h = silu(min(g, 10)) * clamp(u, -10, 10)`` at the forward's FP32 roots ``gu = g | u`` (the
    rounding of h to BF16 passed straight through; the formula of the FP8 kernel's expert backward): FP32 ``[R, 2I]``."""
    g, u = gu[:, :inter], gu[:, inter:]
    gc, uc = g.clamp(max=SWIGLU_LIMIT), u.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    sig = torch.sigmoid(gc)
    return torch.cat([dh * uc * (sig * (1.0 + gc * (1.0 - sig))) * (g <= SWIGLU_LIMIT),
                      dh * (gc * sig) * (u.abs() <= SWIGLU_LIMIT)], dim=1)


class _DenseMlp(torch.autograd.Function):
    """The dense MLP on the FP8 kernel's pieces. Forward: FP32 gate | up roots, ``moe.ue8m0.swiglu``, down under its
    schedule (the no-grad program; at TP > 1 this rank's ``I / tp`` features of gate | up and of h, through its K
    shard of down, the FP32 roots merged by ``tp.merge``, one rounding). Backward: ``ue8m0.project_backward`` three
    times with the activation's derivative in FP32 between them, as the expert program's backward: dh stays FP32
    (at TP > 1 this rank's K slice, which is all its features need), dx is one rounding of dx_gate + dx_up (at
    TP > 1 of the rank-ordered FP32 sum of the ranks' ``dx_gate + dx_up``)."""

    @staticmethod
    def forward(ctx, x, gate_master, up_master, down_master, held, schedules, tp):
        from isoexec.ops.mm.glm_fp8_sm100 import ue8m0

        x = x.detach().contiguous()
        gu, h, y = _dense_forward(x, held, schedules, tp)
        ctx.state = (x, gu, h, held, (gate_master.dtype, up_master.dtype, down_master.dtype), tp)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        from isoexec.ops.mm.glm_fp8_sm100 import ue8m0

        x, gu, h, held, dtypes, tp = ctx.state
        need = ctx.needs_input_grad
        inter = gu.shape[1] // 2
        dh, d_down = ue8m0.project_backward(dy, held[2], h if need[3] else None)
        d_gu = _swiglu_backward(gu, dh, inter)
        dxg, d_gate = ue8m0.project_backward(d_gu[:, :inter], held[0], x if need[1] else None)
        dxu, d_up = ue8m0.project_backward(d_gu[:, inter:], held[1], x if need[2] else None)
        cast = lambda g, dtype: None if g is None else g.to(dtype)
        dx = None
        if need[0]:
            dx = dxg + dxu                                   # FP32: this rank's output features' part of dx
            dx = (dx if tp is None else tp.sum(dx)).to(x.dtype)
        return (dx, cast(d_gate, dtypes[0]), cast(d_up, dtypes[1]), cast(d_down, dtypes[2]), None, None, None)


def _dense_forward(x, held, schedules, tp):
    """``(gu FP32 [R, 2 I'], h BF16 [R, I'], y BF16 [R, N])``, ``I'`` the features this rank holds: all ``I`` at
    TP 1; at TP > 1 the ``I / tp`` whose gate / up weight rows it holds, which are its K shard of down."""
    from isoexec.ops.mm.glm_fp8_sm100 import ue8m0
    from isoexec.ops.moe.glm_checkpoint_sm100 import ue8m0 as moe

    gu = torch.cat([ue8m0.project(x, held[0], schedule=schedules[0], dtype=torch.float32),
                    ue8m0.project(x, held[1], schedule=schedules[1], dtype=torch.float32)], dim=1).contiguous()
    h = moe.swiglu(gu)
    if tp is None:
        return gu, h, ue8m0.project(h, held[2], schedule=schedules[2], dtype=torch.bfloat16)
    if not held[0].n == held[1].n == held[2].k:
        raise ValueError(f"dense MLP at tp {tp.size}: gate / up hold {held[0].n} / {held[1].n} output features, the "
                         f"K shard of down {held[2].k}")
    root = ue8m0.project(h, held[2], schedule=schedules[2], tp_degree=tp.size, dtype=torch.float32)
    return gu, h, tp.merge(root).to(torch.bfloat16)


class _HeadProject(torch.autograd.Function):
    """A projection whose OUTPUT rows are this TP rank's (``q_b_proj``: the rows of its attention heads). A row is a
    chain over K of its own weight row: the forward is the slice of the whole projection. Backward
    (``ue8m0.project_backward``): dW is this rank's rows; dX is this rank's partial of a sum over all output rows, so
    the FP32 partials are summed over the TP group in rank order and rounded once."""

    @staticmethod
    def forward(ctx, x, master, held, schedule, tp):
        from isoexec.ops.mm.glm_fp8_sm100 import ue8m0

        ctx.state = (x.detach(), held, tp, x.dtype, master.dtype)
        return ue8m0.project(ctx.state[0], held, schedule=schedule, dtype=torch.bfloat16)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        from isoexec.ops.mm.glm_fp8_sm100 import ue8m0

        x, held, tp, x_dtype, master_dtype = ctx.state
        need_dx, need_dw = ctx.needs_input_grad[:2]
        dx, dw = ue8m0.project_backward(dy, held, x if need_dw else None)
        return (tp.sum(dx).to(x_dtype) if need_dx else None, dw.to(master_dtype) if need_dw else None, None, None, None)


class _ExpertMasters(torch.autograd.Function):
    """The hosted model registers one Parameter per expert projection; ``ep.ep_moe_train`` takes the local experts'
    stacked masters ``gate_up [G, 2I, H]`` / ``down [G, H, I]``, of which its forward reads the dtype only (the
    forward runs the packed FP8 operands) and to which its backward returns the gradients. This node stands for the
    stack without building it: two tensors of the stacked SHAPE over one element each, and a backward that hands
    every master the view of its rows (a copy when only some masters are trained, so the stacked gradients are
    released). ``masters``: (gate, up, down) per local expert in the pack's order."""

    @staticmethod
    def forward(ctx, *masters):
        groups = len(masters) // 3
        (inter, hidden), dev = masters[0].shape, masters[0].device
        ctx.dtypes = tuple(m.dtype for m in masters)
        direct = all(t == torch.bfloat16 for t in ctx.dtypes)
        dtype = torch.bfloat16 if direct else torch.float32
        return (torch.zeros(1, dtype=dtype, device=dev).expand(groups, 2 * inter, hidden),
                torch.zeros(1, dtype=dtype, device=dev).expand(groups, hidden, inter))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, d_gate_up, d_down):
        need, dtypes = ctx.needs_input_grad, ctx.dtypes
        inter = d_down.shape[-1]
        keep = (lambda t: t) if all(need) else (lambda t: t.clone())
        grads = [None] * len(need)
        for i in range(len(need) // 3):
            parts = (d_gate_up[i, :inter], d_gate_up[i, inter:], d_down[i])
            for j in range(3):
                if need[3 * i + j]:
                    grads[3 * i + j] = keep(parts[j]).to(dtypes[3 * i + j])
        return tuple(grads)


class _plain:
    """No autograd and NOT inference mode: held operands are derived at the first forward (the engine's runs under
    ``torch.inference_mode``) and rewritten in place at every weight update (outside it), so they must be ordinary
    tensors."""

    def __enter__(self):
        self._modes = (torch.inference_mode(False), torch.no_grad())
        for mode in self._modes:
            mode.__enter__()

    def __exit__(self, *exc):
        for mode in reversed(self._modes):
            mode.__exit__(*exc)
        return False


def _registered(weight: ProjWeight):
    """``(codes E4M3 [N, K], exponents uint8 [N / 128, K / 128])``: views of ``weight``'s registered operand (raw
    bytes typed BF16)."""
    codes, exponents = (t.detach().view(torch.uint8) for t in weight.operand)
    return codes.view(torch.float8_e4m3fn), exponents


def _register(weight: ProjWeight, new, changed: bool = True) -> None:
    """Write the operand ``new`` (``Ue8m0Weight``) into ``weight``'s registered operand, if it has one.

    The registered operand is a Parameter that does not require a gradient, and a trainer host may treat such a
    tensor as immutable: SkyRL's model offload keeps the FIRST host copy of every frozen Parameter
    (``param._offload_cpu_data``, ``megatron_utils.offload_megatron_model_to_cpu``) and restores it at every
    reload. ``changed``: drop that copy, so the next offload takes the bytes written here."""
    if weight.operand is not None:
        codes, exponents = _registered(weight)
        codes.copy_(new.codes)
        exponents.copy_(new.exponents)
        if changed:
            for parameter in weight.operand:
                if getattr(parameter, "_offload_cpu_data", None) is not None:
                    parameter._offload_cpu_data = None


class _Release(torch.autograd.Function):
    """Identity on the MoE's input whose backward runs AFTER the MoE's own backward: it drops the pack's dequantized
    BF16 operands (2 B per expert parameter, built by ``expert_rows_backward`` at the first backward and kept by
    the FP8 kernel's ``PackedExperts``), so a trainer holds them for one MoE layer at a time, not for all."""

    @staticmethod
    def forward(ctx, x, packed):
        ctx.packed = packed
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        ctx.packed.__dict__.pop("_dequantized", None)
        return grad, None


class Fp8CheckpointProjections:
    """FP8 training with checkpoint codes and updatable BF16 masters.

    The trainer holds BF16 masters. The forward on BOTH sides runs FP8 operands held per weight:

    * at load: the RELEASED weight -- ``ue8m0.requantize(codes, scale)`` of the checkpoint's own E4M3 codes and
      FP32 block multipliers (the hosted model registers these bytes beside the master, ``runtime.Proj.codes`` /
      ``.exponents``; the in-process model derives them from ``ProjWeight.codes`` / ``.scale``). Until a tensor's
      master is updated both sides run exactly the released codes.
    * after an optimizer step (``refresh(derive=True)``, the trainer): a tensor whose master CHANGED (the master's
      digest, ``ops.digest``, against the one recorded when its operand was last set: ``adopt``) gets
      ``ue8m0.requantize_master(master)``, written into the storage the forward reads and into the registered
      operand; a tensor whose master did not change keeps its bytes.
    * after a weight update (``refresh(derive=False)``, an engine): the registered operand arrived with the stream;
      it is copied into the storage the forward reads. An engine never requantizes.

    The backward is straight-through at BF16-operand / FP32-accumulation precision (``project_backward``,
    ``expert_rows_backward``) with dx and dW."""

    implementation = "fp8_checkpoint"
    backward = "ue8m0_straight_through"

    def __init__(self, deployment=None):
        """``deployment``: the FP8 kernel's declaration (``mm.glm_fp8_sm100.deployment.Deployment``; default their
        ``PRODUCTION``). Schedules are derived from it per weight name and shape."""
        from isoexec.ops.mm.glm_fp8_sm100 import deployment as dep

        self._dep = dep
        self.deployment = dep.PRODUCTION if deployment is None else deployment
        self._bf16 = Bf16MasterProjections()
        #: evidence of the last ``refresh``: operands re-derived by ``requantize_master`` / kept / received
        self.last_refresh = {"requantized": 0, "kept": 0, "received": 0}

    # ---- the forward's operands (cached on the weight)
    @staticmethod
    def _digests(masters) -> list:
        """One digest per master tensor (``ops.digest``: three 64-bit terms over the bytes): the state a later
        ``refresh`` compares the master with."""
        from isoexec.ops.digest.ops import digest_terms

        return digest_terms([m.detach() for m in masters])

    @staticmethod
    def _first(weight: ProjWeight):
        """The operand a weight starts with: the registered bytes (hosted), else ``requantize`` of the checkpoint's
        own codes (in-process), else -- a weight that never had codes -- ``requantize_master`` of its master."""
        from isoexec.ops.mm.glm_fp8_sm100 import ue8m0

        if weight.operand is not None:
            codes, exponents = _registered(weight)
            if weight.master is not None:
                codes, exponents = codes.clone(), exponents.clone()
            return ue8m0.Ue8m0Weight(codes, exponents, ue8m0.pack_weight_scales(exponents))
        if weight.codes is not None:
            return ue8m0.requantize(weight.codes, weight.scale)
        if weight.master is None:
            raise EngineRequantizeRefused(weight.name, "the first operand from requantize_master")
        return ue8m0.requantize_master(weight.master)

    def _held(self, weight: ProjWeight):
        if "ue8m0" not in weight.cache:
            n, k = weight.shape
            if weight.shards > 1 and (k % 512 or not self._dep.is_divisible(self.deployment, weight.name)):
                raise ValueError(f"{weight.name}: a K shard of {k} channels of a projection the FP8 kernel's "
                                 f"declaration does not shard, or not whole packed scale words (512 channels)")
            with _plain():
                held = self._first(weight)                             # of a K shard: the bytes of ``k_shard``
            schedule = self._dep.projection_schedule(self.deployment, weight.name, n, k * weight.shards)
            weight.cache["ue8m0"] = (held, schedule)
            weight.cache["version"] = weight.version()
        return weight.cache["ue8m0"]

    def schedule(self, weight: ProjWeight):
        return self._held(weight)[1]

    def operand(self, weight: ProjWeight):
        """The ``Ue8m0Weight`` the forward reads for ``weight`` (codes, block exponents, packed scales)."""
        return self._held(weight)[0]

    @staticmethod
    def _expert_slices(packed, i, inter):
        """Where expert ``i``'s (gate, up, down) operands live in the pack: ``(codes, exponents)`` views each."""
        b = inter // 128
        return ((packed.gate_up.codes[i, :inter], packed.gate_up.exponents[i, :b]),
                (packed.gate_up.codes[i, inter:], packed.gate_up.exponents[i, b:]),
                (packed.down.codes[i], packed.down.exponents[i]))

    def _fill_packed(self, w: MoeWeights, packed, mode: str) -> tuple:
        """Fill ``packed``'s storage, one expert tensor (gate, up, down) at a time, without stacking masters.
        ``mode``: ``"first"`` (the operand each tensor starts with, ``_first``), ``"receive"`` (an engine after a
        weight update: the registered bytes), ``"derive"`` (the trainer after an optimizer step: ``requantize_master``
        of every tensor whose master's digest changed, also written to its registered operand). The requantization
        is block-local, so gate and up are requantized on their own rows of ``gate | up``.
        Returns ``(tensors written, tensors kept)``."""
        from isoexec.ops.mm.glm_fp8_sm100 import ue8m0

        inter = w.experts[0].gate.shape[0]
        tensors = [p for e in w.experts for p in (e.gate, e.up, e.down)]
        changed = [True] * len(tensors)
        switched = w.cache.setdefault("switched", [False] * len(tensors))
        if mode == "derive":
            _require_masters(tensors, "refresh(derive=True): requantize_master of the expert masters")
            now = self._digests([p.master for p in tensors])
            before = w.cache.get("digests")
            if before is not None:
                changed = [a != b for a, b in zip(now, before)]
            w.cache["digests"] = now
        written = 0
        for i in range(len(w.experts)):
            for j, (codes, exponents) in enumerate(self._expert_slices(packed, i, inter)):
                p = tensors[3 * i + j]
                if not changed[3 * i + j]:
                    if mode == "derive" and switched[3 * i + j]:
                        # a tensor already on requantize_master: its registered operand is stated again from the
                        # bytes the forward reads (a host that restored an older copy of it cannot go unnoticed)
                        _register(p, ue8m0.Ue8m0Weight(codes, exponents, None), changed=False)
                    continue
                if mode == "derive":
                    new = ue8m0.requantize_master(p.master)
                    _register(p, new)
                    switched[3 * i + j] = True
                elif mode == "receive":
                    if p.operand is None:           # in-process: the transfer wrote the pack itself
                        continue
                    new = ue8m0.Ue8m0Weight(*_registered(p), None)
                else:
                    new = self._first(p)
                codes.copy_(new.codes)
                exponents.copy_(new.exponents)
                written += 1
        if written or mode == "receive":
            packed.gate_up.scales.copy_(ue8m0.pack_weight_scales(packed.gate_up.exponents))
            packed.down.scales.copy_(ue8m0.pack_weight_scales(packed.down.exponents))
            packed.__dict__.pop("_dequantized", None)   # the backward's BF16 operands: rebuilt at the next backward
        w.cache["version"] = _expert_versions(w)
        return written, len(tensors) - written

    @staticmethod
    def _engine_pack(projections, shape):
        """Place registered engine parameters into the exact layout the grouped GEMM reads."""
        from isoexec.ops.mm.glm_fp8_sm100 import ue8m0
        from isoexec.ops.moe.shared.packing import packed_slices

        g, n, k = shape
        codes = packed_slices([p.operand[0] for p in projections], (g, n, k // 2)).view(torch.float8_e4m3fn)
        exponents = packed_slices([p.operand[1] for p in projections], (g, n // 128, k // 256)).view(torch.uint8)
        return ue8m0.Ue8m0Weight(codes, exponents, ue8m0.pack_weight_scales(exponents))

    def _packed(self, w: MoeWeights):
        if "packed" not in w.cache:
            from isoexec.ops.mm.glm_fp8_sm100 import ue8m0
            from isoexec.ops.moe.glm_checkpoint_sm100 import ue8m0 as moe

            g = len(w.experts)
            (inter, hidden), dev = w.experts[0].gate.shape, w.router.device
            if any(p.shards != 1 for e in w.experts for p in (e.gate, e.up, e.down)):
                raise ValueError("GLM packed expert projections require a complete local K axis")
            segments = self._dep.expert_segments(self.deployment, hidden, inter)
            operand = lambda n, k: ue8m0.Ue8m0Weight(
                torch.empty((g, n, k), dtype=torch.float8_e4m3fn, device=dev),
                torch.zeros((g, n // 128, k // 128), dtype=torch.uint8, device=dev),
                ue8m0.pack_weight_scales(torch.zeros((g, n // 128, k // 128), dtype=torch.uint8, device=dev)))
            with _plain():
                if w.experts[0].gate.master is None:
                    gu = self._engine_pack([p for e in w.experts for p in (e.gate, e.up)], (g, 2 * inter, hidden))
                    dn = self._engine_pack([e.down for e in w.experts], (g, hidden, inter))
                    packed = moe.PackedExperts(w.ids, gu, dn, segments)
                    w.cache["version"] = _expert_versions(w)
                else:
                    packed = moe.PackedExperts(w.ids, operand(2 * inter, hidden), operand(hidden, inter), segments)
                    self._fill_packed(w, packed, "first")
            w.cache["packed"] = packed
        return w.cache["packed"]

    def packed(self, w: MoeWeights):
        """The ``PackedExperts`` the MoE forward reads (this rank's routed experts in id order, the shared expert
        last)."""
        return self._packed(w)

    def operand_tensors(self, weights, prefix="") -> dict:
        """Every tensor the forward reads for ``weights`` (codes, block exponents, packed scales), by name: what two
        sides compare after a weight update."""
        out = {}
        for w in weights:
            if isinstance(w, MlpWeights):
                out.update(self.operand_tensors((w.gate, w.up, w.down), prefix))
                continue
            if isinstance(w, MoeWeights):
                packed = self._packed(w)
                items = [(f"{prefix}moe.gate_up", packed.gate_up), (f"{prefix}moe.down", packed.down)]
            elif w.fp8:
                items = [(w.name, self._held(w)[0])]
            else:
                continue
            for name, op in items:
                out[name + ".codes"], out[name + ".exponents"], out[name + ".scales"] = op.codes, op.exponents, op.scales
        return out

    def adopt(self, weights, digest: bool = True, renew: bool = False) -> int:
        """After the load: hold the operand of every FP8 weight of ``weights`` as loaded (the released codes) and,
        with ``digest`` (a side that derives: the trainer, the in-process model), record the state of its master --
        the baseline a later ``refresh(derive=True)`` compares with (``renew``: record it again, for masters and
        operands that were set together from outside). Returns the operands held."""
        plain, count = [], 0
        for w in weights:
            if isinstance(w, MlpWeights):
                plain += [w.gate, w.up, w.down]
            elif isinstance(w, MoeWeights):
                self._packed(w)
                count += 3 * len(w.experts)
                if digest and (renew or "digests" not in w.cache):
                    tensors = [p for e in w.experts for p in (e.gate, e.up, e.down)]
                    _require_masters(tensors, "adopt(digest=True): the masters' baseline (a deriving side's)")
                    w.cache["digests"] = self._digests([p.master for p in tensors])
            elif w.fp8:
                plain.append(w)
        for w in plain:
            self._held(w)
        todo = [w for w in plain if renew or "digest" not in w.cache] if digest else []
        _require_masters(todo, "adopt(digest=True): the masters' baseline (a deriving side's)")
        for w, d in zip(todo, self._digests([w.master for w in todo]) if todo else []):
            w.cache["digest"] = d
        return count + len(plain)

    def refresh(self, weights, derive: bool = True) -> int:
        """After the masters changed, into the storage the forward already reads (class docstring). ``derive`` True
        (the trainer after an optimizer step; the in-process model): the operand of every weight whose master's
        digest changed since ``adopt`` / the last refresh becomes ``requantize_master(master)`` (a weight never
        adopted counts as changed); the others keep their bytes. ``derive`` False (an engine after a weight
        update): the registered operands the update wrote are copied in; nothing is requantized. Returns the
        operands examined; ``last_refresh`` says how many were re-derived / kept / received. Operands never held
        (no forward yet) are taken at first use, from the registered bytes as they are then."""
        self.last_refresh = {"requantized": 0, "kept": 0, "received": 0}
        with _plain():
            return self._refresh(weights, derive)

    def _refresh(self, weights, derive: bool) -> int:
        from isoexec.ops.mm.glm_fp8_sm100 import ue8m0

        count, stats = 0, self.last_refresh
        for w in weights:
            if isinstance(w, MlpWeights):
                count += self._refresh((w.gate, w.up, w.down), derive)
            elif isinstance(w, MoeWeights):
                if "packed" in w.cache:
                    written, kept = self._fill_packed(w, w.cache["packed"], "derive" if derive else "receive")
                    stats["requantized" if derive else "received"] += written
                    stats["kept"] += kept
                    count += 2 * len(w.experts)
            elif w.fp8 and "ue8m0" in w.cache:
                held = w.cache["ue8m0"][0]
                if derive:
                    _require_masters([w], "refresh(derive=True): requantize_master of the master")
                    (now,) = self._digests([w.master])
                    if w.cache.get("digest") == now:
                        stats["kept"] += 1
                        new = None
                        if w.cache.get("switched"):
                            _register(w, held, changed=False)       # stated again (see ``_fill_packed``)
                    else:
                        new = ue8m0.requantize_master(w.master)
                        _register(w, new)
                        w.cache["switched"] = True
                        stats["requantized"] += 1
                    w.cache["digest"] = now
                else:
                    # the registered bytes the update wrote (hosted); in-process the transfer wrote ``held`` itself
                    new = held if w.operand is None else ue8m0.Ue8m0Weight(*_registered(w), None)
                    stats["received"] += 1
                if new is not None:
                    if new is not held:
                        held.codes.copy_(new.codes)
                        held.exponents.copy_(new.exponents)
                    held.scales.copy_(ue8m0.pack_weight_scales(held.exponents))
                    for key in ("_dequantized", "_transposed"):
                        held.__dict__.pop(key, None)
                w.cache["version"] = w.version()
                count += 1
        return count

    def stale(self, weights) -> list:
        """Names of held operands whose master was written (version counter) since they were last refreshed."""
        out = []
        for w in weights:
            if isinstance(w, MlpWeights):
                out += self.stale((w.gate, w.up, w.down))
            elif isinstance(w, MoeWeights):
                if "packed" in w.cache and w.cache["version"] != _expert_versions(w):
                    out.append("moe.packed_experts")
            elif w.fp8 and "ue8m0" in w.cache and w.cache["version"] != w.version():
                out.append(w.name or "projection")
        return out

    # ---- forward programs (no autograd)
    @staticmethod
    def _shard_group(weight, tp):
        """The TP transport a row-parallel K shard merges over (None: the whole projection is held here)."""
        if weight.shards == 1:
            return None
        if tp is None or tp.size != weight.shards:
            raise ValueError(f"{weight.name}: a K shard of {weight.shards} needs the TP group of that size")
        return tp

    def _project(self, x, weight, dtype=torch.bfloat16, tp=None):
        from isoexec.ops.mm.glm_fp8_sm100 import ue8m0

        held, schedule = self._held(weight)
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        tp = self._shard_group(weight, tp)
        if tp is None:
            return ue8m0.project(x2, held, schedule=schedule, dtype=dtype).view(*x.shape[:-1], held.n)
        root = ue8m0.project(x2, held, schedule=schedule, tp_degree=tp.size, dtype=torch.float32)
        return tp.merge(root).to(dtype).view(*x.shape[:-1], held.n)

    def _mlp(self, x, w: MlpWeights, tp=None):
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        held = [self._held(p) for p in (w.gate, w.up, w.down)]
        _, _, y = _dense_forward(x2, tuple(h[0] for h in held), tuple(h[1] for h in held),
                                 self._shard_group(w.down, tp))
        return y.view(*x.shape[:-1], -1)

    def _ep_forward(self, home, w: MoeWeights, packed, plan, ep):
        """The engine's EP exchange on this rank's home rows, sized per step on the host (``ep.ep_moe_forward``):
        prefill chunks and mixed steps, which run eagerly."""
        from isoexec.ops.moe.glm_checkpoint_sm100 import ep as lane

        return lane.ep_moe_forward(home.contiguous(), w.router, w.bias, packed, plan, emap=ep.emap, comm=ep.comm)

    def _ep_decode(self, home, w: MoeWeights, packed, plan, ep):
        """The engine's EP exchange of a DECODE step on this rank's home rows (every rank enters with the same
        count): the FP8 kernel's size classes. The router runs here (inside the captured segment); the capacity is
        chosen on the host (``ep.choose_capacity``: one synchronisation, a collective) from the ladder
        ``ep.capacity_ladder(rows, top_k, ep)``; the exchange is ``ep.ep_moe_forward_capacity`` at that capacity.

        Under a captured step (``graphs.capturing()``) the choice is a break of the chain and the exchange is one
        captured graph per capacity (``graphs.Rungs``, all captured with the step: the ladder has at most eight
        capacities), all reading these home rows / ids / weights and writing the same output rows. Every such
        graph of this rank -- every MoE layer, capture size and capacity -- is captured into ONE memory pool
        (``graphs.exchange_pool(ep.comm)``): the inputs and ``out`` are tensors of the enclosing step
        (outside that pool), the result is copied to ``out`` by the graph's last kernel, and one graph of the pool
        is in flight at a time (``graphs``: invariant I1 - I3). Eagerly it is the same three calls in a row. The
        bits are ``ue8m0.moe``'s for every capacity that holds the counts."""
        from isoexec.ops.moe.glm_checkpoint_sm100 import ep as lane
        from isoexec.ops.moe.router_sm100 import ops as r

        from . import graphs

        home = home.contiguous()
        rows, k = home.shape[0], w.top_k
        # Every routing fits rows*k slots per peer, so this variant skips the host count exchange.
        # It keeps the exchange in the rank's shared graph pool and may transfer more padding.
        full = os.getenv("ISOEXEC_GLM53_EP_OVERLAP") in ("dispatch_packed_full", "replicated_decode", "replicated_direct", "replicated_nccl")
        ladder = ((rows * k,) if full
                  else self.ladder(rows, k, ep.size))
        ids, scores = r.route_fused(home, w.router, routing=r.GROUPED, top_k=k, expert_bias=w.bias,
                                    routed_scale=ROUTED_SCALE)
        run = lambda x, i, s, capacity: lane.ep_moe_forward_capacity(x, i, s, packed, plan, emap=ep.emap,
                                                                    comm=ep.comm, capacity=capacity)
        choose = lambda rungs: lane.choose_capacity(ids, ep.emap, ep.comm, rungs, measure_largest=False)
        if not graphs.capturing():
            capacity, largest = choose(ladder)
            EP_DECODE["eager"][capacity] = EP_DECODE["eager"].get(capacity, 0) + 1
            return run(home, ids, scores, capacity)
        out = torch.empty_like(home)

        def synthetic(capacity):
            # routes that fit every capacity: slot j of row t goes to the first expert of owner (t + j) mod ep
            dev = home.device
            owner = (torch.arange(rows, device=dev)[:, None] + torch.arange(k, device=dev)[None, :]) % ep.size
            first = torch.tensor([ep.emap.local_experts(o)[0] for o in range(ep.size)], dtype=ids.dtype, device=dev)
            run(torch.zeros_like(home), first[owner].contiguous(), torch.zeros_like(scores), capacity)

        rungs = graphs.Rungs(ladder, lambda capacity: run(home, ids, scores, capacity), choose, synthetic, out=out,
                             pool=graphs.exchange_pool(ep.comm), key=_moe_key(w))
        import weakref

        EP_DECODE["captured"].append(weakref.ref(rungs))       # the chain owns the rungs (its break is ``rungs.run``)
        graphs.cut(rungs.run, at_capture=rungs.capture_all)
        return out

    @staticmethod
    def ladder(rows: int, top_k: int, size: int) -> tuple:
        """The capacities of a decode step's EP exchange: the FP8 kernel's ``ep.capacity_ladder`` (a function of
        the entry row count, top_k and the group size only, so every rank states the same one)."""
        from isoexec.ops.moe.glm_checkpoint_sm100 import ep as lane

        return lane.capacity_ladder(rows, top_k, size)

    @staticmethod
    def _local(w: MoeWeights, ep):
        want = tuple(range(w.count + 1)) if ep is None else ep.local
        if w.ids != want:
            raise ValueError(f"held experts {w.ids[:3]}...{w.ids[-2:]} ({len(w.ids)}) differ from this rank's "
                             f"placement {want[:3]}...{want[-2:]} ({len(want)})")

    # ---- the seam
    def linear(self, x, weight: ProjWeight, tp=None):
        if not weight.fp8:
            return self._bf16.linear(x, weight)
        if not (torch.is_grad_enabled() and (x.requires_grad or weight.trained)):
            return self._project(x, weight, tp=tp)
        _require_masters([weight], "a forward with autograd (the straight-through backward needs the master)")
        from isoexec.ops.mm.glm_fp8_sm100 import ue8m0

        from . import parallel

        held, schedule = self._held(weight)
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        tp = self._shard_group(weight, tp)
        if tp is None:
            y = ue8m0.project_train(x2, weight.master, held, schedule=schedule, dtype=torch.bfloat16)
        else:
            root = ue8m0.project_train(x2, weight.master, held, schedule=schedule, tp_degree=tp.size,
                                       dtype=torch.float32)
            y = parallel.merge(root, tp).to(torch.bfloat16)
        return y.view(*x.shape[:-1], held.n)

    def linear_heads(self, x, weight: ProjWeight, tp):
        """``linear`` for a weight that is this TP rank's OUTPUT rows (``tp`` None: all of them)."""
        if tp is None or not weight.fp8 or not (torch.is_grad_enabled() and (x.requires_grad or weight.trained)):
            return self.linear(x, weight)
        _require_masters([weight], "a forward with autograd (the straight-through backward needs the master)")
        held, schedule = self._held(weight)
        y = _HeadProject.apply(x.reshape(-1, x.shape[-1]).contiguous(), weight.master, held, schedule, tp)
        return y.view(*x.shape[:-1], held.n)

    def mlp(self, x, w: MlpWeights, tp=None):
        ws = (w.gate, w.up, w.down)
        if not (torch.is_grad_enabled() and (x.requires_grad or any(p.trained for p in ws))):
            return self._mlp(x, w, tp)
        _require_masters(ws, "a forward with autograd (the straight-through backward needs the masters)")
        held = [self._held(p) for p in ws]
        y = _DenseMlp.apply(x.reshape(-1, x.shape[-1]), *(p.master for p in ws), tuple(h[0] for h in held),
                            tuple(h[1] for h in held), self._shard_group(w.down, tp))
        return y.view(*x.shape[:-1], -1)

    def moe(self, x, w: MoeWeights, ep=None, tp=None, decode=False):
        """``ep`` (``parallel.EpGroup``) None: this rank holds every expert. ``tp``: the TP group whose ranks hold the
        same rows (they split them into home rows under EP, and at EP 1 without autograd). ``decode`` (engine, no autograd): the rows are a decode
        step -- at EP > 1 the fixed-capacity exchange (``_ep_decode``); at EP 1 the same grouped launches as any
        other step (``ue8m0.moe`` has no host synchronisation)."""
        from types import SimpleNamespace

        from isoexec.ops.moe.glm_checkpoint_sm100 import ep as lane
        from isoexec.ops.moe.glm_checkpoint_sm100 import ue8m0 as moe

        from . import parallel

        self._local(w, ep)
        tensors = [p for e in w.experts for p in (e.gate, e.up, e.down)]
        grad = torch.is_grad_enabled() and (x.requires_grad or w.router.requires_grad or any(p.trained for p in tensors))
        packed, plan = self._packed(w), SimpleNamespace(top_k=w.top_k, experts=w.count)
        if not grad:
            if ep is not None and ep.rollout_token_limit is not None:
                from isoexec.ops.moe.expert_parallel import engine_home_exchange
                from isoexec.runtimes.vllm.vllm_plugin import engine_token_bound

                def exchange(home):
                    # DP replicas may mix prefill and decode. Enter the same capacity protocol on every peer.
                    return self._ep_decode(home, w, packed, plan, ep)

                bound = engine_token_bound(x.shape[0], fallback=ep.rollout_token_limit)
                return engine_home_exchange(x, tp, bound, exchange)
            mode = os.getenv("ISOEXEC_GLM53_EP_OVERLAP")
            fast = mode in ("replicated_decode", "replicated_direct", "replicated_nccl")
            if ep is None:
                if decode and ep1_capacity_path():
                    return self._ep_decode(x, w, packed, plan, _one_rank_group(w.count))
                # TP > 1: every TP rank holds every expert and the same rows -- each row is computed once, on its
                # home rank, and the completed rows are gathered as bytes (row-invariant: the bits of the whole call)
                home, finish = parallel.engine_home(x, tp)
                if fast:
                    from isoexec.ops.moe.glm_checkpoint_sm100 import replicated
                    if 0 < home.shape[0] <= replicated.MAX_TOKENS:
                        ids, scores = route(home, w)
                        return finish(replicated.forward_routed(home, ids, scores, packed, direct=mode == "replicated_direct"))
                return finish(moe.moe(home.contiguous(), w.router, w.bias, packed, plan))
            if fast:
                from isoexec.ops.moe.glm_checkpoint_sm100 import replicated
                if (0 < x.shape[0] <= replicated.MAX_TOKENS and ep.emap.shared_home
                        and parallel.colocated_tp_ep(tp, ep)):
                    ids, scores = route(x, w)
                    return replicated.forward_routed(x, ids, scores, packed, ep, use_peers=mode != "replicated_nccl",
                                                     direct=mode == "replicated_direct", prefill=not decode)
            home, finish = parallel.engine_home(x, tp)
            return finish((self._ep_decode if decode else self._ep_forward)(home, w, packed, plan, ep))
        _require_masters(tensors, "a forward with autograd (ep_moe_train needs the expert masters)")
        from isoexec.ops.collectives import ep_step_sum

        deferred = [t.name for t in (w.experts[-1].gate, w.experts[-1].up, w.experts[-1].down)
                    if ep_step_sum.deferred(t.master)] + (["router"] if ep_step_sum.deferred(w.router) else [])
        if deferred:     # ep_moe_train sums them in its backward: the finalizer's sum would add them twice
            raise RuntimeError(f"ep_moe_train sums the replicated gradients itself, but {deferred} are deferred to "
                               "the per-step EP sum (ep_step_sum.register is for bf16_training only)")
        gate_up, down = _ExpertMasters.apply(*(p.master for p in tensors))
        if x.requires_grad:
            x = _Release.apply(x, packed)       # after this layer's backward: its dequantized operands are dropped
        if ep is None:
            return lane.ep_moe_train(x, w.router, w.bias, gate_up, down, packed, plan)
        home, finish = parallel.train_home(x, tp)
        return finish(lane.ep_moe_train(home, w.router, w.bias, gate_up, down, packed, plan, emap=ep.emap, comm=ep.comm))


#: Debug switch (off by default): ``1`` runs the DECODE steps of an EP 1 engine through the size-class path of
#: EP > 1 (router, ``choose_capacity``, ``ep_moe_forward_capacity`` on the one-rank transport ``ep.SelfComm``; the
#: ladder is then the full capacity alone). Same bits as ``ue8m0.moe``; it exists so that the chain capture and the
#: per-capacity graphs run under vLLM on one card, where NCCL forms no EP group.
EP1_CAPACITY_ENV = "ISOEXEC_GLM53_EP1_CAPACITY"


def ep1_capacity_path() -> bool:
    return os.environ.get(EP1_CAPACITY_ENV, "0") == "1"


def _moe_key(w: MoeWeights) -> str:
    """What a MoE layer's exchange graphs are named by in the rank's pool (``graphs.SharedPool.records``)."""
    name = w.experts[-1].gate.name
    return name.rsplit(".shared_experts", 1)[0] if ".shared_experts" in name else f"moe@{id(w):x}"


_SELF: dict = {}


def _one_rank_group(experts: int):
    """The one-rank EP group of the debug path; ONE transport object per process, so that its captured exchanges
    share one pool (``graphs.exchange_pool``) like a rank's at EP > 1."""
    from isoexec.ops.moe.glm_checkpoint_sm100 import ep as lane

    from .parallel import EpGroup

    if "comm" not in _SELF:
        _SELF["comm"] = lane.SelfComm()
    return EpGroup(1, 0, lane.contiguous_map(experts, 1), _SELF["comm"])


#: The engine's EP exchange of decode steps (evidence): eager steps per capacity, and weak references to the captured
#: rung sets (``ep_rungs()``: ``graphs.Rungs`` with ``.ladder``, ``.chosen`` replays per capacity, ``.largest`` route
#: count seen), which live as long as the captured step that replays them.
EP_DECODE: dict = {"eager": {}, "captured": []}


def ep_rungs() -> list:
    """The captured rung sets that are still alive, in capture order."""
    return [r for r in (ref() for ref in EP_DECODE["captured"]) if r is not None]


def _expert_versions(w: MoeWeights):
    """Write counters of every expert tensor of ``w`` (``ProjWeight.version``: the master's; on a side without
    masters the registered operand's)."""
    return tuple(p.version() for e in w.experts for p in (e.gate, e.up, e.down))


def _require_masters(weights, asked: str) -> None:
    """Refuse by name (``EngineRequantizeRefused``) when one of ``weights`` has no master."""
    for w in weights:
        if w.master is None:
            raise EngineRequantizeRefused(w.name, asked)


def projections(deployment, fp8_deployment=None, *, geom=None, placement=None):
    """The binding ``deployment`` (the shared declaration) selects. ``fp8_checkpoint``: on the FP8 kernel's
    declaration under THIS declaration's target batch (``config.kernel_lane_deployment``)."""
    if deployment.projection == "bf16_master":
        if geom is not None and not geom.checkpoint_fp8:
            from .bf16 import Bf16CheckpointProjections
            from .config import kernel_lane_declaration

            return Bf16CheckpointProjections(placement, kernel_lane_declaration(deployment)["d_max"], deployment.target_batch)
        return Bf16MasterProjections()
    if fp8_deployment is None:
        from .config import kernel_lane_deployment

        fp8_deployment = kernel_lane_deployment(deployment)
    return Fp8CheckpointProjections(fp8_deployment)


__all__ = ["Bf16MasterProjections", "EngineRequantizeRefused", "Fp8CheckpointProjections", "GLM_FP8_BLOCK", "MlpWeights", "MoeWeights",
           "ProjWeight", "STAND_INS", "projections", "route"]
