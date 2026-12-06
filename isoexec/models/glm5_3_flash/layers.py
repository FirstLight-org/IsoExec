"""GLM-5.3-Flash layer bodies other than sparse attention (``attention.py``): checkpoint reader, GLM RMSNorm, the
four-stream mHC split / merge, the KDA layer, the dense MLP / MoE through the seam, embedding, the stream mean of the
head, and the decoder block that composes them.

    block(streams [R, 4, hidden]):
        post, comb, x = mhc_split(streams; hc_attn_*)          x = sum_s pre_s * stream_s, one BF16 rounding
        streams = mhc_merge(streams, attn(rms(x; input_layernorm)), post, comb)
        post, comb, x = mhc_split(streams; hc_ffn_*)
        streams = mhc_merge(streams, ffn(rms(x; post_attention_layernorm)), post, comb)

Every step except ``attn`` is a function of the token's own row. ``attn`` is a function of the row's own request: the
KDA recurrence (chunks anchored at the request's position 0, state continued across calls) or the pooled sparse
attention. The trainer runs packed whole sequences, the engine runs rows of prefill chunks and decode tokens against
per-request state; both call the same functions below.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from . import parallel
from .attention import GlmSparseAttention, SparseAttentionWeights, _rms
from .config import LAYER_KDA, GlmGeometry
from .seams import MlpWeights, MoeWeights, ProjWeight

rms = _rms      #: GLM RMSNorm: ``weight * bf16(x * rstd)`` (two roundings), row-wise (``norms_sm100``)


# --------------------------------------------------------------------------------------------------- checkpoint
class Checkpoint:
    """Tensors of a safetensors checkpoint directory by name, placed on ``device``."""

    def __init__(self, path, device="cuda"):
        self.root, self.device = Path(path), device
        self.index = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self._files = {}

    def __contains__(self, key):
        return key in self.index

    def get(self, key):
        from safetensors import safe_open

        name = self.index[key]
        if name not in self._files:
            self._files[name] = safe_open(str(self.root / name), framework="pt", device="cpu")
        return self._files[name].get_tensor(key).to(self.device)

    def proj(self, key) -> ProjWeight:
        """``key`` without ``.weight``; FP8 tensors come with their block multipliers and an exact BF16 master."""
        scale = self.get(key + ".weight_scale_inv") if key + ".weight_scale_inv" in self else None
        return ProjWeight.from_checkpoint(self.get(key + ".weight"), scale, name=key)

    def mlp(self, prefix) -> MlpWeights:
        return MlpWeights(self.proj(prefix + ".gate_proj"), self.proj(prefix + ".up_proj"), self.proj(prefix + ".down_proj"))

    def close(self):
        self._files.clear()


# ---------------------------------------------------------------------------------------------------------- mHC
@dataclass
class MhcWeights:
    fn: torch.Tensor        # bf16 [24, 4 * hidden]
    base: torch.Tensor      # fp32 [24]
    scale: torch.Tensor     # fp32 [3]

    @staticmethod
    def from_checkpoint(ck: Checkpoint, prefix):
        return MhcWeights(ck.get(prefix + "_fn").contiguous(), ck.get(prefix + "_base").float(), ck.get(prefix + "_scale").float())

    def trainable(self):
        return {"fn": self.fn, "base": self.base, "scale": self.scale}


def _split_forward(streams, fn, scale, base, region, *, rms_eps, eps, iters, stats):
    if region is not None:
        from isoexec.ops.residual.mhc_sm100 import policy_split

        return policy_split.split_forward(streams, fn, scale, base, region=region, rms_eps=rms_eps,
                                          eps=eps, iters=iters, stats=stats)
    from isoexec.ops.residual.mhc_sm100 import ops as mhc

    return mhc.split_forward(streams, fn, scale, base, rms_eps=rms_eps, eps=eps, iters=iters,
                             collapse="own", stats=stats)


class _Split(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams, fn, base, scale, rms_eps, eps, iters, region):
        _, post, comb, col, (proj, rstd) = _split_forward(streams, fn, scale, base, region, rms_eps=rms_eps,
                                                          eps=eps, iters=iters, stats=True)
        ctx.save_for_backward(streams, fn, scale, base, proj, rstd)
        ctx.cfg = (eps, iters)
        return post, comb, col

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dpost, dcomb, dcol):
        from isoexec.ops.residual.mhc_sm100 import ops as mhc

        streams, fn, scale, base, proj, rstd = ctx.saved_tensors
        eps, iters = ctx.cfg
        dx, dfn, dscale, dbase, _ = mhc.split_backward(streams, fn, scale, base, proj, rstd, dpost, dcomb, eps=eps,
                                                       iters=iters, dcol=dcol)
        return dx, dfn.to(fn.dtype), dbase.to(base.dtype), dscale.to(scale.dtype), None, None, None, None


class _Merge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams, output, post, comb):
        from isoexec.ops.residual.mhc_sm100 import ops as mhc

        ctx.save_for_backward(streams, output, post, comb)
        return mhc.merge_forward(streams, output, post, comb)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        from isoexec.ops.residual.mhc_sm100 import ops as mhc

        return mhc.merge_backward(grad, *ctx.saved_tensors)


def mhc_split(streams, w: MhcWeights, g: GlmGeometry, region=None):
    """``streams`` bf16 [R, 4, hidden] -> ``(post fp32 [R, 4], comb fp32 [R, 4, 4], collapsed bf16 [R, hidden])``."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (streams, w.fn, w.base, w.scale)):
        return _Split.apply(streams, w.fn, w.base, w.scale, float(g.rms_norm_eps), float(g.hc_eps),
                            int(g.hc_sinkhorn_iters), region)
    _, post, comb, col = _split_forward(streams, w.fn, w.scale, w.base, region, rms_eps=g.rms_norm_eps,
                                        eps=g.hc_eps, iters=g.hc_sinkhorn_iters, stats=False)
    return post, comb, col


def mhc_split_norm(streams, w: MhcWeights, g: GlmGeometry, norm_weight, region=None, defer_comb=False):
    """Split then apply the block's output norm on its rounded BF16 collapsed row. ``defer_comb`` (no autograd):
    comb may come back as ``policy_split.DeferredComb`` (its Sinkhorn on a side stream); ``mhc_merge`` joins it."""
    if region is not None and not torch.is_grad_enabled():
        from isoexec.ops.residual.mhc_sm100 import policy_split

        _, post, comb, normed = policy_split.split_forward(
            streams, w.fn, w.scale, w.base, region=region, rms_eps=g.rms_norm_eps,
            eps=g.hc_eps, iters=g.hc_sinkhorn_iters, norm_weight=norm_weight, defer_comb=defer_comb)
        return post, comb, normed
    post, comb, collapsed = mhc_split(streams, w, g, region)
    return post, comb, rms(collapsed, norm_weight, g.rms_norm_eps)


def mhc_merge(streams, output, post, comb, valid=None):
    """``post[:, :, None] * output[:, None, :] + comb^T @ streams`` in BF16 (the GLM cast points). ``valid`` (bool
    [R], optional): rows where it is False take ``output`` as +0 (``torch.where(valid[:, None], output, 0)``)."""
    from isoexec.ops.residual.mhc_sm100 import ops as mhc

    join = getattr(comb, "join", None)
    if join is not None:            # policy_split.DeferredComb: wait for its side-stream Sinkhorn
        comb = join()
    if torch.is_grad_enabled() and any(t.requires_grad for t in (streams, output, post, comb)):
        if valid is not None:
            output = torch.where(valid[:, None], output, torch.zeros((), dtype=output.dtype, device=output.device))
        return _Merge.apply(streams, output, post, comb)
    return mhc.merge_forward(streams, output, post, comb, valid=valid)


def hyperhead(streams):
    """Mean over the stream axis before the final norm: FP32 left-to-right sum, IEEE division by the stream count, one
    rounding. The trainable CUDA entry uses the fused forward and its matching stream-wise adjoint."""
    from isoexec.ops.fused_sm100.ops import hyperhead as fused

    return fused(streams)


# ---------------------------------------------------------------------------------------------------- embedding
class _Embed(torch.autograd.Function):
    """Row gather; backward: per token id, its rows summed in ascending packed order in FP32, one rounding."""

    @staticmethod
    def forward(ctx, weight, ids):
        ctx.save_for_backward(ids)
        ctx.shape, ctx.dtype = weight.shape, weight.dtype
        return weight.index_select(0, ids)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        (ids,) = ctx.saved_tensors
        if ids.numel() == 0:
            return dy.new_zeros(ctx.shape), None
        if dy.is_cuda and dy.dtype == torch.bfloat16:
            from isoexec.ops.fused_sm100.ops import embedding_weight_grad
            return embedding_weight_grad(ids, dy, ctx.shape), None
        order = torch.argsort(ids, stable=True)
        sid = ids[order]
        uniq, inverse, counts = torch.unique_consecutive(sid, return_inverse=True, return_counts=True)
        start = torch.cumsum(counts, 0) - counts
        rank = torch.arange(ids.numel(), device=ids.device) - start[inverse]
        acc = torch.zeros(uniq.numel(), dy.shape[1], dtype=torch.float32, device=dy.device)
        for j in range(int(counts.max())):
            sel = (rank == j).nonzero().squeeze(1)       # each id at most once: a plain indexed store
            acc[inverse[sel]] = acc[inverse[sel]] + dy.index_select(0, order[sel]).float()
        out = torch.zeros(ctx.shape, dtype=ctx.dtype, device=dy.device)
        out[uniq] = acc.to(ctx.dtype)
        return out, None


def embed(weight, ids, streams: int):
    """``ids`` int64 [R] -> the residual streams bf16 [R, streams, hidden] (the embedding row in every stream)."""
    x = _Embed.apply(weight, ids) if torch.is_grad_enabled() and weight.requires_grad else weight.index_select(0, ids)
    return x.unsqueeze(1).expand(-1, streams, -1).contiguous()


# ---------------------------------------------------------------------------------------------------------- KDA
_KDA_PROJ = ("q_proj", "k_proj", "v_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj", "b_proj", "o_proj")


@dataclass
class KdaWeights:
    q_proj: torch.Tensor        # bf16 [H 128, hidden]
    k_proj: torch.Tensor
    v_proj: torch.Tensor
    f_a_proj: torch.Tensor      # bf16 [128, hidden]
    f_b_proj: torch.Tensor      # bf16 [H 128, 128]
    g_a_proj: torch.Tensor
    g_b_proj: torch.Tensor
    b_proj: torch.Tensor        # bf16 [H, hidden]
    o_proj: torch.Tensor        # bf16 [hidden, H 128]
    q_conv: torch.Tensor        # fp32 [H 128, 4] (the checkpoint's BF16 taps widened exactly)
    k_conv: torch.Tensor
    v_conv: torch.Tensor
    A_log: torch.Tensor         # fp32 [H]
    dt_bias: torch.Tensor       # fp32 [H 128]
    o_norm: torch.Tensor        # bf16 [128]

    @staticmethod
    def from_checkpoint(ck: Checkpoint, prefix):
        got = {n: ck.get(f"{prefix}.{n}.weight").to(torch.bfloat16).contiguous() for n in _KDA_PROJ}
        conv = {f"{n}_conv": ck.get(f"{prefix}.{n}_conv1d.weight").float().squeeze(1).contiguous() for n in "qkv"}
        return KdaWeights(**got, **conv, A_log=ck.get(prefix + ".A_log").float(), dt_bias=ck.get(prefix + ".dt_bias").float(),
                          o_norm=ck.get(prefix + ".o_norm.weight"))

    def trainable(self):
        return dict(vars(self))


class GlmKda:
    """The KDA layer on the ``kda/glm_sm100/engine`` programs: q / k / v / gate projections on the BF16 chain GEMM,
    causal SiLU convolutions, forget gate, beta, the chunk recurrence anchored at position 0, the gated RMS output
    and the 8-leaf o_proj tree. Trainer: packed whole sequences. Engine: records + convolution windows per request.

    TP (``tp``: a transport of ``parallel.py``): heads are independent in every stage, so a rank holds
    ``heads / tp`` heads as the op's ``KdaShard(rank, world)`` -- ``weights`` ARE the rank's shard: the rows of its
    heads of q / k / v / f_b / g_b / b, of the convolution taps, ``dt_bias`` and ``A_log``, and its columns of
    o_proj (its ``8 / tp`` aligned leaves); f_a, g_a (low rank) and the output-norm weight are whole on every rank.
    A rank's records and convolution windows are those of its heads (``allocate``). The rank's FP32 o_proj subtree
    root is completed over the TP group (``parallel.leaf_tree``): the TP 1 bits. Backward: everything of a head is
    local; the rank's partial gradients on the layer input, on f_a, g_a and on the output-norm weight are summed
    over the TP group in rank order (``parallel.copy``), so each gets the same complete gradient on every rank."""

    def __init__(self, geom: GlmGeometry, weights: KdaWeights, tp=None):
        from isoexec.ops.kda.glm_sm100 import engine as E

        self.g, self.w, self.tp = geom, weights, tp
        self._held = None
        self.world = 1 if tp is None else tp.size
        self.rank = 0 if tp is None else tp.rank
        if self.world not in E.TP_DEGREES or geom.linear_num_heads % (E.TP_LEAVES * 1):
            raise ValueError(f"KDA: tp {self.world} (one of {E.TP_DEGREES}) over {geom.linear_num_heads} heads in "
                             f"{E.TP_LEAVES} leaves")
        self.heads = heads = geom.linear_num_heads // self.world
        hk, w = heads * geom.linear_head_dim, weights
        held = {"q_proj": w.q_proj.shape[0], "k_proj": w.k_proj.shape[0], "v_proj": w.v_proj.shape[0],
                "f_b_proj": w.f_b_proj.shape[0], "g_b_proj": w.g_b_proj.shape[0], "o_proj": w.o_proj.shape[1],
                "q_conv": w.q_conv.shape[0], "k_conv": w.k_conv.shape[0], "v_conv": w.v_conv.shape[0],
                "dt_bias": w.dt_bias.shape[0], "b_proj": w.b_proj.shape[0] * geom.linear_head_dim,
                "A_log": w.A_log.shape[0] * geom.linear_head_dim}
        if set(held.values()) != {hk}:
            raise ValueError(f"KDA at tp {self.world}: this rank's share is {heads} heads ({hk} channels); held "
                             f"{ {k: v for k, v in held.items() if v != hk} }")

    def _replicated(self):
        """The tensors whole on every rank and read by this rank's heads only (their gradient is a per-rank partial
        summed over TP): f_a, g_a, the output-norm weight."""
        return self.w.f_a_proj, self.w.g_a_proj, self.w.o_norm

    def _shard(self, live: bool, whole=None):
        """``whole``: the live replicated tensors already behind their TP sum (``parallel.sp_gather_copy``); else
        ``parallel.copy_many`` sums the three by one exchange."""
        if not live and self._held is not None:
            return self._held
        if live:
            if whole is None:
                whole = parallel.copy_many(self._replicated(), self.tp)
            whole = dict(zip(map(id, self._replicated()), whole))
            return self._build(lambda t: t, lambda t: whole[id(t)])
        # held operands are derived at the first forward (the engine's runs under ``torch.inference_mode``) and
        # rewritten in place at every weight update (outside it): ordinary tensors (``seams._plain``)
        from .seams import _plain

        with _plain():
            self._held = self._build(lambda t: t.detach())
            if not self.g.checkpoint_fp8:
                from isoexec.ops.kda.glm_sm100.engine import fuse_decode_operands

                fuse_decode_operands(self._held)
                # refresh() copies each released field into these views. Both the
                # fused decode and the separate prefill operands keep their addresses.
                self._held.w_fb, self._held.w_gb = self._held.w_fg.unbind(0)
        return self._held

    def _build(self, keep, shared=None):
        """``keep``: a tensor of this rank's heads; ``shared``: one that is whole on every rank (f_a, g_a, o_norm)."""
        from isoexec.ops.kda.glm_sm100 import engine as E

        w, g = self.w, self.g
        shared = keep if shared is None else shared
        return E.KdaShard(
            rank=self.rank, world=self.world, H=self.heads, hidden=g.hidden,
            w_qkv=torch.cat([keep(w.q_proj), keep(w.k_proj), keep(w.v_proj)], 0).contiguous(),
            conv_w=torch.cat([keep(w.q_conv), keep(w.k_conv), keep(w.v_conv)], 0).contiguous(),
            w_fa=shared(w.f_a_proj), w_fb=keep(w.f_b_proj), w_b=keep(w.b_proj), w_ga=shared(w.g_a_proj),
            w_gb=keep(w.g_b_proj), w_o=keep(w.o_proj), dt_bias=keep(w.dt_bias), A_log=keep(w.A_log),
            norm_w=shared(w.o_norm), eps=float(g.rms_norm_eps), lower_bound=float(g.linear_gate_lower_bound))

    def _out(self, root):
        """This rank's part of the layer -> the layer output: at TP 1 it is the output; at TP > 1 the FP32 subtree
        root of its o_proj leaves, completed over the TP group."""
        return root if self.tp is None else parallel.leaf_tree(root, self.tp)

    def refresh(self):
        """After the weights changed: rewrite the held (detached, concatenated) operands IN PLACE -- captured decode
        graphs keep reading their addresses."""
        held = self._held
        if held is None:
            return
        from .seams import _plain

        with _plain():
            fresh = self._build(lambda t: t.detach())
            for name, value in vars(fresh).items():
                if isinstance(value, torch.Tensor):
                    old = getattr(held, name)
                    if old.shape != value.shape or old.dtype != value.dtype:
                        raise ValueError(f"KDA operand {name} changed shape or dtype in a weight update")
                    if old.data_ptr() != value.data_ptr():
                        old.copy_(value)

    def forward_train(self, x, cu, *, sp=False):
        """``x`` bf16 [N, hidden] packed whole sequences split by int32 ``cu`` -> [N, hidden].

        ``sp`` (sequence parallelism, TP > 1): ``x`` is this rank's chunk of the N rows and so is the output. The
        rows are gathered (bytes) for the recurrence, whose backward sums the ranks' partial dx into this rank's
        rows in rank order (``parallel.sp_gather``, in place of ``copy``; ``sp_gather_copy``: the same exchange
        carries the f_a / g_a / output-norm partials), and the o_proj tree keeps this rank's rows
        (``parallel.leaf_tree_scattered``). Every row has the bits of ``sp=False``."""
        from isoexec.ops.kda.glm_sm100 import engine as E

        live = torch.is_grad_enabled() and (x.requires_grad or any(t.requires_grad for t in vars(self.w).values()))
        if sp:
            if self.tp is None:
                raise ValueError("KDA sequence parallelism needs a TP group")
            whole = None
            if live:      # one backward exchange: this rank's rows of dx and the replicated tensors' whole sums
                x, whole = parallel.sp_gather_copy(x, self._replicated(), self.tp)
            else:
                x = parallel.sp_gather(x, self.tp)
            return parallel.leaf_tree_scattered(E.forward(self._shard(live, whole), x, cu_seqlens=cu), self.tp)
        if live:
            x = parallel.copy(x, self.tp)          # read by this rank's heads: the ranks' partial dx are summed
        return self._out(E.forward(self._shard(live), x, cu_seqlens=cu))

    def allocate(self, requests: int, device="cuda"):
        """Records and convolution windows of this rank's heads, per request."""
        from isoexec.ops.kda.glm_sm100 import engine as E

        return E.KdaStatePool(requests, self.heads, device=device)

    @torch.no_grad()
    def engine_step(self, pool, x, cu, slots, has_prev, *, decode=None, null_slot=-1):
        """Rows of sequences ``slots`` (int32 [S], one contiguous run of rows each, split by ``cu``) continuing their
        state where ``has_prev``. One token per continuing sequence everywhere: the decode kernels.

        ``decode`` None: the program is chosen here from ``has_prev`` (one host synchronisation: eager steps only).
        ``decode`` True: the caller states that every row is one token of a continuing sequence (a decode step
        of a captured bucket): the decode kernels with no host read; lanes whose slot is ``null_slot`` are padding
        (output +0, no state touched)."""
        from isoexec.ops.kda.glm_sm100 import engine as E

        if decode is None:
            decode = x.shape[0] == slots.shape[0] and bool(has_prev.all())
        batch = E.EngineBatch(None if decode else cu, slots, None if decode else has_prev, decode, null_slot)
        return self._out(E.forward(self._shard(False), x, batch, pool))


# -------------------------------------------------------------------------------------------------------- block
@dataclass
class BlockWeights:
    hc_attn: MhcWeights
    hc_ffn: MhcWeights
    input_norm: torch.Tensor
    post_norm: torch.Tensor
    attn: object                # KdaWeights | SparseAttentionWeights
    ffn: object                 # MlpWeights | MoeWeights

    @staticmethod
    def from_checkpoint(ck: Checkpoint, geom: GlmGeometry, layer: int) -> "BlockWeights":
        stored = geom.checkpoint_layer(layer)          # the released layer id in a reduced-depth checkpoint
        p = f"model.language_model.layers.{stored}"
        if geom.layers[layer] == LAYER_KDA:
            attn = KdaWeights.from_checkpoint(ck, p + ".self_attn")
        else:
            attn = SparseAttentionWeights.from_checkpoint(ck.root, stored, ck.device)
        if geom.mlp_layers[layer] == "dense":
            ffn = ck.mlp(p + ".mlp")
        else:
            experts = [ck.mlp(f"{p}.mlp.experts.{e}") for e in range(geom.n_routed_experts)]
            experts.append(ck.mlp(p + ".mlp.shared_experts"))
            ffn = MoeWeights(ck.get(p + ".mlp.gate.weight").to(torch.bfloat16).contiguous(),
                             ck.get(p + ".mlp.gate.e_score_correction_bias").float(), experts, geom.num_experts_per_tok)
        return BlockWeights(MhcWeights.from_checkpoint(ck, p + ".hc_attn"), MhcWeights.from_checkpoint(ck, p + ".hc_ffn"),
                            ck.get(p + ".input_layernorm.weight"), ck.get(p + ".post_attention_layernorm.weight"), attn, ffn)

    def trainable(self):
        out = {"input_layernorm": self.input_norm, "post_attention_layernorm": self.post_norm}
        for tag, part in (("hc_attn", self.hc_attn), ("hc_ffn", self.hc_ffn), ("self_attn", self.attn), ("mlp", self.ffn)):
            out.update({f"{tag}.{k}": v for k, v in part.trainable().items()})
        return out


class GlmBlock:
    """``tp`` / ``ep``: this rank's TP transport and ``parallel.EpGroup`` (None: degree 1). Under TP the sparse
    attention and KDA hold this rank's heads, the dense MLP this rank's features of gate / up and its K shard of
    down, the sparse layer's o_proj its K shard (``attention.py``, ``GlmKda``, ``seams.py``); mHC, the norms, the
    sparse layer's token-wise projections and selector, the router and the experts a rank holds are whole on it
    (``seams.STAND_INS["tp.replicated_compute"]``).

    ``sp`` (the trainer under sequence parallelism, TP > 1, EP a multiple of TP): the streams in and out are this
    rank's contiguous chunk of the packed rows (``parallel.sp_span``). mHC and the norms run on the chunk; the
    attention and the dense MLP gather the normed rows and keep this rank's rows of their TP reduction (KDA's leaf
    tree, the row-parallel o_proj / down_proj); the MoE's home rows ARE the chunk, so its exchange is entered without
    the TP split and gather. Every row has the bits of the replicated block; the row-wise tensors' (mHC, norms)
    gradients become this rank's partials (``GlmLayer.sequence_partial_parameters``)."""

    def __init__(self, geom: GlmGeometry, layer: int, weights: BlockWeights, projections, *, latent_cache="bf16",
                 tp=None, ep=None, sp=False):
        self.g, self.w, self.p, self.layer = geom, weights, projections, layer
        self.mhc_region = getattr(projections, "mhc_region", None)
        self.tp, self.ep = tp, ep
        if sp and tp is None:
            raise ValueError("sequence parallelism shards the streams over a TP group of at least two ranks")
        if sp and not geom.mlp_layers[layer] == "dense" and ep is None:
            raise ValueError("GLM sequence parallelism needs EP > 1: at EP 1 the MoE's tensors would see one chunk")
        if sp and not getattr(projections, "sp", False):
            raise ValueError("GLM sequence parallelism needs projections placed with Placement.sp (the row-parallel "
                             "sites' scattered form, bf16.Bf16CheckpointProjections)")
        self.sp = sp
        self.kda = geom.layers[layer] == LAYER_KDA
        self.dense = geom.mlp_layers[layer] == "dense"
        self.attn = (GlmKda(geom, weights.attn, tp=tp) if self.kda
                     else GlmSparseAttention(geom, weights.attn, projections, latent_cache=latent_cache, tp=tp))

    def ffn(self, x, decode=False):
        """``decode``: the rows are a decode step of the engine (EP > 1: the fixed-capacity exchange)."""
        if self.sp:
            if self.dense:
                return self.p.mlp(x, self.w.ffn, tp=self.tp, sp=True)
            return self.p.moe(x, self.w.ffn, ep=self.ep, tp=self.tp, sp=True)
        if self.dense:
            return self.p.mlp(x, self.w.ffn, tp=self.tp)
        return self.p.moe(x, self.w.ffn, ep=self.ep, tp=self.tp, decode=decode)

    def projection_weights(self):
        """What the projection seam holds operands for: the sparse layer's FP8 projections and the MLP / MoE."""
        attn = [] if self.kda else [v for v in vars(self.w.attn).values() if isinstance(v, ProjWeight) and v.fp8]
        return [*attn, self.w.ffn]

    def adopt(self, digest: bool = True, renew: bool = False) -> int:
        """Take the loaded weights as they are: the seam's FP8 operands (the released codes) and the state of the
        masters they belong to. Called once after the load; a later ``refresh`` re-derives the operand of a tensor
        whose master differs from this state."""
        adopt = getattr(self.p, "adopt", None)
        return adopt(self.projection_weights(), digest=digest, renew=renew) if adopt is not None else 0

    def refresh(self, derive: bool = True) -> int:
        """After the weights changed (optimizer step, weight update): re-derive every operand derived from them --
        KDA's concatenated projections (rewritten in place) and the seam's FP8 operands. ``derive`` (the trainer;
        the in-process model): an FP8 operand whose master was updated becomes ``requantize_master`` of it, the
        others keep their bytes. ``derive`` False (an engine): the operands are the registered bytes the update
        wrote, nothing is requantized. Returns the entries refreshed."""
        count = self.p.refresh(self.projection_weights(), derive=derive)
        if self.kda:
            self.attn.refresh()
            count += 1
        return count

    def stale(self) -> list:
        return self.p.stale(self.projection_weights())

    def body(self, streams, attn, decode=False, valid=None):
        """The block on rows ``streams`` bf16 [R, 4, hidden]; ``attn``: [R, hidden] -> [R, hidden]. ``valid`` (bool
        [R], optional): rows whose attention output enters the merge as +0 (the engine's padding rows)."""
        g, w = self.g, self.w
        # Without autograd each comb's Sinkhorn runs beside the attention / FFN; the merge joins it.
        defer = not torch.is_grad_enabled()
        post, comb, x = mhc_split_norm(streams, w.hc_attn, g, w.input_norm, self.mhc_region, defer)
        streams = mhc_merge(streams, attn(x), post, comb, valid)
        post, comb, x = mhc_split_norm(streams, w.hc_ffn, g, w.post_norm, self.mhc_region, defer)
        return mhc_merge(streams, self.ffn(x, decode), post, comb)

    # ---- trainer: packed whole sequences (``seq``: model.Packed)
    def forward_train(self, streams, seq):
        """``seq`` (``model.Packed``) describes every packed row; under ``sp`` ``streams`` is this rank's chunk."""
        if self.kda:
            return self.body(streams, lambda x: self.attn.forward_train(x, seq.cu, sp=self.sp))
        return self.body(streams, lambda x: self.attn.forward_packed(x, seq, sp=self.sp))

    # ---- engine: rows of prefill chunks and decode tokens (``call``: model.EngineCall)
    def allocate(self, requests: int, blocks: int, device="cuda"):
        return self.attn.allocate(requests, device) if self.kda else self.attn.allocate(blocks, device)

    @torch.no_grad()
    def engine_step(self, streams, state, call):
        """``call.decode`` True (a decode step of a captured bucket, ``model.EngineCall``): no host read anywhere in
        the block; padding rows (``call.valid`` False) leave the attention with zeros."""
        decode = bool(call.decode)

        def attn(x):
            if self.kda and call.native_mamba is not None:
                from isoexec.ops.kda.glm_sm100 import engine as kda_engine

                batch = kda_engine.batch_from_vllm(call.native_mamba)
                if batch.decode:
                    from isoexec.ops.kda.slot_reset_sm100 import reset_fresh_slots

                    reset_fresh_slots(state.conv, state.rec.data, batch.state_indices, call.pos,
                                      null_slot=batch.null_block_id)
                out = self.attn._out(kda_engine.forward(self.attn._shard(False), x, batch, state))
            elif self.kda and call.paged_step is not None:
                from .engine import BLOCK_SIZE
                from .prefix import attention
                out = attention(self.attn, state, x, call.paged_step, BLOCK_SIZE)
            elif self.kda:
                out = self.attn.engine_step(state, x, call.cu, call.slots, call.has_prev,
                                            decode=True if decode else None, null_slot=call.null_slot)
            else:
                out = self.attn.engine_step(state, call.block_tables, call.req, call.pos, x, call.pool_from,
                                            memo=call.memo)
            return out
        # padding rows (call.valid False) enter the merge with a +0 attention output (no separate masking launch)
        return self.body(streams, attn, decode, call.valid)


__all__ = ["BlockWeights", "Checkpoint", "GlmBlock", "GlmKda", "KdaWeights", "MhcWeights", "embed", "hyperhead",
           "mhc_merge", "mhc_split", "rms"]
