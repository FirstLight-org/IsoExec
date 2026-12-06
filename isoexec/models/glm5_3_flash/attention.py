"""GLM-5.3-Flash sparse-attention layer body (``deepseek_sparse_attention`` layers): the projections, the pooled
selector and the absorbed attention, as ONE token-wise program shared by the trainer and the engine.

    q_resid = rms(q_a(x));  q = q_b(q_resid) [64 x 256];  latent = rms(kv_a(x)) [512]
    q_idx = wq_b(q_resid) [32 x 128];  k_idx = layer_norm(wk(x));  gate = x G^T;  w_idx = weights_proj(x)
    lists = select(q_idx, pooled(k_idx, gate), w_idx)                    (no gradient)
    y = o_proj( abs(q, latent, kv_b_proj.weight, lists) )

Every step before the selector is a function of the token's own row, the selector and the attention are functions of
the row's own request, so a position's output does not depend on its call: the trainer runs all positions of all
sequences in one launch, the engine runs prefill chunks and decode rows through the paged caches
(``ops/attention/glm_kpool_sm100/engine.py``). kv_b_proj is never applied to keys (the absorbed program reads the
latent), so the engine caches 512 latent dims per token and layer, not 64 heads x 512.

TP (``tp``: a transport of ``parallel.py``): a rank holds ``heads / tp`` attention heads -- its rows of q_b and of
kv_b_proj and its K shard (columns) of o_proj, as the tensors of ``SparseAttentionWeights`` themselves; q_a, kv_a, the
norms, the indexer and the latent are replicated, so every rank selects the same lists and caches the same latent.
The sum over heads is o_proj's: the ranks' FP32 K-shard roots merged in rank order (``Projections.linear(..., tp)``).
Backward: the head-local consumers leave per-rank partial gradients on the two replicated activations they read --
``q_resid`` (through q_b: summed in FP32 inside ``Projections.linear_heads``) and the latent (through the attention:
``parallel.copy``) -- which are summed over the TP group in rank order, so q_a, kv_a, the norms and everything before
the layer get the same complete gradient on every rank.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from isoexec.ops.attention.glm_kpool_sm100 import absorbed as ab
from isoexec.ops.attention.glm_kpool_sm100 import engine as eng
from isoexec.ops.attention.glm_kpool_sm100 import ops as sel

from . import parallel
from .config import GlmGeometry
from .seams import ProjWeight

_FP8 = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj")
_BF16 = ("kv_b_proj",)
_IDX = ("wq_b", "wk", "weights_proj")


@dataclass
class SparseAttentionWeights:
    q_a_proj: ProjWeight
    q_b_proj: ProjWeight
    kv_a_proj_with_mqa: ProjWeight
    o_proj: ProjWeight
    kv_b_proj: torch.Tensor                 # bf16 [heads * 512, 512]
    q_a_norm: torch.Tensor
    kv_a_norm: torch.Tensor
    wq_b: ProjWeight
    wk: ProjWeight
    weights_proj: ProjWeight
    k_norm_weight: torch.Tensor
    k_norm_bias: torch.Tensor
    ape: torch.Tensor                       # [P, 128]
    gate: ProjWeight                        # [128, hidden]

    @staticmethod
    def from_checkpoint(path, layer: int, device="cuda") -> "SparseAttentionWeights":
        from safetensors import safe_open

        root = Path(path)
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        prefix = f"model.language_model.layers.{layer}.self_attn."
        handles = {}

        def get(name):
            key = prefix + name
            file = index[key]
            if file not in handles:
                handles[file] = safe_open(str(root / file), framework="pt", device="cpu")
            return handles[file].get_tensor(key).to(device)

        def proj(name):
            scale = get(name + ".weight_scale_inv") if prefix + name + ".weight_scale_inv" in index else None
            return ProjWeight.from_checkpoint(get(name + ".weight"), scale, name=prefix + name)

        return SparseAttentionWeights(
            q_a_proj=proj("q_a_proj"), q_b_proj=proj("q_b_proj"), kv_a_proj_with_mqa=proj("kv_a_proj_with_mqa"),
            o_proj=proj("o_proj"), kv_b_proj=get("kv_b_proj.weight").to(torch.bfloat16).contiguous(),
            q_a_norm=get("q_a_layernorm.weight"), kv_a_norm=get("kv_a_layernorm.weight"),
            wq_b=proj("indexer.wq_b"), wk=proj("indexer.wk"), weights_proj=proj("indexer.weights_proj"),
            k_norm_weight=get("indexer.k_norm.weight"), k_norm_bias=get("indexer.k_norm.bias"),
            ape=get("indexer.index_kpool_compress_ape"),
            gate=ProjWeight.from_checkpoint(get("indexer.index_kpool_compress_gate").to(torch.bfloat16),
                                            name=prefix + "indexer.index_kpool_compress_gate"))

    def trainable(self):
        """Leaf tensors the language-model loss trains (the indexer is frozen, as upstream's no-grad selector)."""
        named = {"q_a_proj": self.q_a_proj.master, "q_b_proj": self.q_b_proj.master,
                 "kv_a_proj_with_mqa": self.kv_a_proj_with_mqa.master, "o_proj": self.o_proj.master,
                 "kv_b_proj": self.kv_b_proj, "q_a_norm": self.q_a_norm, "kv_a_norm": self.kv_a_norm}
        return {k: v for k, v in named.items() if v is not None}          # an engine holds no FP8 masters


_UNIT = {}       #: (width, device) -> the BF16 ones weight of ``_rms``'s tracked form (never written)


def _rms(x, weight, eps):
    """GLM's RMSNorm: ``weight * bf16(x * rstd)`` (two roundings), row-wise."""
    from isoexec.ops.norms.norms_sm100 import ops as norms

    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    if not (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad)):
        return norms.rms_norm_round_scale(x2, weight, eps).view(x.shape)
    unit = _UNIT.get((x.shape[-1], x.device))
    if unit is None:
        unit = _UNIT[(x.shape[-1], x.device)] = torch.ones(x.shape[-1], dtype=torch.bfloat16, device=x.device)
    return (weight * norms.rms_norm(x2, unit, eps, False)).view(x.shape)


class GlmSparseAttention:
    def __init__(self, geom: GlmGeometry, weights: SparseAttentionWeights, projections, *, latent_cache="bf16",
                 tp=None):
        self.g, self.w, self.p, self.tp = geom, weights, projections, tp
        self.fp8 = latent_cache == "fp8"
        self.qkv_a = None
        bind_pair = getattr(projections, "bind_replicated_pair", None)
        if bind_pair is not None:
            self.qkv_a = bind_pair(weights.q_a_proj, weights.kv_a_proj_with_mqa)
        degree = 1 if tp is None else tp.size
        self.heads = geom.heads // degree
        if degree not in (1, 2, 4, 8) or geom.heads % degree:
            raise ValueError("a rank holds 64 / tp heads, tp in (1, 2, 4, 8)")
        held = (weights.q_b_proj.shape[0] // geom.qk_nope_head_dim, weights.kv_b_proj.shape[0] // 512,
                weights.o_proj.shape[1] // geom.v_head_dim)
        if held != (self.heads,) * 3 or weights.o_proj.shards != degree:
            raise ValueError(f"q_b / kv_b / o_proj hold {held} heads (o_proj K shards {weights.o_proj.shards}); "
                             f"this rank's share at tp = {degree} is {self.heads}")

    # ------------------------------------------------------------------ token-wise part
    def tokens(self, x, *, need_scores=True, sp=False):
        """``x`` bf16 [R, hidden] -> (q [R, this rank's heads, 256], latent [R, 512], q_idx [R, 32, 128], k_idx,
        gate [R, 128], w_idx [R, 32]). Each row a function of its own token. ``sp`` (sequence parallelism, the rows of
        every rank gathered): the latent comes back already entered into this rank's heads -- its and ``q_resid``'s
        per-rank partial gradients are summed by ONE ``parallel.sp_copy`` (a reduce-scatter and a gather of both, the
        bits of the two ``copy`` sums)."""
        g, w, lin = self.g, self.w, self.p.linear
        if self.qkv_a is not None and not torch.is_grad_enabled():
            q_a, kv_a = self.qkv_a(x)
        else:
            q_a, kv_a = lin(x, w.q_a_proj), lin(x, w.kv_a_proj_with_mqa)
        if not g.checkpoint_fp8:
            from isoexec.ops.norms.norms_sm100.ops import dual_rms_norm_round_scale

            q_resid, latent = dual_rms_norm_round_scale(q_a, kv_a, w.q_a_norm, w.kv_a_norm, g.rms_norm_eps)
        else:
            q_resid = _rms(q_a, w.q_a_norm, g.rms_norm_eps)
            latent = _rms(kv_a, w.kv_a_norm, g.rms_norm_eps)
        if sp:
            q_resid, latent = parallel.sp_copy(self.tp, q_resid, latent)
            q = lin(q_resid, w.q_b_proj)
        else:
            q = self.p.linear_heads(q_resid, w.q_b_proj, self.tp)
        q = q.view(-1, self.heads, g.qk_nope_head_dim)
        with torch.no_grad():
            xd, qd = x.detach(), q_resid.detach()
            q_idx = lin(qd, w.wq_b).view(-1, g.index_n_heads, g.index_head_dim) if need_scores else None
            k_idx = F.layer_norm(lin(xd, w.wk), (g.index_head_dim,), w.k_norm_weight, w.k_norm_bias, 1e-6)
            gate = lin(xd, w.gate)
            w_idx = lin(xd, w.weights_proj) if need_scores else None
        return q, latent, q_idx, k_idx, gate, w_idx

    def _weight(self):
        return self.w.kv_b_proj

    def _out(self, o, *, scatter=False):
        """o_proj: this rank's heads are its K shard; the ranks' FP32 roots are merged in rank order (TP = 1: the
        whole projection, the same segments merged inside the kernel). ``scatter`` (sequence parallelism): the same
        tree keeps this rank's rows (``seams.Bf16MasterProjections`` subclasses: ``linear(..., scatter=True)``)."""
        if scatter:
            return self.p.linear(o.reshape(o.shape[0], -1), self.w.o_proj, tp=self.tp, scatter=True)
        return self.p.linear(o.reshape(o.shape[0], -1), self.w.o_proj, tp=self.tp)

    # ------------------------------------------------------------------ trainer
    def forward_train(self, x, mask=None, *, project_out=True):
        """``x`` bf16 [B, T, hidden], ``mask`` bool [B, T] (contiguous span) -> [B, T, hidden] (or the attention rows
        [B, T, heads, 256] with ``project_out=False``). Differentiable in x and the trainable weights. Every row of
        the padded batch is projected; the trainer's layers run ``forward_packed``."""
        b, t, _ = x.shape
        q, latent, q_idx, k_idx, gate, w_idx = self.tokens(x.reshape(b * t, -1))
        o = self._attend(b, t, mask, q, parallel.copy(latent, self.tp), q_idx, k_idx, gate, w_idx)
        return self._out(o).view(b, t, -1) if project_out else o.view(b, t, -1, self.g.v_head_dim)

    def forward_packed(self, x, seq, *, sp=False):
        """``x`` bf16 [N, hidden]: the valid tokens of ``seq`` (``model.Packed``) in row-major order -> [N, hidden].
        The token-wise projections and o_proj run on the N packed rows, the rows the trainer's declared bound counts
        (``trainer_max_tokens``); only the selector and the attention run on the padded [B, T] layout, where a valid
        query reads only positions of its own sequence at or before its own, so padding is never read.

        ``sp`` (sequence parallelism, TP > 1): ``x`` and the output are this rank's chunk of the N rows. The rows are
        gathered (bytes) for the replicated token-wise part; its input gradient is already complete on every rank
        (q_a / kv_a are whole, the head-local partials are summed through ``parallel.sp_copy``), so the gather's
        backward keeps this rank's rows (``parallel.sp_gather_replicated``). o_proj's tree keeps this rank's rows."""
        if sp:
            if self.tp is None:
                raise ValueError("sparse-attention sequence parallelism needs a TP group")
            x = parallel.sp_gather_replicated(x, self.tp)
            q, latent, q_idx, k_idx, gate, w_idx = self.tokens(x, sp=True)
        else:
            q, latent, q_idx, k_idx, gate, w_idx = self.tokens(x)
            latent = parallel.copy(latent, self.tp)
        b, t = seq.b, seq.t
        q, latent, q_idx, k_idx, gate, w_idx = (seq.scatter(v).view(b * t, *v.shape[1:])
                                                 for v in (q, latent, q_idx, k_idx, gate, w_idx))
        o = self._attend(b, t, seq.mask, q, latent, q_idx, k_idx, gate, w_idx)
        return self._out(seq.gather(o.view(b, t, *o.shape[1:])), scatter=sp)

    def _attend(self, b, t, mask, q, latent, q_idx, k_idx, gate, w_idx):
        """The selector and the absorbed attention on the padded rows of ``tokens`` (``b * t`` each; ``latent`` after
        ``parallel.copy``) -> the attention rows [b * t, heads, 256]."""
        _, lists = sel.glm_kpool_select(q_idx.view(b, t, *q_idx.shape[1:]), k_idx.view(b, t, -1), gate.view(b, t, -1),
                                        self.w.ape, w_idx.view(b, t, -1), mask, topk=self.g.index_topk,
                                        pool_size=self.g.index_kpool, abs_list_stride=t)
        return ab.glm_abs_attention(q.contiguous(), latent.contiguous(), self._weight(), lists.view(b * t, -1),
                                    fp8=self.fp8, max_members=t, causal_sequence_length=t)

    # ------------------------------------------------------------------ engine
    def allocate(self, num_blocks: int, device="cuda") -> eng.PagedCache:
        return eng.allocate(num_blocks, fp8=self.fp8, device=device)

    @torch.no_grad()
    def engine_step(self, cache, block_tables, req, positions, x, pool_from, *, project_out=True, memo=None):
        """Rows of any mix of prefill chunks and decode tokens: ``x`` bf16 [R, hidden] at logical ``positions`` [R] of
        requests ``req`` [R]; ``pool_from`` int32 [N] pools already cached per request. -> [R, hidden]. ``memo``: the
        engine step's shared dict (``EngineCall.memo``) for index tensors every sparse layer of the step derives."""
        # A BF16 release with bounded page capacity includes all visible tokens. ABS consumes only
        # their canonical physical list. The scored logical table remains available to its callers.
        short = not self.g.checkpoint_fp8 and not self.fp8 and block_tables.shape[1] * eng.PAGE <= self.g.index_topk
        q, latent, q_idx, k_idx, gate, w_idx = self.tokens(x, need_scores=not short)
        o = eng.step(cache, self.w.ape, self._weight(), block_tables, req, positions, q.contiguous(), q_idx, w_idx,
                     latent, k_idx, gate, pool_from, short_members=short, memo=memo)
        return self._out(o) if project_out else o


__all__ = ["GlmSparseAttention", "SparseAttentionWeights"]
