"""GLM-5.3-Flash text model over checkpoint tensors: embedding -> decoder blocks (``layers.GlmBlock``) -> stream mean
-> final RMSNorm -> LM head -> log-probs. One program per token row, two drivers:

* trainer  ``GlmModel.forward_train(input_ids [B, T], mask)``: whole padded sequences in one pass (packed rows, each
  sequence from its position 0), differentiable in every trainable tensor;
* engine   ``GlmModel.engine(...)`` -> ``GlmEngine.step({request: new token ids})``: any mix of prefill chunks and decode
  tokens, per-request state (token count, KDA records + convolution windows per KDA layer, paged latent / indexer /
  pooled-key caches per sparse layer).

The relation the tests hold: a position's logits and log-probs are the same bits from both drivers, for every chunking
and batch composition.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from . import config as gcfg
from .layers import BlockWeights, Checkpoint, GlmBlock, embed, hyperhead, rms
from .seams import ProjWeight, projections as bind_projections


# ------------------------------------------------------------------------------------------------------ weights
@dataclass
class ModelWeights:
    embed: torch.Tensor          # bf16 [vocab, hidden]
    blocks: list                 # BlockWeights per layer
    norm: torch.Tensor           # bf16 [hidden]
    lm_head: ProjWeight          # bf16 [vocab, hidden]

    @staticmethod
    def from_checkpoint(path, geom: gcfg.GlmGeometry, device="cuda") -> "ModelWeights":
        ck = Checkpoint(path, device)
        w = ModelWeights(ck.get("model.language_model.embed_tokens.weight"),
                         [BlockWeights.from_checkpoint(ck, geom, i) for i in range(len(geom.layers))],
                         ck.get("model.language_model.norm.weight"), ck.proj("lm_head"))
        ck.close()
        return w

    def trainable(self):
        """Every tensor the language-model loss trains, by name (FP8 projections: their BF16 masters; the sparse
        layers' indexer is frozen, as upstream's no-grad selector)."""
        out = {"embed_tokens": self.embed, "norm": self.norm, "lm_head": self.lm_head.master}
        for i, b in enumerate(self.blocks):
            out.update({f"layers.{i}.{k}": v for k, v in b.trainable().items()})
        return out


# ------------------------------------------------------------------------------------------------ trainer layout
class Packed:
    """The valid tokens of a padded ``[B, T]`` batch in row-major order (each sequence's tokens contiguous, from its
    first valid column = its position 0). ``mask`` rows are contiguous spans.

    ``gather`` and ``scatter`` move rows with ``index_select`` (a row gather, no sort) by two index vectors: the padded
    row of each packed row, and the packed row of each padded position (its running count of valid positions). They
    give the bits of ``padded[rows, cols]`` and of ``index_put`` into zeros, forward and backward, without the sorted
    ``index_put`` deterministic mode runs (a NaN keeps its payload, where that path's FP32 round trip wrote the device's
    canonical NaN)."""

    def __init__(self, mask):
        self.mask = mask
        self.b, self.t = mask.shape
        self.rows, self.cols = mask.nonzero(as_tuple=True)
        counts = mask.sum(-1)
        self.seqs = (counts > 0).nonzero().squeeze(1)
        self.cu = torch.zeros(self.seqs.numel() + 1, dtype=torch.int32, device=mask.device)
        self.cu[1:] = counts[self.seqs].cumsum(0).to(torch.int32)

    @functools.cached_property
    def _rows(self):
        """(padded row of each packed row [N], packed row of each padded position [B * T] (padding: any valid row),
        padding [B * T] bool)."""
        valid = self.mask.reshape(-1)
        return self.rows * self.t + self.cols, (valid.cumsum(0) - 1).clamp_(min=0), ~valid

    def _pad(self, packed):
        """[N, ...] -> [B * T, ...], zeros at padding."""
        _, src, pad = self._rows
        out = packed.index_select(0, src)
        return out.masked_fill_(pad.view(-1, *(1,) * (packed.ndim - 1)), 0)

    def gather(self, padded):
        if torch.is_grad_enabled() and padded.requires_grad:
            return _FromPadded.apply(padded, self)
        return padded.reshape(self.b * self.t, *padded.shape[2:]).index_select(0, self._rows[0])

    def scatter(self, packed):
        if not packed.shape[0]:
            return packed.new_zeros((self.b, self.t, *packed.shape[1:]))
        if torch.is_grad_enabled() and packed.requires_grad:
            return _ToPadded.apply(packed, self)
        return self._pad(packed).view(self.b, self.t, *packed.shape[1:])


class _FromPadded(torch.autograd.Function):
    """``Packed.gather``. Backward: the gradient rows at their padded rows, zeros at padding, plus 0 (the bits of
    ``padded[rows, cols]``'s backward, an accumulating ``index_put`` into zeros: a -0.0 becomes +0.0)."""

    @staticmethod
    def forward(ctx, padded, seq):
        ctx.seq = seq
        return padded.reshape(seq.b * seq.t, *padded.shape[2:]).index_select(0, seq._rows[0])

    @staticmethod
    def backward(ctx, grad):
        seq = ctx.seq
        return seq._pad(grad).add_(0).view(seq.b, seq.t, *grad.shape[1:]), None


class _ToPadded(torch.autograd.Function):
    """``Packed.scatter``. Backward: the gradient's rows at the packed rows (``index_put``'s)."""

    @staticmethod
    def forward(ctx, packed, seq):
        ctx.seq = seq
        return seq._pad(packed).view(seq.b, seq.t, *packed.shape[1:])

    @staticmethod
    def backward(ctx, grad):
        seq = ctx.seq
        return grad.reshape(seq.b * seq.t, *grad.shape[2:]).index_select(0, seq._rows[0]), None


@dataclass
class TrainOut:
    logits: torch.Tensor         # bf16 [N, vocab], valid tokens row-major
    seq: Packed

    def padded(self):
        return self.seq.scatter(self.logits)


# ------------------------------------------------------------------------------------------------------- engine
@dataclass
class EngineCall:
    req: torch.Tensor            # int64 [R] request of each row (a request's rows contiguous, positions ascending)
    pos: torch.Tensor            # int64 [R] logical position of each row
    cu: torch.Tensor             # int32 [S + 1] row split by sequence
    slots: torch.Tensor          # int32 [S] request of each sequence of the call
    has_prev: torch.Tensor       # bool [S] the request has tokens before this call
    pool_from: torch.Tensor      # int32 [N] pools already cached per request
    block_tables: torch.Tensor   # int32 [N, max_blocks]
    #: a decode step of a captured bucket: every row is one token of a continuing request (or padding), nothing in
    #: the step reads the host; KDA lanes whose slot is ``null_slot`` are padding; ``valid`` bool [R] (None: all)
    decode: bool = False
    null_slot: int = -1
    valid: torch.Tensor | None = None
    paged_step: object | None = None
    native_mamba: object | None = None
    #: tensors derived from this step's request structure, shared by every layer of the step (one dict per step)
    memo: dict | None = None


@dataclass
class EngineOut:
    logits: torch.Tensor         # bf16 [R, vocab] in call order
    req: torch.Tensor
    pos: torch.Tensor


class GlmEngine:
    """Per-request state for ``requests`` concurrent requests of up to ``max_tokens`` tokens each.

    ``decode_graphs``: capture sizes (row counts). A step in which every request advances by ONE token over
    existing context then replays the captured decode step of the smallest size that holds it (``graphs.Chain``:
    one CUDA graph, or segments with host breaks where the step has collectives of a multiplexed transport or the
    EP size-class choice); the rows beyond the step's requests are padding on the null request (slot ``requests``,
    one page of its own). Every other step runs eagerly. The bits do not depend on the mode."""

    def __init__(self, model: "GlmModel", requests: int, max_tokens: int, *, shuffle_blocks: int | None = None,
                 device="cuda", decode_graphs=()):
        from isoexec.ops.attention.glm_kpool_sm100.engine import PAGE

        self.model, self.n, self.device = model, requests, device
        self.max_tokens = max_tokens
        per = -(-max_tokens // PAGE)
        blocks = requests * per
        order = (torch.arange(blocks) if shuffle_blocks is None
                 else torch.randperm(blocks, generator=torch.Generator().manual_seed(shuffle_blocks)))
        # row ``requests``: the null request (every entry the null page ``blocks``)
        tables = torch.cat([order.view(per, requests).t(), torch.full((1, per), blocks)])
        self.block_tables = tables.to(device, torch.int32).contiguous()
        self.null = requests
        self.count = [0] * requests
        self.state = [b.allocate(requests + 1, blocks + 1, device) for b in model.blocks]
        self.buckets = tuple(sorted({int(v) for v in decode_graphs}))
        self._captured: dict = {}
        #: evidence: captures per size, replays per size, eager steps
        self.graph_stats = {"captured": {}, "replayed": {}, "eager": 0}

    def reset(self, request: int):
        """Start ``request`` over at position 0 (its slots and blocks are reused; nothing is cleared)."""
        self.count[request] = 0

    @torch.no_grad()
    def step(self, feeds: dict, *, hidden=False) -> EngineOut:
        """``feeds``: request -> int64 [n] new token ids (n >= 1). Returns the logits of every row of the call (or the
        final normed hidden rows with ``hidden=True``), requests in ascending order."""
        m, dev = self.model, self.device
        reqs = sorted(feeds)
        ids, req, pos, lens = [], [], [], []
        for r in reqs:
            t = feeds[r].to(dev).reshape(-1)
            n, c = t.numel(), self.count[r]
            if n < 1 or c + n > self.max_tokens:
                raise ValueError(f"request {r}: {n} new tokens at position {c} (capacity {self.max_tokens})")
            ids.append(t)
            req.append(torch.full((n,), r, dtype=torch.long, device=dev))
            pos.append(torch.arange(c, c + n, device=dev))
            lens.append(n)
        bucket = next((b for b in self.buckets if b >= len(reqs)), None)
        if bucket is not None and all(n == 1 for n in lens) and all(self.count[r] > 0 for r in reqs):
            out = self._replay(bucket, hidden, torch.cat(ids), reqs)
            for r in reqs:
                self.count[r] += 1
            return EngineOut(out, torch.cat(req), torch.cat(pos))
        self.graph_stats["eager"] += 1
        cu = torch.tensor([0] + lens, dtype=torch.int32).cumsum(0).to(dev, torch.int32)
        before = torch.tensor(self.count + [0], dtype=torch.int32, device=dev)
        call = EngineCall(req=torch.cat(req), pos=torch.cat(pos), cu=cu,
                          slots=torch.tensor(reqs, dtype=torch.int32, device=dev),
                          has_prev=torch.tensor([self.count[r] > 0 for r in reqs], dtype=torch.bool, device=dev),
                          pool_from=before // m.g.index_kpool, block_tables=self.block_tables)
        streams = embed(m.w.embed, torch.cat(ids), m.g.hc_mult)
        for block, state in zip(m.blocks, self.state):
            streams = block.engine_step(streams, state, call)
        for r, n in zip(reqs, lens):
            self.count[r] += n
        h = m.final(streams)
        return EngineOut(h if hidden else m.head(h), call.req, call.pos)

    # ---- captured decode steps
    def _decode_rows(self, ids, slot, pos, hidden):
        """The decode step on static rows: ``ids`` int64 [N], ``slot`` int32 [N] (the request of each row, or the
        null request), ``pos`` int64 [N] (0 on padding rows). No host read."""
        m = self.model
        req = slot.long()
        valid = slot != self.null
        pool_from = torch.zeros(self.n + 1, dtype=torch.int32, device=slot.device)
        pool_from.scatter_(0, req, (pos // m.g.index_kpool).to(torch.int32))
        call = EngineCall(req=req, pos=pos, cu=None, slots=slot, has_prev=None, pool_from=pool_from,
                          block_tables=self.block_tables, decode=True, null_slot=self.null, valid=valid)
        streams = embed(m.w.embed, ids, m.g.hc_mult)
        for block, state in zip(m.blocks, self.state):
            streams = block.engine_step(streams, state, call)
        h = m.final(streams)
        return h if hidden else m.head(h)

    def _replay(self, bucket: int, hidden: bool, ids, reqs):
        from . import graphs

        dev, n = self.device, len(reqs)
        hit = self._captured.get((bucket, hidden))
        if hit is None:
            bufs = (torch.zeros(bucket, dtype=torch.long, device=dev),
                    torch.full((bucket,), self.null, dtype=torch.int32, device=dev),
                    torch.zeros(bucket, dtype=torch.long, device=dev))
            self._decode_rows(*bufs, hidden)                   # eager, on the null request: operands, tables, kernels
            with graphs.capture() as chain:
                out = self._decode_rows(*bufs, hidden)
            hit = self._captured[bucket, hidden] = (chain, bufs, out)
            self.graph_stats["captured"][bucket] = (chain.segments, chain.breaks)
        chain, (b_ids, b_slot, b_pos), out = hit
        b_ids.zero_()
        b_ids[:n] = ids
        b_slot.fill_(self.null)
        b_slot[:n] = torch.tensor(reqs, dtype=torch.int32, device=dev)
        b_pos.zero_()
        b_pos[:n] = torch.tensor([self.count[r] for r in reqs], dtype=torch.long, device=dev)
        chain.replay()
        self.graph_stats["replayed"][bucket] = self.graph_stats["replayed"].get(bucket, 0) + 1
        return out[:n].clone()


# -------------------------------------------------------------------------------------------------------- model
class GlmModel:
    def __init__(self, geom: gcfg.GlmGeometry, weights: ModelWeights, projections, *, latent_cache="bf16"):
        if not geom.mlp_layers:
            raise gcfg.GlmConfigError("GLM_LAYER_TYPE", "config has no mlp_layer_types")
        self.g, self.w, self.p = geom, weights, projections
        self.latent_cache = latent_cache
        self.blocks = [GlmBlock(geom, i, w, projections, latent_cache=latent_cache) for i, w in enumerate(weights.blocks)]
        for block in self.blocks:
            block.adopt()                  # the checkpoint's own codes are the operands until a master is updated
        self._lm_head = self._runtime_head()

    def _runtime_head(self):
        """The head the runtimes build (``isoexec.nn.LMHead``, BF16 logits) over THIS model's ``lm_head`` tensor,
        placed as a TP 1 trainer: one head program for the in-process model and the hosted one, forward and
        backward. The tensor becomes the head's Parameter (the same storage; ``trainable()`` returns
        it)."""
        from torch import nn

        import isoexec.nn as inn
        from isoexec.schema import Axis, Placement

        w = self.w.lm_head
        if not isinstance(w.master, nn.Parameter):
            w.master = nn.Parameter(w.master, requires_grad=w.master.requires_grad)
        head = inn.LMHead(vocab=w.master.shape[0], hidden=w.master.shape[1], logits_dtype="bf16", tied_to=w.master)
        one = Axis(1, 0, None)
        head.apply_placement(Placement(tp=one, ep=one, dp=one, pp=one, etp=one, cp=one, side="trainer", leaves=8),
                             site="head")
        return head

    @staticmethod
    def load(path, *, deployment: gcfg.Deployment | None = None, weights: ModelWeights | None = None, device="cuda"):
        """From a checkpoint directory under a deployment declaration (projection binding, latent cache). ``weights``:
        already loaded tensors of the same checkpoint (two bindings over one copy)."""
        geom = gcfg.geometry(json.loads((Path(path) / "config.json").read_text()))
        deployment = deployment or gcfg.deployment_from_env(geom)
        gcfg.admit(geom, deployment)
        weights = weights or ModelWeights.from_checkpoint(path, geom, device)
        return GlmModel(geom, weights, bind_projections(deployment, geom=geom), latent_cache=deployment.latent_cache)

    def trainable(self):
        return self.w.trainable()

    def refresh(self, derive: bool = True) -> int:
        """After the weights changed: re-derive the operands derived from them (KDA's concatenated projections; under
        ``fp8_checkpoint`` the FP8 operand of every projection whose master was updated becomes
        ``requantize_master`` of it; a tensor whose master is unchanged keeps the checkpoint's codes). ``derive``
        False: an engine copy -- its operands are what ``receive_operands`` wrote. ``last_refresh``: the FP8 tensors
        re-derived / kept / received over all blocks."""
        count, self.last_refresh = 0, {"requantized": 0, "kept": 0, "received": 0}
        for b in self.blocks:
            count += b.refresh(derive=derive)
            for key, value in getattr(self.p, "last_refresh", {}).items():
                self.last_refresh[key] += value
        return count

    def projection_weights(self) -> list:
        return [w for b in self.blocks for w in b.projection_weights()]

    def release_checkpoint_codes(self) -> int:
        """Drop the checkpoint's raw E4M3 codes and multipliers the in-process weights carry (``ProjWeight.codes`` /
        ``.scale``: 1 B per FP8 parameter): the operands derived from them are held (``adopt``), nothing reads
        them again. For checkpoints whose three copies per FP8 parameter do not fit beside the test's own."""
        from .seams import MlpWeights, MoeWeights

        count = 0
        for w in self.projection_weights():
            items = ([p for e in w.experts for p in (e.gate, e.up, e.down)] if isinstance(w, MoeWeights)
                     else [w.gate, w.up, w.down] if isinstance(w, MlpWeights) else [w])
            for p in items:
                if p.codes is not None and ("ue8m0" in p.cache or isinstance(w, MoeWeights)):
                    p.codes = p.scale = None
                    count += 1
        return count

    def operands(self) -> dict:
        """Every tensor the FP8 forward reads (codes, block exponents, packed scales) by name
        (``fp8_checkpoint``)."""
        out = {}
        for i, b in enumerate(self.blocks):
            out.update(self.p.operand_tensors(b.projection_weights(), prefix=f"layers.{i}."))
        return out

    @torch.no_grad()
    def receive_operands(self, source: "GlmModel") -> int:
        """The weight transfer of the FP8 operands in process: copy ``source``'s operand bytes into this model's
        (what a weight stream carries beside the masters; this side requantizes nothing). Returns the tensors
        copied."""
        mine, theirs = self.operands(), source.operands()
        if set(mine) != set(theirs):
            raise ValueError("operand sets differ")
        for name, dst in mine.items():
            dst.copy_(theirs[name])
        self.refresh(derive=False)
        return len(mine)

    # ---- the tail shared by both drivers (row-wise)
    def final(self, streams):
        """Residual streams [R, 4, hidden] -> the final normed hidden rows bf16 [R, hidden]."""
        return rms(hyperhead(streams), self.w.norm, self.g.rms_norm_eps)

    def head(self, h):
        """Hidden rows -> logits bf16 [R, vocab]: ``isoexec.nn.LMHead``'s head GEMM (``logprobs.head``), the
        runtimes' program. Its backward is the framework's: dW through ``ops.mm.wgrad``, the gradient into the
        body ``aten::mm.out(dY, W)`` (``ops.mm.trainer._MmFn.backward``)."""
        head = self._lm_head
        return head.head_output(head.slots.lm_head_slice(h))

    @staticmethod
    def logprobs(logits, targets):
        """FP32 log-prob of ``targets`` [R] under each logits row (``logprobs_sm100``; reads the BF16 logits widened
        exactly to FP32, as upstream's sampler does)."""
        from isoexec.ops.logprobs.logprobs_sm100 import ops as lp

        return lp.sampled_logprobs(logits.float(), targets)

    # ---- trainer
    def streams_train(self, input_ids, mask=None, *, upto=None):
        """The residual streams of the valid tokens after ``upto`` blocks (default: all)."""
        if mask is None:
            mask = torch.ones_like(input_ids, dtype=torch.bool)
        seq = Packed(mask)
        streams = embed(self.w.embed, seq.gather(input_ids), self.g.hc_mult)
        for block in self.blocks[:upto]:
            streams = block.forward_train(streams, seq)
        return streams, seq

    def forward_train(self, input_ids, mask=None) -> TrainOut:
        """``input_ids`` int64 [B, T], ``mask`` bool [B, T] (each row one contiguous span; default all valid) -> the
        logits of every valid token. Differentiable; ``logprobs(out.logits, targets)`` scores them."""
        streams, seq = self.streams_train(input_ids, mask)
        return TrainOut(self.head(self.final(streams)), seq)

    # ---- engine
    def engine(self, requests: int, max_tokens: int, **kw) -> GlmEngine:
        return GlmEngine(self, requests, max_tokens, **kw)


# The architecture class the runtimes build (``compiler/source.py:ModelSource`` reads this module): the components of
# ``runtime.py`` host the bodies above over registered Parameters.
from .runtime import CONFIG_CLASS, Glm5NextForConditionalGeneration  # noqa: E402

__all__ = ["CONFIG_CLASS", "EngineCall", "EngineOut", "Glm5NextForConditionalGeneration", "GlmEngine", "GlmModel",
           "ModelWeights", "Packed", "TrainOut"]
