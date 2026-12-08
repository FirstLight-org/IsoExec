"""The V4.1 low-bit recipe's dense projection provider: the attention composition's ``linear_fn`` seam at native's
MXFP8 precision under the Policy 7.4 schedule (``deployment.py``).

Sites (``quant/deepseek_v41_native/spec.py`` ``DENSE_INPUTS``): ``wq_a | wkv`` (packed, one launch), ``wq_b`` and the
indexer's ``wq_b`` quantize their BF16 input by ``q_fi`` and run one chain over K (G = 1 at every M); ``wo_b``
(``leaves``) runs the declared eight 1024-K segments, ``8 / tp`` on a rank, as one launch whose root is BF16 at TP 1
and FP32 at TP > 1 (the composition's cross-rank tree adds the rest), on wo_a's MXFP8 output as it is (``codes``,
native's ``q_dg`` bytes from the ``fp8_einsum`` epilogue) or, given BF16 rows, on their ``q_dg`` quantization.

Weights: a holder that holds the release's encoding (E4M3 ``weight`` and UE8M0 32 x 32 ``scale``, the low-bit
recipe's loader) is read as stored (``Fp8Weight.from_release``: the codes in place, the scales broadcast to rows); a
BF16 master that IS an FP8 block weight (the BF16 recipe's exact decode) is encoded once per parameter version by
``Fp8Weight.from_master``. The GEMM reads values only, so both are the release bytes' projection bit for bit. A
trainer holder whose codes are derived on use (``holders.Proj.release_codes``: master and resident scale, no codes)
is read through ``Proj.codes`` at each call and nothing is cached: the codes live for that call only.

Backward (``_Fp8LinearFn``, the trainer's straight-through estimator): the activation quantizer (``q_fi`` / ``q_dg``) is
the identity and the weight is ``dequant_fn``'s decoded BF16 value ``W_deq`` (the values the forward multiplied), so
``dX = dY W_deq`` and ``dW = dY^T X`` on the pre-quantization BF16 input, both by the composition's BF16 backward GEMMs
(``attention/deepseek_v41_cache_sm100/ops.mm_grads``: mm_sm100/general, ``sm100_tcgen05_ksegtree_v1``, no atomics,
deterministic run to run). ``dW`` reaches the holder's master unchanged (``dL/dmaster = dL/dW_deq``): on the trainer a
holder of the release's encoding carries the BF16 master the optimizer updates beside its codes (``master``,
``holders.Proj.add_master``); a BF16 holder is its own master. ``wo_b``'s segment tree is a sum of K slices of one
GEMM, so its backward is the same linear's. The forward bits do not change under autograd.
"""
from __future__ import annotations

import torch

from isoexec.ops.mm.deepseek_fp8_sm100 import ops
from isoexec.ops.mm.deepseek_fp8_sm100.deployment import RELEASE, TP_LEAVES, projection_schedule


def holds_release(holder) -> bool:
    """The holder holds the release's FP8 encoding (E4M3 ``weight`` with its UE8M0 32 x 32 ``scale``)."""
    return holder.weight.dtype == torch.float8_e4m3fn and getattr(holder, "scale", None) is not None


def _derives(holder) -> bool:
    """The trainer derives the holder's codes on use (``holders.Proj.release_codes``): none are held."""
    return bool(getattr(holder, "derives_codes", False))


def _shape(holder) -> tuple[int, ...]:
    """The codes' ``[N, K]`` (held, or derived on use: ``holders.Proj.code_shape``)."""
    return tuple(holder.code_shape) if _derives(holder) else tuple(holder.weight.shape)


def _sources(holders):
    return tuple(t for h in holders for t in ((h.weight, h.scale) if holds_release(h) else (h.weight,)))


def _cached_weight(owner, name, holders):
    """The FP8 weight of ``holders`` (row-stacked): the release's codes and scales as held, or the encoding of BF16
    masters; derived once per (id, data_ptr, version) of each source tensor."""
    from isoexec.ops.attention.deepseek_v41_cache_sm100.ops import _cache

    if any(_derives(h) for h in holders):
        # codes derived on use (the trainer's master and resident scale): this call's, kept by no one
        with torch.no_grad():
            parts = [ops.Fp8Weight.from_release(h.codes(), h.scale) if holds_release(h)
                     else ops.Fp8Weight.from_master(h.weight) for h in holders]
        return parts[0] if len(parts) == 1 else ops.Fp8Weight.cat_rows(parts)

    def make():
        parts = [ops.Fp8Weight.from_release(h.weight, h.scale) if holds_release(h)
                 else ops.Fp8Weight.from_master(h.weight) for h in holders]
        w = parts[0] if len(parts) == 1 else ops.Fp8Weight.cat_rows(parts)
        return (w.codes, w.block_scale, w.row_scales)
    return ops.Fp8Weight(*_cache(owner).get(name, _sources(holders), make))


def master(holder):
    """The parameter a weight gradient reaches: the trainer's BF16 master of a holder of the release's encoding
    (``holders.Proj.add_master``; None where the holder has none, e.g. on an engine), else the BF16 weight itself."""
    return getattr(holder, "master", None) if holds_release(holder) else holder.weight


def _tracked(x, *weights):
    return torch.is_grad_enabled() and (x.requires_grad or any(w is not None and w.requires_grad for w in weights))


def _project(x, w, segments, fp32_root):
    if segments is None:
        return ops.project(x, w, 1, rule="fi")
    return ops.project(x, w, segments, rule="dg", out_dtype=torch.float32 if fp32_root else torch.bfloat16)


class _Fp8LinearFn(torch.autograd.Function):
    """``ops.project`` (forward bits unchanged) with the straight-through backward of the module docstring.

    ``master`` is the parameter the gradient reaches (None: no weight gradient); ``w_deq`` (a detached tensor equal in
    value to the encoded weight) is what dgrad multiplies with. The FP8 encoding ``w`` is non-differentiable state."""

    @staticmethod
    def forward(ctx, x, master, w_deq, w, segments, fp32_root):
        ctx.save_for_backward(x, w_deq)
        ctx.master_dtype = None if master is None else master.dtype
        return _project(x, w, segments, fp32_root)

    @staticmethod
    def backward(ctx, dy):
        from isoexec.ops.attention.deepseek_v41_cache_sm100.ops import mm_grads
        x, w_deq = ctx.saved_tensors
        need_dx, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        k = x.shape[-1]
        dx2, dw = mm_grads(dy.reshape(-1, w_deq.shape[0]), x.reshape(-1, k), w_deq, need_da=need_dx, need_dw=need_dw)
        dx = None if dx2 is None else dx2.to(x.dtype).view(x.shape)
        return dx, (None if dw is None else dw.to(ctx.master_dtype)), None, None, None, None


class _SteValues(torch.autograd.Function):
    """``values`` (the exact BF16 decode of a holder's codes) forward; the gradient reaches ``master`` unchanged."""

    @staticmethod
    def forward(ctx, master, values):
        ctx.master_dtype = master.dtype
        return values.view_as(values)

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.master_dtype), None


def _wo_b_segments(w, leaves):
    tp = TP_LEAVES // max(int(leaves), 1)
    if leaves * tp != TP_LEAVES:
        raise ValueError(f"wo_b: {leaves} leaves is not a TP share of the declared {TP_LEAVES} segments")
    projection_schedule(RELEASE, "attn.wo_b", w.n, w.k * tp)     # whole 128-K blocks per segment, policy 7.4
    return int(leaves)


class Fp8Linear:
    """``linear_fn`` / ``dequant_fn`` of the V4.1 low-bit recipe (see the module docstring)."""

    implementation = "isoexec_mxfp8_policy_7_4"
    grouped_deepgemm = True          # wo_a stays the BF16 grouped einsum (L7 moves it to FP8)
    supports_leaf_tree = True        # wo_b: the declared d_max = 8 segments
    #: the composition may hand it holders of the release's FP8 codes (it reads them as stored)
    release_codes = True

    def __call__(self, holder, x, *, leaves=None, fp32_root=False):
        w = _cached_weight(holder, "mxfp8", [holder])
        segments = None if leaves is None else _wo_b_segments(w, leaves)
        m = master(holder)
        if _tracked(x, m):
            return _Fp8LinearFn.apply(x, m, self._values(holder).detach(), w, segments, bool(fp32_root))
        return _project(x, w, segments, fp32_root)

    def codes(self, holder, codes, scales, *, leaves, fp32_root=False):
        """``wo_b`` on its MXFP8 input as produced (wo_a's ``fp8_einsum`` epilogue: E4M3 ``codes [rows, K]`` and the
        packed UE8M0 ``scales [rows, K / 128]`` in the GEMM's MN-major layout, ``ops.packed_scales``): the declared
        segments without re-quantizing; == ``self(holder, decode(codes, scales), leaves=...)`` bit for bit."""
        if _tracked(codes, master(holder)):
            raise NotImplementedError("wo_b on wo_a's codes is forward only; under autograd the composition hands "
                                      "the linear wo_a's decoded output (ops.attention_lowbit)")
        w = _cached_weight(holder, "mxfp8", [holder])
        segments = _wo_b_segments(w, leaves)
        return ops.project_codes(codes, scales, w, segments,
                                 out_dtype=torch.float32 if fp32_root else torch.bfloat16)

    def dequant_fn(self, holder):
        """The weight's values (BF16, exact): the decoded release codes, or the BF16 master. Under autograd a holder's
        trainable master receives the gradient of the decoded values unchanged (straight-through)."""
        values = self._values(holder)
        m = master(holder)
        if values is not m and m is not None and torch.is_grad_enabled() and m.requires_grad:
            return _SteValues.apply(m, values)
        return values

    @staticmethod
    def _values(holder):
        """The holder's BF16 values, decoded on each call and never kept: a call under autograd holds its copy until its
        layer's backward (one layer's at a time under the trainer's layer recompute), and none outlives a step."""
        if not holds_release(holder):
            return holder.weight
        if _derives(holder):
            return holder.values()            # the master itself while it holds the release's values
        with torch.no_grad():
            return ops.decode_release(holder.weight, holder.scale)

    def packs(self, holders) -> bool:
        """The members run as ONE projection: release projections (modules; a derived BF16 operand such as the indexer's
        padded ``weights_proj`` rows is not one: native keeps it BF16), each a whole number of 32-row blocks but the
        last, of one K."""
        return (all(isinstance(h, torch.nn.Module) for h in holders)
                and all(_shape(h)[0] % 32 == 0 for h in holders[:-1])
                and len({_shape(h)[1] for h in holders}) == 1
                and len({holds_release(h) for h in holders}) == 1)

    def packed(self, holders, x):
        """``tuple(self(h, x) for h in holders)`` as one projection over the stacked weight: every output column is its
        own chain over K, so column block i is member i's output bit for bit."""
        if _tracked(x, *(master(h) for h in holders)) or not self.packs(holders):
            # training: one autograd node per member (the same bits: every output column is its own chain over K)
            return tuple(self(h, x) for h in holders)
        w = _cached_weight(holders[0], "mxfp8_packed", list(holders))
        return ops.project(x, w, 1, rule="fi").split([_shape(h)[0] for h in holders], dim=-1)


__all__ = ["Fp8Linear", "holds_release", "master"]
