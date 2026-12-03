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
``Fp8Weight.from_master``. The GEMM reads values only, so both are the release bytes' projection bit for bit.

Forward only: a grad-tracked call raises (L3 adds the straight-through backward on ``dequant_fn``).
"""
from __future__ import annotations

import torch

from isoexec.ops.mm.deepseek_fp8_sm100 import ops
from isoexec.ops.mm.deepseek_fp8_sm100.deployment import RELEASE, TP_LEAVES, projection_schedule


def holds_release(holder) -> bool:
    """The holder holds the release's FP8 encoding (E4M3 ``weight`` with its UE8M0 32 x 32 ``scale``)."""
    return holder.weight.dtype == torch.float8_e4m3fn and getattr(holder, "scale", None) is not None


def _sources(holders):
    return tuple(t for h in holders for t in ((h.weight, h.scale) if holds_release(h) else (h.weight,)))


def _cached_weight(owner, name, holders):
    """The FP8 weight of ``holders`` (row-stacked): the release's codes and scales as held, or the encoding of BF16
    masters; derived once per (id, data_ptr, version) of each source tensor."""
    from isoexec.ops.attention.deepseek_v41_cache_sm100.ops import _cache

    def make():
        parts = [ops.Fp8Weight.from_release(h.weight, h.scale) if holds_release(h)
                 else ops.Fp8Weight.from_master(h.weight) for h in holders]
        w = parts[0] if len(parts) == 1 else ops.Fp8Weight.cat_rows(parts)
        return (w.codes, w.block_scale, w.row_scales)
    return ops.Fp8Weight(*_cache(owner).get(name, _sources(holders), make))


def _forward_only(x, *weights):
    if torch.is_grad_enabled() and (x.requires_grad or any(w.requires_grad for w in weights)):
        raise NotImplementedError("the FP8 projection is forward-only until L3's straight-through backward")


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
        _forward_only(x, holder.weight)
        w = _cached_weight(holder, "mxfp8", [holder])
        if leaves is None:
            return ops.project(x, w, 1, rule="fi")
        segments = _wo_b_segments(w, leaves)
        return ops.project(x, w, segments, rule="dg", out_dtype=torch.float32 if fp32_root else torch.bfloat16)

    def codes(self, holder, codes, scales, *, leaves, fp32_root=False):
        """``wo_b`` on its MXFP8 input as produced (wo_a's ``fp8_einsum`` epilogue: E4M3 ``codes [rows, K]`` and the
        packed UE8M0 ``scales [rows, K / 128]`` in the GEMM's MN-major layout, ``ops.packed_scales``): the declared
        segments without re-quantizing; == ``self(holder, decode(codes, scales), leaves=...)`` bit for bit."""
        _forward_only(codes, holder.weight)
        w = _cached_weight(holder, "mxfp8", [holder])
        segments = _wo_b_segments(w, leaves)
        return ops.project_codes(codes, scales, w, segments,
                                 out_dtype=torch.float32 if fp32_root else torch.bfloat16)

    def dequant_fn(self, holder):
        """The weight's values (BF16, exact): the decoded release codes, or the BF16 master."""
        if not holds_release(holder):
            return holder.weight
        from isoexec.ops.attention.deepseek_v41_cache_sm100.ops import _cache
        return _cache(holder).get("bf16", (holder.weight, holder.scale),
                                  lambda: ops.Fp8Weight.from_release(holder.weight, holder.scale).dequantized())

    def packs(self, holders) -> bool:
        """The members run as ONE projection: release projections (modules; a derived BF16 operand such as the indexer's
        padded ``weights_proj`` rows is not one: native keeps it BF16), each a whole number of 32-row blocks but the
        last, of one K."""
        return (all(isinstance(h, torch.nn.Module) for h in holders)
                and all(h.weight.shape[0] % 32 == 0 for h in holders[:-1])
                and len({h.weight.shape[1] for h in holders}) == 1
                and len({holds_release(h) for h in holders}) == 1)

    def packed(self, holders, x):
        """``tuple(self(h, x) for h in holders)`` as one projection over the stacked weight: every output column is its
        own chain over K, so column block i is member i's output bit for bit."""
        _forward_only(x, *(h.weight for h in holders))
        if not self.packs(holders):
            return tuple(self(h, x) for h in holders)
        w = _cached_weight(holders[0], "mxfp8_packed", list(holders))
        return ops.project(x, w, 1, rule="fi").split([h.weight.shape[0] for h in holders], dim=-1)


__all__ = ["Fp8Linear", "holds_release"]
