"""The V4.1 low-bit recipe's dense projection provider: the attention composition's ``linear_fn`` seam at native's
MXFP8 precision under the Policy 7.4 schedule (``deployment.py``).

Sites (``quant/deepseek_v41_native/spec.py`` ``DENSE_INPUTS``): ``wq_a | wkv`` (packed, one launch), ``wq_b`` and the
indexer's ``wq_b`` quantize their BF16 input by ``q_fi`` and run one chain over K (G = 1 at every M); ``wo_b``
(``leaves``) quantizes by ``q_dg`` and runs the declared eight 1024-K segments, ``8 / tp`` on a rank, as one launch
whose root is BF16 at TP 1 and FP32 at TP > 1 (the composition's cross-rank tree adds the rest). The weights are the
BF16 masters the loader decodes from the release (exact), encoded once per parameter version by
``Fp8Weight.from_master``; the GEMM reads values only, so this is the release bytes' projection bit for bit.

Forward only: a grad-tracked call raises (L3 adds the straight-through backward on ``dequant_fn``).
"""
from __future__ import annotations

import torch

from isoexec.ops.mm.deepseek_fp8_sm100 import ops
from isoexec.ops.mm.deepseek_fp8_sm100.deployment import RELEASE, TP_LEAVES, projection_schedule


def _cached_weight(owner, name, masters):
    """The FP8 encoding of ``masters`` (row-stacked), derived once per (id, data_ptr, version) of each master."""
    from isoexec.ops.attention.deepseek_v41_cache_sm100.ops import _cache

    def make():
        w = ops.Fp8Weight.from_master(masters[0] if len(masters) == 1 else torch.cat(masters))
        return (w.codes, w.block_scale, w.row_scales)
    return ops.Fp8Weight(*_cache(owner).get(name, tuple(masters), make))


def _forward_only(x, *weights):
    if torch.is_grad_enabled() and (x.requires_grad or any(w.requires_grad for w in weights)):
        raise NotImplementedError("the FP8 projection is forward-only until L3's straight-through backward")


class Fp8Linear:
    """``linear_fn`` / ``dequant_fn`` of the V4.1 low-bit recipe (see the module docstring)."""

    implementation = "isoexec_mxfp8_policy_7_4"
    grouped_deepgemm = True          # wo_a stays the BF16 grouped einsum (L7 moves it to FP8)
    supports_leaf_tree = True        # wo_b: the declared d_max = 8 segments

    def __call__(self, holder, x, *, leaves=None, fp32_root=False):
        master = holder.weight
        _forward_only(x, master)
        w = _cached_weight(holder, "mxfp8", [master])
        if leaves is None:
            return ops.project(x, w, 1, rule="fi")
        tp = TP_LEAVES // max(int(leaves), 1)
        if leaves * tp != TP_LEAVES:
            raise ValueError(f"wo_b: {leaves} leaves is not a TP share of the declared {TP_LEAVES} segments")
        projection_schedule(RELEASE, "attn.wo_b", w.n, w.k * tp)     # whole 128-K blocks per segment, policy 7.4
        return ops.project(x, w, leaves, rule="dg", out_dtype=torch.float32 if fp32_root else torch.bfloat16)

    def dequant_fn(self, holder):
        """The weight's values (the decoded BF16 master): what the projection multiplies with."""
        return holder.weight

    def packs(self, holders) -> bool:
        """The members run as ONE projection: release projections (modules; a derived BF16 operand such as the indexer's
        padded ``weights_proj`` rows is not one: native keeps it BF16), each a whole number of 32-row blocks but the
        last, of one K."""
        return (all(isinstance(h, torch.nn.Module) for h in holders)
                and all(h.weight.shape[0] % 32 == 0 for h in holders[:-1])
                and len({h.weight.shape[1] for h in holders}) == 1)

    def packed(self, holders, x):
        """``tuple(self(h, x) for h in holders)`` as one projection over the stacked weight: every output column is its
        own chain over K, so column block i is member i's output bit for bit."""
        masters = [h.weight for h in holders]
        _forward_only(x, *masters)
        if not self.packs(holders):
            return tuple(self(h, x) for h in holders)
        w = _cached_weight(holders[0], "mxfp8_packed", masters)
        return ops.project(x, w, 1, rule="fi").split([m.shape[0] for m in masters], dim=-1)


__all__ = ["Fp8Linear"]
