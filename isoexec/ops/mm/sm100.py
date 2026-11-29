"""Strict SM100 dense forward with the trainer's established GEMM backward."""

import torch

from isoexec.ops.mm.trainer import _MmFn


class _SM100Mm(_MmFn):
    @staticmethod
    def forward(ctx, x, w, out_features=None):
        from isoexec.ops.mm.mm_sm100.ops import mm_sm100
        from isoexec.ops.mm.mm_sm100.segments import PITCH_ALIGN_N

        _MmFn.setup_context_for_backward(ctx, x, w)
        region = {} if out_features is None else {"out_features": out_features}
        n = w.shape[0]
        pad = -n % PITCH_ALIGN_N
        if pad:
            # The output's TMA pitch must be 16 bytes. Every output column is its own K chain, so the
            # zero rows appended past N leave the first N columns' bits untouched (e.g. Qwen3.5-0.8B's
            # GDN in_proj at TP 8, N = 1028).
            w = torch.nn.functional.pad(w, (0, 0, 0, pad))
            return mm_sm100(x, w.t(), **region)[:, :n].contiguous()
        return mm_sm100(x, w.t(), **region)


class _SM100MmRegion(_SM100Mm):
    """The same forward under a region declaration; the declaration is not differentiated."""

    @staticmethod
    def forward(ctx, x, w, out_features):
        return _SM100Mm.forward(ctx, x, w, out_features)

    @staticmethod
    def backward(ctx, dy):
        return (*_MmFn.backward(ctx, dy), None)


def mm_linear(x, w, out_features=None):
    """Unsupported shapes refuse; they never change the recorded forward provider.

    ``out_features``: the region's declared output width (``mm_sm100.segments.schedule``), the logical weight's on
    every rank; with a declared target batch it lets the schedule policy cut the K reduction. Left out: one segment."""
    if out_features is None:
        return _SM100Mm.apply(x.contiguous(), w)
    return _SM100MmRegion.apply(x.contiguous(), w, int(out_features))

