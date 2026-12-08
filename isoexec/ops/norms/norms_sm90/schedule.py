"""The numerical schedule of the norms_sm90 FORWARD sum of squares, stated through the policy.

This module states the schedule from the reducer specification declared in ``spec.py`` (``RMS_REDUCER``,
``GATED_REDUCER``) and :mod:`isoexec.ops.schedule_policy`; ``tests/test_schedule_policy_cpu.py`` checks the
kernels' plan (``csrc/plan.h::fwd_lanes``, ``csrc/launch_fwd.cu``) and the oracle (``reference.py``) against it.
The kernels do not read it.

The reduction: one row's ``sum_h x[h] * x[h]`` over the hidden axis (RMSNorm, the fused add + RMSNorm on
``h = rn_bf16(x + r)``, and the gated out-norm over one value head). The hidden axis of a norm is not sharded
(``HIDDEN_SHARDS = 1``), the reducer declares no ``min_segment`` / ``max_segments`` / ``occupancy``, so rule 3
gives one segment per row: ``G = 1``, ``S = width``. The lanes are ``policy.lanes(accumulators)`` = 32, and a
segment runs the largest power of two up to that dividing ``S / 8``. Below the segment, the reducer's fixed DAG:

    leaf        8 consecutive columns (one 16-byte bf16 load)
    membership  lane l owns columns  k * 8L + 8l + j,  k = 0..K-1, j = 0..7
    lane chain  fp32, from +0, k ascending then j ascending:  acc = add_rn(acc, mul_rn(v, v))  (no fma)
    combine     butterfly, strides L/2, ..., 1:  acc[l] = add_rn(acc[l], acc[l ^ s]); the sum is lane 0's

This is recipe v1, the same reducer ``norms_sm100/schedule.py::V1`` states and the pik owner's fused
add + RMS epilogue (``sm90_add_rms_v1``) reproduces. The execution plans of ``csrc/plan.h`` (one warp per row,
the wide latency plan, the staged bandwidth plan, rows per lane group of the gated kernel) run this DAG
unchanged; they never enter it.
"""

from __future__ import annotations

from isoexec.ops import schedule_policy as policy
from isoexec.ops.norms.norms_sm90 import spec

#: d_max of the hidden axis: it is not sharded.
HIDDEN_SHARDS = 1


def pow2_dividing(m: int, cap: int) -> int:
    """The largest power of two ``<= cap`` that divides ``m``."""
    lanes = 1
    while lanes * 2 <= cap and m % (lanes * 2) == 0:
        lanes *= 2
    return lanes


def supported(width: int) -> bool:
    """Widths the forward has a fold for (``csrc/plan.h::fwd_supported``)."""
    return width > 0 and (width % 256 == 0 or width in (128, 384))


def segment(width: int, reducer: dict = spec.RMS_REDUCER) -> policy.Segments:
    """Rule 3 with the declared specification."""
    occ = reducer["occupancy"]
    return policy.reduce(width // HIDDEN_SHARDS, b=reducer["block"], min_segment=reducer["min_segment"],
                         p=None if occ is None else policy.workers(132, occ),
                         max_segments=reducer["max_segments"])


def lanes(width: int, reducer: dict = spec.RMS_REDUCER) -> tuple[int, int]:
    """``(L, K)``: lanes and leaves per lane on the policy's segment of ``width``."""
    if not supported(width):
        raise ValueError(f"norms_sm90 has no forward fold for width {width}")
    s, b = segment(width, reducer).S, reducer["block"]
    ell = pow2_dividing(s // b, policy.lanes(reducer["accumulators"]))
    return ell, s // (b * ell)


def members(width: int, lane: int, reducer: dict = spec.RMS_REDUCER) -> tuple[int, ...]:
    """The columns of ``lane``, in the order its chain adds them."""
    ell, k = lanes(width, reducer)
    b = reducer["block"]
    return tuple(v * b * ell + b * lane + j for v in range(k) for j in range(b))


def strides(width: int, reducer: dict = spec.RMS_REDUCER) -> tuple[int, ...]:
    ell = lanes(width, reducer)[0]
    return tuple(ell >> i for i in range(1, ell.bit_length()))


def evaluate(x, reducer: dict = spec.RMS_REDUCER):
    """The stated DAG evaluated from the data above: fp32 ``[M]`` sums of squares of ``x [M, S]``."""
    import torch

    n = x.shape[-1]
    ell = lanes(n, reducer)[0]
    idx = torch.tensor([members(n, lane, reducer) for lane in range(ell)], device=x.device)
    v = x.float()[:, idx]
    acc = torch.zeros(x.shape[0], ell, device=x.device, dtype=torch.float32)
    for t in range(idx.shape[1]):
        acc = acc + v[:, :, t] * v[:, :, t]
    lane = torch.arange(ell, device=x.device)
    for stride in strides(n, reducer):
        acc = acc + acc[:, lane ^ stride]
    return acc[:, 0]


__all__ = ["HIDDEN_SHARDS", "evaluate", "lanes", "members", "pow2_dividing", "segment", "strides", "supported"]
