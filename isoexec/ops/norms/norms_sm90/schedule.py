"""The numerical schedule of the norms_sm90 FORWARD sum of squares, stated through the policy.

This module states the schedule from the reducer specifications that :mod:`isoexec.ops.schedule_policy` states
(``NORMS_SM90``, re-exported as ``spec.RMS_REDUCER`` / ``spec.GATED_REDUCER``); ``tests/test_schedule_policy_cpu.py``
checks the kernels' plan (``csrc/plan.h::fwd_lanes`` / ``gated_lanes``, ``csrc/launch_fwd.cu``) and the oracle
(``reference.py``) against it. The kernels do not read it.

The reduction: one row's ``sum_h x[h] * x[h]`` over the hidden axis (RMSNorm, the fused add + RMSNorm on
``h = rn_bf16(x + r)``, and the gated out-norm over one value head). The hidden axis of a norm is not sharded
(``HIDDEN_SHARDS = 1``), the reducers declare no ``min_segment`` / ``max_segments`` / ``occupancy``, so rule 3
gives one segment per row: ``G = 1``, ``S = width``. The lanes are ``policy.segment_lanes(S, 8, accumulators)``:
the largest power of two up to ``policy.lanes(accumulators)`` dividing ``S / 8`` -- 128 accumulators for RMS and
add + RMS (recipe v2), 32 for the gated out-norm (recipe v1). Below the segment, the reducer's fixed DAG:

    leaf        8 consecutive columns (one 16-byte bf16 load)
    membership  lane l owns columns  k * 8L + 8l + j,  k = 0..K-1, j = 0..7
    lane chain  fp32, from +0, k ascending then j ascending:  acc = add_rn(acc, mul_rn(v, v))  (no fma)
    combine     butterfly, strides L/2, ..., 1:  acc[l] = add_rn(acc[l], acc[l ^ s]); the sum is lane 0's

Recipe v1 (32 lanes) is the reducer ``norms_sm100/schedule.py::V1`` states; recipe v2 here is the same DAG as
``norms_sm100/schedule.py::V2`` at a cap of 128 (sm100 binds it at widths 1536/4096/5120/7168 only). The pik
owner's fused all-reduce + add + RMS epilogue (``sm90_add_rms_v2``) reproduces the RMS reducer. The execution
plans of ``csrc/plan.h`` (quad, one warp per row, wide, staged, rows per lane group of the gated kernel) run
this DAG unchanged; they never enter it.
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
    ell = policy.segment_lanes(s, b, reducer["accumulators"])
    return ell, s // (b * ell)


def threads(width: int, reducer: dict = spec.RMS_REDUCER) -> tuple[int, int, int]:
    """``(L, K, A)`` of the kernels' chunk addressing (``csrc/plan.h::Lanes``): L threads of A chains each,
    K chunks of 8 columns per thread; lane ``32q + t`` is chain q of thread t."""
    ell, k = lanes(width, reducer)
    t = min(ell, 32)
    return t, ell * k // t, ell // t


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


__all__ = ["HIDDEN_SHARDS", "evaluate", "lanes", "threads", "members", "pow2_dividing", "segment", "strides", "supported"]
