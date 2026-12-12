"""Executable statement of norms_sm90 RMS recipe v2 (RMSNorm and fused add + RMSNorm), independent of the kernels.

The kernels must reproduce THIS, bit for bit, for every batch size, composition, padding, phase and execution plan.
It differs from recipe v1 (``reference.py``, which still states the gated out-norm) only in the lane count: the
policy's ``segment_lanes(N, 8, 128)`` (``isoexec/ops/schedule_policy.py::NORMS_SM90["rms"]``) instead of at most 32.

    L       = the largest power of two <= 128 dividing N / 8;  K = N / (8 L)
    lane l owns columns  c(k, j) = k*8L + 8l + j   for k in [0, K), j in [0, 8)
    chain   acc_l = +0; for k ascending, j ascending: acc_l = fl32(acc_l + fl32(v*v))
    fold    for s = L/2, L/4, ..., 1:  acc_l = fl32(acc_l + acc_{l^s})     (all lanes hold the root)
    rstd    = rn32(1 / sqrt(rn32(rn32(root / N) + eps)))                   (correctly rounded)
    y       = rn_bf16( fl32( fl32(v * rstd) * g ) ),  g = w | fl32(1 + w)
"""

from __future__ import annotations

import torch

from isoexec.ops import schedule_policy as policy
from isoexec.ops.norms.norms_sm90.reference import _gamma, inv_rms

#: The reducer specification the policy states for this recipe.
REDUCER = policy.NORMS_SM90["rms"]


def lanes(n: int) -> tuple[int, int]:
    """``(L, K)`` for width ``n`` -- ``csrc/plan.h::fwd_lanes`` read as ``(L * A, K / A)``."""
    if n <= 0 or not (n % 256 == 0 or n in (128, 384)):
        raise ValueError(f"norms_sm90 recipe v2 has no fold for width {n}")
    ell = policy.segment_lanes(n, REDUCER["block"], REDUCER["accumulators"])
    return ell, n // (8 * ell)


def _swizzle(n: int) -> torch.Tensor:
    """Column order as (lane, chain position): ``idx[l, t]`` is the column of lane ``l``'s t-th leaf."""
    L, K = lanes(n)
    k = torch.arange(K).view(K, 1, 1)
    l = torch.arange(L).view(1, L, 1)
    j = torch.arange(8).view(1, 1, 8)
    cols = k * 8 * L + 8 * l + j  # (K, L, 8)
    return cols.permute(1, 0, 2).reshape(L, K * 8)  # (L, C)


def row_sum_of_squares(x: torch.Tensor) -> torch.Tensor:
    """The recipe's per-row fold of ``x*x`` in fp32. ``x`` is [M, N] (any float dtype, read exactly)."""
    n = x.shape[-1]
    L, _ = lanes(n)
    idx = _swizzle(n).to(x.device)
    v = x.float()[:, idx]  # (M, L, C)
    acc = torch.zeros(v.shape[0], L, device=x.device, dtype=torch.float32)
    for t in range(v.shape[2]):  # the ordered chain: one rounded fma-free step per leaf
        acc = acc + v[:, :, t] * v[:, :, t]
    s = L >> 1
    while s:
        acc = acc + acc[:, torch.arange(L, device=x.device) ^ s]
        s >>= 1
    return acc[:, 0]


def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float, zero_centered: bool) -> torch.Tensor:
    """Recipe v2 RMSNorm. Returns bf16 [..., N]."""
    x2 = x.reshape(-1, x.shape[-1])
    r = inv_rms(row_sum_of_squares(x2), x2.shape[-1], eps)
    y = x2.float() * r[:, None]
    g = _gamma(w, zero_centered)
    if g is not None:
        y = y * g
    return y.bfloat16().view(x.shape)


def add_rms_norm(x: torch.Tensor, res: torch.Tensor, w: torch.Tensor | None, eps: float,
                 zero_centered: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """``h = rn_bf16(x + res)`` (the stored residual stream), then recipe v2 on ``h``."""
    h = (x.float() + res.float()).bfloat16()
    return rms_norm(h, w, eps, zero_centered), h


__all__ = ["REDUCER", "add_rms_norm", "inv_rms", "lanes", "rms_norm", "row_sum_of_squares"]
