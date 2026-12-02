"""The fused q/k norm + rotation (and the standalone rotation) evaluated literally on the CPU from the recipe
module's own data (``hetero_recipe_rope.lanes`` / ``members`` / ``spans``) and the recipe's table: one IEEE fp32
operation per statement. Nothing here touches a GPU: this oracle is independent of both device builds."""

from __future__ import annotations

import torch

from isoexec.ops import _hetero_corpus as C
from isoexec.ops.attention import hetero_recipe_rope as recipe


def sum_of_squares(x: torch.Tensor) -> torch.Tensor:
    """fp32 ``[..., ]`` over the last dim ``D``: lane chains from the first term, then the adjacent tree."""
    d = x.shape[-1]
    L, K = recipe.lanes(d)
    xf = x.detach().cpu().float()
    idx = torch.tensor([recipe.members(d, lane) for lane in range(L)])       # [L, K]
    v = xf[..., idx]
    acc = v[..., 0] * v[..., 0]
    for i in range(1, K):
        acc = acc + v[..., i] * v[..., i]
    for span in recipe.spans(d):
        left = torch.arange(0, L, 2 * span)
        acc = acc.clone()
        acc[..., left] = acc[..., left] + acc[..., left + span]
    return acc[..., 0]


def cos_sin(table: torch.Tensor, positions: torch.Tensor, m1: int, m2: int):
    """Per token and column ``[T, h]``: column j reads the position of its MRoPE axis (0 unless masked)."""
    table, positions = table.cpu(), positions.cpu()
    half = table.shape[1] // 2
    if positions.ndim == 1:
        rows = table[positions]
        return rows[:, :half], rows[:, half:]
    axis = torch.tensor([((m1 >> j) & 1) + 2 * ((m2 >> j) & 1) for j in range(half)])
    pos = positions[axis]                                                    # [h, T]
    cols = torch.arange(half)
    return table[pos, cols[:, None]].t(), table[pos, (cols + half)[:, None]].t()


def rotate(n: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot: int) -> torch.Tensor:
    """neox pairs (j, j + rot / 2) of fp32 ``n [T, H, D]``; lanes >= rot pass."""
    c, s = cos[:, None, :], sin[:, None, :]
    n1, n2 = n[..., : rot // 2], n[..., rot // 2: rot]
    a = n1 * c
    b = n2 * s
    y1 = a - b
    a = n2 * c
    b = n1 * s
    y2 = a + b
    return torch.cat((y1, y2, n[..., rot:]), dim=-1)


def qk_norm_rope(x, w, positions, table, eps: float, m1: int = 0, m2: int = 0, *, rot: int | None = None):
    """One operand ``x [T, H, D]`` (zero-centred gamma) -> the operand dtype, on the CPU."""
    rot = table.shape[1] if rot is None else rot
    d = x.shape[-1]
    xf = x.detach().cpu().float()
    ss = sum_of_squares(xf)
    ms = ss / float(d)
    ms = ms + torch.tensor(eps, dtype=torch.float32)
    inv = 1.0 / C.ieee_sqrt(ms)
    g = 1.0 + w.detach().cpu().float()
    n = xf * inv[..., None]
    n = n * g
    cos, sin = cos_sin(table, positions, m1, m2)
    return rotate(n, cos, sin, rot).to(x.dtype)


def rope(x, positions, table, m1: int = 0, m2: int = 0, *, rot: int | None = None):
    rot = table.shape[1] if rot is None else rot
    cos, sin = cos_sin(table, positions, m1, m2)
    return rotate(x.detach().cpu().float(), cos, sin, rot).to(x.dtype)


__all__ = ["cos_sin", "qk_norm_rope", "rope", "rotate", "sum_of_squares"]
