"""The class's draw (recipe ``ops/logprobs/hetero_recipe_draw.py``, version 2) on the CPU, written from the statement
with numpy fp32 arithmetic (IEEE round-to-nearest, no fma) and Python integers: a full sort of the row, no radix,
no leaves. The noise term of each column is an input: ``neg_noise[v] = -G(r)``, the head's Gumbel value of x = 0 for
the row's (seed, position, column) (``gumbel_probe``; equal to vLLM's over all 2^32 hash values, ``draw_battery``),
so ``fl(y - G) = fl(y + neg_noise)``. Builds nothing; CPU only."""

from __future__ import annotations

from fractions import Fraction
from math import ceil

import numpy as np

from isoexec.ops.logprobs import hetero_recipe_draw as recipe

F = np.float32
_COEFFS = tuple(np.array([b], dtype=np.uint32).view(np.float32)[0] for b in recipe.EXP2_COEFFS_BITS)
_LOG2E = np.array([recipe.LOG2E_BITS], dtype=np.uint32).view(np.float32)[0]
_SCALE = F(2.0 ** recipe.MASS_SCALE_LOG2)


def processed(x: np.ndarray, t: float) -> np.ndarray:
    """y: x at t in {0, 1}, else the IEEE fp32 quotient."""
    x = np.asarray(x, dtype=F)
    if t == 0.0 or t == 1.0:
        return x.copy()
    with np.errstate(over="ignore", under="ignore"):
        return (x / F(t)).astype(F)


def exp2_poly(f: np.ndarray) -> np.ndarray:
    p = np.full_like(f, _COEFFS[0])
    for c in _COEFFS[1:]:
        p = (p * f).astype(F) + c
    return p.astype(F)


def mass(y: np.ndarray, M) -> np.ndarray:
    """The integer masses (uint64) of fp32 values ``y`` against the row's largest value ``M``."""
    y = np.asarray(y, dtype=F)
    M = F(M)
    with np.errstate(invalid="ignore", over="ignore"):
        d = np.where(y == M, F(0), (y - M).astype(F)).astype(F)
        ok = d >= F(recipe.MASS_CUTOFF)
        d = np.where(ok, d, F(0)).astype(F)
        t = (d * _LOG2E).astype(F)
        n = np.rint(t).astype(F)
        f = (t - n).astype(F)
        e = (exp2_poly(f) * np.ldexp(F(1), n.astype(np.int32)).astype(F)).astype(F)
        q = np.rint((e * _SCALE).astype(F)).astype(np.float64).astype(np.uint64)
    return np.where(ok, q, np.uint64(0))


def target(p: float, Z: int) -> int:
    """P = max(1, ceil(p * Z)) for the fp32 value of ``p``, exactly."""
    return max(1, ceil(Fraction(float(F(p))) * int(Z)))


def _bf16_exact(x: np.ndarray) -> bool:
    bits = np.ascontiguousarray(x, dtype=F).view(np.uint32)
    return not np.any(bits & np.uint32(0xFFFF))


def draw_row(x: np.ndarray, t: float, k: int, p: float, neg_noise: np.ndarray | None, nan_col: int) -> int:
    """The token of one row (fp32 ``x`` of bf16 values; vLLM's normalized ``k``; ``p`` in (0, 1])."""
    x = np.asarray(x, dtype=F)
    V = x.shape[0]
    cols = np.nonzero(~np.isnan(x))[0]
    if cols.size == 0:
        return int(nan_col)
    # largest x first, then the lowest column (-0 sorts with +0); y is nondecreasing in x, so this is the order
    order = cols[np.lexsort((cols, -x[cols]))]
    if t == 0.0:
        return int(order[0])
    k_on = 0 < k < V and k < order.size
    p_on = p < 1.0
    if ((0 < k < V) or p_on) and not _bf16_exact(x[cols]):
        return -1
    y = processed(x, t)
    kept = order[:k] if k_on else order
    if p_on:
        q = mass(y[kept], y[order[0]])
        P = target(p, int(q.sum(dtype=np.uint64)))
        before = np.concatenate(([0], np.cumsum(q.astype(object))[:-1]))
        kept = kept[np.array([int(b) < P for b in before], dtype=bool)]
    assert neg_noise is not None, "t > 0 needs the row's noise"
    with np.errstate(invalid="ignore"):
        vals = (y[kept] + np.asarray(neg_noise, dtype=F)[kept]).astype(F)
    # gumbel_better: v > best, or v == best at a lower column, from (-inf, no column); NaN never wins
    finite = ~np.isnan(vals)
    if not finite.any():
        return int(nan_col)
    best = vals[finite].max()
    return int(kept[finite & (vals == best)].min())


def kept_set(x: np.ndarray, t: float, k: int, p: float) -> np.ndarray:
    """The columns the row's top-k / top-p keep (t > 0), in the order; for tests and the vLLM comparison."""
    x = np.asarray(x, dtype=F)
    V = x.shape[0]
    cols = np.nonzero(~np.isnan(x))[0]
    order = cols[np.lexsort((cols, -x[cols]))]
    kept = order[:k] if 0 < k < V and k < order.size else order
    if p < 1.0:
        y = processed(x, t)
        q = mass(y[kept], y[order[0]])
        P = target(p, int(q.sum(dtype=np.uint64)))
        before = np.concatenate(([0], np.cumsum(q.astype(object))[:-1]))
        kept = kept[np.array([int(b) < P for b in before], dtype=bool)]
    return kept


def draw(x: np.ndarray, temps, top_k, top_p, neg_noise, nan_col: int) -> np.ndarray:
    """Every row of ``x`` [rows, V] with its own (t, k, p) and noise row (None where t = 0)."""
    return np.array([draw_row(x[r], float(temps[r]), int(top_k[r]), float(top_p[r]),
                              None if neg_noise is None else neg_noise[r], nan_col) for r in range(x.shape[0])],
                    dtype=np.int64)


__all__ = ["draw", "draw_row", "exp2_poly", "kept_set", "mass", "processed", "target"]
