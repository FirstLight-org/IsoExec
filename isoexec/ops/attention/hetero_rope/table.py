"""The cos/sin table of the heterogeneous class's RoPE, built on the CPU and defined by correct rounding, so
both hosts hold the same bytes whatever their device or host libm:

    pow_j   = RN64(theta ** (2j / rotary_dim))        the real power of the double ``theta``, rounded once
    inv_j   = RN64(1 / pow_j)                          IEEE double division
    angle   = RN64(p * inv_j)                          IEEE double product (``p`` exact)
    T[p, j]     = RN32(cos(angle))                     the real cosine of the double ``angle``, rounded once
    T[p, h + j] = RN32(sin(angle))                     to fp32 (round to nearest even), h = rotary_dim / 2

(The arch families' tables are ``float(cos(a))`` of the DEVICE libm's double result, with ``inv_j`` from the
host's ``pow``: the same statement up to those two libraries' last-bit behaviour.)

Evaluation: NumPy float64 ``cos`` / ``sin`` and a float32 cast give ``RN32`` of the real value unless the
float64 result lies within ``GUARD`` fp32-ulps of an fp32 rounding boundary; exactly those entries (a few tens
out of 16.8 million) and the ``pow_j`` are re-evaluated with mpmath at 120 bits beyond double and rounded
exactly. ``GUARD = 2**-20`` is about 500 float64 ulps: any libm within that of the true value yields the same
table. The recipe pins the table's SHA-256 for the 27B constants and the builder checks it.
"""

from __future__ import annotations

import hashlib
import numpy as np

GUARD = 2.0 ** -20
_PRECISION_BITS = 200


def _mp():
    import mpmath

    return mpmath


def _rn64(x) -> float:
    """Nearest double (ties to even) of an mpmath real evaluated at ``_PRECISION_BITS``."""
    return float(x)          # mpmath's mpf -> float conversion rounds to nearest even


def pow_double(theta: float, rotary_dim: int) -> list[float]:
    mp = _mp()
    with mp.workprec(_PRECISION_BITS):
        th = mp.mpf(float(theta))
        return [_rn64(mp.power(th, mp.mpf(2 * j) / rotary_dim)) for j in range(rotary_dim // 2)]


def inv_freq(theta: float, rotary_dim: int) -> list[float]:
    """``inv_j`` (float64) for ``j = 0 .. rotary_dim / 2 - 1``."""
    if rotary_dim <= 0 or rotary_dim % 2:
        raise ValueError(f"rotary_dim must be positive and even, got {rotary_dim}")
    return [1.0 / p for p in pow_double(theta, rotary_dim)]


def _rn32_exact(fn_name: str, angle: float) -> np.float32:
    """``RN32(fn(angle))`` by exact comparison with the midpoint of the two neighbouring fp32 values."""
    mp = _mp()
    with mp.workprec(_PRECISION_BITS):
        v = getattr(mp, fn_name)(mp.mpf(angle))
        near = np.float32(float(v))                                   # one of the two candidates
        other = np.nextafter(near, np.float32(np.inf) if v > mp.mpf(float(near)) else np.float32(-np.inf))
        lo, hi = sorted((float(near), float(other)))
        mid = (mp.mpf(lo) + mp.mpf(hi)) / 2                           # exact: both are doubles
        if v == mid:                                                  # cannot happen for a transcendental value
            raise ArithmeticError(f"{fn_name}({angle!r}) is an fp32 midpoint at {_PRECISION_BITS} bits")
        return np.float32(lo if v < mid else hi)


def _round(fn, fn_name: str, angle: np.ndarray) -> tuple[np.ndarray, int]:
    y = fn(angle)
    out = y.astype(np.float32)
    # distance of the float64 result from the nearest fp32 rounding boundary, in fp32 ulps
    # (below a power of two the fp32 grid is twice as fine: take the spacing on the side y is on)
    mag = np.abs(out)
    ulp = np.where(np.abs(y) < mag, mag - np.nextafter(mag, np.float32(0)), np.spacing(mag)).astype(np.float64)
    ulp = np.where(ulp == 0, 1.0, ulp)
    frac = np.abs(y - out.astype(np.float64)) / ulp                   # in [0, 0.5]
    doubt = np.argwhere(np.abs(frac - 0.5) < GUARD)
    for idx in map(tuple, doubt):
        out[idx] = _rn32_exact(fn_name, float(angle[idx]))
    return out, len(doubt)


def build(theta: float, rotary_dim: int, positions: int, first: int = 0) -> tuple[np.ndarray, dict]:
    """``(table float32 [positions, rotary_dim], info)`` for positions ``first .. first + positions - 1``."""
    inv = np.asarray(inv_freq(theta, rotary_dim), dtype=np.float64)
    p = np.arange(first, first + positions, dtype=np.float64)
    angle = p[:, None] * inv[None, :]
    cos, n_cos = _round(np.cos, "cos", angle)
    sin, n_sin = _round(np.sin, "sin", angle)
    table = np.ascontiguousarray(np.concatenate([cos, sin], axis=1))
    return table, {"exactly_rounded_entries": n_cos + n_sin, "entries": int(table.size)}


def sha256(table: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(f"float32|{table.shape[0]}x{table.shape[1]}|".encode())
    h.update(np.ascontiguousarray(table, dtype="<f4").tobytes())
    return h.hexdigest()


def exact_rows(theta: float, rotary_dim: int, positions) -> np.ndarray:
    """Rows evaluated ENTIRELY with mpmath (every entry rounded exactly): the slow independent statement."""
    inv = inv_freq(theta, rotary_dim)
    rows = []
    for p in positions:
        a = [float(p) * f for f in inv]
        rows.append([_rn32_exact("cos", x) for x in a] + [_rn32_exact("sin", x) for x in a])
    return np.asarray(rows, dtype=np.float32)


__all__ = ["GUARD", "build", "exact_rows", "inv_freq", "pow_double", "sha256"]
