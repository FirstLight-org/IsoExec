"""Portable inputs and hashes for the heterogeneous GDN batteries (both sides run this module).

Inputs are generated on the host from integers only -- a PCG64 raw stream, exact float64 arithmetic, an integer
round-to-nearest-even to bf16 -- so a Hopper host and a Blackwell host produce the same bits whatever their
torch or libm; every case carries the SHA-256 of its inputs and the twin bundle records it.

``oracle/h100_gdn_isoexec.json`` is the TWIN BUNDLE: hashes of the Hopper side's outputs and boundary states on
the corpus below, of the convolution cases, and of the exhaustive scalar sweeps, written by
``python -m isoexec.ops.gdn.hetero_gdn.battery --write-bundle`` on an sm90 device. The Blackwell side's battery
compares its own results with it; a mismatch there is that side refusing the twin claim.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from isoexec.ops.gdn import hetero_recipe as recipe
from isoexec.ops.gdn.hetero_gdn import ORACLE

D = recipe.HEAD_DIM
C = recipe.BLOCK
TWIN_BUNDLE = ORACLE

#: (key heads, value heads) per rank of the 27B GDN layer (16 key x 128, 48 value x 128): TP8, TP4 (the
#: trainer), TP2 (the engine), unsharded.
TP_GEOMETRIES = {"tp8": (2, 6), "tp4": (4, 12), "tp2": (8, 24), "tp1": (16, 48)}

#: Lengths around every boundary of the recipe: the 16-row blocks of the solve / the K16 steps over rows, the
#: 64-token chunk, and multiples of it.
BOUNDARY_LENGTHS = (1, 2, 3, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 80, 81, 95, 96, 97, 111, 112, 113,
                    127, 128, 129, 191, 192, 193, 255, 256, 257)


# ------------------------------------------------------------------------------------------ portable numbers
def _raw(seed: int, n: int) -> np.ndarray:
    return np.random.PCG64(int(seed)).random_raw(int(n))


def uniform(seed: int, shape) -> np.ndarray:
    """float64 in [0, 1), 53 bits, exact."""
    n = int(np.prod(shape))
    return ((_raw(seed, n) >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)).reshape(shape)


def normalish(seed: int, shape) -> np.ndarray:
    """Unit-variance, bell-shaped float64 (Irwin-Hall of four uniforms): additions and one multiplication."""
    n = int(np.prod(shape))
    u = ((_raw(seed, 4 * n) >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)).reshape(4, n)
    return (((u[0] + u[1]) + (u[2] + u[3])) - 2.0).reshape(shape) * 1.7320508075688772


def choice(seed: int, shape, values) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64)
    idx = (_raw(seed, int(np.prod(shape))) % np.uint64(len(vals))).astype(np.int64)
    return vals[idx].reshape(shape)


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """float64 -> bf16 bit patterns (uint16): IEEE float32 round-to-nearest, then round-to-nearest-even in
    integers (finite inputs only)."""
    assert np.isfinite(x).all()
    with np.errstate(over="raise"):
        b = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    r = (b + np.uint64(0x7FFF) + ((b >> np.uint64(16)) & np.uint64(1))) >> np.uint64(16)
    return r.astype(np.uint16)


def to_bf16(bits: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(bits.view(np.int16).copy()).to(device).view(torch.bfloat16)


def sha_bits(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def sha(t: torch.Tensor) -> str:
    """SHA-256 of a tensor's bytes (logical order)."""
    t = t.detach().contiguous()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()


# ------------------------------------------------------------------------------------------ cases
@dataclass(frozen=True)
class Case:
    name: str
    hk: int
    hv: int
    lens: tuple[int, ...]
    kind: str = "normal"
    seed: int = 0
    params: str = "fp32"       # dtype of A_log / dt_bias as the caller hands them over
    tier: str = "full"         # "smoke" cases are the subset a quick job runs

    @property
    def tokens(self) -> int:
        return sum(self.lens)

    @property
    def chunks(self) -> int:
        return sum((n + C - 1) // C for n in self.lens)


@dataclass
class Inputs:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    cu: torch.Tensor           # int32 [N + 1] on the device
    lens: tuple[int, ...]
    sha256: str

    def args(self):
        return self.q, self.k, self.v, self.a, self.b, self.A_log, self.dt_bias, self.cu

    def rows(self, lo: int, hi: int):
        return tuple(t[lo:hi] for t in (self.q, self.k, self.v, self.a, self.b))


#: What a kind does to the plain case (unit-variance q / k / v, gates of a trained layer's range).
KINDS = ("normal", "gates", "zeros", "denormal", "large", "mixed")

_GATE_A = (-60.0, -40.0, -20.0, -5.0, 0.0, 5.0, 19.875, 20.0, 20.125, 30.0, 60.0)
_GATE_B = (-200.0, -100.0, -40.0, -5.0, 0.0, 5.0, 40.0, 100.0, 200.0)


def _values(case: Case):
    T, hk, hv, s = case.tokens, case.hk, case.hv, 1000003 * case.seed + 17
    q = normalish(s + 1, (T, hk, D))
    k = normalish(s + 2, (T, hk, D))
    v = normalish(s + 3, (T, hv, D))
    a = normalish(s + 4, (T, hv)) * 2.0 - 1.0
    b = normalish(s + 5, (T, hv)) * 2.0
    A_log = uniform(s + 6, (hv,)) * 4.0 - 3.0           # e^A in [0.05, 2.7]
    dt_bias = uniform(s + 7, (hv,)) * 5.0 - 6.0
    kind = case.kind
    if kind in ("gates", "mixed"):
        # per-token gates at and beyond every branch: softplus's threshold (20), saturated decay (gam = +0
        # after one token), no decay at all (lg = -0), beta = +0 and beta = 1
        pick = uniform(s + 8, (T, hv)) < (0.5 if kind == "gates" else 0.15)
        a = np.where(pick, choice(s + 9, (T, hv), _GATE_A), a)
        b = np.where(pick, choice(s + 10, (T, hv), _GATE_B), b)
        A_log = uniform(s + 11, (hv,)) * 9.0 - 6.0      # e^A in [0.0025, 20]
    if kind in ("zeros", "mixed"):
        # whole rows of +0 and of -0, and scattered zero elements, in every operand
        for i, (name, x) in enumerate((("q", q), ("k", k), ("v", v))):
            rows = uniform(s + 20 + i, x.shape[:2]) < (0.25 if kind == "zeros" else 0.05)
            neg = uniform(s + 30 + i, x.shape[:2]) < 0.5
            x[rows & ~neg] = 0.0
            x[rows & neg] = -0.0
            x[uniform(s + 40 + i, x.shape) < 0.1] = 0.0
    if kind in ("denormal", "mixed"):
        # bf16 subnormals (below 1.18e-38) and the smallest normals, as rows and as scattered elements
        for i, x in enumerate((q, k, v)):
            tiny = normalish(s + 50 + i, x.shape) * 3.0e-39
            rows = uniform(s + 60 + i, x.shape[:2]) < (0.3 if kind == "denormal" else 0.05)
            x[rows] = tiny[rows]
            el = uniform(s + 70 + i, x.shape) < 0.05
            x[el] = tiny[el]
    if kind in ("large", "mixed"):
        # per-row magnitudes up to 2^60 (q, k: the sum of squares overflows fp32 past 1.8e19, so the inverse
        # norm is +0 and the row normalizes to zeros) and up to 2^100 for v (u, d and the state reach 1e30)
        frac = 0.6 if kind == "large" else 0.1
        for i, (x, top) in enumerate(((q, 70), (k, 70), (v, 100))):
            e = np.floor(uniform(s + 80 + i, x.shape[:2]) * top)
            rows = uniform(s + 90 + i, x.shape[:2]) < frac
            x[rows] = (x * np.ldexp(1.0, e.astype(np.int64))[..., None])[rows]
    return q, k, v, a, b, A_log, dt_bias


@lru_cache(maxsize=8)
def _bits(case: Case):
    q, k, v, a, b, A_log, dt_bias = _values(case)
    bits = [bf16_bits(x) for x in (q, k, v, a, b)]
    if case.params == "bf16":
        par = [bf16_bits(A_log), bf16_bits(dt_bias)]
    else:
        par = [A_log.astype(np.float32), dt_bias.astype(np.float32)]
    return bits, par, sha_bits(*bits, *par, np.asarray(case.lens, dtype=np.int64))


def inputs(case: Case, device="cuda") -> Inputs:
    bits, par, digest = _bits(case)
    q, k, v, a, b = (to_bf16(x, device) for x in bits)
    if case.params == "bf16":
        A_log, dt_bias = (to_bf16(x, device) for x in par)
    else:
        A_log, dt_bias = (torch.from_numpy(x.copy()).to(device) for x in par)
    cu = torch.tensor([0, *np.cumsum(case.lens).tolist()], dtype=torch.int32, device=device)
    return Inputs(q, k, v, a, b, A_log, dt_bias, cu, tuple(case.lens), digest)


def _ragged(seed: int, n: int, top: int) -> tuple[int, ...]:
    return tuple(int(x) for x in (1 + (_raw(seed, n) % np.uint64(top))).tolist())


@lru_cache(None)
def cases() -> tuple[Case, ...]:
    """The fixed corpus. Names are stable: they key the twin bundle."""
    out: list[Case] = []
    hk, hv = TP_GEOMETRIES["tp8"]
    # every length around a block / chunk boundary, as one ragged pack, in each value regime
    for i, kind in enumerate(KINDS):
        out.append(Case(f"boundary/{kind}", hk, hv, BOUNDARY_LENGTHS, kind, seed=10 + i,
                        tier="smoke" if kind == "normal" else "full"))
    # ragged packs: many short sequences, mixed with long ones, in each regime
    for i, kind in enumerate(KINDS):
        out.append(Case(f"ragged/{kind}", hk, hv, _ragged(700 + i, 24, 200) + (517, 1), kind, seed=30 + i))
    # long sequences (tens of chunks of one continued chain), plain and extreme
    out.append(Case("long/normal/2085", hk, hv, (2085,), "normal", seed=50))
    out.append(Case("long/gates/1301", hk, hv, (1301, 64), "gates", seed=51))
    out.append(Case("long/mixed/1153", hk, hv, (1153, 130), "mixed", seed=52))
    out.append(Case("long/normal/4133", hk, hv, (4133,), "normal", seed=53))
    # the model's TP geometries (rank-local head counts), ragged, plain and mixed
    for i, (tp, (gk, gv)) in enumerate(TP_GEOMETRIES.items()):
        out.append(Case(f"geometry/{tp}/normal", gk, gv, (1, 63, 64, 65, 130, 200, 17), "normal", seed=60 + i,
                        tier="smoke" if tp == "tp4" else "full"))
        out.append(Case(f"geometry/{tp}/mixed", gk, gv, (129, 5, 64, 31, 97), "mixed", seed=70 + i))
    # A_log / dt_bias handed over as bf16 (the kernels widen them exactly)
    out.append(Case("params/bf16", hk, hv, (70, 64, 3, 129), "gates", seed=80, params="bf16"))
    # single tiny sequences
    out.append(Case("single/1", hk, hv, (1,), "normal", seed=81, tier="smoke"))
    out.append(Case("single/zeros", hk, hv, (64, 65), "zeros", seed=82))
    assert len({c.name for c in out}) == len(out)
    return tuple(out)


def case(name: str) -> Case:
    for c in cases():
        if c.name == name:
            return c
    raise KeyError(name)


# ------------------------------------------------------------------------------------------ convolution cases
@dataclass(frozen=True)
class ConvCase:
    name: str
    channels: int
    lens: tuple[int, ...]
    kind: str = "normal"
    seed: int = 0
    weight: str = "bf16"
    state: bool = False        # the three inputs before each sequence are given (a continued sequence)


@lru_cache(None)
def conv_cases() -> tuple[ConvCase, ...]:
    out = []
    for i, kind in enumerate(("normal", "zeros", "denormal", "large", "mixed")):
        out.append(ConvCase(f"conv/boundary/{kind}", 256, (1, 2, 3, 4, 5, 7, 8, 9, 63, 64, 65, 200), kind, seed=200 + i))
        out.append(ConvCase(f"conv/state/{kind}", 256, (1, 2, 3, 4, 33, 1, 1), kind, seed=220 + i, state=True))
    # the model's conv widths per rank: 2 * key_dim + value_dim = 2 * hk * 128 + hv * 128
    for tp, (gk, gv) in TP_GEOMETRIES.items():
        out.append(ConvCase(f"conv/geometry/{tp}", (2 * gk + gv) * D, (300, 1, 17, 64), "mixed", seed=240 + gk))
    out.append(ConvCase("conv/fp32-weight", 256, (5, 130, 2), "normal", seed=260, weight="fp32"))
    return tuple(out)


def conv_inputs(case: ConvCase, device="cuda"):
    """-> (x bf16 [T, D], weight [D, 4], cu int32, initial_state bf16 [N, D, 3] or None, sha256)."""
    T, Dc, s = sum(case.lens), case.channels, 7000003 * case.seed + 5
    x = normalish(s + 1, (T, Dc))
    w = normalish(s + 2, (Dc, 4)) * 0.5
    st = normalish(s + 3, (len(case.lens), Dc, 3))
    kind = case.kind
    for i, t in enumerate((x, st)):
        if kind in ("zeros", "mixed"):
            z = uniform(s + 10 + i, t.shape) < (0.3 if kind == "zeros" else 0.05)
            t[z & (uniform(s + 20 + i, t.shape) < 0.5)] = 0.0
            t[z & (t != 0.0)] = -0.0
        if kind in ("denormal", "mixed"):
            el = uniform(s + 30 + i, t.shape) < (0.3 if kind == "denormal" else 0.05)
            t[el] = (normalish(s + 40 + i, t.shape) * 3.0e-39)[el]
        if kind in ("large", "mixed"):
            # pre-activations from the SiLU's flat tails (|acc| > 88: expf saturates) up to 1e30
            el = uniform(s + 50 + i, t.shape) < (0.5 if kind == "large" else 0.05)
            t[el] = (t * np.ldexp(1.0, np.floor(uniform(s + 60 + i, t.shape) * 100.0).astype(np.int64)))[el]
    xb, sb = bf16_bits(x), bf16_bits(st)
    wb = bf16_bits(w) if case.weight == "bf16" else w.astype(np.float32)
    digest = sha_bits(xb, wb, sb if case.state else np.zeros(0), np.asarray(case.lens, dtype=np.int64))
    weight = to_bf16(wb, device) if case.weight == "bf16" else torch.from_numpy(wb.copy()).to(device)
    cu = torch.tensor([0, *np.cumsum(case.lens).tolist()], dtype=torch.int32, device=device)
    return to_bf16(xb, device), weight, cu, (to_bf16(sb, device) if case.state else None), digest


# ------------------------------------------------------------------------------------------ the twin bundle
@lru_cache(None)
def twin_bundle() -> dict | None:
    """The Hopper side's hashes, or None while nothing has been written."""
    return json.loads(TWIN_BUNDLE.read_text()) if TWIN_BUNDLE.is_file() else None


__all__ = ["BOUNDARY_LENGTHS", "C", "Case", "ConvCase", "D", "Inputs", "KINDS", "TP_GEOMETRIES", "TWIN_BUNDLE",
           "bf16_bits", "case", "cases", "conv_cases", "conv_inputs", "inputs", "sha", "sha_bits", "to_bf16",
           "twin_bundle"]
