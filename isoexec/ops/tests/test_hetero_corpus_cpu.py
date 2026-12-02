"""The CPU arithmetic the heterogeneous class's literal references stand on (``ops/_hetero_corpus.py``)."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from isoexec.ops import _hetero_corpus as C  # noqa: E402


def _samples(n: int) -> np.ndarray:
    g = np.random.Generator(np.random.PCG64(7))
    bits = g.integers(0x00800000, 0x7F800000, size=n, dtype=np.int64).astype(np.int32)   # every positive normal exponent
    x = bits.view(np.float32).copy()
    x[: n // 2] = (g.random(n // 2, dtype=np.float32) * 2000 + np.float32(1e-6)).astype(np.float32)  # the norms' range
    return x


def test_ieee_sqrt_is_the_correctly_rounded_fp32_square_root(capsys):
    x = _samples(1_000_000)
    # fp64 sqrt of an fp32 value rounded to fp32 is the correctly rounded fp32 square root (53 >= 2 * 24 + 2)
    want = np.sqrt(x.astype(np.float64)).astype(np.float32)
    got = C.ieee_sqrt(torch.from_numpy(x)).numpy()
    assert got.dtype == np.float32 and np.array_equal(got, want)
    aten = int((torch.sqrt(torch.from_numpy(x)).numpy() != want).sum())
    with capsys.disabled():
        print(f"\n[hetero corpus] torch.sqrt (CPU fp32, {torch.__version__}) is one ulp off the correctly rounded value in "
              f"{aten} of {x.size} samples; references use _hetero_corpus.ieee_sqrt")


def test_rsqrt_rn_is_exact_on_a_sample():
    x = _samples(4000)
    got = C.rsqrt_rn(torch.from_numpy(x)).numpy()
    for xv, r in zip(x.tolist(), got.tolist()):
        lo = (Fraction(r) + Fraction(float(np.nextafter(np.float32(r), np.float32(-np.inf))))) / 2
        hi = (Fraction(r) + Fraction(float(np.nextafter(np.float32(r), np.float32(np.inf))))) / 2
        # lo < 1/sqrt(x) < hi, exactly
        assert lo * lo * Fraction(xv) < 1 < hi * hi * Fraction(xv), (xv, r)


def test_rsqrt_rn_specials_and_shape():
    x = torch.tensor([[0.0, 1.0, 4.0], [float("inf"), 0.25, float("nan")]], dtype=torch.float32)
    got = C.rsqrt_rn(x)
    assert got.shape == x.shape and got.dtype == torch.float32
    assert got[0].tolist() == [float("inf"), 1.0, 0.5] and got[1, :2].tolist() == [0.0, 2.0] and bool(torch.isnan(got[1, 2]))


def test_same_values_ignores_nan_payloads_only():
    a = torch.tensor([1.0, float("nan"), -0.0], dtype=torch.float32)
    b = a.clone()
    b.view(torch.int32)[1] = 0x7FC12345
    assert not C.same(a, b) and C.same_values(a, b)
    assert not C.same_values(a, torch.tensor([1.0, float("nan"), 0.0]))            # the sign of zero is compared
    assert not C.same_values(a, torch.tensor([1.0, 2.0, -0.0]))                    # NaN against a number
