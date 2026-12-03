"""The class's draw recipe (version 2) on the CPU: the kernel source states the recipe's constants, the CPU reference
follows the statement on small rows, and the digest covers the draw kernel's sources. Builds nothing."""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from isoexec.ops.logprobs import hetero_recipe as lp_recipe
from isoexec.ops.logprobs import hetero_recipe_draw as recipe
from isoexec.ops.logprobs.hetero_logprobs import draw_reference as R

SRC = (recipe.DRAW_CSRC / "draw.cu").read_text()
F = np.float32


def test_the_kernel_source_states_the_recipe_constants():
    body = SRC[SRC.index("__device__ __forceinline__ float exp2_poly"):SRC.index("// ceil(p * Z)")]
    bits = [int(b, 16) for b in re.findall(r"__int_as_float\((0x[0-9A-F]{8})\)", body)]
    assert bits[:7] == list(recipe.EXP2_COEFFS_BITS)  # Horner order, highest first
    assert bits[7] == recipe.LOG2E_BITS
    assert np.array([bits[8]], dtype=np.uint32).view(np.float32)[0] == 2.0 ** recipe.MASS_SCALE_LOG2
    assert "if (!(d >= -80.f)) return 0ull;" in body and recipe.MASS_CUTOFF == -80.0
    assert "fmaf" not in body and "__expf" not in body and "exp2f" not in body  # separate RN multiply and add only
    assert "__fdiv_rn(x, t)" in SRC and "atomic" not in SRC.lower().replace("no atomics", "")
    assert "constexpr int MAX_LEAF = 1 << 16;" in SRC and recipe.DRAW_MAX_VOCAB == 8 << 16  # 8 CTAs, 2^16 keys each
    lo, hi = recipe.NOISE_BOUNDS
    assert f"constexpr float NOISE_LO = {lo:g}.f;" in SRC and f"constexpr float NOISE_HI = {hi:g}.f;" in SRC
    for i, b in enumerate(reversed(recipe.EXP2_COEFFS_BITS)):  # fl32(ln2^i / i!)
        assert np.array([b], dtype=np.uint32).view(np.float32)[0] == F(math.log(2) ** i / math.factorial(i))
    assert np.array([recipe.LOG2E_BITS], dtype=np.uint32).view(np.float32)[0] == F(1 / math.log(2))


def test_mass_is_the_stated_integer():
    assert R.mass(np.array([3.0], F), 3.0)[0] == 2 ** 40
    assert R.mass(np.array([-np.inf, -81.0, 1.0], F), 1.0).tolist() == [0, 0, 2 ** 40]
    assert R.mass(np.array([-np.inf], F), -np.inf)[0] == 2 ** 40  # a row of -inf: every column its maximum
    d = np.linspace(-20, 0, 4001, dtype=F)
    got = R.mass(d, 0.0).astype(np.float64) / 2.0 ** 40
    want = np.exp(d.astype(np.float64))  # fixed point: within half a unit of 2^-40 plus 1e-6 relative
    assert np.all(np.abs(got - want) <= 2.0 ** -41 + 1e-6 * want)
    assert R.mass(np.array([-80.0], F), 0.0)[0] == 0 and R.mass(np.array([-20.0], F), 0.0)[0] == 2266
    assert R.mass(np.array([-28.5], F), 0.0)[0] == 0  # below half a unit of 2^-40: rint gives 0 well above the cutoff


def test_no_column_below_d_minus_32_has_a_mass():
    """The draw kernel leaves out of its top-p sums every column whose d = fl(y - M) is below -32 (``mass_reach``):
    exact only if each of them has q = 0. Every fp32 d in (-80, -32) (the cutoff zeroes the rest), exhaustively."""
    d = np.arange(0xC2000001, 0xC2A00001, dtype=np.uint64).astype(np.uint32).view(np.float32)
    assert d[0] < -32.0 and d[-1] == -80.0 and d.size == 0xA00000
    assert not np.any(R.mass(d, 0.0))
    assert R.mass(np.array([-32.0], F), 0.0)[0] == 0 and R.mass(np.array([-28.0], F), 0.0)[0] == 1


def test_target_is_exact():
    assert R.target(0.5, 3) == 2 and R.target(0.9, 10) == 9 and R.target(1e-45, 5) == 1
    p, Z = F(0.9), 2 ** 58 + 1
    m = int(p.view(np.int32)) & 0x7FFFFF | 0x800000  # p = m * 2^-24
    assert R.target(p, Z) == -((-m * Z) >> 24)


def _row(values):
    return np.array(values, dtype=F)


def test_reference_follows_the_statement_on_small_rows():
    V = 16
    zero = np.zeros(V, F)
    x = _row([1, 3, 3, 2, 3, 0, -1, 2, 2, 1, 0, 0, 0, 0, 0, 0])
    assert R.draw_row(x, 0.0, 2, 0.5, None, 9) == 1  # t = 0: the largest, lowest column; k and p do not apply
    assert R.kept_set(x, 1.0, 2, 1.0).tolist() == [1, 2]  # three tied 3s, k = 2: the two lowest columns
    assert R.kept_set(x, 1.0, 4, 1.0).tolist() == [1, 2, 4, 3]  # then the first 2
    assert R.kept_set(x, 1.0, V, 1.0).size == V and R.kept_set(x, 1.0, 0, 1.0).size == V  # off
    # top-p: masses 2^40 at the maximum; p = 0.3 of Z keeps the first column only, p just above 3 maxima' share keeps 4
    q = R.mass(R.processed(x, 1.0), 3.0)
    Z = int(q.sum(dtype=np.uint64))
    assert R.kept_set(x, 1.0, V, 1e-30).tolist() == [1]
    share = F(3 * 2 ** 40 / Z * (1 + 1e-6))  # just above the three maxima's share
    assert R.kept_set(x, 1.0, V, share).tolist() == [1, 2, 4, 3] and int(q[[1, 2, 4]].sum()) < R.target(share, Z)
    # the draw is the largest y + noise over the kept set, lowest column on ties
    noise = np.zeros(V, F)
    noise[2] = 0.5
    assert R.draw_row(x, 1.0, 2, 1.0, noise, 9) == 2
    noise[0] = 10.0  # outside the top-2
    assert R.draw_row(x, 1.0, 2, 1.0, noise, 9) == 2 and R.draw_row(x, 1.0, V, 1.0, noise, 9) == 0
    # NaN columns take no part; every column NaN: nan_col
    xn = x.copy()
    xn[1] = np.nan
    assert R.kept_set(xn, 1.0, 2, 1.0).tolist() == [2, 4]
    assert R.draw_row(np.full(V, np.nan, F), 0.7, 3, 0.9, zero, 9) == 9
    # temperature: one IEEE divide, the order is x's
    y = R.processed(_row([1.0, 7.0]), 0.7)
    assert y.dtype == F and y[1] == F(F(7.0) / F(0.7))
    # a non-bf16 value refuses the row when k or p is on
    assert R.draw_row(_row([1.0000001] + [0.0] * 15), 1.0, 3, 1.0, zero, 9) == -1
    assert R.draw_row(_row([1.0000001] + [0.0] * 15), 1.0, V, 1.0, zero, 9) == 0


def test_version_2_reduces_to_version_1_and_keeps_the_log_softmax_digest():
    c = recipe.constants()
    assert (recipe.VERSION, recipe.RECIPE_ID, recipe.TWIN_CLASS) == (2, "hetero_gumbel_lowcol_v2",
                                                                     "logprobs.hetero_gumbel_lowcol_v2")
    assert c["tie_break"] == "largest value, lowest global column" and c["head"] == lp_recipe.SHARD_SAMPLE_IMPL
    names = {p.name for p in recipe.draw_source_files()}
    assert names == {"draw.cu", "draw_bindings.cpp", "binding.py"}
    assert not {p.name for p in lp_recipe.source_files()} & {"draw.cu", "draw_bindings.cpp"}
    assert '#include "../../logprobs_sm90/csrc/shard_sample.cu"' in SRC  # the noise is the head's own code


def test_the_digest_covers_the_constants(monkeypatch):
    before = recipe.digest()
    recipe.digest.cache_clear()
    monkeypatch.setattr(recipe, "MASS_CUTOFF", -79.0)
    try:
        assert recipe.digest() != before
    finally:
        recipe.digest.cache_clear()


@pytest.mark.parametrize("k", [1, 5, 15, 16, 40])
def test_top_k_keeps_exactly_k_of_the_non_nan_columns(k):
    x = np.round(np.random.default_rng(k).normal(size=16) * 2).astype(F)
    kept = R.kept_set(x, 0.7, k, 1.0)
    assert kept.size == min(k, 16) and len(set(kept.tolist())) == kept.size
    order = sorted(range(16), key=lambda c: (-x[c], c))
    assert kept.tolist() == order[:min(k, 16)]
