"""Every forward execution plan gives the recipe's bits: engine == trainer == oracle, batch invariant.

The plans of ``csrc/plan.h`` (narrow / wide / staged rows for the RMS forwards, 1 / 2 / 4 rows per lane group for
the gated out-norm, PDL on or off) change only how rows are scheduled, never the reduction DAG of
``schedule.py``. For the production widths (2048, 4096, 5120 hidden; 128 value head) and row counts that cross
every plan threshold, each forced plan must equal the oracle, the no-grad (engine) and grad-enabled (trainer)
entry points must agree, and a row must not depend on the batch it sits in.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.norms.norms_sm90 import ops as O
from isoexec.ops.norms.norms_sm90 import reference as R
from isoexec.ops.norms.norms_sm90 import reference_v2 as R2
from isoexec.ops.norms.norms_sm90._extension import extension

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires H100/SM90"
)
EPS = 1e-6
WIDTHS = (512, 1024, 2048, 4096, 5120)
ROWS = (1, 64, 129, 1100, 2400, 4097)  # quad at A = 4; v1 thresholds of wide / narrow / staged otherwise
PLANS = (0, 1, 2, 3, 4)  # measured choice, narrow, wide, staged, quad (where A = 4)


@pytest.fixture
def plan():
    e = extension()
    yield e
    e.set_fwd_plan(0)
    e.set_gated_rows(0)
    e.set_gated_once(-1)


def _data(m, n, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(m, n, device="cuda", generator=g) * 3).bfloat16()
    r = (torch.randn(m, n, device="cuda", generator=g) * 4).bfloat16()
    x[0, :7] = torch.tensor([0.0, -0.0, 1e-40, -1e-40, 3e38, 1e-30, -2.0]).bfloat16()
    w = (torch.randn(n, device="cuda", generator=g) * 0.1).bfloat16()
    return x, r, w


@pytest.mark.parametrize("n", WIDTHS)
@pytest.mark.parametrize("m", ROWS)
@pytest.mark.parametrize("zc", (True, False))
def test_rms_and_add_rms_every_plan(plan, n, m, zc):
    x, r, w = _data(m, n, n + m)
    want_y = R2.rms_norm(x, w, EPS, zc)
    want_ay, want_h = R2.add_rms_norm(x, r, w, EPS, zc)
    for p in PLANS:
        plan.set_fwd_plan(p)
        with torch.no_grad():
            y = O.rms_norm(x, w, EPS, zc)
            ay, h = O.add_rms_norm(x, r, w, EPS, zc)
        assert bitwise_equal(y, want_y), (p, "rms")
        assert bitwise_equal(ay, want_ay) and bitwise_equal(h, want_h), (p, "add_rms")
        # the trainer's entry point (autograd, rstd saved)
        ty = O.rms_norm(x.clone().requires_grad_(), w.clone().requires_grad_(), EPS, zc)
        tay, th = O.add_rms_norm_fused(x.clone().requires_grad_(), r.clone().requires_grad_(),
                                       w.clone().requires_grad_(), EPS, zc)
        assert bitwise_equal(ty.detach(), want_y) and bitwise_equal(tay.detach(), want_ay), (p, "trainer")
        assert bitwise_equal(th.detach(), want_h), (p, "trainer h")


@pytest.mark.parametrize("n", WIDTHS)
def test_rows_do_not_depend_on_the_batch(n):
    """independent(token): a row alone, in a decode batch, in a prefill chunk and in a trainer SP slice."""
    x, r, w = _data(4096, n, n)
    with torch.no_grad():
        full_y, full_h = O.add_rms_norm(x, r, w, EPS, True)
        for a, b in ((0, 1), (4095, 4096), (0, 64), (100, 612), (1024, 2048), (0, 1100)):
            y, h = O.add_rms_norm(x[a:b], r[a:b], w, EPS, True)
            assert bitwise_equal(y, full_y[a:b]) and bitwise_equal(h, full_h[a:b]), (a, b)
            assert bitwise_equal(O.rms_norm(x[a:b], w, EPS, True), O.rms_norm(x, w, EPS, True)[a:b]), (a, b)


@pytest.mark.parametrize("t,hv", ((1, 4), (64, 4), (80, 24), (1591, 24), (8192, 4), (20480, 8)))
def test_gated_every_rows_per_group(plan, t, hv):
    g = torch.Generator(device="cuda").manual_seed(t * hv)
    o = torch.randn(t, hv, 128, device="cuda", generator=g).bfloat16()
    proj = (torch.randn(t, 2 * hv * 128 + 64, device="cuda", generator=g) * 4).bfloat16()
    z = proj[:, hv * 128 + 32: 2 * hv * 128 + 32].unflatten(-1, (hv, 128))  # a column slice, like in_proj
    w = (torch.randn(128, device="cuda", generator=g) * 0.1).bfloat16()
    want = R.gated_rms_norm(o, z, w, EPS, True)
    for rows in (0, 1, 2, 4):
        plan.set_gated_rows(rows)
        for once in (-1, 0, 1):  # L2 evict_first hint: measured choice, off, on
            plan.set_gated_once(once)
            with torch.no_grad():
                assert bitwise_equal(O.gated_rms_norm(o, z, w, EPS, True), want), (rows, once)
        plan.set_gated_once(-1)
        trainer = O.gated_rms_norm(o.clone().requires_grad_(), z.clone().requires_grad_(),
                                   w.clone().requires_grad_(), EPS, True)
        assert bitwise_equal(trainer.detach(), want), rows
    plan.set_gated_rows(0)
    with torch.no_grad():
        a, b = t // 3, t // 3 + max(1, t // 5)
        part = O.gated_rms_norm(o[a:b], z[a:b], w, EPS, True)
    assert bitwise_equal(part, want[a:b])
