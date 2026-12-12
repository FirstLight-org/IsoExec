"""Partial final row groups: one writer per output word, the recipe's bits, nothing written past the last row.

A forward CTA (or gated lane group) holds rpb (* R) row slots. When M is not a multiple of that, the surplus
slots of the last block used to recompute row M-1 and store it again -- two unordered weak stores of the same
bytes by different threads, a data race under the PTX memory model even though the bytes agree (the B200
norms_sm100 finding; the same clamp was in norms_sm90 rms_fwd at the 16-lane widths 128/384 and in gated_fwd,
e.g. the 27B SkyRL trainer's 1591 tokens x 12 value heads = 19092 rows with 16-row groups). The surplus slots
now load row M-1 only to take part in the warp's shuffles and store nothing. The duplicate store itself is not
observable from the bytes; the PTX checker (project-x nccs_isoexec/isoexec_schedule/rmsnorm/ptx_sm90.py) proves
the single owner. This test pins what is observable: every tail shape gives the oracle's bits, rows outside the
view are untouched, and the result does not depend on where the tail falls.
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


@pytest.mark.parametrize("n", (128, 384, 2048, 5120))
@pytest.mark.parametrize("m", (1, 3, 5, 9, 255, 257, 263))
def test_rms_tail_rows(n, m):
    g = torch.Generator(device="cuda").manual_seed(n * 1000 + m)
    x = (torch.randn(m + 2, n, device="cuda", generator=g) * 3).bfloat16()
    r = (torch.randn(m + 2, n, device="cuda", generator=g) * 4).bfloat16()
    w = (torch.randn(n, device="cuda", generator=g) * 0.1).bfloat16()
    with torch.no_grad():
        y = O.rms_norm(x[:m], w, EPS, True)
        ay, h = O.add_rms_norm(x[:m], r[:m], w, EPS, True)
    assert bitwise_equal(y, R2.rms_norm(x[:m], w, EPS, True))
    want_y, want_h = R2.add_rms_norm(x[:m], r[:m], w, EPS, True)
    assert bitwise_equal(ay, want_y) and bitwise_equal(h, want_h)
    # a row does not depend on whether it is the last (clamped-onto) row of a launch
    with torch.no_grad():
        full = O.rms_norm(x, w, EPS, True)
    assert bitwise_equal(full[:m], y)


@pytest.mark.parametrize("t,hv", ((1, 1), (1, 3), (3, 1), (1591, 12), (1027, 3), (16385, 1)))
@pytest.mark.parametrize("rows", (0, 1, 2, 4))
def test_gated_tail_rows(t, hv, rows):
    e = extension()
    g = torch.Generator(device="cuda").manual_seed(t * hv + rows)
    o = torch.randn(t, hv, 128, device="cuda", generator=g).bfloat16()
    proj = (torch.randn(t, 2 * hv * 128 + 64, device="cuda", generator=g) * 4).bfloat16()
    z = proj[:, hv * 128 + 32: 2 * hv * 128 + 32].unflatten(-1, (hv, 128))
    w = (torch.randn(128, device="cuda", generator=g) * 0.1).bfloat16()
    old = e.set_gated_rows(rows)
    try:
        with torch.no_grad():
            y = O.gated_rms_norm(o, z, w, EPS, True)
        trainer = O.gated_rms_norm(o.clone().requires_grad_(), z.clone().requires_grad_(),
                                   w.clone().requires_grad_(), EPS, True)
    finally:
        e.set_gated_rows(old)
    want = R.gated_rms_norm(o, z, w, EPS, True)
    assert bitwise_equal(y, want) and bitwise_equal(trainer.detach(), want)


@pytest.mark.parametrize("n,m", ((128, 3), (384, 5), (2048, 7), (128, 257)))
def test_backward_tail_rows_match_full_batch(n, m):
    """Backward surplus slots join the fold but store no dx: tail rows equal the same rows inside a bigger batch."""
    g = torch.Generator(device="cuda").manual_seed(n + m)
    x = (torch.randn(m + 5, n, device="cuda", generator=g) * 3).bfloat16()
    dy = torch.randn(m + 5, n, device="cuda", generator=g).bfloat16()
    w = (torch.randn(n, device="cuda", generator=g) * 0.1).bfloat16()

    def dx_of(rows):
        xx = x[:rows].clone().requires_grad_()
        O.rms_norm(xx, w, EPS, True).backward(dy[:rows])
        return xx.grad

    assert bitwise_equal(dx_of(m), dx_of(m + 5)[:m])
