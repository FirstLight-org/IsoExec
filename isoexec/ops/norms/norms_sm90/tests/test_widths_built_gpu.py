"""The stated width domain is what the loaded extension serves: every width of the recipe's domain is launched
(forward and backward, RMSNorm / add + RMSNorm / gated), and it runs exactly when ``ops.RMS_WIDTHS`` /
``ops.GATED_WIDTHS`` says so. A width with a recipe fold but no kernel (RMS 3072 and gated 256) is
refused by name before any launch, at the extension and -- earlier -- at resolve time (test_widths_built_cpu.py).
"""

from __future__ import annotations

import pytest
import torch

from isoexec.ops.norms.norms_sm90 import ops as O
from isoexec.ops.norms.norms_sm90 import schedule

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires H100/SM90"
)
EPS = 1e-6
DOMAIN = tuple(n for n in range(1, 16385) if schedule.supported(n))  # N % 256 == 0, 128, 384


def _r(*shape):
    return torch.randn(*shape, device="cuda").bfloat16()


def _runs(fn) -> bool:
    """Whether ``fn`` (forward + backward) is served; a refusal must name the kernel it lacks."""
    try:
        fn()
    except RuntimeError as e:
        assert "has no instantiated" in str(e), e
        return False
    return True


def _rms(n):
    x, w = _r(3, n).requires_grad_(), _r(n).requires_grad_()
    O.rms_norm(x, w, EPS, True).float().sum().backward()
    assert x.grad.shape == x.shape and w.grad.shape == w.shape


def _add_rms(n):
    x, r, w = _r(3, n).requires_grad_(), _r(3, n).requires_grad_(), _r(n).requires_grad_()
    y, h = O.add_rms_norm(x, r, w, EPS, True)
    (y.float().sum() + h.float().sum()).backward()
    y, h = O.add_rms_norm_fused(x, r, w, EPS, True)
    (y.float().sum() + h.float().sum()).backward()


def _gated(n):
    x, z, w = _r(2, 3, n).requires_grad_(), _r(2, 3, n).requires_grad_(), _r(n).requires_grad_()
    O.gated_rms_norm(x, z, w, EPS, True).float().sum().backward()
    assert x.grad.shape == x.shape and z.grad.shape == z.shape and w.grad.shape == w.shape


def test_the_stated_widths_are_the_ones_the_extension_launches():
    assert len(DOMAIN) == 66 and O.RMS_WIDTHS <= set(DOMAIN) and O.GATED_WIDTHS <= set(DOMAIN)
    rms = {n for n in DOMAIN if _runs(lambda: _rms(n))}
    add = {n for n in DOMAIN if _runs(lambda: _add_rms(n))}
    gated = {n for n in DOMAIN if _runs(lambda: _gated(n))}
    torch.cuda.synchronize()  # the refusals launched nothing: the context is intact
    assert rms == set(O.RMS_WIDTHS), sorted(rms ^ set(O.RMS_WIDTHS))
    assert add == set(O.RMS_WIDTHS), sorted(add ^ set(O.RMS_WIDTHS))
    assert gated == set(O.GATED_WIDTHS), sorted(gated ^ set(O.GATED_WIDTHS))
    for n in DOMAIN:
        assert O.supported_width(n) == (n in rms) and O.gated_supported_width(n) == (n in gated), n


@pytest.mark.parametrize("n", (3072, 1536))
def test_an_unbuilt_rms_width_is_refused_by_name(n):
    assert schedule.supported(n) and not O.supported_width(n)
    with pytest.raises(RuntimeError, match=f"width {n} has no instantiated forward kernel"):
        O.rms_norm(_r(4, n), _r(n), EPS, False)
    with pytest.raises(RuntimeError, match=f"width {n} has no instantiated forward kernel"):
        O.add_rms_norm(_r(4, n), _r(4, n), _r(n), EPS, False)


@pytest.mark.parametrize("n", (256, 2048))
def test_an_unbuilt_gated_width_is_refused_by_name(n):
    assert schedule.supported(n) and not O.gated_supported_width(n)
    with pytest.raises(RuntimeError, match=f"width {n} has no instantiated gated kernel"):
        O.gated_rms_norm(_r(1, 4, n), _r(1, 4, n), _r(n), EPS, False)
