"""Closed-form gradient of one mHC post coefficient, including inter-segment rounding."""
from types import SimpleNamespace

import pytest
import torch

from isoexec.core.arch import live_device_arch
from isoexec.models.glm5_3_flash import layers
from isoexec.ops.mm.mm_sm100 import segments


def adjacent(values):
    while len(values) > 1:
        values = [values[i] + values[i + 1] if i + 1 < len(values) else values[i]
                  for i in range(0, len(values), 2)]
    return values[0]


def test_adjacent_order_is_distinguishable():
    leaves = list(torch.tensor([2.0**25, 1, -(2.0**25), 1, 2]))
    assert adjacent(leaves).item() == 2
    assert sum(leaves).item() == 3
    assert sum(float(v) for v in leaves) == 4


def test_analytic_gradient_against_double_equations_on_cpu():
    from isoexec.ops.residual.mhc_sm100.reference import split_reference

    hidden = 64
    terms = torch.tensor([2.0**25, 1, -(2.0**25), 1, 2], dtype=torch.float64)
    x = torch.ones(len(terms), 4, hidden, dtype=torch.float64)
    x[1::3, :, 1::2] = -1
    fn = torch.zeros(24, 4 * hidden, dtype=torch.float64)
    fn[4, 0] = 1
    base = torch.zeros(24, dtype=torch.float64)
    base[4] = -1
    scale = torch.ones(3, dtype=torch.float64)
    inputs = [v.requires_grad_() for v in (x, fn, base, scale)]
    _, post, *_ = split_reference(x, fn, scale, base, rms_eps=0, hc_eps=1e-6, iters=20)
    dx, dw, db, ds = torch.autograd.grad(post[:, 0], inputs, 2 * terms)
    expected_dx = -x.detach() * terms[:, None, None] / (4 * hidden)
    expected_dx[:, 0, 0] += terms
    assert torch.equal(dx, expected_dx)
    expected_dw = torch.zeros_like(dw)
    expected_dw[4] = (x.detach().flatten(1) * terms[:, None]).sum(0)
    assert torch.equal(dw, expected_dw)
    assert db[4].item() == ds[1].item() == 4
    assert torch.count_nonzero(db) == torch.count_nonzero(ds) == 1


def check(positions, terms):
    hidden = 4096
    rows = max(positions) + 1
    shape = (rows, 4, hidden)
    device = "cuda"
    x = torch.ones(shape, dtype=torch.bfloat16, device=device)
    # Vary the sign of all odd features across active tokens. Feature zero stays one.
    for i, row in enumerate(positions):
        if i % 3 == 1:
            x[row, :, 1::2] = -1
    fn = torch.zeros(24, 4 * hidden, device=device, dtype=torch.bfloat16)
    fn[4, 0] = 1
    base = torch.zeros(24, device=device)
    base[4] = -1
    scale = torch.ones(3, device=device)
    x.requires_grad_()
    w = layers.MhcWeights(fn.requires_grad_(), base.requires_grad_(), scale.requires_grad_())
    geom = SimpleNamespace(rms_norm_eps=0.0, hc_eps=1e-6, hc_sinkhorn_iters=20)
    post, _, _ = layers.mhc_split(x, w, geom, segments.Region(24, 128))
    torch.cuda.synchronize()
    assert torch.equal(post[:, 0], torch.ones_like(post[:, 0]))
    cotangent = torch.zeros_like(post)
    for row, term in zip(positions, terms, strict=True):
        cotangent[row, 0] = 2 * term
    got_x, got_fn, got_base, got_scale = torch.autograd.grad(post, (x, fn, base, scale), cotangent)
    torch.cuda.synchronize()
    # ||x||^2 / (4H) = 1 and projected feature zero is 1. Thus m=1, z=m-1=0,
    # d(2 sigmoid(z))/dz=1/2. Each 512-token segment has at most one nonzero
    # cotangent, so its root is exact for the scalar, MMA, and FP64 evaluations.
    leaves = [torch.tensor(v, dtype=torch.float32) for v in terms]
    expected_base = torch.zeros_like(base)
    expected_scale = torch.zeros_like(scale)
    expected_base[4] = expected_scale[1] = adjacent(leaves).item()
    expected_fn = torch.zeros_like(fn)
    expected_fn[4] = adjacent([v.item() * x[i].detach().flatten().float() for v, i in zip(leaves, positions)])
    assert torch.equal(got_base, expected_base)
    assert torch.equal(got_scale, expected_scale)
    assert torch.equal(got_fn, expected_fn)
    expected_x = torch.zeros_like(x)
    for row, v in zip(positions, terms, strict=True):
        grad = -x[row].detach().float() * (v / (4 * hidden))
        grad[0, 0] += v
        expected_x[row] = grad
    assert torch.equal(got_x, expected_x)


@pytest.mark.skipif(live_device_arch() != "sm100", reason="requires SM100")
@pytest.mark.parametrize("positions,terms", [
    ([511], [3]),
    ([511, 512, 1327], [2.0**25, 1, -(2.0**25)]),
    ([0, 862, 1501, 1829, 2048], [2.0**25, 1, -(2.0**25), 1, 2]),
])
def test_closed_form_registered_adjoint(positions, terms):
    check(positions, terms)


if __name__ == "__main__":
    check([0], [3])
    print("One-token official-width mHC forward and analytic dX, dFn, dBase and dScale synchronized")
