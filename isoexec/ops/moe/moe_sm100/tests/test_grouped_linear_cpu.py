"""Verify the grouped linear node's gradient ownership independently of its CUDA realization."""
from types import SimpleNamespace

import pytest
import torch

from isoexec.ops.moe.moe_sm100.grouped_linear import _Linear


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("leaves", [1, 2])
def test_gradient_returns_to_original_expert_parameters(paired, leaves):
    torch.manual_seed(9135)
    x = torch.randn(7, 16, dtype=torch.bfloat16, requires_grad=True)
    fields = 2 if paired else 1
    weights = [torch.nn.Parameter(torch.randn(8, 16, dtype=torch.bfloat16))
               for _ in range(3 * fields)]
    plan = SimpleNamespace(offsets=torch.tensor([0, 3, 3, 7]), tiles=torch.empty((0, 3), dtype=torch.int32))
    def ordinary(rows, plan):
        chunks = []
        for e, (lo, hi) in enumerate(zip(plan.offsets.tolist(), plan.offsets.tolist()[1:])):
            if lo != hi:
                chunks.append(torch.cat([rows[lo:hi] @ weights[e * fields + i].T for i in range(fields)], dim=1))
        return torch.cat(chunks)
    projection = SimpleNamespace(width=8, paired=paired, leaves=leaves, forward=ordinary)
    actual = _Linear.apply(x, plan, projection, *weights)
    expected = ordinary(x, plan)
    dy = torch.randn_like(expected)
    watched = (x, *weights)
    grads = torch.autograd.grad(actual, watched, dy, allow_unused=True)
    refs = torch.autograd.grad(expected, watched, dy, allow_unused=True)
    for got, want in zip(grads, refs):
        if want is None:
            assert got is None
        else:
            assert torch.equal(got.view(torch.int16), want.view(torch.int16))

@pytest.mark.parametrize("rows,eks,peak,expected", [
    (1108, 10, 856, True), (4613, 10, 3555, True), (4613, 10, 2000, False),
    (1024, 10, 1024, False), (5121, 10, 4999, False), (1108, 1, 1108, False),
    (5000, 17, 4500, False), (1152, 5, 960, True), (1152, 5, 640, False)])
def test_dominant_training_geometry(rows, eks, peak, expected):
    from isoexec.ops.moe.moe_sm100.grouped_linear import actor_gradient_plan, dominant_owner, token_tile_for

    assert dominant_owner(rows,eks,peak) is expected
    shape = dict(width=2048,k=4096,paired=True,leaves=2)
    if expected:
        assert actor_gradient_plan((10,0),**shape,rows=rows,experts=eks,target_batch=128,peak=peak) == (True,True)
        assert token_tile_for((10,0),**shape,routes=rows,experts=eks,target_batch=128,peak=peak) == 128
        for cap, nominal, leaves in (((9,0),128,2),((10,0),743,2),((10,0),128,1)):
            assert actor_gradient_plan(cap,**{**shape,"leaves":leaves},rows=rows,experts=eks,
                                       target_batch=nominal,peak=peak) == (False,False)
