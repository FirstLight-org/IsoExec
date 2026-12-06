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

@pytest.mark.parametrize("counts", [
    (), (0,0,0), (1,), (0,31,0), (15,16,0), (16,16), (73,0,21), (73,21,0),
    (127,1,129), (257,511,0,32), (122,)*17, (4097,0,3,9), (129,)*37])
def test_owner_tile_accounting_is_invariant_to_expert_order(counts):
    from isoexec.ops.moe.moe_sm100.owner_layout import owner_tile, projection_layout, projection_waves

    for sms in (64,148):
        for width in (1536,4096,7168):
            reverse=tuple(reversed(counts))
            tile, wave = owner_tile(counts,width,sms)
            assert tile in (32,64,128)
            assert owner_tile(reverse,width,sms)==(tile,wave)
            assert wave.separate >= wave.grouped
            assert projection_layout(reverse,width,width,1,sms)==projection_layout(counts,width,width,1,sms)
            assert projection_layout(reverse,width,width,2,sms)==projection_layout(counts,width,width,2,sms)
            cost=[projection_waves(counts,m,width,sms).grouped * m for m in (32,64,128)]
            assert tile*wave.grouped == min(cost)
        if sum(i>0 for i in counts)<2:
            assert not projection_layout(counts,4096,4096,2,sms).grouped


def test_persistent_wave_counts_include_cluster_width_and_serial_token_subtiles():
    from isoexec.ops.moe.moe_sm100.owner_layout import Waves, projection_waves
    # One 128-row job contains four dependent 32-row iterates on the same CTA.
    assert projection_waves((128,), 32, 256, 148) == Waves(4,4)
    # Two CTA pairs can run one 512-column block each on four SMs.
    assert projection_waves((128,128,128),128,512,4) == Waves(3,2)
