"""Captured weights retain their storage after both in-place updates and replacing named tensors."""
from dataclasses import replace

import pytest
import torch

from isoexec.models.glm5_3_flash import bf16_mega, seams
from isoexec.ops.moe.shared.packing import packed_slices


def bank():
    def param(*shape):
        return torch.nn.Parameter(torch.randn(shape, dtype=torch.bfloat16))
    experts = [seams.MlpWeights(*(seams.ProjWeight(param(*shape)) for shape in ((8, 16), (8, 16), (16, 8))))
               for _ in range(3)]
    weights = seams.MoeWeights(param(2, 16), param(2).float(), experts, 1)
    gu = packed_slices([p.master for e in experts for p in (e.gate, e.up)], (3, 16, 16))
    down = packed_slices([e.down.master for e in experts], (3, 16, 8))
    return bf16_mega.BoundExperts(weights, None, None, gu, down, weights.router.detach(), weights.bias.detach())


def test_stable_bank_across_named_parameter_replacement_and_alias_swaps():
    b = bank()
    w = b.weights
    gu_addr, down_addr, router_addr = b.gate_up.data_ptr(), b.down.data_ptr(), b.router.data_ptr()
    assert b.refresh(w) == 0
    old = w.experts[1]
    expected = b.gate_up[1].detach().clone()
    live = replace(w, experts=[w.experts[0], replace(old, gate=old.up, up=old.gate), w.experts[2]],
                   router=torch.nn.Parameter(torch.zeros_like(w.router)))
    w.experts[0].down.master.data = torch.full_like(w.experts[0].down.master, 5)
    assert b.refresh(live) == 4
    assert torch.equal(b.gate_up[1], torch.cat(tuple(reversed(expected.chunk(2)))))
    assert b.down[0].eq(5).all() and b.router.eq(0).all()
    assert (b.gate_up.data_ptr(), b.down.data_ptr(), b.router.data_ptr()) == (gu_addr, down_addr, router_addr)
    assert live.experts[0].down.master.data_ptr() == b.down[0].data_ptr()
    assert live.router.data_ptr() == router_addr
    assert b.refresh(live) == 0


def test_invalid_replacement_detected_before_any_graph_storage_is_written():
    b = bank()
    previous = b.router.clone()
    w = replace(b.weights, router=torch.zeros_like(b.router), bias=b.bias.to(torch.float64))
    with pytest.raises(ValueError, match="layout"):
        b.refresh(w)
    assert torch.equal(b.router, previous)


@pytest.mark.parametrize("hidden,inter,top_k,sms,leaves,expected", [
    (4096, 2048, 8, 148, 1, True),
    (4096, 2048, 8, 148, 2, True),
    (3072, 1536, 8, 148, 1, True),
    (4096, 1024, 4, 148, 1, False),
    (2048, 1024, 6, 148, 2, False),
    (4096, 1024, 4, 64, 1, True),
    (4096, 512, 8, 148, 2, False),
])
def test_local_route_tiles_require_full_waves_in_both_projections(hidden, inter, top_k, sms, leaves, expected):
    from isoexec.ops.moe.deepseek_v41_sm100.mega import ExpertSchedule
    from isoexec.ops.moe.moe_sm100.sparse_slots import SlotProjections

    schedule = ExpertSchedule(leaves, True)
    assert SlotProjections.fills_projection_wave(hidden, inter, top_k, schedule, sms) == expected
