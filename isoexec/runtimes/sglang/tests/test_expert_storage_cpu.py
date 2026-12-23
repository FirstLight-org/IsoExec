"""SGLang allocates only the local experts and keeps their storage across weight updates."""

import pytest
import torch
from torch import nn

from isoexec.compiler.realization.storage import allocate_tensors
from isoexec.nn import MLP
from isoexec.nn.tests import _moe_fixtures as F
from isoexec.ops.moe.shared import packed_experts
from isoexec.runtimes.sglang.model import _allocate_engine_tensors
from isoexec.storage import (
    attach_packed_experts,
    attach_packed_proj,
    prepare_packed_storage,
    refresh_packed_storage,
    release_packing_to_storage_owner,
)


@pytest.mark.parametrize("pack", [True, False])
@torch.no_grad()
def test_ep4_expert_storage_survives_load_and_refresh(monkeypatch, pack):
    monkeypatch.setenv("ISOEXEC_MOE_PACKED_EXPERTS", "1" if pack else "0")
    model = nn.Module()
    layer = F.component(F.spec())
    layer.narrow_held(F.placement(tp=4, rank=2, ep=4, ep_rank=2, side="engine"), site=F.SITE)
    model.add_module("body", layer)
    model.add_module("head", None)
    held = layer.held_experts()
    assert [e.expert_id for e in held] == [4, 5]
    held[0].gate.requires_grad_(False)
    setattr(held[0].gate, "allreduce", False)
    before = packed_experts.ALLOC_COUNT
    _allocate_engine_tensors(model, torch.device("cpu"))
    try:
        assert all(p.device.type == "cpu" for p in model.parameters())
        assert not held[0].gate.requires_grad and getattr(held[0].gate, "allreduce") is False
        assert packed_experts.ALLOC_COUNT - before == (2 if pack else 0)
        initial = [p.data_ptr() for p in layer.experts.parameters()]
        attach_packed_experts(layer)
        attach_packed_proj(layer)
        prepare_packed_storage(layer)
        for version in (0, 1):
            for i, param in enumerate(layer.experts.parameters()):
                param.fill_(10 * version + i)
            refresh_packed_storage(layer)
            gate_up, down = layer.expert_weight_views()
            assert torch.equal(gate_up, torch.stack([torch.cat([e.gate, e.up]) for e in held]))
            assert torch.equal(down, torch.stack([e.down for e in held]))
            assert [p.data_ptr() for p in layer.experts.parameters()] == initial
            assert packed_experts.ALLOC_COUNT - before == (2 if pack else 0)
            if pack:
                for slot, expert in enumerate(held):
                    assert expert.gate.data_ptr() == gate_up[slot, 0].data_ptr()
                    assert expert.up.data_ptr() == gate_up[slot, F.INTERMEDIATE].data_ptr()
                    assert expert.down.data_ptr() == down[slot].data_ptr()
            else:
                assert packed_experts.packed_expert_weights(layer) is None
    finally:
        release_packing_to_storage_owner(layer)


def test_dense_projection_bank_and_tied_head():
    embed = F.embedding()
    head = F.head(tied_to=embed.weight)
    mlp = MLP(hidden=F.HIDDEN, intermediate=F.INTERMEDIATE)
    model = nn.Module()
    model.add_module("body", nn.Sequential(embed, mlp))
    model.add_module("head", head)
    _allocate_engine_tensors(model, torch.device("cpu"))
    assert head.weight is embed.weight and not head.weight.is_meta
    gate, up = mlp.get_parameter("gate"), mlp.get_parameter("up")
    assert gate.untyped_storage().data_ptr() == up.untyped_storage().data_ptr()
    assert up.storage_offset() == gate.numel()


def test_unexpected_materialized_parameter_is_rejected():
    model = nn.Module()
    model.add_module("body", F.embedding(device="cpu"))
    with pytest.raises(ValueError, match="requires meta parameters"):
        _allocate_engine_tensors(model, torch.device("cpu"))


def test_preallocated_must_be_local_real_and_disjoint_from_banks():
    layer = nn.Linear(2, 2, bias=False, device="meta")
    for param in (layer.get_parameter("weight"), nn.Parameter(torch.zeros(2))):
        with pytest.raises(ValueError, match="Preallocated parameters"):
            allocate_tensors(layer, device=torch.device("cpu"), preallocated=[param])
    layer.to_empty(device=torch.device("cpu"))
    weight = layer.get_parameter("weight")
    with pytest.raises(ValueError, match="Preallocated parameters"):
        allocate_tensors(layer, device=torch.device("cuda", 0), preallocated=[weight])
    with pytest.raises(ValueError, match="two bank slices"):
        allocate_tensors(layer, device=torch.device("cpu"), preallocated=[weight], parameter_banks=[[weight]])
