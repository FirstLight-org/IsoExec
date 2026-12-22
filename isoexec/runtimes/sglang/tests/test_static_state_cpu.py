"""SGLang's static state must not retain packed aliases of the model weights."""

import pytest
import torch
from torch import nn

from isoexec.nn import MLP
from isoexec.nn.tests import _moe_fixtures as F
from isoexec.runtimes.sglang.model import SglangModel, _allocate_engine_tensors
from isoexec.runtimes.sglang.patches import _export_static_state
from isoexec.storage import (
    attach_packed_experts,
    attach_packed_proj,
    prepare_packed_storage,
    refresh_packed_storage,
    release_packing_to_storage_owner,
)


def _model():
    model = SglangModel.__new__(SglangModel)
    nn.Module.__init__(model)
    return model


def _export(model):
    # SGLang 0.5.23 snapshots named buffers, including those absent from state_dict.
    return {"buffers": [(name, buf.detach().clone()) for name, buf in model.named_buffers()]}


@torch.no_grad()
def test_static_state_does_not_clone_or_restore_packed_weights(monkeypatch):
    monkeypatch.setenv("ISOEXEC_MOE_PACKED_EXPERTS", "1")
    moe = F.component(F.spec())
    moe.narrow_held(F.placement(tp=4, rank=2, ep=4, ep_rank=2, side="engine"), site=F.SITE)
    mlp = MLP(hidden=F.HIDDEN, intermediate=F.INTERMEDIATE)
    model = _model()
    body = nn.Sequential(moe, mlp)
    model.add_module("body", body)
    _allocate_engine_tensors(model, torch.device("cpu"))
    attach_packed_experts(body)
    attach_packed_proj(body)
    try:
        prepare_packed_storage(body)
        packed = dict(model.named_buffers())
        assert set(packed) == {"body.0._isoexec_packed_gate_up", "body.0._isoexec_packed_down", "body.1.fc1_packed"}
        body.register_buffer("constant", torch.tensor([17]))
        body.register_buffer("scratch", torch.tensor([23]), persistent=False)
        for p in model.parameters():
            p.fill_(1)
        state = _export_static_state(_export, model)
        assert {name for name, _ in state["buffers"]} == {"body.constant", "body.scratch"}

        # Load new weights, then exercise SGLang's name-based restore with the previous snapshot.
        for p in model.parameters():
            p.fill_(2)
        refresh_packed_storage(body)
        buffers = dict(model.named_buffers())
        buffers["body.constant"].zero_()
        buffers["body.scratch"].zero_()
        for name, value in state["buffers"]:
            buffers[name][...] = value
        assert buffers["body.constant"].item() == 17
        assert buffers["body.scratch"].item() == 23
        for name, original in packed.items():
            assert buffers[name] is original
            assert (original == 2).all()
        assert all((p == 2).all() for p in model.parameters())
    finally:
        release_packing_to_storage_owner(body)


@pytest.mark.parametrize("persistent", [False, True])
@torch.no_grad()
def test_static_state_keeps_partial_storage_and_persistent_buffers(persistent):
    model = _model()
    body = MLP(hidden=F.HIDDEN, intermediate=F.INTERMEDIATE)
    model.add_module("body", body)
    _allocate_engine_tensors(model, torch.device("cpu"))
    attach_packed_proj(body)
    try:
        prepare_packed_storage(body)
        bank = body.get_buffer("fc1_packed")
        bank.fill_(7)
        if persistent:
            body.register_buffer("fc1_packed", bank, persistent=True)
        else:
            # Only gate still aliases the bank. Its up slice is no longer backed by a live parameter.
            body.register_parameter("up", nn.Parameter(body.get_parameter("up").clone()))
        state = _export_static_state(_export, model)
        assert torch.equal(dict(state["buffers"])["body.fc1_packed"], bank)
    finally:
        release_packing_to_storage_owner(body)


def test_empty_static_state_and_foreign_model():
    assert _export_static_state(_export, _model()) == {"buffers": []}
    foreign = nn.Linear(2, 2)
    foreign.register_buffer("_isoexec_packed_down", foreign.weight.detach(), persistent=False)
    assert _export_static_state(lambda model: model, foreign) is foreign
