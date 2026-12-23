"""Exercise native loading and SGLang's CP call surface without constructing a CUDA model."""

import json
from types import SimpleNamespace

import pytest
import torch

from isoexec.nn import Embedding
from isoexec.runtimes.engine_ops import BindingError
from isoexec.runtimes.sglang.model import WEIGHT_RECEIPT_NAME, SglangModel


@pytest.fixture
def model(monkeypatch):
    model = SglangModel.__new__(SglangModel)
    torch.nn.Module.__init__(model)
    model.body = torch.nn.Module()
    model.body.embed = Embedding(vocab=4, hidden=2, device="cpu")
    model.settings = {"verify_weight_updates": True}
    model._tp_group = torch.distributed.ProcessGroup(0, 1)
    model._weight_update_cpu_group = object()
    model._pp = SimpleNamespace(rank_in_group=0)
    model.start_layer, model.end_layer = 0, 1
    model._remote_updates, model._update_aliases = set(), {}
    model._ep_size, model._etp_size, model._pruned_experts = 1, None, frozenset()
    model._loaded_weights, model._weight_update_failed = None, False
    model.weight_receipt = None
    model._logits_processor = lambda *args: args
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    return model


def stream(model):
    return [(name, torch.full_like(param, 0.5)) for name, param in model.named_parameters()]


def test_round_compares_actual_parameters_and_then_allows_completion(model):
    source = stream(model)
    model.start_weight_update()
    model.load_weights(source)
    model.load_weights(source)
    receipt = model.finish_weight_update()
    assert receipt["parameters"] == receipt["verified_parameters"] == 1
    assert receipt["compared_bytes"] == receipt["parameter_bytes"] == 16
    assert model._loaded_weights is None


def test_missing_weight_and_missing_comparison_are_refused(model):
    model.start_weight_update()
    with pytest.raises(ValueError, match="missing parameters"):
        model.finish_weight_update()
    model.start_weight_update()
    model.load_weights(stream(model))
    with pytest.raises(ValueError, match="did not compare applied bytes"):
        model.finish_weight_update()


def test_corrupted_destination_is_refused_and_can_be_replaced(model):
    source = stream(model)
    model.start_weight_update()
    model.load_weights(source)
    model.body.embed.weight.detach().view(torch.uint8).flatten()[0] ^= 1
    with pytest.raises(ValueError, match="applied bytes differ"):
        model.load_weights(source)
    assert model._weight_update_failed
    model.start_weight_update()
    model.load_weights(source)
    model.load_weights(source)
    model.finish_weight_update()
    assert not model._weight_update_failed


@pytest.mark.parametrize("failed", [False, True])
def test_forward_refuses_unfinished_or_failed_round(model, failed):
    model.start_weight_update()
    model._weight_update_failed = failed
    with pytest.raises(BindingError, match="unfinished or failed"):
        model.run_body(None, None, None, input_embeds=None, pp_proxy_tensors=None, cp_prefill=False)


def test_prefill_cp_public_processor_is_the_same_as_regular_forward(model):
    assert model.logits_processor is model._logits_processor
    assert model.logits_processor("tokens", "hidden", "head", "batch", None) == (
        "tokens", "hidden", "head", "batch", None,
    )


def test_receipt_includes_all_engine_ranks_not_just_local_attention_tp(model, monkeypatch):
    group = model._weight_update_cpu_group
    model.weight_receipt = {"rank": 0, "pp_rank": 0}
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda actual: 4 if actual is group else 1)

    def gather(out, local, *, group):
        assert group is model._weight_update_cpu_group
        out[:] = [{"rank": i, "pp_rank": i // 2} for i in range(4)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    receipt = json.loads(bytes(model.get_weights_by_name(WEIGHT_RECEIPT_NAME, 1000)))
    assert [rank["rank"] for rank in receipt["ranks"]] == [0, 1, 2, 3]


@pytest.mark.parametrize("pp_rank", [0, 1])
def test_pp_stage_updates_only_registered_parameters(pp_rank, model):
    # Both PP stages receive the complete logical stream. Each writes and
    # verifies only its own registered Parameter.
    local = "embed" if pp_rank == 0 else "later"
    remote = "later" if pp_rank == 0 else "embed"
    if pp_rank == 1:
        del model.body.embed
        model.body.later = Embedding(vocab=4, hidden=2, device="cpu")
        model.head = torch.nn.Module()
        model.head.register_parameter("weight", torch.nn.Parameter(torch.zeros(4, 2, dtype=torch.bfloat16)))
    model._remote_updates = {f"body.{remote}.weight"} | ({"head.weight"} if pp_rank == 0 else set())
    model._pp.rank_in_group = pp_rank
    tensor = torch.full_like(model.get_parameter(f"body.{local}.weight"), 0.5)
    full = [(f"body.{name}.weight", tensor) for name in ("embed", "later")]
    full.append(("head.weight", tensor))
    model.start_weight_update()
    model.load_weights(full)
    model.load_weights(full)
    receipt = model.finish_weight_update()
    assert receipt["parameters"] == receipt["verified_parameters"] == (1 if pp_rank == 0 else 2)
    assert receipt["compared_bytes"] == receipt["parameter_bytes"] == (16 if pp_rank == 0 else 32)
    assert torch.equal(model.get_parameter(f"body.{local}.weight"), full[0][1])
    if pp_rank == 1:
        assert torch.equal(model.head.weight, tensor)


def test_static_state_snapshot_moves_packed_buffers_to_cpu(model):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from isoexec.runtimes.sglang.patches import _offload_static_state

    with FakeTensorMode():
        model.body.register_buffer("packed", torch.empty(64, 1024, 2048, dtype=torch.bfloat16, device="cuda"),
                                   persistent=False)
        state = _offload_static_state(lambda _: pytest.fail("unexpected default export"))(model)
        snapshot = dict(state["buffers"])["body.packed"]
        assert snapshot.device.type == "cpu"
        assert snapshot.shape == model.body.packed.shape and snapshot.dtype == model.body.packed.dtype
        assert model.body.packed.device.type == "cuda"


def test_static_state_round_trip_keeps_weight_aliases(model):
    from isoexec.runtimes.sglang.patches import _offload_static_state

    original = torch.arange(16, dtype=torch.bfloat16)
    model.body.register_buffer("packed", original.clone(), persistent=False)
    model.body.weight = torch.nn.Parameter(model.body.packed.view(4, 4))
    export = _offload_static_state(lambda other: other)
    other = torch.nn.Linear(2, 2)
    assert export(other) is other
    state = export(model)
    model.body.packed.zero_()
    assert torch.equal(dict(state["buffers"])["body.packed"], original)
    # SGLang restores by name into the live buffers at their captured addresses.
    buffers = dict(model.named_buffers())
    for name, saved in state["buffers"]:
        buffers[name].copy_(saved)
    assert model.body.weight.data_ptr() == model.body.packed.data_ptr()
    assert torch.equal(model.body.weight.detach().flatten(), original)
