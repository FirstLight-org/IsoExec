"""Native actor hooks with CPU tensors and host scheduling/RPC boundaries replaced."""

import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


def _module(monkeypatch, name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def actor_module(monkeypatch):
    _module(monkeypatch, "slime.backends.megatron_utils.actor", MegatronTrainRayActor=object)
    path = Path(__file__).parents[1] / "actor.py"
    spec = importlib.util.spec_from_file_location("isoexec.integrations.slime._actor_cpu_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("verify", [False, True])
def test_drop_weight_is_absent_from_every_pass(actor_module, verify):
    source = SimpleNamespace(iter_full=lambda: iter([("first", 1), ("second", 2)]))
    actual = list(actor_module.GateStream(source, verify=verify, fault="drop_weight").iter_full())
    assert actual == [("second", 2)] * (2 if verify else 1)


def test_stop_mid_round_stops_before_second_parameter(actor_module):
    source = SimpleNamespace(iter_full=lambda: iter([("first", 1), ("second", 2)]))
    stream = actor_module.GateStream(source, verify=True, fault="stop_mid_round").iter_full()
    assert next(stream) == ("first", 1)
    with pytest.raises(RuntimeError, match="stopped mid-round"):
        next(stream)


@pytest.mark.parametrize("rank", [0, 1])
def test_all_trainer_ranks_read_source_metadata_at_creation(actor_module, monkeypatch, rank):
    reads = []

    class Source:
        def __init__(self, *args):
            pass

        @property
        def metadata(self):
            reads.append(rank)
            return [("body.weight", torch.bfloat16, (2, 2))]

    _module(monkeypatch, "isoexec.runtimes.megatron.weight_source", MegatronWeightSource=Source)
    _module(monkeypatch, "slime.backends.megatron_utils.update_weight", create_weight_updater=lambda *a, **k: k)
    actor = actor_module.IsoExecMegatronTrainRayActor()
    actor.args = SimpleNamespace(isoexec={"verify_weights": True, "fault": None})
    actor.model, actor.hf_config = [], object()
    actor.create_weight_updater()
    assert reads == [rank]
    assert actor._weight_metadata == [("body.weight", torch.bfloat16, (2, 2))]


@pytest.fixture
def megatron_module(monkeypatch):
    _module(monkeypatch, "isoexec.runtimes.megatron.model", MegatronModel=torch.nn.Module)
    _module(monkeypatch, "slime.utils.distributed_utils", get_gloo_group=lambda: "gloo")
    path = Path(__file__).parents[1] / "megatron.py"
    spec = importlib.util.spec_from_file_location("isoexec.integrations.slime._megatron_cpu_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stateless_adam_requires_adam_and_no_save_optim(megatron_module):
    args = SimpleNamespace(use_stateless_adam=False, optimizer="sgd", no_save_optim=False)
    assert megatron_module._optimizer_builder(args) is None
    args.use_stateless_adam = True
    with pytest.raises(ValueError, match="--optimizer adam"):
        megatron_module.initialize_model_and_optimizer(args, "actor")
    args.optimizer = "adam"
    with pytest.raises(ValueError, match="--no-save-optim"):
        megatron_module.initialize_model_and_optimizer(args, "actor")


@pytest.mark.parametrize("fail", [False, True])
def test_stateless_adam_wraps_only_optimizer_construction(megatron_module, monkeypatch, fail):
    # Megatron builds its hybrid optimizer from both Adam and CPUAdam.
    adam, cpu_adam, stateless = object(), object(), object()
    host = SimpleNamespace(Adam=adam, CPUAdam=cpu_adam)
    disabled = []
    options = dict(config=object(), model_chunks=[object()], config_overrides={"fp32": {}},
                   use_gloo_process_groups=False, pg_collection=object())

    @contextmanager
    def patch_adam(cls):
        host.Adam = host.CPUAdam = cls
        try:
            yield
        finally:
            host.Adam, host.CPUAdam = adam, cpu_adam

    def build(**kwargs):
        assert kwargs == options and not torch.is_grad_enabled()
        if fail:
            raise RuntimeError("construction failed")
        return host.Adam, host.CPUAdam

    _module(monkeypatch, "slime.backends.megatron_utils.model", _patch_megatron_adam=patch_adam,
            _disable_distributed_optimizer_state_initialization=disabled.append)
    _module(monkeypatch, "slime.backends.megatron_utils.stateless_adam", StatelessAdam=stateless)
    _module(monkeypatch, "megatron.core.optimizer", get_megatron_optimizer=build)
    args = SimpleNamespace(use_stateless_adam=True, optimizer="adam", no_save_optim=True)
    builder = megatron_module._optimizer_builder(args)
    with torch.enable_grad():
        if fail:
            with pytest.raises(RuntimeError, match="construction failed"):
                builder(**options)
            assert not disabled
        else:
            result = builder(**options)
            assert result == (stateless, stateless) and disabled == [result]
        assert torch.is_grad_enabled()
    assert (host.Adam, host.CPUAdam) == (adam, cpu_adam)


@pytest.mark.parametrize("remote_nonfinite", [0, 1])
def test_gradient_check_allows_zero_local_gradients_but_refuses_bad_peer(megatron_module, monkeypatch, remote_nonfinite):
    model = [SimpleNamespace(buffers=[SimpleNamespace(grad_data=torch.zeros(4))], expert_parallel_buffers=[])]

    def reduce(counts, group):
        assert group == "gloo"
        counts += torch.tensor([0, remote_nonfinite, 2])

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    if remote_nonfinite:
        with pytest.raises(RuntimeError, match="nonfinite gradients before"):
            megatron_module.gradient_receipt(model)
    else:
        receipt = megatron_module.gradient_receipt(model)
        assert receipt["nonzero"] == 0 and receipt["nonzero_all_ranks"] == 2


def test_gradient_check_counts_every_scan_chunk(megatron_module, monkeypatch):
    # A buffer longer than one scan chunk, with a value in each chunk and the bad one in the short tail.
    monkeypatch.setattr(megatron_module, "_GRAD_SCAN_ELEMENTS", 3)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda counts, group: None)
    grad = torch.tensor([0.0, 1.0, 0.0, 2.0, 0.0, 0.0, -3.0])
    model = [SimpleNamespace(buffers=[SimpleNamespace(grad_data=grad)], expert_parallel_buffers=[])]
    assert megatron_module.gradient_receipt(model)["nonzero"] == 3
    grad[6] = float("inf")
    with pytest.raises(RuntimeError, match="nonfinite gradients before"):
        megatron_module.gradient_receipt(model)


def test_reference_weights_load_in_place_and_the_updated_actor_returns(actor_module, megatron_module, monkeypatch):
    monkeypatch.setitem(sys.modules, "isoexec.integrations.slime.megatron", megatron_module)
    model = torch.nn.Linear(3, 2, dtype=torch.bfloat16)
    weights = actor_module.LiveWeights(lambda: list(model.parameters()))
    weights.backup("actor")
    weights.backup("ref")
    initial = [parameter.detach().clone() for parameter in model.parameters()]
    storage = [parameter.data_ptr() for parameter in model.parameters()]
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1)  # an optimizer step
    updated = [parameter.detach().clone() for parameter in model.parameters()]

    weights.restore("ref")
    assert all(torch.equal(parameter, value) for parameter, value in zip(model.parameters(), initial, strict=True))
    with pytest.raises(RuntimeError, match="only the actor's live Parameters are recorded"):
        weights.backup("actor")  # the live values are the reference's now
    weights.restore("actor")
    assert all(torch.equal(parameter, value) for parameter, value in zip(model.parameters(), updated, strict=True))
    # DDP buffers and the optimizer hold views of these storages.
    assert [parameter.data_ptr() for parameter in model.parameters()] == storage
    assert weights.backup_tags == ["actor", "ref"]


def test_actor_weights_dropped_by_a_sleep_are_rewritten_from_the_host_copy(actor_module, megatron_module, monkeypatch):
    monkeypatch.setitem(sys.modules, "isoexec.integrations.slime.megatron", megatron_module)
    model = torch.nn.Linear(3, 2, dtype=torch.bfloat16)
    weights = actor_module.LiveWeights(lambda: list(model.parameters()), offload_train=True)
    weights.backup("actor")
    weights.backup("ref")
    recorded = [parameter.detach().clone() for parameter in model.parameters()]
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()  # a sleep without DDP buffer backup returns unspecified bytes
    weights.live_valid = False
    with pytest.raises(RuntimeError, match="dropped by a sleep and not restored"):
        weights.restore("ref")
    weights.restore("actor")
    assert weights.live_valid
    assert all(torch.equal(parameter, value) for parameter, value in zip(model.parameters(), recorded, strict=True))
    weights.restore("ref")  # allowed again once the actor's bytes are back


def test_reference_pass_must_equal_the_actor_pass_until_the_first_update(megatron_module, monkeypatch, tmp_path):
    class Host:
        def compute_log_prob(self, data_iterator, num_microbatches, store_prefix="", use_rollout_top_p_replay=True):
            return self.passes[store_prefix]

    _module(monkeypatch, "slime.backends.megatron_utils.actor", MegatronTrainRayActor=Host)
    monkeypatch.setitem(sys.modules, "isoexec.integrations.slime.megatron", megatron_module)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda counts, group: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    spec = importlib.util.spec_from_file_location("isoexec.integrations.slime._actor_reference_cpu_test",
                                                  Path(__file__).parents[1] / "actor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    actor = module.IsoExecMegatronTrainRayActor()
    actor.args = SimpleNamespace(isoexec={"full_logprobs": False, "gate_dir": str(tmp_path)})
    actor._rollout_id, actor._successful_steps, actor._reference_log_probs = 0, 0, None
    rows = [torch.tensor([-0.5, -1.25]), torch.tensor([-2.0])]
    one_ulp = [rows[0], torch.tensor([-2.0]).view(torch.int32).add(1).view(torch.float32)]

    iterator = [SimpleNamespace(rollout_data={})]  # no engine log-probabilities: only the reference comparison

    def rollout(actor_rows):
        actor.passes = {"ref_": {"ref_log_probs": rows}, "": {"log_probs": actor_rows}}
        actor.compute_log_prob(iterator, None, store_prefix="ref_")
        actor.compute_log_prob(iterator, None)

    rollout([row.clone() for row in rows])
    assert json.loads((tmp_path / "reference_rollout0.json").read_text()) == {
        "rollout_id": 0, "log_prob_elements": 3, "different": 0}
    with pytest.raises(RuntimeError, match="1 of 3 log-prob elements differ"):
        rollout(one_ulp)
    actor._successful_steps = 2  # the actor has moved away from the reference
    rollout(one_ulp)


@pytest.mark.parametrize("gate", [False, True])
def test_engine_log_probs_are_compared_with_the_actor_pass_every_rollout(megatron_module, monkeypatch, tmp_path, gate):
    class Host:
        def compute_log_prob(self, data_iterator, num_microbatches, store_prefix="", use_rollout_top_p_replay=True):
            return self.out

    _module(monkeypatch, "slime.backends.megatron_utils.actor", MegatronTrainRayActor=Host)
    monkeypatch.setitem(sys.modules, "isoexec.integrations.slime.megatron", megatron_module)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op=None, group=None: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    spec = importlib.util.spec_from_file_location("isoexec.integrations.slime._actor_sampled_cpu_test",
                                                  Path(__file__).parents[1] / "actor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    actor = module.IsoExecMegatronTrainRayActor()
    actor.args = SimpleNamespace(isoexec={"full_logprobs": False, "gate_dir": str(tmp_path)})
    actor._rollout_id, actor._successful_steps, actor._reference_log_probs = 3, 6, None
    # With --isoexec-full-logprobs the pass itself compares full rows inside slime's schedule; only its output matters here.
    actor._log_prob_pass = lambda data_iterator, num_microbatches, store_prefix, replay: actor.out
    trainer = [torch.tensor([-0.5, -1.25]), torch.tensor([-2.0])]
    one_ulp = [trainer[0].clone(), torch.tensor([-2.0]).view(torch.int32).add(1).view(torch.float32)]
    receipt = tmp_path / "sampled_logprob_rollout3.json"

    def rollout(engine, out):
        actor.out = out
        actor.compute_log_prob([SimpleNamespace(rollout_data={"rollout_log_probs": engine})], None)
        return json.loads(receipt.read_text())

    assert rollout([row.clone() for row in trainer], {"log_probs": trainer}) == {
        "rollout_id": 3, "successful_steps_before": 6, "log_prob_elements": 3, "different": 0, "max_abs_diff": 0.0}
    # A stage without the head holds no output of the pass: it reports zero elements and still joins the sum.
    assert rollout([row.clone() for row in trainer], {})["log_prob_elements"] == 0
    # The reference pass and a rollout without engine log-probabilities are not compared.
    receipt.unlink()
    actor.out = {"ref_log_probs": trainer}
    actor.compute_log_prob([SimpleNamespace(rollout_data={"rollout_log_probs": one_ulp})], None, store_prefix="ref_")
    actor.out = {"log_probs": trainer}
    actor.compute_log_prob([SimpleNamespace(rollout_data={})], None)
    assert not receipt.exists()

    actor.args.isoexec["full_logprobs"] = gate
    if gate:
        with pytest.raises(RuntimeError, match="1 of 3 elements"):
            rollout(one_ulp, {"log_probs": trainer})
    else:
        rollout(one_ulp, {"log_probs": trainer})  # the 50-step run records the difference
    written = json.loads(receipt.read_text())
    assert written["different"] == 1 and written["max_abs_diff"] == pytest.approx(2.384185791015625e-07)
    with pytest.raises(ValueError):  # a sample the pass did not score is a layout error on every rank
        rollout([trainer[0]], {"log_probs": trainer})


@pytest.fixture
def scoring_module():
    path = Path(__file__).parents[1] / "scoring.py"
    spec = importlib.util.spec_from_file_location("isoexec.integrations.slime._scoring_cpu_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Head:
    """``LMHead.log_probs`` on CPU: the sampled entry of a float64 log-softmax, so it is told apart from slime's."""

    def __init__(self):
        self.calls = []

    def log_probs(self, logits, targets, temperature):
        self.calls.append(temperature)
        return torch.log_softmax(logits.double(), dim=-1).gather(-1, targets[:, None])[:, 0].float()


def _slime_calculate(calls):
    def calculate(logits, tokens, tp_group, with_entropy=False, chunk_size=-1, log_prob_keep_mask=None,
                  with_entropy_grad=True):
        calls.append({"requires_grad": logits.requires_grad, "grad_mode": torch.is_grad_enabled(),
                      "chunk_size": chunk_size, "with_entropy_grad": with_entropy_grad, "tp_group": tp_group})
        probabilities = torch.softmax(logits, dim=-1)
        return logits.new_full((logits.shape[0], 1), 7.0), -(probabilities * torch.log(probabilities)).sum(-1)

    return calculate


def test_log_probs_come_from_the_head_and_entropy_stays_slimes(scoring_module):
    head, calls = _Head(), []
    calculate = scoring_module.log_probs_and_entropy(head, _slime_calculate(calls))
    logits = torch.randn(5, 8, generator=torch.Generator().manual_seed(3)).requires_grad_()
    tokens = torch.tensor([1, 0, 7, 3, 3])

    log_prob, entropy = calculate(logits, tokens, "tp")
    assert entropy is None and calls == [] and head.calls == [1.0]
    assert log_prob.shape == (5, 1) and log_prob.dtype == torch.float32
    expected = torch.log_softmax(logits.detach().double(), dim=-1)[torch.arange(5), tokens].float()
    assert torch.equal(log_prob[:, 0].detach().view(torch.int32), expected.view(torch.int32))
    log_prob.sum().backward()  # the head's operation carries the gradient
    assert logits.grad is not None and torch.count_nonzero(logits.grad) > 0

    # Metric-only entropy: slime's function runs without a graph and its log-prob is not used.
    log_prob, entropy = calculate(logits, tokens, "tp", with_entropy=True, chunk_size=4, with_entropy_grad=False)
    assert calls[-1] == {"requires_grad": False, "grad_mode": False, "chunk_size": 4, "with_entropy_grad": False,
                         "tp_group": "tp"}
    assert entropy.shape == (5,) and not entropy.requires_grad and log_prob.requires_grad
    assert not torch.equal(log_prob, torch.full((5, 1), 7.0))
    # An entropy term in the loss: slime's function keeps its graph.
    _, entropy = calculate(logits, tokens, "tp", with_entropy=True)
    assert calls[-1]["requires_grad"] and calls[-1]["grad_mode"] and entropy.requires_grad


def test_log_prob_binding_refuses_what_it_cannot_score(scoring_module):
    calculate = scoring_module.log_probs_and_entropy(_Head(), _slime_calculate([]))
    logits, tokens = torch.zeros(2, 8), torch.zeros(2, dtype=torch.long)
    with pytest.raises(ValueError, match="top-p keep mask"):
        calculate(logits, tokens, None, log_prob_keep_mask=torch.ones(2, 8, dtype=torch.bool))
    empty, entropy = calculate(logits[:0], tokens[:0], None, with_entropy=True)
    assert empty.shape == (0,) and entropy.shape == (0,)
    assert calculate(logits[:0], tokens[:0], None)[1] is None
    with pytest.raises(RuntimeError, match="holds no LM head"):
        scoring_module.log_probs_and_entropy(None, _slime_calculate([]))(logits, tokens, None)


def test_bind_replaces_slimes_one_log_prob_call_with_this_stage_head(scoring_module, monkeypatch):
    from isoexec.nn import LMHead

    slime_calculate = _slime_calculate([])
    host = _module(monkeypatch, "slime.backends.megatron_utils.loss", calculate_log_probs_and_entropy=slime_calculate)
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils",
                        SimpleNamespace(loss=host, __path__=[], __name__="slime.backends.megatron_utils"))
    head = LMHead(vocab=8, hidden=4)
    stages = {"last": SimpleNamespace(graph_module=torch.nn.Sequential(torch.nn.Identity(), head)),
              "first": SimpleNamespace(graph_module=torch.nn.Sequential(torch.nn.Identity()))}
    _module(monkeypatch, "isoexec.integrations.slime.megatron", native_stage=lambda model: stages[model])

    assert scoring_module.bind("last") is True
    bound = host.calculate_log_probs_and_entropy
    assert bound is not slime_calculate and bound._isoexec_original is slime_calculate
    # Binding again keeps slime's function as the entropy source, not the previous binding.
    assert scoring_module.bind("first") is False
    assert host.calculate_log_probs_and_entropy._isoexec_original is slime_calculate
    with pytest.raises(RuntimeError, match="holds no LM head"):
        host.calculate_log_probs_and_entropy(torch.zeros(1, 8), torch.zeros(1, dtype=torch.long), None)


def test_prescore_rejects_stale_versions_on_all_ranks(monkeypatch):
    from isoexec.integrations.slime.prescore import PrescorePass, finish_pass

    mpu = SimpleNamespace()
    for axis in ("data", "pipeline_model", "context", "tensor_model"):
        setattr(mpu, f"get_{axis}_parallel_world_size", lambda: 1)
        setattr(mpu, f"get_{axis}_parallel_rank", lambda: 0)
    _module(monkeypatch, "megatron.core", mpu=mpu)
    _module(monkeypatch, "slime.utils.distributed_utils", get_gloo_group=lambda: "gloo")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "all_gather_object", lambda out, local, **kw: out.__setitem__(0, local))
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", lambda *a, **kw: None)
    state = PrescorePass(temperature=1.0, vocab=4,
                         version_failures=[{"sample": 0, "versions": ["1"], "expected": "2"}])
    with pytest.raises(RuntimeError, match="rollout weight version differs before the update"):
        finish_pass(state, step=1)


def test_attention_dp_engine_receipt_is_one_receipt_and_must_agree(actor_module):
    receipt = {"ranks": [{"rank": 0}, {"rank": 1}]}
    raw = list(json.dumps(receipt).encode())
    # One attention-DP rank answers with the bytes; two answer with one copy each.
    assert actor_module.engine_receipt(raw) == receipt
    assert actor_module.engine_receipt([raw, raw]) == receipt
    with pytest.raises(RuntimeError, match="different weight-update receipts"):
        actor_module.engine_receipt([raw, list(json.dumps({"ranks": []}).encode())])
