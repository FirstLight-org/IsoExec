"""CPU checks for the N-step IsoExec verl trainer: optimizer receipts per step, config switch, validator."""

import pytest
from omegaconf import OmegaConf

from isoexec.checks import Refusal
from isoexec.integrations.verl import config as iso_config


@pytest.fixture
def receipts():
    return []


def _write(events, rank, steps, *, changed=True):
    events.extend({"event": "optimizer_step", "step": step, "rank": rank, "grad_norm": 0.5,
                   "changed": changed} for step in steps)


@pytest.mark.usefixtures("verl")
def test_two_updates_per_step_are_counted_per_window(receipts):
    from isoexec.integrations.verl.trainer import verify_optimizer_steps

    for rank in range(4):
        _write(receipts, rank, [1, 2, 3, 4])
    assert verify_optimizer_steps(receipts, 4, 1, 2)["updates"] == 2
    assert verify_optimizer_steps(receipts, 4, 3, 4)["updates"] == 2
    with pytest.raises(Refusal):
        verify_optimizer_steps(receipts, 4, 5, 6)


@pytest.mark.usefixtures("verl")
def test_a_missing_rank_update_is_refused(receipts):
    from isoexec.integrations.verl.trainer import verify_optimizer_steps

    for rank in range(3):
        _write(receipts, rank, [1, 2])
    _write(receipts, 3, [1])
    with pytest.raises(Refusal):
        verify_optimizer_steps(receipts, 4, 1, 2)


@pytest.mark.usefixtures("verl")
def test_a_duplicate_receipt_cannot_replace_a_missing_minibatch(receipts):
    from isoexec.integrations.verl.trainer import verify_optimizer_steps

    _write(receipts, 0, [1, 1])
    with pytest.raises(Refusal, match="expected updates"):
        verify_optimizer_steps(receipts, 1, 1, 2)


@pytest.mark.usefixtures("verl")
def test_an_unchanged_minibatch_still_requires_a_change_over_the_step(receipts):
    from isoexec.integrations.verl.trainer import verify_optimizer_steps

    _write(receipts, 0, [1], changed=False)
    _write(receipts, 0, [2])
    assert verify_optimizer_steps(receipts, 1, 1, 2)["updates"] == 2
    with pytest.raises(Refusal, match="no parameter change"):
        verify_optimizer_steps(receipts, 1, 1, 1)


def _base_config(**isoexec):
    return OmegaConf.create({
        "model_engine": "megatron",
        "isoexec": {"enable": True, **isoexec},
        "trainer": {"val_before_train": True, "v1": {"trainer_mode": "sync"}},
        "data": {"train_batch_size": 64},
        "actor_rollout_ref": {"model": {}, "actor": {"ppo_mini_batch_size": 64, "ppo_epochs": 1},
                              "rollout": {"engine_kwargs": {"vllm": {}}}},
    })


def test_collector_isolates_replicas_and_retires_completed_updates():
    from isoexec.integrations.verl.collector import EvidenceCollector

    collector = EvidenceCollector()
    for version in (0, 1):
        for rank in (0, 1):
            collector.acknowledge(dict(version=version, replica_rank=rank, dp_rank=0, rank=0))
    collector.receipt({"event": "optimizer_step", "step": 1})
    assert [ack["replica_rank"] for ack in collector.get_acks(0, 1)] == [1]
    assert collector.updates() == [{"event": "optimizer_step", "step": 1}]
    collector.receipt(dict(event="step_complete", weight_version=1, updates=1))
    assert not collector.get_acks(0) and not collector.updates()
    assert len(collector.get_acks(1)) == 2


def test_multi_step_switch_keeps_validation_and_selects_the_multistep_trainer():
    config = _base_config(multi_step=True)
    iso_config.apply(config)
    assert config.trainer.v1.trainer_mode == iso_config.MULTI_STEP_TRAINER_MODE
    assert config.trainer.val_before_train is True
    assert OmegaConf.select(config, "ray_kwargs.ray_init.runtime_env.env_vars.ISOEXEC_VERL_FULL_ROWS") is None


def test_explicit_single_step_selects_one_update_qualification():
    config = _base_config()
    config.trainer.total_training_steps = 1
    iso_config.apply(config)
    assert config.trainer.v1.trainer_mode == iso_config.TRAINER_MODE
    assert config.trainer.val_before_train is False
    assert config.ray_kwargs.ray_init.runtime_env.env_vars.ISOEXEC_VERL_FULL_ROWS == "1"


@pytest.mark.parametrize("steps", [None, 2, 50])
def test_normal_training_preserves_the_step_budget_and_validation(steps):
    config = _base_config()
    config.trainer.total_training_steps = steps
    config.trainer.total_epochs = 3
    iso_config.apply(config)
    assert config.trainer.v1.trainer_mode == iso_config.MULTI_STEP_TRAINER_MODE
    assert config.trainer.total_training_steps == steps
    assert config.trainer.total_epochs == 3
    assert config.trainer.val_before_train is True
    assert iso_config.apply(config) == []


def test_explicit_mode_override_preserves_the_qualification_boundary():
    config = _base_config(multi_step=True)
    config.trainer.total_training_steps = 1
    iso_config.apply(config)
    assert config.trainer.v1.trainer_mode == iso_config.MULTI_STEP_TRAINER_MODE
    with pytest.raises(ValueError, match="one-update qualification"):
        iso_config.apply(_base_config(multi_step=False))


@pytest.mark.parametrize("mini,epochs", [(32, 1), (48, 1), (64, 2)])
def test_one_training_step_with_multiple_actor_updates_uses_regular_training(mini, epochs):
    config = _base_config()
    config.trainer.total_training_steps = 1
    config.actor_rollout_ref.actor.ppo_mini_batch_size = mini
    config.actor_rollout_ref.actor.ppo_epochs = epochs
    iso_config.apply(config)
    assert config.trainer.v1.trainer_mode == iso_config.MULTI_STEP_TRAINER_MODE
    assert config.trainer.val_before_train is True
    assert config.actor_rollout_ref.actor.ppo_mini_batch_size == mini
    assert config.actor_rollout_ref.actor.ppo_epochs == epochs
    assert iso_config.apply(config) == []
    config.isoexec.multi_step = False
    with pytest.raises(ValueError, match="one-update qualification"):
        iso_config.apply(config)


@pytest.mark.parametrize("steps", [0, -1, True, 1.5])
def test_invalid_step_budgets_are_refused(steps):
    config = _base_config()
    config.trainer.total_training_steps = steps
    with pytest.raises(ValueError, match="total_training_steps"):
        iso_config.apply(config)


def _trainer_config(**overrides):
    base = {
        "trainer": {"critic_warmup": 0, "save_freq": -1, "v1": {"sync": {"parameter_sync_step": 1}}},
        "data": {"train_batch_size": 64, "gen_batch_size": None},
        "algorithm": {"rollout_correction": {"bypass_mode": False}},
        "actor_rollout_ref": {"actor": {"ppo_mini_batch_size": 32, "ppo_epochs": 1},
                              "rollout": {"calculate_log_probs": True, "n": 5}},
    }
    return OmegaConf.merge(OmegaConf.create(base), OmegaConf.create(overrides))


@pytest.mark.usefixtures("verl")
def test_validator_admits_several_updates_per_step_and_refuses_checkpointing():
    from isoexec.integrations.verl.trainer import validate_multistep_trainer_config

    validate_multistep_trainer_config(_trainer_config())
    with pytest.raises(ValueError):
        validate_multistep_trainer_config(_trainer_config(trainer={"save_freq": 10}))
    validate_multistep_trainer_config(_trainer_config(actor_rollout_ref={"actor": {"ppo_mini_batch_size": 48}}))


@pytest.mark.usefixtures("verl")
@pytest.mark.parametrize("key", ["ppo_mini_batch_size", "ppo_epochs"])
@pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
def test_invalid_ppo_sizes_rejected_before_training(key, invalid):
    from isoexec.integrations.verl.trainer import validate_multistep_trainer_config

    with pytest.raises(ValueError, match=key):
        validate_multistep_trainer_config(_trainer_config(actor_rollout_ref={"actor": {key: invalid}}))


@pytest.mark.usefixtures("verl")
def test_mismatch_policy_defaults_to_refuse_and_admits_record():
    from isoexec.integrations.verl.trainer import mismatch_policy, validate_multistep_trainer_config

    assert mismatch_policy(_trainer_config()) == "refuse"
    recording = _trainer_config(isoexec={"on_mismatch": "record"})
    validate_multistep_trainer_config(recording)
    assert mismatch_policy(recording) == "record"
    with pytest.raises(ValueError):
        validate_multistep_trainer_config(_trainer_config(isoexec={"on_mismatch": "ignore"}))


@pytest.mark.usefixtures("verl")
def test_sampled_agreement_counts_bit_patterns():
    import torch

    from isoexec.integrations.verl.trainer import sampled_logprob_agreement

    trainer = torch.tensor([[0.0, -1.0, -2.5, -7.0]])
    engine = torch.tensor([[-0.0, -1.0, -2.0, float("nan")]])  # the last column is outside the response
    mask = torch.tensor([[1, 1, 1, 0]])
    agreement = sampled_logprob_agreement(trainer, engine, mask)
    assert agreement == {"tokens": 3, "samples": 1, "mismatched_tokens": 2, "max_abs_diff": 0.5}


@pytest.mark.usefixtures("verl")
@pytest.mark.parametrize("value", [float("nan"), float("-inf"), float("inf")])
@pytest.mark.parametrize("side", ["trainer", "rollout", "both"])
def test_sampled_agreement_refuses_nonfinite_values_even_with_identical_bits(value, side):
    import torch

    from isoexec.integrations.verl.trainer import sampled_logprob_agreement

    trainer = torch.tensor([[value if side != "rollout" else -1.]])
    rollout = torch.tensor([[value if side != "trainer" else -1.]])
    with pytest.raises(Refusal, match="non-finite"):
        sampled_logprob_agreement(trainer, rollout, torch.ones_like(trainer))


@pytest.mark.usefixtures("verl")
def test_sampled_agreement_refuses_empty_mask():
    import torch

    from isoexec.integrations.verl.trainer import sampled_logprob_agreement

    scores = torch.zeros((2, 3))
    with pytest.raises(Refusal, match="no response tokens"):
        sampled_logprob_agreement(scores, scores, torch.zeros_like(scores))


@pytest.mark.usefixtures("verl")
@pytest.mark.parametrize("mini, epochs, rows, padded, updates", [
    (3, 2, 8, 12, 4),  # Four prompts do not divide into groups of three.
    (3, 2, 6, 6, 2),   # Fewer trajectories than requested: count the batch that reached the actor.
    (2, 1, 8, 8, 2),
])
def test_regular_trainer_counts_balanced_minibatches_before_one_sync(
    receipts, monkeypatch, mini, epochs, rows, padded, updates,
):
    from types import SimpleNamespace
    from typing import Any

    import torch
    import transfer_queue as tq
    from tensordict import TensorDict
    from verl.utils.tensor.tensordict_utils import make_iterator

    from isoexec.integrations.verl import trainer
    from isoexec.integrations.verl.tests.test_verl_enable_flag_cpu import _compose

    cfg = _compose("model_engine=megatron", "isoexec.enable=true", "trainer.n_gpus_per_node=2",
                   "trainer.total_training_steps=2", "algorithm.adv_estimator=grpo", "data.train_batch_size=4",
                   "actor_rollout_ref.rollout.n=2", "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
                   "actor_rollout_ref.actor.use_dynamic_bsz=true", f"actor_rollout_ref.actor.ppo_epochs={epochs}",
                   f"actor_rollout_ref.actor.ppo_mini_batch_size={mini}")
    iso_config.apply(cfg)
    monkeypatch.setattr(trainer, "start_collector", lambda: None)
    monkeypatch.setattr(trainer, "collect", lambda method, *args: receipts if method == "updates" else None)
    policy: Any = trainer.IsoExecPPOTrainerSyncMultiStep(config=cfg)
    policy.global_steps, policy.timing_raw = 1, {}
    policy.tokenizer = SimpleNamespace(eos_token_id=0)
    monkeypatch.setattr(tq, "kv_batch_get", lambda **kw: [{}])
    monkeypatch.setattr(tq, "kv_batch_put", lambda **kw: None)

    def update_actor(batch):
        # Replace the worker RPC, using the actual metadata and iterator on each DP shard.
        info = batch.extra_info
        assert info["mini_batch_size"] == mini * 2
        for rank in range(2):
            shard = TensorDict({"index": torch.arange(len(batch) // 2)}, batch_size=[len(batch) // 2])
            batches = make_iterator(shard, info["mini_batch_size"] // 2, info["epochs"],
                                    seed=info["seed"] + rank, dataloader_kwargs=info["dataloader_kwargs"])
            steps = [step for step, _ in enumerate(batches, 1)]
            assert len(steps) == updates
            _write(receipts, rank, steps)
        return {"metrics": {"mfu": [0.]}}

    policy.actor_rollout_wg = SimpleNamespace(update_actor=update_actor, _dispatch_info={
        "actor": [SimpleNamespace(dp_rank=rank) for rank in range(2)]})
    syncs = []
    policy.checkpoint_manager = SimpleNamespace(update_weights=syncs.append)
    policy._isoexec_summary = {"w0_sync": {"parameter_sha256": {"worker": "before"}}, "w0_compare": {"rows": rows}}
    monkeypatch.setattr(trainer, "verify_acks", lambda *_: {"parameter_sha256": {"worker": "after"}})
    batch = tq.KVBatchMeta(keys=[f"p{i % 4}_{i // 4}_0" for i in range(rows)], partition_id="train",
                           tags=[{"seq_len": 256} for _ in range(rows)])
    batch = policy._balance_batch(batch, metrics={})
    assert len(batch) == padded and sum(tag.get("is_padding", False) for tag in batch.tags) == padded - rows
    assert sorted(trainer._rollout_keys(batch)) == sorted(f"p{i % 4}_{i // 4}_0" for i in range(rows))
    policy._update_actor(batch, metrics={})
    policy.on_step_end()
    assert syncs == [1] and policy._isoexec_version == 1
    assert policy._isoexec_summary["step_complete"]["updates"] == updates
