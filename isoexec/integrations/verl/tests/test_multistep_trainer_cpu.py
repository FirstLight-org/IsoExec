"""CPU checks for the N-step IsoExec verl trainer: optimizer receipts per step, config switch, validator."""

import pytest
from omegaconf import OmegaConf

from isoexec.checks import Refusal
from isoexec.integrations.verl import config as iso_config


def _base_config(**isoexec):
    return OmegaConf.create({
        "model_engine": "megatron",
        "isoexec": {"enable": True, **isoexec},
        "trainer": {"val_before_train": True, "v1": {"trainer_mode": "sync"}},
        "data": {"train_batch_size": 64},
        "actor_rollout_ref": {"model": {}, "actor": {"ppo_mini_batch_size": 64, "ppo_epochs": 1},
                              "rollout": {"engine_kwargs": {"vllm": {}}}},
    })


def test_checkpoint_resolution_shared_by_both_workers(tmp_path, monkeypatch):
    from isoexec.integrations.verl import collector, model

    config = tmp_path / "config.json"
    config.write_text('{"model_type":"qwen3_5","hidden_size":128}')
    path = str(tmp_path)
    store = collector.EvidenceCollector(model.resolve_model(path))
    monkeypatch.setattr(collector, "collect", lambda method, *args: getattr(store, method)(*args))
    config.unlink()
    for _ in range(2):
        source, raw = model.worker_source(path)
        assert source.package == "isoexec.models.qwen3_5" and raw["hidden_size"] == 128
    with pytest.raises(ValueError, match="checkpoint"):
        model.worker_source("different")
    config.write_text('{"model_type":"unknown"}')
    with pytest.raises(ValueError, match="unknown"):
        model.resolve_model(path)


def test_full_comparison_is_independent_of_training_budget(monkeypatch, capsys):
    monkeypatch.setenv("ISOEXEC_VERL_FULL_ROWS", "1")
    config = _base_config()
    config.trainer.total_training_steps = 2
    iso_config.apply(config)
    assert config.trainer.v1.trainer_mode == iso_config.TRAINER_MODE
    assert config.trainer.val_before_train is True
    assert config.ray_kwargs.ray_init.runtime_env.env_vars.ISOEXEC_VERL_FULL_ROWS == "1"
    assert "comparison=full-vocabulary" in capsys.readouterr().out
    assert iso_config.apply(config) == []


def test_explicit_ray_environment_overrides_driver(monkeypatch):
    monkeypatch.setenv("ISOEXEC_VERL_FULL_ROWS", "1")
    config = _base_config()
    key = "ray_kwargs.ray_init.runtime_env.env_vars.ISOEXEC_VERL_FULL_ROWS"
    OmegaConf.update(config, key, "0", force_add=True)
    iso_config.apply(config)
    assert OmegaConf.select(config, key) == "0"


def test_conflicting_rollout_is_not_overwritten():
    config = _base_config()
    config.actor_rollout_ref.rollout.name = "sglang"
    with pytest.raises(ValueError, match="rollout.name=vllm"):
        iso_config.apply(config)
    assert config.actor_rollout_ref.rollout.name == "sglang"
    assert config.trainer.v1.trainer_mode == "sync"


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


def test_one_step_keeps_validation_and_sampled_scoring(monkeypatch):
    monkeypatch.delenv("ISOEXEC_VERL_FULL_ROWS", raising=False)
    config = _base_config()
    config.trainer.total_training_steps = 1
    iso_config.apply(config)
    assert config.trainer.v1.trainer_mode == iso_config.TRAINER_MODE
    assert config.trainer.val_before_train is True
    assert config.ray_kwargs.ray_init.runtime_env.env_vars.ISOEXEC_VERL_FULL_ROWS == "0"


def test_qualification_requires_explicit_trainer_selection(monkeypatch):
    monkeypatch.setenv("ISOEXEC_VERL_FULL_ROWS", "0")
    config = _base_config()
    config.trainer.total_training_steps = 1
    config.trainer.v1.trainer_mode = iso_config.QUALIFICATION_MODE
    iso_config.apply(config)
    assert config.trainer.v1.trainer_mode == iso_config.QUALIFICATION_MODE
    assert "isoexec.integrations.verl.qualification" in config.actor_rollout_ref.model.external_lib
    assert iso_config.apply(config) == []
    assert config.ray_kwargs.ray_init.runtime_env.env_vars.ISOEXEC_VERL_FULL_ROWS == "1"


@pytest.mark.parametrize("steps", [None, 2, 50])
def test_normal_training_preserves_the_step_budget_and_validation(steps):
    config = _base_config()
    config.trainer.total_training_steps = steps
    config.trainer.total_epochs = 3
    iso_config.apply(config)
    assert config.trainer.v1.trainer_mode == iso_config.TRAINER_MODE
    assert config.trainer.total_training_steps == steps
    assert config.trainer.total_epochs == 3
    assert config.trainer.val_before_train is True
    assert iso_config.apply(config) == []


@pytest.mark.parametrize("mini,epochs", [(32, 1), (48, 1), (64, 2)])
def test_one_training_step_with_multiple_actor_updates_uses_regular_training(mini, epochs):
    config = _base_config()
    config.trainer.total_training_steps = 1
    config.actor_rollout_ref.actor.ppo_mini_batch_size = mini
    config.actor_rollout_ref.actor.ppo_epochs = epochs
    iso_config.apply(config)
    assert config.trainer.v1.trainer_mode == iso_config.TRAINER_MODE
    assert config.trainer.val_before_train is True
    assert config.actor_rollout_ref.actor.ppo_mini_batch_size == mini
    assert config.actor_rollout_ref.actor.ppo_epochs == epochs
    assert iso_config.apply(config) == []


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
    from isoexec.integrations.verl.trainer import validate_trainer_config

    validate_trainer_config(_trainer_config())
    with pytest.raises(ValueError):
        validate_trainer_config(_trainer_config(trainer={"save_freq": 10}))
    validate_trainer_config(_trainer_config(actor_rollout_ref={"actor": {"ppo_mini_batch_size": 48}}))


@pytest.mark.usefixtures("verl")
@pytest.mark.parametrize("key", ["ppo_mini_batch_size", "ppo_epochs"])
@pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
def test_invalid_ppo_sizes_rejected_before_training(key, invalid):
    from isoexec.integrations.verl.trainer import validate_trainer_config

    with pytest.raises(ValueError, match=key):
        validate_trainer_config(_trainer_config(actor_rollout_ref={"actor": {key: invalid}}))


@pytest.mark.usefixtures("verl")
def test_mismatch_policy_defaults_to_refuse_and_admits_record():
    from isoexec.integrations.verl.trainer import mismatch_policy, validate_trainer_config

    assert mismatch_policy(_trainer_config()) == "refuse"
    recording = _trainer_config(isoexec={"on_mismatch": "record"})
    validate_trainer_config(recording)
    assert mismatch_policy(recording) == "record"
    with pytest.raises(ValueError):
        validate_trainer_config(_trainer_config(isoexec={"on_mismatch": "ignore"}))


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
def test_regular_trainer_syncs_once_even_when_weights_do_not_change(monkeypatch):
    from types import SimpleNamespace
    from typing import Any

    from isoexec.integrations.verl import trainer
    from isoexec.integrations.verl.tests.test_verl_enable_flag_cpu import _compose

    cfg = _compose("model_engine=megatron", "isoexec.enable=true", "trainer.n_gpus_per_node=2",
                   "trainer.total_training_steps=2", "algorithm.adv_estimator=grpo", "data.train_batch_size=4",
                   "actor_rollout_ref.rollout.n=2", "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
                   "actor_rollout_ref.actor.use_dynamic_bsz=true", "actor_rollout_ref.actor.ppo_epochs=2",
                   "actor_rollout_ref.actor.ppo_mini_batch_size=2")
    iso_config.apply(cfg)
    monkeypatch.setattr(trainer, "resolve_model", lambda path: {})
    monkeypatch.setattr(trainer, "start_collector", lambda model: None)
    monkeypatch.setattr(trainer, "collect", lambda method, *args: None)
    policy: Any = trainer.IsoExecPPOTrainerSync(config=cfg)
    policy.global_steps, policy.timing_raw = 1, {}
    syncs = []
    policy.checkpoint_manager = SimpleNamespace(update_weights=syncs.append)
    policy._isoexec_summary = {"w0_sync": {"parameter_sha256": {"worker": "before"}}, "w0_compare": {"rows": 8}}
    monkeypatch.setattr(trainer, "verify_acks", lambda *_: {"parameter_sha256": {"worker": "before"}})
    policy.on_step_end()
    assert syncs == [1] and policy._isoexec_version == 1
    assert policy._isoexec_summary["step_complete"]["weight_version"] == 1
