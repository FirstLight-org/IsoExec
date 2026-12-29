"""verl's synchronous PPO trainer with IsoExec's one-update qualification lifecycle.

verl's sync trainer synchronizes W0, generates, rescores, updates once and synchronizes W1, then
stops: it never generates or rescores with W1. This subclass keeps that native order and adds the
missing tail, plus host-side gates that read only compact receipts:

    W0 sync -> every inference worker acks -> rollout -> Megatron rescoring compares every row
    -> coverage gate -> one optimizer update -> W1 sync -> acks -> W1 rollout -> rescoring
    compares every row -> coverage gate -> stop

Selected with ``trainer.v1.trainer_mode=isoexec_qualification`` after ``actor_rollout_ref.model.external_lib``
imports this module in the task runner.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync

from isoexec.checks import Refusal

from . import full_distribution as fd
from .collector import collect
from .config import QUALIFICATION_MODE
from .trainer import IsoExecPPOTrainerSync, _validate_ppo_sizes, verify_acks


def validate_qualification(config: Any) -> None:
    """The one-update qualification lifecycle; anything else is refused before workers start."""
    trainer, actor = config.trainer, config.actor_rollout_ref.actor
    rollout = config.actor_rollout_ref.rollout
    from .rollout import refuse_engine_context_parallel

    refuse_engine_context_parallel(rollout)  # before any worker starts
    _validate_ppo_sizes(actor)
    required = {
        "trainer.total_training_steps": (trainer.total_training_steps, 1),
        "trainer.val_before_train": (bool(trainer.get("val_before_train", True)), False),
        "trainer.critic_warmup": (trainer.get("critic_warmup", 0), 0),
        "actor_rollout_ref.actor.ppo_epochs": (actor.ppo_epochs, 1),
        "actor_rollout_ref.actor.ppo_mini_batch_size": (actor.ppo_mini_batch_size, config.data.train_batch_size),
        "actor_rollout_ref.rollout.calculate_log_probs": (bool(rollout.calculate_log_probs), True),
        "algorithm.rollout_correction.bypass_mode": (
            bool((config.algorithm.get("rollout_correction") or {}).get("bypass_mode", False)), False),
        "trainer.v1.sync.parameter_sync_step": (
            int(((trainer.v1.get("sync") or {}).get("parameter_sync_step", 1))), 1),
    }
    for name, (value, expected) in required.items():
        if value != expected:
            raise ValueError(f"IsoExec qualification requires {name}={expected!r}, got {value!r}")
    if trainer.get("test_freq", -1) > 0 or trainer.get("save_freq", -1) > 0:
        raise ValueError("IsoExec qualification requires trainer.test_freq<=0 and trainer.save_freq<=0")
    if rollout.n < 1 or config.data.get("gen_batch_size") not in (None, config.data.train_batch_size):
        raise ValueError("IsoExec qualification requires gen_batch_size == train_batch_size")


def verify_optimizer(events: list[dict[str, Any]], expected_ranks: int) -> dict[str, Any]:
    ranks = {event["rank"] for event in events}
    if len(events) != expected_ranks or len(ranks) != expected_ranks or any(event["step"] != 1 for event in events):
        raise Refusal(f"optimizer: expected exactly one native update on each of {expected_ranks} ranks, "
                      f"found {len(events)} events on {len(ranks)} ranks")
    if not all(event["changed"] for event in events):
        raise Refusal("optimizer: a trainer rank's local parameters did not change across the update")
    return {"ranks": len(ranks), "grad_norm": sorted({event["grad_norm"] for event in events})}


def learning_signal(scores, advantages, response_mask, uids) -> dict[str, Any]:
    """Per-group rewards and advantage size of the batch the one optimizer update consumes.

    GRPO normalizes rewards within each prompt group, so groups with identical rewards contribute
    zero advantages; with the reference equal to the actor at step 0 the KL term is zero too.
    """
    import torch

    mask = response_mask.to(torch.bool)
    # verl's outcome reward is the sum of the token-level scores (the reward sits on the last token).
    rewards = scores.to(torch.float32).sum(dim=-1)
    valid_advantages = advantages.to(torch.float32).masked_select(mask)
    if not bool(torch.isfinite(rewards).all()) or not bool(torch.isfinite(valid_advantages).all()):
        raise Refusal("learning_signal: non-finite rewards or advantages before the optimizer update")
    groups: dict[str, list[float]] = defaultdict(list)
    for uid, reward in zip(uids, rewards.tolist(), strict=True):
        groups[str(uid)].append(reward)
    return {
        "samples": int(rewards.numel()), "groups": len(groups), "group_rewards": dict(groups),
        "groups_with_reward_spread": sum(len(set(values)) > 1 for values in groups.values()),
        "reward_mean": float(rewards.mean()) if rewards.numel() else 0.0,
        "advantage_abs_max": float(valid_advantages.abs().max()) if valid_advantages.numel() else 0.0,
    }


def batch_learning_signal(padded) -> dict[str, Any]:
    """learning_signal over a padded TensorDict read back from TransferQueue."""
    # Read uid as verl's own _compute_advantage does: pop returns the NonTensorStack; indexing returns
    # its raw LinkedList, which has no tolist().
    uids = padded.pop("uid").tolist()
    return learning_signal(padded["rm_scores"], padded["advantages"], padded["response_mask"], uids)


@register_trainer(QUALIFICATION_MODE)
class QualificationTrainer(IsoExecPPOTrainerSync):
    """Native sync GRPO plus the W1 rollout, rescoring and receipt gates."""

    def __init__(self, config):
        validate_qualification(config)
        if not fd.full_rows_enabled():
            raise Refusal(f"IsoExec qualification requires {fd.FULL_ROWS_ENV}=1 in the Ray job environment")
        super().__init__(config)

    def _compute_advantage(self, batch, metrics):
        import transfer_queue as tq
        from verl import DataProto

        batch = super()._compute_advantage(batch, metrics)
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id,
                               select_fields=["uid", "response_mask", "rm_scores", "advantages"])
        signal = batch_learning_signal(DataProto(batch=data.to_padded_tensor()).batch)
        self._isoexec_record("learning_signal", signal)
        metrics["isoexec/groups_with_reward_spread"] = signal["groups_with_reward_spread"]
        if signal["advantage_abs_max"] == 0.0:
            raise Refusal("learning_signal: all advantages selected by response_mask are zero; this qualification "
                          f"requires a nonzero GRPO advantage before its single update ({signal})")
        return batch

    def on_step_end(self):
        world = self._isoexec_expected_workers()
        optimizer = verify_optimizer(collect("updates"), world)
        self._isoexec_record("optimizer", optimizer)
        PPOTrainerSync.on_step_end(self)  # Keep W0 receipts for the W1 comparison.
        self._isoexec_version = 1
        w1 = verify_acks(1, world)
        w0 = self._isoexec_summary["w0_sync"]
        unchanged = [name for name, digest in w1["parameter_sha256"].items() if w0["parameter_sha256"].get(name) == digest]
        if unchanged:
            raise Refusal(f"weight_sync: inference workers {unchanged} hold the same parameters at W0 and W1")
        self._isoexec_record("w1_sync", w1)
        probe_metrics: dict[str, Any] = {}
        self._isoexec_w1_rollout(probe_metrics)
        metrics = {
            "isoexec/optimizer_updates": 1,
            "isoexec/grad_norm": optimizer["grad_norm"][0],
            "isoexec/w0_rows_compared": self._isoexec_summary["w0_compare"]["rows"],
            "isoexec/w1_rows_compared": self._isoexec_summary["w1_compare"]["rows"],
            "isoexec/inference_workers_acked": world,
            **{key: value for key, value in probe_metrics.items() if key.startswith("isoexec/")},
        }
        self._pending_sync_metrics = {**(getattr(self, "_pending_sync_metrics", None) or {}), **metrics}
        self._isoexec_record("complete", {"passed": True, "metrics": metrics})

    def _isoexec_w1_rollout(self, metrics: dict[str, Any]) -> None:
        """Generate once with W1 and rescore it without another training step."""
        import transfer_queue as tq

        # The sync StreamingDataloader dispatches fresh prompts on demand. Its step k
        # consumes weights k-1. Keep the trainer at its one completed optimizer step.
        partition = "train"
        batch, _, _ = self._sample_replay(
            global_steps=self.global_steps + 1, partition_id=partition, batch_size=self.config.data.train_batch_size,
        )
        try:
            # The regular sample already closed the rollout profiler for this step.
            self.checkpoint_manager.sleep_replicas()
            batch.extra_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
            # Current veRL balances inside _compute_old_log_prob; older releases balance once per step.
            balance = getattr(self, "_balance_batch", None)
            if balance is not None:
                batch = balance(batch, metrics=metrics)
            self._compute_old_log_prob(batch, metrics)
        finally:
            tq.kv_clear(keys=batch.keys, partition_id=partition)
