"""Native veRL sync training with IsoExec scoring and weight-sync checks."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync

from isoexec.checks import Refusal

from . import full_distribution as fd
from .collector import collect, log_receipt, start_collector
from .config import TRAINER_MODE
from .model import resolve_model


def _validate_ppo_sizes(actor: Any) -> None:
    for name in ("ppo_mini_batch_size", "ppo_epochs"):
        value = getattr(actor, name)
        if type(value) is not int or value < 1:
            raise ValueError(f"actor_rollout_ref.actor.{name} must be a positive integer, got {value!r}")


def validate_trainer_config(config: Any) -> None:
    """Check the supported sync GRPO contract independently of the training budget."""
    trainer, actor = config.trainer, config.actor_rollout_ref.actor
    rollout = config.actor_rollout_ref.rollout
    from .rollout import refuse_engine_context_parallel

    refuse_engine_context_parallel(rollout)  # before any worker starts
    required = {
        "trainer.critic_warmup": (trainer.get("critic_warmup", 0), 0),
        "actor_rollout_ref.rollout.calculate_log_probs": (bool(rollout.calculate_log_probs), True),
        "algorithm.rollout_correction.bypass_mode": (
            bool((config.algorithm.get("rollout_correction") or {}).get("bypass_mode", False)), False),
        "trainer.v1.sync.parameter_sync_step": (
            int(((trainer.v1.get("sync") or {}).get("parameter_sync_step", 1))), 1),
    }
    for name, (value, expected) in required.items():
        if value != expected:
            raise ValueError(f"IsoExec training requires {name}={expected!r}, got {value!r}")
    if trainer.get("save_freq", -1) > 0:
        raise ValueError("IsoExec training requires trainer.save_freq<=0 (checkpointing is not supported)")
    _validate_ppo_sizes(actor)
    if rollout.n < 1 or config.data.get("gen_batch_size") not in (None, config.data.train_batch_size):
        raise ValueError("IsoExec training requires gen_batch_size == train_batch_size")
    mismatch_policy(config)


#: ``isoexec.on_mismatch``: what a trainer/engine sampled-logprob bit difference does. ``refuse`` (default)
#: stops the run, as qualification requires. ``record`` logs the agreement metrics and continues, for
#: measurement runs that report the bitwise-equal token fraction (e.g. a configuration under evaluation).
MISMATCH_POLICIES = ("refuse", "record")


def mismatch_policy(config: Any) -> str:
    from omegaconf import OmegaConf

    policy = OmegaConf.select(config, "isoexec.on_mismatch", default="refuse")
    if policy not in MISMATCH_POLICIES:
        raise ValueError(f"isoexec.on_mismatch must be one of {MISMATCH_POLICIES}, got {policy!r}")
    return policy


def sampled_logprob_agreement(old_log_probs, rollout_log_probs, response_mask) -> dict[str, Any]:
    """Bitwise agreement of trainer and engine sampled-token logprobs over the response mask."""
    import torch

    mask = response_mask.to(torch.bool)
    if not bool(mask.any()):
        raise Refusal("sampled_logprobs: no response tokens to compare")
    trainer = old_log_probs.to(torch.float32)[mask].contiguous()
    engine = rollout_log_probs.to(torch.float32)[mask].contiguous()
    if trainer.shape != engine.shape:
        raise Refusal(f"sampled_logprobs.shape: trainer {tuple(trainer.shape)} engine {tuple(engine.shape)}")
    if not bool(torch.isfinite(trainer).all()) or not bool(torch.isfinite(engine).all()):
        raise Refusal("sampled_logprobs: non-finite trainer or rollout response logprob")
    differ = trainer.view(torch.int32) != engine.view(torch.int32)
    return {"tokens": int(mask.sum()), "samples": int(mask.shape[0]), "mismatched_tokens": int(differ.sum()),
            "max_abs_diff": float((trainer - engine).abs().max())}


def verify_acks(version: int, expected: int, trainer_ranks: int | None = None) -> dict[str, Any]:
    """Every one of the ``expected`` engine workers acknowledged ``version``, and they and the ``trainer_ranks``
    training workers (default: as many as engine workers, the colocated layout) bound one attention schedule."""
    acks = collect("get_acks", version)
    identities = {(ack["replica_rank"], ack["dp_rank"], ack["rank"]) for ack in acks}
    if len(acks) != expected or len(identities) != expected or any(ack["version"] != version for ack in acks):
        raise Refusal(f"weight_sync.acks: version {version} has {len(acks)} worker acks, expected {expected}")
    # The parties that compute bound one attention schedule (the optional target batch among its inputs): every
    # training worker's record against every engine worker's. This process (verl's task runner) computes no
    # attention, so its own environment is not compared. A party launched with another declaration computes
    # other bits and is refused here, at version 0 before the first rollout and again at every later version.
    from .schedule import require_same_schedules

    require_same_schedules(collect("get_schedules"), acks, expected if trainer_ranks is None else trainer_ranks)
    fields = ("pid", "version", "tp_rank", "pp_rank", "dp_rank", "pcp_rank", "dcp_rank")
    return {"workers": len(acks), "runner_classes": sorted({ack["runner_class"] for ack in acks}),
            "acks": [{key: ack[key] for key in fields} for ack in acks],
            "parameter_sha256": {f"r{a['replica_rank']}d{a['dp_rank']}k{a['rank']}": a["parameter_sha256"] for a in acks}}


def verify_coverage(root: Path, version: int, comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    """Every published row of ``version`` was compared once per vocabulary slice, and every slice set
    covers the engine vocabulary exactly. Returns compact counts; refuses any gap or mismatch."""
    published: dict[str, dict[str, Any]] = {}
    directory = root / "rows" / f"v{version}"
    for sidecar in sorted(directory.glob("*.json")) if directory.exists() else []:
        record = json.loads(sidecar.read_text())
        published[record["key"]] = record
    if not published:
        raise Refusal(f"full_distribution.coverage: no rows were published at version {version}")
    columns: dict[tuple[str, int, int], list[int]] = defaultdict(list)
    vocab: dict[str, int] = {}
    for event in comparisons:
        if event["version"] != version:
            raise Refusal(f"full_distribution.coverage: unexpected comparison version {event['version']}, expected {version}")
        if event["first_bad_row"] is not None:
            raise Refusal(f"full_distribution.bits: rank {event['rank']} recorded a mismatch at version {version}")
        start, end = event["vocab_slice"]
        columns[(event["key"], start, end)].extend(event["response_columns"])
        vocab[event["key"]] = event["engine_vocab"]
    compared_keys = {key for key, _, _ in columns}
    if compared_keys != set(published):
        missing, extra = sorted(set(published) - compared_keys), sorted(compared_keys - set(published))
        raise Refusal(f"full_distribution.coverage: version {version} missing {len(missing)} samples, "
                      f"unexpected {len(extra)}: {missing[:3]} {extra[:3]}")
    rows = samples = 0
    for key, record in published.items():
        slices = sorted((start, end) for k, start, end in columns if k == key)
        width = record["shape"][1]
        if vocab[key] != width or slices[0][0] != 0 or slices[-1][1] != width or any(
                previous[1] != current[0] for previous, current in zip(slices, slices[1:])):
            raise Refusal(f"full_distribution.coverage: sample {key} vocabulary slices {slices} do not tile [0, {width})")
        # Identical prompt+completion requests share one key; each must be compared once per slice.
        request_ids = record.get("request_ids", [])
        if not request_ids or len(request_ids) != len(set(request_ids)):
            raise Refusal(f"full_distribution.coverage: sample {key} has invalid request_ids {request_ids!r}")
        count = len(request_ids)
        expected = Counter({column: count for column in range(record["response_len"])})
        for start, end in slices:
            got = Counter(columns[(key, start, end)])
            if got != expected:
                raise Refusal(f"full_distribution.coverage: sample {key} slice [{start}, {end}) compared "
                              f"{sum(got.values())} rows; expected each of {record['response_len']} response rows "
                              f"exactly {count} time(s)")
        samples += count
        rows += record["response_len"] * count
    return {"samples": samples, "rows": rows, "vocab": sorted({r["shape"][1] for r in published.values()})}


def _rollout_keys(batch) -> list[str]:
    """Exclude verl's synthetic padding from rollout counts and reward statistics."""
    return [key for key, tag in zip(batch.keys, batch.tags, strict=True) if not tag.get("is_padding", False)]


@register_trainer(TRAINER_MODE)
class IsoExecPPOTrainerSync(PPOTrainerSync):
    """Leave sampling, advantages and optimizer scheduling to veRL."""

    def __init__(self, config):
        from omegaconf import open_dict

        validate_trainer_config(config)
        model = resolve_model(config.actor_rollout_ref.model.path)
        # verl chose this class by name; its sync branches (replay buffer, dataloader refill, weight-sync
        # cadence) test trainer_mode == "sync". Present that mode so the native sync paths apply unchanged.
        with open_dict(config):
            config.trainer.v1.trainer_mode = "sync"
        self._collector = start_collector(model)
        super().__init__(config=config)
        if self.trainer_mode != "sync":
            raise RuntimeError("IsoExec trainer requires verl's native sync trainer mode")
        self._isoexec_version = 0
        self._isoexec_summary: dict[str, Any] = {}

    def _isoexec_expected_workers(self) -> int:
        from .rollout import expected_workers
        from verl.workers.config import RolloutConfig  # noqa: F401  (validated config type)
        from ._compat import verl_module

        omega_conf_to_dataclass = verl_module("config").omega_conf_to_dataclass

        rollout = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout)
        per_replica = expected_workers(rollout)
        world = self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes
        if world % per_replica:
            raise Refusal(f"rollout replica size {per_replica} does not divide the trainer world {world}")
        return world

    def _isoexec_record(self, name: str, payload: dict[str, Any]) -> None:
        self._isoexec_summary[name] = payload
        event = {"event": name, **payload}
        if name == "step_complete":
            collect("receipt", event)
        log_receipt({key: value for key, value in event.items() if key not in ("parameter_sha256", "group_rewards")})

    def on_init_end(self):
        super().on_init_end()
        self._isoexec_record("w0_sync", verify_acks(0, self._isoexec_expected_workers()))

    def _compute_old_log_prob(self, batch, metrics):
        batch.extra_info["isoexec_weight_version"] = self._isoexec_version
        batch = super()._compute_old_log_prob(batch, metrics)
        version = self._isoexec_version
        if fd.full_rows_enabled():
            coverage = collect("finish_rows", version)
            self._isoexec_record(f"w{version}_compare", coverage)
            metrics[f"isoexec/w{version}_rows_compared"] = coverage["rows"]
            metrics[f"isoexec/w{version}_samples_compared"] = coverage["samples"]
            return batch
        import transfer_queue as tq
        from verl import DataProto

        data = tq.kv_batch_get(keys=_rollout_keys(batch), partition_id=batch.partition_id,
                               select_fields=["old_log_probs", "rollout_log_probs", "response_mask"])
        padded = DataProto(batch=data.to_padded_tensor()).batch
        agreement = sampled_logprob_agreement(padded["old_log_probs"], padded["rollout_log_probs"],
                                              padded["response_mask"])
        self._isoexec_record(f"w{self._isoexec_version}_compare", {**agreement, "rows": agreement["tokens"]})
        metrics["isoexec/sampled_tokens_compared"] = agreement["tokens"]
        metrics["isoexec/sampled_tokens_mismatched"] = agreement["mismatched_tokens"]
        metrics["isoexec/sampled_tokens_max_abs_diff"] = agreement["max_abs_diff"]
        if agreement["mismatched_tokens"]:
            if mismatch_policy(self.config) == "refuse":
                raise Refusal(f"sampled_logprobs.bits: weight version {self._isoexec_version}: {agreement}")
            print(f"[ISOEXEC-VERL] isoexec.on_mismatch=record: weight version {self._isoexec_version}: {agreement}",
                  flush=True)
        return batch

    def on_step_end(self):
        world = self._isoexec_expected_workers()
        previous = self._isoexec_version
        super().on_step_end()
        self._isoexec_version = previous + 1
        acks = verify_acks(self._isoexec_version, world)
        self._isoexec_record(f"w{self._isoexec_version}_sync", acks)
        compare = self._isoexec_summary.pop(f"w{previous}_compare")
        self._isoexec_summary.pop(f"w{previous}_sync", None)
        self._pending_sync_metrics = {
            **(getattr(self, "_pending_sync_metrics", None) or {}),
            "isoexec/weight_version": self._isoexec_version,
            "isoexec/rows_compared": compare["rows"],
            "isoexec/samples_compared": compare.get("samples", 0),
            "isoexec/inference_workers_acked": world,
        }
        self._isoexec_record("step_complete", {"weight_version": self._isoexec_version})

    def on_validate_begin(self):
        if fd.full_rows_enabled():
            collect("suspend", True, self._isoexec_version)
        super().on_validate_begin()

    def on_validate_end(self):
        super().on_validate_end()
        if fd.full_rows_enabled() and collect("suspend", False, self._isoexec_version):
            raise Refusal(f"full_distribution: validation at weight version {self._isoexec_version} published rows")
