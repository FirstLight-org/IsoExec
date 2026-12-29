"""CPU contracts for verl full-row exchange, comparison, slot selection and lifecycle gates."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from isoexec.checks import Refusal
from isoexec.integrations.verl import full_distribution as fd
from isoexec.integrations.verl.collector import EvidenceCollector


def _rows(n: int, vocab: int, seed: int = 0) -> np.ndarray:
    logits = torch.randn(n, vocab, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return torch.log_softmax(logits, dim=-1).float().numpy().astype("<f4")


@pytest.fixture
def root(tmp_path):
    return tmp_path


def test_sample_key_separates_prompt_and_response():
    assert fd.sample_key([1, 2], [3]) != fd.sample_key([1], [2, 3])
    assert fd.sample_key([1, 2], [3]) == fd.sample_key([1, 2], [3])


def test_rows_round_trip_by_token_identity_and_version(root):
    rows = _rows(3, 64)
    ref = fd.write_rows(root, version=0, prompt_ids=[5, 6], response_ids=[7, 8, 9], rows=rows, request_id="r0")
    assert ref["shape"] == [3, 64] and ref["prompt_len"] == 2
    loaded = fd.read_rows(root, version=0, prompt_ids=[5, 6], response_ids=[7, 8, 9])
    assert loaded.tobytes() == rows.tobytes()
    with pytest.raises(fd.RowExchangeRefusal, match="version 1"):
        fd.read_rows(root, version=1, prompt_ids=[5, 6], response_ids=[7, 8, 9])
    with pytest.raises(fd.RowExchangeRefusal):
        fd.read_rows(root, version=0, prompt_ids=[5], response_ids=[6, 7, 8])


def test_collector_routes_rows_without_a_shared_path():
    collector = EvidenceCollector()
    rows = _rows(2, 16)
    key = dict(version=0, prompt_ids=[0], response_ids=[1, 2])
    collector.publish(**key, rows=rows, request_id="r0")
    assert collector.read(**key).tobytes() == rows.tobytes()
    with pytest.raises(fd.RowExchangeRefusal, match="version 1"):
        collector.read(**{**key, "version": 1})
    collector.suspend(True, 1)
    assert collector.is_suspended()
    collector.suspend(False, 1)
    assert not collector.is_suspended()


def test_republishing_a_key_requires_identical_bytes(root):
    rows = _rows(2, 32)
    fd.write_rows(root, version=0, prompt_ids=[1], response_ids=[2, 3], rows=rows, request_id="a")
    fd.write_rows(root, version=0, prompt_ids=[1], response_ids=[2, 3], rows=rows.copy(), request_id="b")
    sidecar = json.loads(fd.rows_path(root, 0, fd.sample_key([1], [2, 3])).with_suffix(".json").read_text())
    assert sidecar["request_ids"] == ["a", "b"]
    changed = rows.copy()
    changed[0, 0] = np.nextafter(changed[0, 0], np.float32(0))
    with pytest.raises(fd.RowExchangeRefusal, match="different bytes"):
        fd.write_rows(root, version=0, prompt_ids=[1], response_ids=[2, 3], rows=changed, request_id="c")


def test_write_refuses_incomplete_or_non_fp32_rows(root):
    with pytest.raises(fd.RowExchangeRefusal):
        fd.write_rows(root, version=0, prompt_ids=[1], response_ids=[2, 3], rows=_rows(1, 8), request_id="x")
    with pytest.raises(fd.RowExchangeRefusal):
        fd.write_rows(root, version=0, prompt_ids=[1], response_ids=[2], rows=_rows(1, 8).astype(np.float64),
                      request_id="x")


def test_row_stats_accepts_distributions_and_refuses_degenerate_rows():
    stats = fd.row_stats(torch.from_numpy(_rows(4, 128)))
    assert stats.rows == 4 and stats.max_abs_logsumexp <= fd.LOGSUMEXP_TOLERANCE
    assert stats.min_distinct_non_integer >= fd.MIN_DISTINCT_NON_INTEGER
    unnormalized = torch.from_numpy(_rows(2, 128)) + 1.0
    with pytest.raises(Refusal, match="logsumexp"):
        fd.row_stats(unnormalized)
    uniform = torch.full((1, 128), float(np.log(1 / 128)), dtype=torch.float32)
    with pytest.raises(Refusal, match="distinct"):
        fd.row_stats(uniform)
    with pytest.raises(Refusal):
        fd.row_stats(torch.from_numpy(_rows(1, 128)).double())


def test_compare_slices_reports_the_first_differing_bit():
    engine = torch.from_numpy(_rows(3, 64))
    trainer = engine.clone()
    assert fd.compare_slices(trainer, engine, vocab_start=32).first_bad_row is None
    trainer[1, 5] = torch.nextafter(trainer[1, 5], torch.tensor(0.0))
    result = fd.compare_slices(trainer, engine, vocab_start=32)
    assert (result.first_bad_row, result.first_token, result.mismatch_count) == (1, 37, 1)
    trainer[2, 0] = trainer[2, 0] + 0.5
    result = fd.compare_slices(trainer, engine, vocab_start=32)
    assert result.mismatched_rows == 2 and result.max_abs_diff == pytest.approx(0.5)


def _compare_tp_worker(rank, root, queue):
    """Use actual TP collectives, with the model and Megatron placement supplied at the CPU boundary."""
    from datetime import timedelta
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch.distributed as dist

    from isoexec.integrations.verl import collector, engine

    events = []

    def local_collect(method, *args, **kwargs):
        if method == "read":
            return fd.read_rows(root, **kwargs)
        assert method == "receipt"
        events.append(args[0])

    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(), world_size=2,
                            rank=rank, timeout=timedelta(seconds=30))
    try:
        scores = torch.from_numpy(_rows(1, 128))
        batch = {"input_ids": torch.nested.nested_tensor([torch.tensor([3, 5])], layout=torch.jagged),
                 "loss_mask": torch.nested.nested_tensor([torch.tensor([1])], layout=torch.jagged),
                 "rollout_log_probs": scores[:, 5:6]}
        owner = SimpleNamespace(module=None, _isoexec_optimizer_steps=0)
        compare = getattr(engine.IsoExecMegatronEngine, "_compare_full_rows")
        with patch.object(collector, "collect", local_collect), patch.multiple(
                            engine.mpu, get_tensor_model_parallel_group=lambda: dist.group.WORLD,
                            get_tensor_model_parallel_world_size=lambda: 2, get_tensor_model_parallel_rank=lambda: rank,
                            get_data_parallel_rank=lambda: 0, get_pipeline_model_parallel_rank=lambda: 0):
            for version, reason in enumerate((None, "full_distribution.bits", "finite", "exceeds")):
                owner._isoexec_optimizer_steps = version
                if rank == 0:
                    rows = scores[:, :96] if reason == "exceeds" else scores
                    fd.write_rows(root, version=version, prompt_ids=[3], response_ids=[5],
                                  rows=rows.numpy(), request_id="a")
                dist.barrier()
                local = scores[:, rank * 64:(rank + 1) * 64].clone()
                if rank == 1 and reason == "full_distribution.bits":
                    local[0, 0] = torch.nextafter(local[0, 0], torch.tensor(0.0))
                if rank == 1 and reason == "finite":
                    local[0, 0] = float("nan")
                with patch.object(engine, "_trainer_full_rows", return_value=local):
                    if reason is None:
                        compare(owner, local, torch.tensor([1]), batch, [2], 1.0)
                    else:
                        with pytest.raises(Refusal, match=f"TP rank 1: .*{reason}"):
                            compare(owner, local, torch.tensor([1]), batch, [2], 1.0)
    finally:
        dist.destroy_process_group()
    queue.put(events)


@pytest.mark.usefixtures("verl")
@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="needs two CPU Gloo ranks")
def test_tp_refuses_a_single_bad_slice_on_every_rank_and_records_the_mismatch(root):
    from multiprocessing import get_context

    from torch.multiprocessing.spawn import spawn

    from isoexec.integrations.verl.trainer import verify_coverage

    queue = get_context("spawn").SimpleQueue()
    spawn(_compare_tp_worker, args=(root, queue), nprocs=2, join=True)
    events = queue.get() + queue.get()
    compared = [event for event in events if event["version"] == 0]
    assert verify_coverage(root, 0, compared) == {"samples": 1, "rows": 1, "vocab": [128]}
    mismatch, = [event for event in events if event["version"] == 1]
    assert mismatch["first_token"] == 64 and mismatch["mismatch_count"] == 1


@pytest.mark.usefixtures("verl")
def test_select_response_slots_maps_packed_predictors_to_response_columns():
    from isoexec.integrations.verl.engine import SAMPLE_STRIDE, select_response_slots

    lengths, responses = [5, 3], [2, 1]  # prompts of 3 and 2 tokens
    codes = []
    for sample, length in enumerate(lengths):
        codes += [sample * SAMPLE_STRIDE + position + 1 for position in range(length)]
        codes += [0] * (2 - length % 2 if length % 2 else 0)  # TP=2 padding
    slots, samples, columns = select_response_slots(torch.tensor(codes, dtype=torch.int64), lengths, responses)
    # Sample 0: positions 2 and 3 predict response tokens at positions 3 and 4 (columns 0, 1).
    # Sample 1: position 1 predicts its only response token at position 2 (column 0).
    assert slots.tolist() == [2, 3, 7]
    assert samples.tolist() == [0, 0, 1]
    assert columns.tolist() == [0, 1, 0]


def _publish(root, version, prompt, response, vocab=16):
    return fd.write_rows(root, version=version, prompt_ids=prompt, response_ids=response,
                         rows=_rows(len(response), vocab, seed=len(prompt)), request_id="r")


def _compare_event(events, rank, key, version, columns, vocab_slice, engine_vocab=16, bad=None):
    events.append({
        "event": "compare", "version": version, "key": key, "response_columns": columns,
        "rows": len(columns), "mismatched_rows": int(bad is not None), "max_abs_diff": 0.0,
        "vocab_slice": list(vocab_slice), "engine_vocab": engine_vocab, "first_bad_row": bad, "rank": rank,
    })


@pytest.mark.usefixtures("verl")
@pytest.mark.parametrize("mismatch", [False, True])
def test_w1_sync_resamples_and_rescores_without_another_update(monkeypatch, mismatch):
    """Run verl's sync and streaming replay hooks with the actor RPCs replaced."""
    from types import SimpleNamespace
    from typing import Any

    import ray
    import transfer_queue as tq

    from isoexec.integrations.verl import qualification, trainer

    events = []
    monkeypatch.setenv(fd.FULL_ROWS_ENV, "1")
    policy: Any = object.__new__(qualification.QualificationTrainer)
    policy.config = SimpleNamespace(data=SimpleNamespace(train_batch_size=4),
                                    actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(temperature=0.8)))
    policy.timing_raw = {}
    policy.global_steps = policy._isoexec_version = 0
    policy._isoexec_summary = {}
    policy._isoexec_expected_workers = lambda: 1
    policy.checkpoint_manager = SimpleNamespace(update_weights=lambda step: events.append(f"sync{step}"),
                                                sleep_replicas=lambda: events.append("sleep"))

    store = EvidenceCollector()
    monkeypatch.setattr(trainer, "collect", lambda method, *args: getattr(store, method)(*args))
    monkeypatch.setattr(qualification, "collect", trainer.collect)
    root = store._rows_root()

    def acknowledge(version, world):
        events.append(f"ack{version}")
        return {"parameter_sha256": {"worker": f"w{version}"}}

    def sample(step, count, partition, prompts):
        assert (step, count, partition, prompts) == (2, 4, "train", None)
        events.append("sample")
        ref = _publish(root, 1, [1, 2], [3, 4])
        return SimpleNamespace(keys=[ref["key"]], partition_id=partition, extra_info={}), {}, 1

    def balance(batch, metrics):
        events.append("balance")
        assert batch.extra_info["temperature"] == 0.8
        return batch

    def rescore(self, batch, metrics):
        events.append("rescore")
        _compare_event(store.comparisons, 0, batch.keys[0], 1, [0, 1], (0, 16), bad=0 if mismatch else None)
        return batch

    def clear(keys, partition_id):
        assert keys == [fd.sample_key([1, 2], [3, 4])] and partition_id == "train"
        events.append("clear")

    monkeypatch.setattr(ray, "get", lambda value: value)
    monkeypatch.setattr(tq, "kv_clear", clear)
    monkeypatch.setattr(trainer, "verify_acks", acknowledge)
    monkeypatch.setattr(qualification, "verify_acks", acknowledge)
    monkeypatch.setattr(trainer.PPOTrainerSync, "_compute_old_log_prob", rescore)
    policy.streaming_dataloader = SimpleNamespace(sample=SimpleNamespace(remote=sample))
    policy._balance_batch = balance
    policy._update_actor = lambda *a, **kw: pytest.fail("W1 must not update the actor")
    policy.on_init_end()
    policy._isoexec_record("w0_compare", {"rows": 3})
    policy.global_steps = 1
    store.receipt({"event": "optimizer_step", "rank": 0, "step": 1, "changed": True, "grad_norm": 1.0})
    if mismatch:
        with pytest.raises(Refusal, match="recorded a mismatch"):
            policy.on_step_end()
        assert "complete" not in policy._isoexec_summary
    else:
        policy.on_step_end()
        metrics = policy._isoexec_summary["complete"]["metrics"]
        assert metrics["isoexec/optimizer_updates"] == 1 and metrics["isoexec/w1_rows_compared"] == 2
        assert not (root / "rows/v1").exists()
    assert policy.global_steps == 1
    assert events == ["sync0", "ack0", "sync1", "ack1", "sample", "sleep", "balance", "rescore", "clear"]


@pytest.mark.usefixtures("verl")
def test_coverage_requires_every_row_once_per_tiling_vocabulary_slice(root):
    from isoexec.integrations.verl.trainer import verify_coverage

    ref = _publish(root, 0, [1, 2], [3, 4, 5])
    events = []
    _compare_event(events, 0, ref["key"], 0, [0, 1, 2], (0, 8))
    with pytest.raises(Refusal, match="tile"):
        verify_coverage(root, 0, events)
    _compare_event(events, 1, ref["key"], 0, [0, 2], (8, 16))
    with pytest.raises(Refusal, match="exactly 1 time"):
        verify_coverage(root, 0, events)
    _compare_event(events, 1, ref["key"], 0, [1], (8, 16))
    assert verify_coverage(root, 0, events) == {"samples": 1, "rows": 3, "vocab": [16]}


@pytest.mark.usefixtures("verl")
def test_coverage_refuses_unscored_samples_and_mismatches(root):
    from isoexec.integrations.verl.trainer import verify_coverage

    first = _publish(root, 1, [1], [2])
    events = []
    _publish(root, 1, [9], [8])
    _compare_event(events, 0, first["key"], 1, [0], (0, 16))
    with pytest.raises(Refusal, match="missing 1"):
        verify_coverage(root, 1, events)
    _compare_event(events, 2, first["key"], 1, [0], (0, 16), bad=0)
    with pytest.raises(Refusal, match="mismatch"):
        verify_coverage(root, 1, events)


@pytest.mark.usefixtures("verl")
def test_acks_and_optimizer_gates(monkeypatch):
    from isoexec.integrations.verl import trainer
    from isoexec.integrations.verl.schedule import trainer_schedule
    from isoexec.integrations.verl.qualification import verify_optimizer
    from isoexec.integrations.verl.trainer import verify_acks

    from isoexec.ops.attention.target_batch import schedule_record

    acks, schedules, updates = {}, [], []
    monkeypatch.setattr(trainer, "collect", lambda method, *args: list(acks.values()) if method == "get_acks" else schedules)

    def ack(rank, **changed):
        acks[rank] = {
            "replica_rank": 0, "dp_rank": 0, "rank": rank, "version": 0,
            "pid": 100 + rank, "tp_rank": rank, "pp_rank": 0, "pcp_rank": 0, "dcp_rank": 0,
            "runner_class": "vllm.v1.worker.gpu.model_runner.GPUModelRunner", "parameter_sha256": f"h{rank}",
            "attention_schedule": schedule_record(), **changed,
        }

    for rank in range(2):
        ack(rank)
    # the training workers have not recorded the schedule they bound: the engines cannot be shown to match them
    with pytest.raises(Refusal, match="attention_schedule.missing: 2 training workers"):
        verify_acks(0, 2)

    for rank in range(2):
        schedules.append(trainer_schedule(rank))
    assert verify_acks(0, 2)["workers"] == 2
    with pytest.raises(Refusal):
        verify_acks(0, 4)
    # an engine worker that bound another attention schedule (another target batch) is refused at the sync
    other = schedule_record()
    other["mla_sm100"] = {**other["mla_sm100"], "target_batch": 64, "seg_tokens": 5120}
    ack(1, attention_schedule=other)
    with pytest.raises(Refusal, match="attention_schedule.mla_sm100.seg_tokens.*rank 1"):
        verify_acks(0, 2)
    ack(1, attention_schedule=None)
    with pytest.raises(Refusal, match="attention_schedule.missing"):
        verify_acks(0, 2)
    ack(1)
    for rank in range(2):
        updates.append({
            "event": "optimizer_step", "step": 1, "grad_norm": 1.5, "changed": True, "rank": rank,
        })
    assert verify_optimizer(updates, 2) == {"ranks": 2, "grad_norm": [1.5]}
    updates.append({
        "event": "optimizer_step", "step": 2, "grad_norm": 1.0, "changed": True, "rank": 0,
    })
    with pytest.raises(Refusal, match="exactly one"):
        verify_optimizer(updates, 2)


@pytest.mark.usefixtures("verl")
def test_coverage_counts_identical_samples_once_each(root):
    from isoexec.integrations.verl.trainer import verify_coverage

    rows = _rows(2, 16, seed=7)
    events = []
    for request in ("a", "b"):
        ref = fd.write_rows(root, version=0, prompt_ids=[1, 2], response_ids=[3, 4], rows=rows, request_id=request)
    _compare_event(events, 0, ref["key"], 0, [0, 1], (0, 16))
    with pytest.raises(Refusal, match="exactly 2 time"):
        verify_coverage(root, 0, events)
    _compare_event(events, 1, ref["key"], 0, [0, 1], (0, 16))
    assert verify_coverage(root, 0, events) == {"samples": 2, "rows": 4, "vocab": [16]}


@pytest.mark.parametrize("truncated", [False, True])
def test_receipt_requires_census_from_every_acknowledged_worker(tmp_path, truncated):
    import subprocess
    import sys
    from pathlib import Path

    run = tmp_path / "run"
    logs = run / "logs"
    logs.mkdir(parents=True)
    sync = {"event": "w1_sync", "workers": 4, "runner_classes": [],
            "acks": [{"pid": 100 + rank, "pp_rank": 0, "version": 1} for rank in range(4)]}
    lines = ["(TaskRunner pid=12) [ISOEXEC-VERL-RECEIPT] " + json.dumps(sync),
             '[ISOEXEC-VERL-RECEIPT] {"event":"terminal","exit_code":0}',
             "[ISOEXEC-V2-CUDAGRAPH] pid=100 captures=3 replays=8",
             "[ISOEXEC-SAMPLER-LOGPROBS-V2] pid=100 hook: calls=4 full_rows=9 rowinv_owned=4 incumbent=0 partial=0"]
    if truncated:
        lines.append('[ISOEXEC-VERL-RECEIPT] {"event":"mismatch"')
    (logs / "main_ppo.log").write_text("\n".join(lines))
    script = Path(__file__).resolve().parents[4] / "examples" / "verl_mrv2" / "collect_receipt.py"
    out = tmp_path / "receipt.json"
    subprocess.run([sys.executable, str(script), "--run-dir", str(run), "--case", "2", "--out", str(out)], check=True,
                   capture_output=True)
    receipt = json.loads(out.read_text())
    assert receipt["passed"] is False
    if truncated:
        assert receipt["items"]["structured_logs"]["status"] == "fail"
    assert receipt["items"]["terminal_exit_zero"]["status"] == "pass"
    assert receipt["items"]["train_inference_mismatch"]["status"] == "missing"
    assert receipt["items"]["cuda_graph_capture_replay"]["status"] == "missing"
    assert receipt["items"]["cuda_graph_capture_replay"]["detail"]["missing_pids"] == ["101", "102", "103"]


@pytest.mark.usefixtures("verl")
def test_learning_signal_reports_groups_without_reward_spread():
    from isoexec.integrations.verl.qualification import learning_signal

    mask = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 1, 0]])
    flat = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    none = learning_signal(flat, torch.zeros(4, 3), mask, ["a", "a", "b", "b"])
    assert none["groups"] == 2 and none["groups_with_reward_spread"] == 0 and none["advantage_abs_max"] == 0.0
    scores = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    advantages = torch.tensor([[0.7, 0.7, 9.0], [-0.7, -0.7, -0.7], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    some = learning_signal(scores, advantages, mask, ["a", "a", "b", "b"])
    # Padding columns (mask 0) never count, so the 9.0 is ignored.
    assert some["groups_with_reward_spread"] == 1 and some["advantage_abs_max"] == pytest.approx(0.7)
    assert some["reward_mean"] == pytest.approx(0.25)
    assert some["group_rewards"] == {"a": [1.0, 0.0], "b": [0.0, 0.0]}
    with pytest.raises(Refusal, match="non-finite"):
        learning_signal(scores, advantages.masked_fill(mask.bool(), float("nan")), mask, ["a", "a", "b", "b"])


@pytest.mark.usefixtures("verl")
def test_batch_learning_signal_reads_uid_from_a_padded_tensordict():
    from tensordict import NonTensorData, NonTensorStack, TensorDict

    from isoexec.integrations.verl.qualification import batch_learning_signal

    def nested(rows):
        return torch.nested.nested_tensor([torch.tensor(row, dtype=torch.float32) for row in rows], layout=torch.jagged)

    data = TensorDict({
        "uid": NonTensorStack(*(NonTensorData(uid) for uid in ["a", "a", "b"])),
        "response_mask": nested([[1, 1], [1, 1, 1], [1]]),
        "rm_scores": nested([[0, 1], [0, 0, 0], [0]]),
        "advantages": nested([[0.7, 0.7], [-0.7, -0.7, -0.7], [0]]),
    }, batch_size=[3])
    signal = batch_learning_signal(data.to_padded_tensor())
    assert signal["group_rewards"] == {"a": [1.0, 0.0], "b": [0.0]}
    assert signal["groups_with_reward_spread"] == 1 and signal["advantage_abs_max"] == pytest.approx(0.7)


@pytest.mark.usefixtures("verl")
def test_trainer_rows_use_the_rollout_temperature(monkeypatch):
    """The engine scores logits / T, so the trainer's comparison rows must use the same T, not 1.0."""
    from isoexec.integrations.verl import engine

    seen = []

    class Model:
        def compute_full_logprobs_for_check_shard(self, logits, temperature):
            seen.append(temperature)
            return torch.log_softmax(logits / temperature, dim=-1), temperature, (0, logits.shape[1])

    monkeypatch.setattr(engine, "_unwrap", lambda module: Model())
    logits = torch.randn(3, 8)
    rows = engine._trainer_full_rows(object(), logits, 0, 8, None, 0.8)
    assert seen == [0.8]
    assert torch.equal(rows, torch.log_softmax(logits / 0.8, dim=-1))
