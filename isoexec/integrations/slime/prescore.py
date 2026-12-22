"""Compare engine full-vocabulary rows with an independent trainer forward inside slime's log-prob pass.

slime's actor recomputes log-probabilities with ``forward_only(get_log_probs_and_entropy, ...)``. The
wrapped callback receives each microbatch's logits; it selects every response position's predictor
row, produces the trainer's FP32 rows with the trainer recipe, and compares raw bits with the rows
the engine returned for the same sample. Coverage is decided afterwards from every rank's report by
``checks.prescore.verify_prescore``: each row compared once per TP vocabulary slice on the last PP
stage, and DP owners tiling the batch.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

import torch

from isoexec.checks import Refusal
from isoexec.checks.prescore import ComparedShard, PrescorePlan, PrescoreReport, RowIdentity, verify_prescore


@dataclass
class PrescorePass:
    """One rank's state for one ``compute_log_prob`` pass."""

    temperature: float
    vocab: int
    flip_bit: bool = False
    input_rows: list[RowIdentity] = field(default_factory=list)
    shards: list[ComparedShard] = field(default_factory=list)
    weight_versions: set[str] = field(default_factory=set)
    version_failures: list[dict[str, Any]] = field(default_factory=list)
    first_failure: dict[str, Any] | None = None


def row_identities(tokens: torch.Tensor, response_length: int, sample: int) -> list[RowIdentity]:
    """Identities of a sample's response rows: response position, sampled token and its exact prefix."""
    ids = tokens.tolist()
    prompt = len(ids) - response_length
    return [RowIdentity(int(sample), j, int(ids[prompt + j]), tuple(int(t) for t in ids[:prompt + j]))
            for j in range(response_length)]


def _trainer_rows(selected: torch.Tensor, temperature: float):
    """The trainer's FP32 full rows for this rank's vocabulary columns, and the slice they cover."""
    from megatron.core import mpu

    from isoexec.runtimes.trainer_installs import compute_full_logprobs_for_check, compute_full_logprobs_for_check_shard

    tp = mpu.get_tensor_model_parallel_world_size()
    if tp == 1:
        rows, _ = compute_full_logprobs_for_check(selected, temperature)
        return rows, 0, int(rows.shape[1])
    width = int(selected.shape[1])
    start = mpu.get_tensor_model_parallel_rank() * width
    rows, _ = compute_full_logprobs_for_check_shard(selected, temperature, vocab_start_index=start,
                                                    vocab_end_index=start + width,
                                                    group=mpu.get_tensor_model_parallel_group())
    return rows, start, start + width


def _owned_predictors(total_lengths: list[int], response_lengths: list[int]):
    """This rank's local logit rows that predict response tokens, with their (sample, position) owners.

    The row predicting response token j of a sample sits at global packed index offset + prompt + j - 1.
    At CP1 that is the local index. Under zigzag CP each sequence is padded to a multiple of 2 * cp
    (slime's ``slice_with_cp``); the rank holding a global index and its local row come from
    ``cp_layout.owner_and_local_index`` over those padded boundaries.
    """
    from megatron.core import mpu

    cp = mpu.get_context_parallel_world_size()
    padded = [total if cp == 1 else -(-total // (2 * cp)) * 2 * cp for total in total_lengths]
    cu = [0]
    for length in padded:
        cu.append(cu[-1] + length)
    if cp > 1:
        from isoexec.ops.collectives.cp_layout import owner_and_local_index

        owner, local = owner_and_local_index(cu, cp)
        rank = mpu.get_context_parallel_rank()
    predictors, owners = [], []
    for index, (total, response) in enumerate(zip(total_lengths, response_lengths, strict=True)):
        start = cu[index] + total - response
        for j in range(response):
            g = start - 1 + j
            if cp == 1:
                predictors.append(g)
            elif owner[g] == rank:
                predictors.append(local[g])
            else:
                continue
            owners.append((index, j))
    return predictors, owners


@torch.no_grad()
def compare_microbatch(state: PrescorePass, logits: torch.Tensor, *, samples: list[int], tokens: list[torch.Tensor],
                       total_lengths: list[int], response_lengths: list[int], engine_rows: list[torch.Tensor],
                       weight_versions: list[list[str]]) -> None:
    """Compare every response row of one packed microbatch.

    A failure is recorded, not raised: the other ranks are still inside this schedule's collectives.
    ``finish_pass`` refuses on every rank together.
    """
    from isoexec.checks.full_distribution import compare_full_distribution, compare_full_distribution_cuda

    if logits.ndim != 3 or logits.shape[0] != 1 or logits.dtype != torch.float32:
        raise Refusal(f"prescore: expected FP32 [1, T, V] logits, got {tuple(logits.shape)} {logits.dtype}")
    packed = logits[0]
    predictors, owners = _owned_predictors(total_lengths, response_lengths)
    engine_all = torch.cat([rows.reshape(-1, rows.shape[-1]) for rows in engine_rows])
    if engine_all.shape != (sum(response_lengths), state.vocab):
        raise Refusal(f"prescore: engine rows {tuple(engine_all.shape)} do not match "
                      f"{sum(response_lengths)} response rows over vocabulary {state.vocab}")
    if not predictors:
        return  # this CP rank owns none of this microbatch's predictor rows
    if max(predictors) >= packed.shape[0]:
        raise Refusal("prescore: response predictor rows fall outside the packed logits")
    selected = packed[torch.tensor(predictors, device=packed.device)].contiguous()
    trainer_rows, vocab_start, vocab_end = _trainer_rows(selected, state.temperature)
    flat = [sum(response_lengths[:index]) + j for index, j in owners]
    engine = engine_all[torch.tensor(flat)].to(trainer_rows.device)[:, vocab_start:vocab_end].contiguous()
    if state.flip_bit:
        engine.view(torch.int32).view(-1)[0] ^= 1
    bad = int(compare_full_distribution_cuda(trainer_rows, engine).item())
    if bad != len(predictors):
        if state.first_failure is not None:
            return
        sample_index, response = owners[bad]
        mismatch = compare_full_distribution(trainer_rows[bad].cpu().contiguous(), engine[bad].cpu().contiguous())
        state.first_failure = {
            "sample": samples[sample_index], "response_position": response,
            "vocab_index": None if mismatch is None else vocab_start + mismatch.first_token,
            "trainer_u32": None if mismatch is None else f"0x{mismatch.trainer_u32:08x}",
            "engine_u32": None if mismatch is None else f"0x{mismatch.engine_u32:08x}",
            "mismatch_count": None if mismatch is None else mismatch.mismatch_count,
            "nonfinite": mismatch is None,
            "weight_versions": sorted(weight_versions[sample_index]),
        }
        return
    identities = {index: row_identities(tokens[index], response_lengths[index], sample)
                  for index, sample in enumerate(samples)}
    for index, j in owners:
        state.shards.append(ComparedShard(identities[index][j], vocab_start, vocab_end, vocab_end - vocab_start))


def finish_pass(state: PrescorePass, *, step: int) -> dict[str, Any] | None:
    """Gather every rank's report and decide coverage on global rank 0; refuses on every rank otherwise."""
    import torch.distributed as dist
    from megatron.core import mpu

    from slime.utils.distributed_utils import get_gloo_group

    shape = (mpu.get_data_parallel_world_size(), mpu.get_pipeline_model_parallel_world_size(),
             mpu.get_context_parallel_world_size(), mpu.get_tensor_model_parallel_world_size())
    coordinate = (mpu.get_data_parallel_rank(), mpu.get_pipeline_model_parallel_rank(),
                  mpu.get_context_parallel_rank(), mpu.get_tensor_model_parallel_rank())
    local = {"coordinate": coordinate, "input_rows": state.input_rows, "shards": state.shards,
             "versions": sorted(state.weight_versions), "failure": state.first_failure,
             "version_failures": state.version_failures}
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local, group=get_gloo_group())
    verdict: list[Any] = [None]
    if dist.get_rank() == 0:
        try:
            version_failures = [failure for item in gathered for failure in item["version_failures"]]
            if version_failures:
                raise Refusal(f"rollout weight version differs before the update: {version_failures[0]}")
            failures = [item["failure"] for item in gathered if item["failure"] is not None]
            if failures:
                raise Refusal(f"full-logprob bits differ before the update: {failures[0]}")
            rows = sorted({row for item in gathered for row in item["input_rows"]})
            plan = PrescorePlan(uuid.uuid4().hex, step, state.vocab, (tuple(rows),))
            reports = [PrescoreReport(plan.id, step, 0, tuple(item["coordinate"]), shape,
                                      tuple(sorted(set(item["input_rows"]))), tuple(item["shards"]), True)
                       for item in gathered]
            receipt = verify_prescore(plan, reports)
            receipt["weight_versions"] = sorted({v for item in gathered for v in item["versions"]})
            receipt["trainer_temperature"] = state.temperature
            verdict[0] = receipt
        except Exception as error:  # noqa: BLE001 -- every rank refuses with the same reason
            verdict[0] = {"error": f"{type(error).__name__}: {error}"}
    dist.broadcast_object_list(verdict, src=0, group=get_gloo_group())
    if verdict[0].get("error"):
        raise Refusal(f"prescore.coverage: {verdict[0]['error']}")
    return verdict[0]


__all__ = ["PrescorePass", "compare_microbatch", "finish_pass", "row_identities"]
