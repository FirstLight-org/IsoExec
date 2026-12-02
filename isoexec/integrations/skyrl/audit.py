"""The checks SkyRL's trainer runs around its policy forward, every step and before the update.

Trainer == engine: the trainer's logprob of each trainable response token must equal, bit for bit, the
logprob the engine reported when it sampled the token. With the full comparison on, every vocabulary
entry of every trainable row is compared in the workers during that forward, and a collector confirms
that every row and vocabulary slice was compared by some rank.
"""

import os
from typing import Any

import torch

from isoexec.checks import Refusal
from isoexec.integrations.full_distribution import full_comparison_enabled

from .online_prescore import TOKEN, begin_online_prescore, finish_online_prescore


def before_policy_forward(isoexec: Any, training_input: Any, policy_data_fwd_pass: Any, *, global_step: int) -> None:
    """Called before SkyRL's policy forward: with the full comparison on, register what it has to compare.

    ``policy_data_fwd_pass`` is the batch SkyRL sends to the policy workers. The plan rides its metadata
    to the workers, which report to the collector what they compared.
    """
    if not full_comparison_enabled(isoexec):
        return
    if policy_data_fwd_pass.get("rollout_full_logprobs") is None:
        raise Refusal("IsoExec's full comparison is on but the rollout carried no full-vocabulary rows")
    if not bool((policy_data_fwd_pass["loss_mask"] > 0).any()):
        raise Refusal("IsoExec has no trainable response tokens to audit")
    boundaries = training_input.metadata.get("policy_mini_batch_boundaries")
    begin_online_prescore(policy_data_fwd_pass, boundaries, global_step)


def after_policy_forward(training_input: Any, policy_data_fwd_pass: Any, action_log_probs: Any) -> dict[str, int]:
    """Refuse the step unless the policy forward's logprobs equal the rollout's; return the metrics to log."""
    rollout = training_input.get("rollout_logprobs")
    if rollout is None or action_log_probs is None:
        raise Refusal("IsoExec requires rollout_logprobs and a pre-update policy forward")
    mask = training_input["loss_mask"] > 0
    if not bool(mask.any()):
        raise Refusal("IsoExec has no trainable response tokens to audit")
    # SkyRL's forward output can be longer than the batch; it slices it the same way.
    trainer = action_log_probs[: len(training_input["sequences"])]
    engine_logprobs = rollout[mask].to(torch.float32).contiguous()
    trainer_logprobs = trainer[mask].to(torch.float32).contiguous()
    # Equal bits are not enough on their own: NaN or -inf on both sides would also be equal.
    if not bool(torch.isfinite(engine_logprobs).all()) or not bool(torch.isfinite(trainer_logprobs).all()):
        raise Refusal("trainer != engine: a trainable response-token logprob is not finite")
    engine_bits = engine_logprobs.view(torch.int32)
    trainer_bits = trainer_logprobs.view(torch.int32)
    tokens = int(engine_bits.numel())
    mismatches = int((engine_bits != trainer_bits).sum().item())
    print(f"[ISOEXEC-SKYRL] trainer vs rollout logprobs: {mismatches} of {tokens} trainable tokens differ", flush=True)
    if mismatches:
        where = mismatch_profile(rollout, trainer, mask)
        print(f"[ISOEXEC-SKYRL] trainer vs rollout mismatch profile: {where}", flush=True)
        if os.environ.get("ISOEXEC_AUDIT_DUMP"):
            path = os.path.join(os.environ["ISOEXEC_AUDIT_DUMP"], f"audit-mismatch-step{training_input.metadata.get('global_step', 'x')}.pt")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save({"engine": rollout.cpu(), "trainer": trainer.detach().cpu(), "mask": mask.cpu(),
                        "sequences": training_input["sequences"].cpu()}, path)
            print(f"[ISOEXEC-SKYRL] wrote {path}", flush=True)
        raise Refusal(f"trainer != engine: {mismatches} of {tokens} trainable response-token logprobs differ ({where})")
    metrics = {"isoexec/rollout_train_logprob_tokens": tokens, "isoexec/rollout_train_logprob_mismatches": mismatches}
    if TOKEN in (policy_data_fwd_pass.metadata or {}):
        receipt = finish_online_prescore(policy_data_fwd_pass)
        metrics["policy/full_logprobs_verified_rows"] = int(receipt["rows"])
    return metrics


def mismatch_profile(rollout: torch.Tensor, trainer: torch.Tensor, mask: torch.Tensor) -> str:
    """Where and by how much the trainer's logprobs differ from the engine's, for the refusal: |difference| mean and
    maximum, the rows with any difference, and per such row the trainable position of its first difference (0 is the
    row's first trainable token, so a difference there does not come from a long context)."""
    engine = rollout.to(torch.float32)
    ours = trainer.to(torch.float32)
    diff = (engine - ours).abs().masked_fill(~mask, 0.0)
    differs = (engine.view(torch.int32) != ours.view(torch.int32)) & mask
    rows = differs.any(dim=-1)
    ordinal = mask.long().cumsum(dim=-1) - 1                         # trainable position of each token in its row
    first = torch.where(differs, ordinal, torch.full_like(ordinal, 1 << 30)).amin(dim=-1)[rows]
    picked = diff[mask]
    text = (f"|diff| mean {picked.mean().item():.3g} max {picked.max().item():.3g}; "
            f"rows with a difference {int(rows.sum())} of {int(mask.any(dim=-1).sum())}")
    if first.numel():
        q = torch.quantile(first.double(), torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)).tolist()
        text += (f"; first differing trainable position min/median/max {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}, "
                 f"rows already differing at position 0: {int((first == 0).sum())}")
    return text
