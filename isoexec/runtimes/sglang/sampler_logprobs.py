"""Report the model's own logprob rows from SGLang's sampler.

SGLang's standard sampling path returns ``torch.log(softmax(logits / T))`` for the sampled token. A
trainer built from the same definition scores that token with ``logprobs.log_softmax``, whose engine
side is ``isoexec.ops.logprobs.full_logprobs``. The two FP32 recipes round differently: on bit-identical
logits the reported value and the trainer's differ by about 1e-6.

``bind_sampler_logprobs`` makes this runner's sampler hand SGLang's ``OutputLogprobProcessor`` the rows
of ``full_logprobs`` at the model's ``score_temperature``, for every row whose request temperature is
that temperature. The rows are computed from the logits the sampler receives, before it divides them in
place. Token selection, the RNG, and rows at another temperature keep SGLang's own path; the row choice
is a device-side ``torch.where``, so no value is read back per step.
"""

from __future__ import annotations

import json
from functools import wraps

import torch


def _full_logprobs(*args, **kwargs):
    """The live provider's producer, resolved per call (the facade picks the architecture's kernels)."""
    from isoexec.ops.logprobs import full_logprobs

    return full_logprobs(*args, **kwargs)


def score_rows(logits, temperatures, score_temperature: float, full_logprobs):
    """``(rows, own)`` for one sampler call, or ``None`` when the producer does not serve this batch.

    ``rows`` is ``full_logprobs`` of ``logits`` at ``score_temperature``; ``own`` is the ``[B, 1]`` mask of
    the rows whose request temperature is ``score_temperature``.
    """
    if logits is None or logits.ndim != 2 or logits.shape[0] == 0:
        return None
    if temperatures is None or tuple(temperatures.shape) != (logits.shape[0], 1):
        return None
    temperature = None if score_temperature == 1.0 else torch.tensor(
        score_temperature, dtype=torch.float32, device=logits.device)
    rows = full_logprobs(logits.contiguous(), src_dtype=logits.dtype, temperature=temperature)
    if rows is None:
        return None
    return rows, temperatures == score_temperature


def bind_sampler_logprobs(runner) -> dict:
    """Bind only this IsoExec runner's sampler; publish the status and counters as a receipt.

    Call after ``ModelRunner.load_model`` created the sampler and before requests run. A sampler this
    binding does not understand keeps SGLang's logprobs, and the receipt names the reason.
    """
    from .model import SglangModel

    previous = getattr(runner, "_isoexec_sampler_logprobs_receipt", None)
    if previous is not None:
        return previous
    receipt = {"installed": False, "reason": "", "calls": 0, "served": 0, "declined": 0}
    runner._isoexec_sampler_logprobs_receipt = receipt

    def report(reason):
        receipt["reason"] = reason
        print("[ISOEXEC-SGLANG] sampler logprobs: " + json.dumps(receipt, sort_keys=True), flush=True)
        return receipt

    model = runner.model
    if not isinstance(model, SglangModel):
        return report("model is not SglangModel")
    from sglang.srt.layers import sampler as native

    sampler = runner.sampler
    if type(sampler) is not native.Sampler:
        return report("custom sampler class; SGLang's logprobs retained")
    if sampler.use_ascend_backend or sampler.rl_on_policy_target is not None or sampler.enable_deterministic:
        return report("sampler uses Ascend, RL reporting or deterministic inference; SGLang's logprobs retained")
    if native.SGLANG_RETURN_ORIGINAL_LOGPROB:
        return report("SGLANG_RETURN_ORIGINAL_LOGPROB is set; SGLang's logprobs retained")
    head = getattr(model, "head", None)
    if head is None:
        return report("this stage holds no LM head; SGLang's logprobs retained")
    score = float(model.score_temperature)
    device = torch.device(runner.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", runner.gpu_id)
    # One row through the producer now: its extension is built or loaded before any request, and a
    # provider that does not serve this vocabulary or device is known here, not inside a request.
    probe = torch.zeros((1, int(head.vocab)), dtype=torch.float32, device=device)
    if score_rows(probe, torch.full((1, 1), score, dtype=torch.float32, device=device), score, _full_logprobs) is None:
        return report(f"the logprobs provider does not serve vocabulary {int(head.vocab)} on {device}; "
                      "SGLang's logprobs retained")
    install(sampler, score, _full_logprobs, receipt)
    sampler._isoexec_sampler_logprobs_receipt = receipt
    receipt["installed"] = True
    return report(f"full_logprobs rows at score_temperature {score!r}")


def install(sampler, score_temperature: float, full_logprobs, receipt: dict) -> None:
    """Wrap ``sampler.forward`` and its ``output_logprob_processor.compute_logprobs`` (instance attributes)."""
    forward, processor = sampler.forward, sampler.output_logprob_processor
    compute = processor.compute_logprobs
    pending: list = []  # the rows of the sampler call in progress, read once by compute_logprobs

    @wraps(compute)
    def compute_logprobs(logprobs, top_logprobs_nums, token_ids_logprobs, batch_next_token_ids):
        if pending:
            rows, own = pending.pop()
            logprobs = torch.where(own, rows, logprobs)
        return compute(logprobs, top_logprobs_nums, token_ids_logprobs, batch_next_token_ids)

    @wraps(forward)
    def sample(logits_output, sampling_info, return_logprob, *args, **kwargs):
        pending.clear()
        # logprob_logits (watermarking) and custom logit processors make SGLang report another distribution.
        if (return_logprob and kwargs.get("logprob_logits") is None
                and not getattr(sampling_info, "has_custom_logit_processor", False)):
            receipt["calls"] += 1
            scored = score_rows(logits_output.next_token_logits, sampling_info.temperatures, score_temperature,
                                full_logprobs)
            key = "declined" if scored is None else "served"
            receipt[key] += 1
            if receipt[key] == 1:
                print(f"[ISOEXEC-SGLANG] sampler logprobs: first call {key}", flush=True)
            if scored is not None:
                pending.append(scored)
        try:
            return forward(logits_output, sampling_info, return_logprob, *args, **kwargs)
        finally:
            pending.clear()

    processor.compute_logprobs = compute_logprobs
    sampler.forward = sample


__all__ = ["bind_sampler_logprobs", "install", "score_rows"]
