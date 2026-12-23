"""slime's sampled-token log-probabilities from the model-owned logprob operation.

slime's loss and its independent log-prob pass both reach ``calculate_log_probs_and_entropy`` through
one call in ``slime.backends.megatron_utils.loss``. slime's own function is a second FP32 recipe
(``predicted_logits - log(sum(exp(logits - max)))`` with two TP all-reduces): on bit-identical logits it
differs from the engine's reported value by about 1e-6. ``bind`` replaces that name in the trainer
process, so the log-probability is ``LMHead.log_probs`` (``logprobs.log_softmax``), the trainer side of
the recipe the engine's ``full_logprobs`` rows come from. Entropy stays slime's own.
"""

from __future__ import annotations

import torch


def log_probs_and_entropy(head, original):
    """slime's ``calculate_log_probs_and_entropy`` contract over ``head.log_probs``.

    ``logits`` is this rank's FP32 ``[T, V_local]`` vocabulary shard and ``tokens`` the ``[T]`` targets;
    the result is ``([T, 1] log-probabilities, [T] entropy or None)``. ``chunk_size`` only bounds slime's
    own softmax buffers, which the model-owned operation does not allocate.
    """

    def calculate(logits, tokens, tp_group, with_entropy: bool = False, chunk_size: int = -1,
                  log_prob_keep_mask=None, with_entropy_grad: bool = True):
        if head is None:
            raise RuntimeError("this pipeline stage holds no LM head: slime scores logits on the last stage only")
        if log_prob_keep_mask is not None:
            raise ValueError("a top-p keep mask truncates the distribution; the model-owned log-prob operation "
                             "scores the untruncated one")
        logits = logits.contiguous()
        if logits.size(0) == 0:
            return logits.new_zeros((0,)), (logits.new_zeros((0,)) if with_entropy else None)
        log_prob = head.log_probs(logits, tokens, 1.0).unsqueeze(-1)
        entropy = None
        if with_entropy and with_entropy_grad:
            _, entropy = original(logits, tokens, tp_group, with_entropy=True, chunk_size=chunk_size,
                                  with_entropy_grad=True)
        elif with_entropy:
            with torch.no_grad():  # a metric: no softmax is kept for a backward that never reads it
                _, entropy = original(logits.detach(), tokens, tp_group, with_entropy=True, chunk_size=chunk_size,
                                      with_entropy_grad=False)
        return log_prob, entropy

    calculate._isoexec_original = original
    return calculate


def bind(model) -> bool:
    """Route slime's log-prob call to the native model's head; True when this rank's stage holds the head.

    Call once per trainer process, after the model is built. Every rank binds: a stage without the head
    (PP) never receives logits, and the bound function says so if it is called there.
    """
    from isoexec.nn import LMHead
    from slime.backends.megatron_utils import loss as host

    from .megatron import native_stage

    stage = native_stage(model)
    head = next((module for module in stage.graph_module.modules() if isinstance(module, LMHead)), None)
    current = host.calculate_log_probs_and_entropy
    host.calculate_log_probs_and_entropy = log_probs_and_entropy(head, getattr(current, "_isoexec_original", current))
    return head is not None


__all__ = ["bind", "log_probs_and_entropy"]
