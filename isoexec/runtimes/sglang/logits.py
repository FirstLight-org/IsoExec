"""SGLang's logits processor around the native model's head chain.

SGLang keeps row pruning, logprob bookkeeping and the sampler; the head GEMM, the TP vocabulary
gather and the FP32 widening are the model's own. SGLang copies FP32 logits into its FP32 buffer
without changing a bit.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

_CLASS = None


class HeadStandIn(nn.Module):
    """A parameterless ``lm_head`` argument: computation enters through the overridden head hook."""


def logits_processor(config, head: Callable[[torch.Tensor], torch.Tensor],
                     rows: Callable[[torch.Tensor], dict] | None = None):
    """Return SGLang's logits processor whose lm-head step is ``head`` (which already gathers TP).

    ``rows`` maps the selected next-token logits to ``customized_info`` before SGLang's sampler, which
    divides the logits in place. It runs inside the processor so the prefill-CP runner, which calls
    the processor directly, reports the same rows.
    """
    global _CLASS
    if _CLASS is None:
        from sglang.srt.layers.logits_processor import LogitsProcessor

        class NativeHeadLogitsProcessor(LogitsProcessor):
            def __init__(self, config, head_fn, rows_fn):
                super().__init__(config, skip_all_gather=True)
                self._head_fn = head_fn
                self._rows_fn = rows_fn

            def forward(self, *args, **kwargs):
                output = super().forward(*args, **kwargs)
                if self._rows_fn is not None:
                    output.customized_info = self._rows_fn(output.next_token_logits)
                return output

            def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None, *, out=None):
                if embedding_bias is not None:
                    raise ValueError("SglangModel's head takes no embedding bias")
                return self._head_fn(hidden_states)

        _CLASS = NativeHeadLogitsProcessor
    return _CLASS(config, head, rows)
