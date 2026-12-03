"""The token draw of the heterogeneous op class: which token an engine step selects from a row of head logits.
The ONE module both sides bind; its kernels are the log-softmax recipe's vocab-parallel head (``shard_sample.cu``,
built per side by ``ops/logprobs/hetero_logprobs``). Import-light.

Statement, per row: ``x`` the head GEMM's bf16 logits widened to fp32 and NOT processed, ``t`` the request's
temperature, ``s`` its seed (int64), ``p`` the row's position, ``v`` a global vocabulary column:

    t = 0     token = the largest x[v]; among equal values the LOWEST column
    t = 1     token = the largest x[v] + g(r), lowest column among equal values, where
                r = murmur3(s lo, s hi, p lo; v) (vLLM's ``murmur3_hash32``, domain 0)
                u = hi16(r) * 2^-16 + (lo16(r) + 0.5) * 2^-32                       (fp32, exact halves)
                g = -logf(-l), l = the degree-8 series of log1p(-u) below u = 0.25, else logf(max(1 - u, 2^-24))
              with logf libdevice's sequence under Triton's flush-to-zero reflect (vLLM ``gumbel.py`` at the pins
              below). ``shard_sample.cu`` writes every instruction of g out (``fma.rn.ftz``, ``__f*_rn``,
              exact conversions): no MUFU instruction and no rounding choice for either device's compiler.
    every column NaN   the column vLLM's ``gumbel_sample`` returns for such a row, probed once per engine and
              agreed over TP (``runtimes/vllm/vllm_patches.vllm_all_nan_column``); a function of the vocabulary.
    some columns NaN   no claim: such a row has no order-free argmax, and the two implementations below differ.

"Largest value, lowest column" is a total order on non-NaN values, so per-leaf candidates combine in any order:
every TP sharding of the vocabulary (world 1, 2, 4, 8 of the log-softmax recipe's 8 leaves) and every batch
composition selects the same token. The seed is the request's own: a request at t = 1 without an explicit seed
gets one from each engine process's NumPy stream (vLLM ``SamplingStates.add_request``), which is not a function
of the request, so the class admits t = 1 only with an explicit seed.

Implementations. A step that asks for no logprob columns: the vocab-parallel head (``logprobs.shard_sample``:
per-leaf candidates on each rank's shard, gathered in rank order, the best one taken). A step that asks for
logprob columns: vLLM's ``gumbel_sample`` (fp32 noise, ``apply_temperature=False``) on the gathered row, admitted
only at ``GATHERED_TRITON`` and ``GATHERED_GUMBEL_SHA256``. Each side's battery proves the two equal on its own
device (``hetero_logprobs/draw_battery.py``: all 2^32 hash values, vLLM's block winners, token / logprob / rank at
TP 1, 2, 4 and 8, ties across shards, all-NaN rows); the twin bundles carry the draw's hashes across devices.

Admitted steps (an engine under the class refuses any other, ``vllm_patches.class_draw_refusal``): every row at
t = 0 or t = 1 with no logits processing (min_p, top-k / top-p, penalties, logit bias, allowed tokens, bad words,
min_tokens, thinking budget, custom processors), no structured output, no speculative decoding, no batch-sharded
sampling, vLLM's own ``Sampler`` with fp32 noise, and an explicit seed on every t = 1 row. Temperature, top-k / top-p
and min_p are vLLM kernels (a Triton divide, sorts, a FlashInfer sampler with its own RNG) no recipe states.

Not drawn, recorded here: the top-N alternative columns a request with ``logprobs=N`` gets (vLLM
``compute_topk_scores``: ``torch.topk`` of the raw fp32 row; their values are the log-softmax recipe's full row at
those columns). Among equal values the ORDER and the membership at the N boundary are torch's sort, which states
no tie rule (measured on B200: not lowest-column first; the same for a row alone and in batches of 2 to 512). The
class carries them across devices by the bundle hash only (``draw_battery.alternatives``). ``logprobs=-1``
consumers index the row by column (``integrations/full_distribution.py``), so its order does not reach them.
"""

from __future__ import annotations

from functools import lru_cache

from isoexec.core.registry import ImplSpec
from isoexec.ops.logprobs import hetero_recipe as logprobs_recipe

RECIPE_ID = "hetero_gumbel_lowcol_v1"
IMPL_ID = "hetero_gumbel_lowcol_v1"
VERSION = 1
TWIN_CLASS = "logprobs.hetero_gumbel_lowcol_v1"

TIE_BREAK = "largest value, lowest global column"
#: Request temperatures the draw admits: 0 (argmax) and 1 (Gumbel-max of the raw row).
TEMPERATURES = (0.0, 1.0)
NOISE = "vllm murmur3_uniform32 -> _log1p_neg_stable -> -logf(-l), fp32, logf under ftz (Triton 3.8 lowering)"

#: vLLM's gathered implementation, pinned: Triton's major.minor (its lowering of libdevice logf) and the source of
#: vLLM's Gumbel-max path (the functions below, hashed in order). ``runtimes/vllm/vllm_patches`` reads these.
GATHERED_TRITON = "3.8"
GATHERED_GUMBEL_FUNCTIONS = (
    "_murmur3_rotl32", "_murmur3_mix", "_murmur3_fmix32", "murmur3_hash32", "murmur3_uniform32",
    "_log1p_neg_stable", "gumbel_noised_argmax", "gumbel_block_argmax", "_gumbel_sample_kernel", "gumbel_sample",
)
GATHERED_GUMBEL_SHA256 = "cf04a7443ff342cf4877c720103552b9f5d7546636185c3e274cd2b5ae40f3c6"


def constants() -> dict:
    return {"recipe": RECIPE_ID, "impl": IMPL_ID, "version": VERSION, "tie_break": TIE_BREAK,
            "temperatures": list(TEMPERATURES), "noise": NOISE, "seed": "explicit per request",
            "partial_nan_rows": "no claim", "alternatives": "torch.topk of the raw fp32 row; ties: torch's order",
            "head": logprobs_recipe.SHARD_SAMPLE_IMPL,
            "gathered": {"triton": GATHERED_TRITON, "vllm_gumbel_sha256": GATHERED_GUMBEL_SHA256}}


@lru_cache(None)
def digest() -> str:
    """Over the constants and the head's sources (the log-softmax recipe's files: ``shard_sample.cu`` includes
    ``logprobs.cu``, and ``logprobs_sm90/ops.py`` gathers the candidates)."""
    from isoexec.ops._hetero_source import recipe_digest

    return recipe_digest(constants(), logprobs_recipe.source_digest())


#: The draw binds no op of its own: its kernels are ``logprobs.shard_sample`` (declared by the log-softmax recipe's
#: ``IMPLS``) and vLLM's ``gumbel_sample`` at the pins above.
IMPLS: tuple[ImplSpec, ...] = ()

__all__ = ["GATHERED_GUMBEL_FUNCTIONS", "GATHERED_GUMBEL_SHA256", "GATHERED_TRITON", "IMPLS", "IMPL_ID", "NOISE",
           "RECIPE_ID", "TEMPERATURES", "TIE_BREAK", "TWIN_CLASS", "VERSION", "constants", "digest"]
