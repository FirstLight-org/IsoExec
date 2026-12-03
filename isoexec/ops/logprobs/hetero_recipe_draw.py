"""The token draw of the heterogeneous op class: which token an engine step selects from a row of head logits.
The ONE module both sides bind; its kernels are the log-softmax recipe's vocab-parallel head (``shard_sample.cu``)
and the draw kernel (``hetero_logprobs/csrc/draw.cu``, which includes the head for its noise), each built per side by
``ops/logprobs/hetero_logprobs``. Import-light.

Statement, per row: ``x`` the head GEMM's bf16 logits widened to fp32 and NOT processed, ``t`` the request's
temperature, ``k`` its top_k (vLLM's normalized value: 1..V, V = off), ``p`` its top_p (0 < p <= 1, 1 = off), ``s``
its seed (int64), ``pos`` the row's position, ``v`` a global vocabulary column; NaN columns take no part:

    t = 0     token = the largest x[v]; among equal values the LOWEST column (top-k / top-p cannot change it)
    t > 0     y[v] = x[v] at t = 1, else div_rn(x[v], t): ONE IEEE round-to-nearest divide, the only rounding of y
              order: larger y first, then larger x, then the lower column (y is nondecreasing in x, so this is
                "largest x, lowest column"; two different x give one y only where x / t overflows or underflows)
              top-k (k below the number of non-NaN columns): keep the first k columns of the order
              mass: q[v] = rint(EXP(d) * 2^40), an integer, d = 0 if y[v] == M else fl(y[v] - M), M the largest y,
                EXP(d) = 0 for d < -80, else exp2_poly(f) * 2^n with tt = fl(d * fl32(log2 e)), n = rint(tt),
                f = fl(tt - n), exp2_poly the degree-6 Horner of ``EXP2_COEFFS`` with separate fp32 multiplies and
                adds (no fma). Integer sums are exact, so every partition of the row sums the same.
              top-p (p < 1): Z = the sum of q over the columns top-k kept, P = max(1, ceil(p * Z)) computed exactly
                (p is an fp32 value, so p * Z is a rational); keep a column iff the mass of the kept columns before
                it in the order is < P: the shortest prefix whose mass reaches p of Z
              token = the kept column with the largest fl(y[v] - G(r)), lowest column among equal values, where
                r = murmur3(s lo, s hi, pos lo; v) (vLLM's ``murmur3_hash32``, domain 0)
                u = hi16(r) * 2^-16 + (lo16(r) + 0.5) * 2^-32                     (fp32, exact halves)
                G = logf(-l), l = the degree-8 series of log1p(-u) below u = 0.25, else logf(max(1 - u, 2^-24))
              with logf libdevice's sequence under Triton's flush-to-zero reflect (vLLM ``gumbel.py`` at the pins
              below). ``shard_sample.cu`` writes every instruction of G out (``fma.rn.ftz``, ``__f*_rn``, exact
              conversions): no MUFU instruction and no rounding choice for either device's compiler.
    every column NaN   the column vLLM's ``gumbel_sample`` returns for such a row, probed once per engine and agreed
              over TP (``runtimes/vllm/vllm_patches.vllm_all_nan_column``); a function of the vocabulary.
    some columns NaN   no claim: vLLM's gathered draw (one implementation of t in {0, 1} below) picks by its
              reduction tree there; the class's kernels leave the NaN columns out.

At t = 1, k = V, p = 1 this is version 1 of the recipe (the Gumbel-max of the raw row) bit for bit. Every rule is
a total order or an integer sum, so the token is the same for every partition of the row: each TP sharding of the
vocabulary (world 1, 2, 4, 8 of the log-softmax recipe's 8 leaves), every batch composition and both devices.

Against vLLM 0.33.0 (``Sampler.sample``: processors -> thinking budget -> temperature -> min_p -> top-k/top-p ->
``gumbel_sample(apply_temperature=False)``; FlashInfer's own-RNG sampler only for steps without explicit seeds, so
never for a step the class admits). The same order and the same rules: top-k keeps exactly k columns, the boundary
ties lowest column first (Qrita); top-p keeps the shortest prefix of the top-k survivors whose probability reaches p,
boundary ties lowest column first; the draw is vLLM's Gumbel-max of y with vLLM's noise. Where they differ, stated:
vLLM divides by t with Triton's ``/`` (``div.full.f32``, approximate; the class rounds once, IEEE); vLLM's top-p sums
fp32 softmax probabilities and finds the boundary by an approximate pivot search (the class sums the exact integer
masses above); vLLM orders equal y by column where the class first orders by x (only where x / t overflows or
underflows). On rows where y and the kept sets agree, the token is vLLM's (``draw_battery.topkp_vs_vllm`` counts it).

Seeds. The seed is the request's own: a request at t > 0 without an explicit seed gets one from each engine
process's NumPy stream (vLLM ``SamplingStates.add_request``), and the request id the worker sees carries a random
suffix (``InputProcessor``), so no default seed is a function of the request: the class admits t > 0 only with an
explicit seed.

Implementations. A step whose rows are all at t in {0, 1} with neither top-k nor top-p: as version 1, the
vocab-parallel head (``logprobs.shard_sample``: per-leaf candidates on each rank's shard) when no logprob columns are
asked, else vLLM's ``gumbel_sample`` (fp32 noise, ``apply_temperature=False``) on the gathered row, admitted only at
``GATHERED_TRITON`` and ``GATHERED_GUMBEL_SHA256``. Any other admitted step: the draw kernel (``logprobs.topkp_draw``)
on the gathered row, every row of the step (one cluster of CTAs per row, each a contiguous slice of the row: 16 when
the step's rows fill at most two CTAs per SM, else 8, the same tokens either way; the slice's 16-bit keys of x staged
in shared memory, exact integer radix selection 4 bits per level, no atomics; V <= 2^19; the noise is computed only
for columns that can still be drawn, by ``NOISE_BOUNDS``). Each side's battery proves them equal to each other and to
the CPU reference (``hetero_logprobs/draw_reference.py``) on its own device; the twin bundles carry the hashes across.

Admitted steps (an engine under the class refuses any other, ``vllm_patches.class_draw_refusal``): every row with
temperature, top-k and top-p only (no min_p on a row with t > 0, no penalties, logit bias, allowed tokens, bad words,
live min_tokens mask, thinking budget or custom processor), no structured output, no speculative decoding, no
batch-sharded sampling, vLLM's own ``Sampler`` with fp32 noise, no sampling mask or trace replay, an explicit seed
on every t > 0 row, raw logprobs (or raw logits) when the step has a processed row, and bf16 head logits (an fp32
head refuses top-k / top-p: the selection keys are bf16).

Not drawn, recorded here: the top-N alternative columns a request with ``logprobs=N`` gets (vLLM
``compute_topk_scores``: ``torch.topk`` of the RAW fp32 row, whatever t, k and p are; their values are the log-softmax
recipe's full row at those columns). Among equal values the ORDER and the membership at the N boundary are torch's
sort, which states no tie rule (measured on B200: not lowest-column first; the same for a row alone and in batches
of 2 to 512). The class carries them across devices by the bundle hash only (``draw_battery.alternatives``).
``logprobs=-1`` consumers index the row by column (``integrations/full_distribution.py``), so its order does not
reach them.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from isoexec.core.registry import ImplSpec
from isoexec.ops.logprobs import hetero_recipe as logprobs_recipe

RECIPE_ID = "hetero_gumbel_lowcol_v2"
IMPL_ID = "hetero_gumbel_lowcol_v2"
VERSION = 2
TWIN_CLASS = "logprobs.hetero_gumbel_lowcol_v2"

TIE_BREAK = "largest value, lowest global column"
TEMPERATURE = "y = x at t in {0, 1}, else div_rn(x, t) (fp32, one IEEE round-to-nearest divide)"
ORDER = "y descending, then x descending, then column ascending; NaN columns excluded; -0 == +0"
TOP_K = "keep the first k columns of the order (k below the non-NaN count; else all)"
TOP_P = "Z = sum of q over the top-k survivors; P = max(1, ceil(p * Z)) exact; keep iff the mass before it < P"
NOISE = "vllm murmur3_uniform32 -> _log1p_neg_stable -> -logf(-l), fp32, logf under ftz (Triton 3.8 lowering)"
#: The integer mass: rint(EXP(d) * 2^MASS_SCALE_LOG2), EXP = 0 below MASS_CUTOFF.
MASS_SCALE_LOG2 = 40
MASS_CUTOFF = -80.0
#: fl32(log2 e) and fl32(ln2^i / i!) for i = 6 .. 0 (Horner order), as fp32 bit patterns.
LOG2E_BITS = 0x3FB8AA3B
EXP2_COEFFS_BITS = (0x39218489, 0x3AAEC3FF, 0x3C1D955B, 0x3D635847, 0x3E75FDF0, 0x3F317218, 0x3F800000)
DRAW_KERNEL = "hetero_topkp_cluster8or16_smemkeys_radix4_pruned_v1"
#: Bounds on every Gumbel term -L the head computes (all 2^32 hash outputs, ``draw_battery.conformance``): the draw
#: kernel computes no noise for a column with fl(y + hi) < fl(M + lo), which cannot be drawn whatever its noise.
NOISE_BOUNDS = (-3.0, 23.0)

#: vLLM's gathered implementation, pinned: Triton's major.minor (its lowering of libdevice logf) and the source of
#: vLLM's Gumbel-max path (the functions below, hashed in order). ``runtimes/vllm/vllm_patches`` reads these.
GATHERED_TRITON = "3.8"
GATHERED_GUMBEL_FUNCTIONS = (
    "_murmur3_rotl32", "_murmur3_mix", "_murmur3_fmix32", "murmur3_hash32", "murmur3_uniform32",
    "_log1p_neg_stable", "gumbel_noised_argmax", "gumbel_block_argmax", "_gumbel_sample_kernel", "gumbel_sample",
)
GATHERED_GUMBEL_SHA256 = "cf04a7443ff342cf4877c720103552b9f5d7546636185c3e274cd2b5ae40f3c6"

#: The draw kernel: one portable source built for both arches (``hetero_logprobs.binding.Side.draw_ext``).
DRAW_CSRC = Path(__file__).resolve().parent / "hetero_logprobs" / "csrc"
DRAW_SOURCES = ("draw_bindings.cpp", "draw.cu")
DRAW_BINDING = Path(__file__).resolve().parent / "hetero_logprobs" / "binding.py"


def constants() -> dict:
    return {"recipe": RECIPE_ID, "impl": IMPL_ID, "version": VERSION, "tie_break": TIE_BREAK,
            "temperature": TEMPERATURE, "order": ORDER, "top_k": TOP_K, "top_p": TOP_P,
            "mass": {"scale_log2": MASS_SCALE_LOG2, "cutoff": MASS_CUTOFF, "log2e": f"{LOG2E_BITS:#010x}",
                     "exp2_coeffs": [f"{b:#010x}" for b in EXP2_COEFFS_BITS],
                     "evaluation": "Horner, separate fp32 RN multiply and add, exact 2^n scale, rint to integer"},
            "noise": NOISE, "seed": "explicit per request (t > 0)", "partial_nan_rows": "no claim",
            "input": "bf16 head logits (top-k / top-p select on the bf16 key)",
            "alternatives": "torch.topk of the raw fp32 row; ties: torch's order",
            "head": logprobs_recipe.SHARD_SAMPLE_IMPL, "draw_kernel": DRAW_KERNEL, "noise_bounds": list(NOISE_BOUNDS),
            "gathered": {"triton": GATHERED_TRITON, "vllm_gumbel_sha256": GATHERED_GUMBEL_SHA256}}


def draw_source_files() -> tuple[Path, ...]:
    return (*(DRAW_CSRC / f for f in DRAW_SOURCES), DRAW_BINDING)


@lru_cache(None)
def draw_source_digest() -> str:
    from isoexec.ops._hetero_source import files_digest

    return files_digest(draw_source_files())


@lru_cache(None)
def digest() -> str:
    """Over the constants, the head's sources (the log-softmax recipe's files: ``shard_sample.cu`` includes
    ``logprobs.cu``, and ``logprobs_sm90/ops.py`` gathers the candidates) and the draw kernel's (``draw.cu`` includes
    ``shard_sample.cu``; ``binding.py`` launches it)."""
    from isoexec.ops._hetero_source import recipe_digest

    return recipe_digest(constants(), f"{logprobs_recipe.source_digest()}+{draw_source_digest()}")


#: The draw binds no op of its own: its kernels are ``logprobs.shard_sample`` (declared by the log-softmax recipe's
#: ``IMPLS``), ``logprobs.topkp_draw`` (this recipe's kernel, served by the class's logprobs packages) and vLLM's
#: ``gumbel_sample`` at the pins above.
IMPLS: tuple[ImplSpec, ...] = ()

__all__ = ["DRAW_CSRC", "DRAW_KERNEL", "DRAW_SOURCES", "EXP2_COEFFS_BITS", "GATHERED_GUMBEL_FUNCTIONS",
           "GATHERED_GUMBEL_SHA256", "GATHERED_TRITON", "IMPLS", "IMPL_ID", "LOG2E_BITS", "MASS_CUTOFF",
           "MASS_SCALE_LOG2", "NOISE", "NOISE_BOUNDS", "ORDER", "RECIPE_ID", "TEMPERATURE", "TIE_BREAK", "TOP_K",
           "TOP_P", "TWIN_CLASS", "VERSION", "constants", "digest", "draw_source_digest", "draw_source_files"]
