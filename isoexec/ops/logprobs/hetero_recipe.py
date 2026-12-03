"""The log-softmax recipe of the heterogeneous op class: the ONE module ``logprobs_sm90_100`` (Hopper) and
``logprobs_sm100_90`` (Blackwell) both bind. Import-light.

Today the two arch families bind DIFFERENT reducers for the deployed vocabulary: ``logprobs_sm90`` the online
recipe v1, ``logprobs_sm100`` the two-pass recipe v2 for bf16 logits at 248320 (v1 for fp32). The class pins
ONE: **v1 (online normalizer), from ``logprobs_sm90/csrc``** compiled for sm_90a and sm_100a. Why v1:
  * it is the one kernel source both families already hold (``logprobs_sm100/csrc/logprobs.cu`` is kept equal
    to it, ``logprobs_sm100/tests/test_source_matches_sm90_cpu.py``); v2 exists in the sm100 family only;
  * it carries every entry the 27B deployment calls on either host from one leaf pass: engine full rows, the
    trainer's sampled logprobs with the TP-sharded vocabulary, the entropy metric and the engine's
    vocab-parallel sampling head (``shard_sample``), none of which v2's source has in one place;
  * the schedule (below) is the same for both; v1 / v2 differ in the reducer's interior DAG only, which the
    policy leaves to the binding.
The Blackwell host therefore runs v1 where its arch family runs v2 (cost on B200: not measured here).

Schedule, from :mod:`isoexec.ops.schedule_policy` (version 7.4). The reduction is one row's
``log sum_v exp(x[v])`` over the vocabulary axis, which TP shards: a rank of a world ``w`` holds ``V / w``
contiguous columns and ``w`` divides 8, so ``d_max = VOCAB_SHARDS = 8``. No hardware specification for the
segment rule, so rule 3: ONE segment per shard, ``policy.reduce(V / 8) = Segments(S = V / 8, G = 1, "tree")``,
shards combined by an adjacent tree. The reducer's hardware specification is its accumulators:
``ACCUMULATORS = 256`` (one per thread, eight warps share a row) -- ONE value for both sides (both families'
kernels use 256 already) -- and ``LANES = policy.lanes(256) = 256``.

Reducer interior (fixed DAG, fp32, round-to-nearest, no fma; ``expf`` is libdevice's of the pinned toolkit):

    strip        8 consecutive columns; lane l owns strips l, l + 256, l + 512, ... of the segment
    lane         (m, s) from (-inf, +0), strip ascending then column ascending:
                   v > m:           s = add_rn(mul_rn(s, expf(sub_rn(m, v))), 1);  m = v
                   else v != -inf:  s = add_rn(s, expf(sub_rn(v, m)))
    segment      M = max over lanes' m; lane value = mul_rn(s, expf(sub_rn(m, M))) (+0 for an empty lane);
                 S = one chain over the lanes ascending from lane 0, S = add_rn(S, lane[l]);  partial (M, S)
    shard merge  fp64 (libdevice ``exp`` / ``log``): M = max over the 8 shards; w_g = double(S_g) *
                 exp(double(M_g) - double(M)); adjacent tree (0,1)(2,3)(4,5)(6,7) | (01,23)(45,67) | (0123,4567),
                 lower shard on the left; L32 = RN32(log(w));  logp[v] = sub_rn(sub_rn(v, M), L32)
    temperature  v = div_rn(x, t) per column before anything else (IEEE divide)

The entropy partial and the sampled path's backward ride the same leaf pass; they are metrics / trainer
gradients, not part of the twin statement. ``logprobs.head`` is the class's ``mm`` (its own recipe and digest)
widened to fp32, and ``logprobs.lm_head_slice`` selects rows: neither has arithmetic of its own. The TOKEN the
engine selects (the head's candidates, or vLLM's sampler on the gathered row) is the draw recipe's,
``hetero_recipe_draw.py``: its own statement and digest, so this recipe's is unchanged by it.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from isoexec.core.registry import ImplSpec
from isoexec.ops import schedule_policy as policy

RECIPE_ID = "hetero_online_leaf8_v1"
IMPL_ID = "hetero_online_leaf8_v1"
VERSION = 1
TWIN_CLASS = "logprobs.hetero_online_leaf8_v1"
POLICY_VERSION = policy.VERSION
SHARD_SAMPLE_IMPL = "hetero_shard_gumbel_leaf8_v1"

#: d_max of the vocabulary axis: the largest TP world; a kernel "leaf" is one shard at d_max.
VOCAB_SHARDS = 8
STRIP = 8
#: The reducer's hardware specification, ONE value for both sides: independent accumulators for one row.
ACCUMULATORS = 256
FAMILY_ACCUMULATORS = {"sm90": 256, "sm100": 256}
LANES = policy.lanes(ACCUMULATORS)
#: What the arch families bind for (bf16, 248320) today; the class binds NORMALIZER on both.
FAMILY_REDUCER_BF16_248320 = {"sm90": "online (v1)", "sm100": "segment_max two-pass (v2)"}
NORMALIZER = "online"
VOCAB_27B = 248320

CSRC = Path(__file__).resolve().parent / "logprobs_sm90" / "csrc"
SOURCES = ("bindings.cpp", "logprobs.cu")
SHARD_SOURCES = ("shard_bindings.cpp", "shard_sample.cu")
BINDINGS = (Path(__file__).resolve().parent / "logprobs_sm90" / "ops.py",
            Path(__file__).resolve().parent / "logprobs_sm90" / "integration.py")
EXTRA_CUDA_FLAGS = ("-Xptxas=-warn-spills",)


def supported(vocab: int, world: int = 1) -> bool:
    return vocab > 0 and vocab % (VOCAB_SHARDS * STRIP) == 0 and world >= 1 and VOCAB_SHARDS % world == 0


def segment(vocab: int) -> policy.Segments:
    """Rule 3, no hardware specification: one segment per shard of the vocabulary axis at ``d_max``."""
    if not supported(vocab):
        raise ValueError(f"hetero logprobs: vocabulary {vocab} is not a multiple of {VOCAB_SHARDS * STRIP}")
    return policy.reduce(vocab // VOCAB_SHARDS)


def members(s: int, lane: int) -> tuple[int, ...]:
    """Positions of ``lane`` inside a segment of ``s`` columns, in the order its chain visits them."""
    if s <= 0 or s % STRIP:
        raise ValueError(f"hetero logprobs: a segment of {s} is not whole strips of {STRIP}")
    return tuple(STRIP * q + j for q in range(lane, s // STRIP, LANES) for j in range(STRIP))


def shard_tree(shards: int = VOCAB_SHARDS) -> tuple[tuple[tuple[int, int], ...], ...]:
    """The adjacent tree over shard partials, level by level, as (left, right) slots; left keeps the result."""
    levels, step = [], 1
    while step < shards:
        levels.append(tuple((g, g + step) for g in range(0, shards - step, 2 * step)))
        step *= 2
    return tuple(levels)


def constants() -> dict:
    return {"recipe": RECIPE_ID, "impl": IMPL_ID, "version": VERSION, "policy": POLICY_VERSION,
            "vocab_shards": VOCAB_SHARDS, "strip": STRIP, "accumulators": ACCUMULATORS, "lanes": LANES,
            "normalizer": NORMALIZER, "segments_per_shard": 1, "shard_merge": "fp64 adjacent tree, lower left",
            "segment_27b": [segment(VOCAB_27B).S, segment(VOCAB_27B).G, segment(VOCAB_27B).merge]}


def source_files() -> tuple[Path, ...]:
    return (*(CSRC / f for f in SOURCES), *(CSRC / f for f in SHARD_SOURCES), *BINDINGS)


@lru_cache(None)
def source_digest() -> str:
    from isoexec.ops._hetero_source import files_digest

    return files_digest(source_files())


@lru_cache(None)
def digest() -> str:
    from isoexec.ops._hetero_source import recipe_digest

    return recipe_digest(constants(), source_digest())


_BOTH = frozenset({"sm90", "sm100"})

IMPLS: tuple[ImplSpec, ...] = (
    ImplSpec(op="logprobs.head", impl_id="eager", version=1, supported_archs=_BOTH),
    ImplSpec(op="logprobs.lm_head_slice", impl_id="identity", version=1, supported_archs=_BOTH,
             twin_class="logprobs.row_select"),
    ImplSpec(op="logprobs.lm_head_slice", impl_id="sampled_rows", version=1, supported_archs=_BOTH,
             twin_class="logprobs.row_select"),
    ImplSpec(op="logprobs.log_softmax", impl_id=IMPL_ID, version=VERSION, supported_archs=_BOTH),
    ImplSpec(op="logprobs.shard_sample", impl_id=SHARD_SAMPLE_IMPL, version=1, supported_archs=_BOTH),
)

__all__ = ["ACCUMULATORS", "IMPLS", "IMPL_ID", "LANES", "RECIPE_ID", "STRIP", "TWIN_CLASS", "VERSION",
           "VOCAB_SHARDS", "constants", "digest", "members", "segment", "shard_tree", "source_digest", "supported"]
