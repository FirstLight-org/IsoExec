"""The GEMM recipe of the heterogeneous op class: the ONE module ``mm_sm90_100`` (Hopper) and ``mm_sm100_90``
(Blackwell) both bind. Import-light: no torch, no kernels.

Numerical program -- upstream ``hetero_gemm_segtree_v1`` (``hetero_gemm/kernels/RECIPE.md`` §1, §1.1):

  C[M, N] = A[M, K] . W[N, K]^T, bf16 operands, K % 8 == 0. The K axis is cut into S equal segments; each
  segment is one FP32 accumulator per output, ascending K, one K16 tensor-core update per 16 elements from
  zero (wgmma on sm90, tcgen05 kind::f16 on sm100, mma.sync in the shared decode / reference kernels; a K
  tail is zero-padded at the high end and only exists at S = 1); the S FP32 results are merged by the balanced
  adjacent-pair tree over the segment index (``add.rn.f32``, lower index left); ONE round-to-nearest-even to
  bf16 at the root. Tile shapes, clusters, pipelines, which CTA folds: ownership, never bits.

The K schedule -- how many segments, how long, how they merge -- is NOT a table of this class: it is rule 3 of
``isoexec/ops/schedule_policy.py`` applied to the reducer's hardware specification below, stated once for both
sides (``schedule``). What follows from it, and how it relates to what upstream publishes:

  * The reducer is one FP32 accumulator per output fed by ascending K16 tensor-core updates: block 16, no
    published shortest segment (``REDUCER_SHORTEST``), so the rule gives G = 1 segment per shard.
        K not sharded (column-parallel / replicated / packed / lm_head):  d_max = 1, S = 1
                                                                            (exactly ``hetero_gemm_chain_v1``)
        K sharded (row-parallel weight), declared largest TP degree d_max: S = d_max over the GLOBAL K, each
                                                                            shard one segment of K / d_max
    ``d_max`` is the DEPLOYMENT's declaration: the largest world size of K among its processes (engine and
    trainer), stated as ``ISOEXEC_PIK_LEAVES`` (``Placement.leaves``) on BOTH sides -- a FUNCTION flag the two
    runtimes must agree on; two different declarations are two different trees. It is never the TP degree a
    process happens to run at: every degree d | d_max evaluates the same tree. The 27B recipe (engine TP 2,
    trainer TP 4) declares 4: four shards of one segment each (K = 6144: 1536 per segment, K = 17408: 4352);
    the 35B recipe declares 8. An undeclared deployment gets pik's library default (``DEFAULT_D_MAX`` = 8),
    which is the library's leaf count, not a policy input: declare the recipe's own degree.
  * Upstream's published S(K, N) (policy 1, digest ``UPSTREAM_TABLE_DIGEST``) is a table that reads N. It is not
    the policy's output and this class does not run it: in IsoExec the N a kernel sees depends on projection
    packing and on the column TP degree, which differ between the engine and the trainer, so the same weight
    would get different S, i.e. different bits. The kernels still accept any forced S (the B200 oracle bundle's
    records carry their own), so upstream's configurations stay reachable through ``binding.Side.gemm``.
  * Row-parallel TP (K shards on d ranks, d | d_max): a rank owns m = d_max / d adjacent segments, an aligned
    subtree. It evaluates that subtree and emits the FP32 node (``rank_segments``); the d nodes are added by the
    same balanced tree in rank order (the upper log2 d levels; pik's ``combine_order``) and the root is rounded
    once. ``segtree.cuh`` states the decomposition is exact, so the bits equal the one-device S = d_max run at
    every d. No value is rounded below the root: the merge is the policy's tree over FP32 segment results (pik's
    bf16-leaf plan rounds every leaf, which is another program, and is refused by the class).
  * Backward is not part of the recipe: each side keeps its arch family's GEMM backward on the saved (x, w).
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from isoexec.core.registry import ImplSpec
from isoexec.ops import schedule_policy

RECIPE_ID = "hetero_gemm_segtree_v1"
#: Arch-neutral: the Hopper engine and the Blackwell trainer record the SAME impl id and version.
IMPL_ID = "hetero_gemm_segtree_v1"
VERSION = 1
#: Key of the cross-device batteries in ``core/registry.TWIN_PROOFS``. The ImplSpec below does not carry it as
#: ``twin_class``: the registry's twin classes equate DISTINCT impl ids of one op (and require two members);
#: this recipe has one impl id on both devices, so there is nothing for the registry to equate. The claim that
#: Hopper and Blackwell agree is the class record's (``ops/_op_class.record``: twin class id + ``digest()``).
TWIN_CLASS = "mm.dense.hetero_gemm_segtree_v1"

#: Tensor-core K step of every chain (wgmma k16 == tcgen05 kind::f16 k16 == mma.sync m16n8k16).
K_STEP = 16
#: 16-byte TMA row pitch.
K_ALIGN = 8
#: Largest S any kernel of both arches accepts (sm100 kernel: 16; sm90, decode, reference: 32).
MAX_SEGMENTS = 16

# ------------------------------------------------------------------------------------- the schedule
# The hardware specification of the reducer, ONE statement for the Hopper and the Blackwell side (the wgmma,
# tcgen05 and mma.sync kernels are the same reducer: the recipe makes them one bit function). Everything rule 3
# reads is in these names; nothing is keyed on a weight, on N, on M or on the machine.

#: The reducer's exact block: one K16 tensor-core update consumes 16 K terms, ascending k, FP32 accumulator,
#: fresh start per segment.
REDUCER_BLOCK = K_STEP
#: The reducer's published shortest segment (the policy's ``min_segment``). None: a tensor-core K sum publishes
#: no cost parameter, so rule 3 gives G = 1, one segment per shard, and reads no p, no occupancy, no target batch.
REDUCER_SHORTEST = None
#: The most partial results the kernels of BOTH arches hold for one output (the policy's ``max_segments``):
#: the tcgen05 kernel's cap. It bounds d_max * G.
REDUCER_MAX_SEGMENTS = MAX_SEGMENTS
#: Independent accumulators per output (the policy's lanes): one, so a segment is sequential (L = 1).
REDUCER_ACCUMULATORS = None

#: Name of the rule in records and logs: rule 3 of the schedule policy on the specification above.
SEGMENT_POLICY = f"schedule_policy_{schedule_policy.VERSION}_rule3"
#: The declared largest TP degree on the K axis when a deployment declares nothing else: pik's
#: ``ISOEXEC_PIK_LEAVES`` default. A deployment's own declaration replaces it (``row_segments(K, d_max)``).
DEFAULT_D_MAX = 8
#: Historical name of :data:`DEFAULT_D_MAX` (the row-parallel segment count at the default declaration).
ROW_LEAVES = DEFAULT_D_MAX
#: S of a GEMM whose K is not sharded, as the policy gives it (``schedule(K).G`` at d_max = 1); kept as a name
#: for the provider's messages. ``test_hetero_gemm_policy_cpu`` holds it equal to the policy's output.
COLUMN_SEGMENTS = 1

#: The build profile (``ops/_hetero_build.NUMERICS_FLAGS`` is the same tuple; a CPU test keeps them equal).
NUMERICS_FLAGS = ("--fmad=false", "--ftz=false", "-prec-div=true", "-prec-sqrt=true")

#: Upstream's own S(K, N) table digest (gemm/segments.py, policy 1). Recorded for provenance; NOT the rule
#: this class runs (see the module docstring). A CPU test recomputes it from the vendored file.
UPSTREAM_POLICY_VERSION = 1
UPSTREAM_TABLE_DIGEST = "ec7679798c864bb3a19ce0fd"

TREE = Path(__file__).resolve().parent / "hetero_gemm"


class RecipeError(ValueError):
    """A GEMM the recipe does not define (shape or shard the published rule excludes)."""


def schedule(K: int, d_max: int = 1) -> schedule_policy.Segments:
    """The policy's schedule of ONE shard of a K reduction whose k axis is divisible up to degree ``d_max``.

    ``d_max`` is 1 when K is not sharded (a column shard and a packed projection hold the whole K, so they are the
    same program as the whole weight) and the deployment's declared largest TP degree for a row-parallel weight;
    the shard is ``K / d_max``. Takes no N on purpose. ``Segments.S`` is in whole reducer blocks: an unsharded K
    with ``K % 16 == 8`` is the next whole block, the missing terms being the recipe's zero K tail at the high end.
    """
    if d_max < 1 or d_max & (d_max - 1):
        raise RecipeError(f"hetero_gemm: d_max = {d_max} is not a power of two")
    if K <= 0 or K % K_ALIGN:
        raise RecipeError(f"hetero_gemm: K = {K} must be a positive multiple of {K_ALIGN}")
    if K % d_max:
        raise RecipeError(f"hetero_gemm: K = {K} is not {d_max} equal shards")
    sched = schedule_policy.reduce(K // d_max, b=REDUCER_BLOCK, min_segment=REDUCER_SHORTEST,
                                   max_segments=REDUCER_MAX_SEGMENTS)
    leaves = d_max * sched.G
    if leaves > REDUCER_MAX_SEGMENTS:
        raise RecipeError(f"hetero_gemm: {leaves} segments (d_max = {d_max}) exceed the {REDUCER_MAX_SEGMENTS} "
                          f"partial results the kernels of both arches hold")
    if leaves > 1 and K % (REDUCER_BLOCK * leaves):
        raise RecipeError(f"hetero_gemm: a K axis cut into {leaves} segments needs K % ({REDUCER_BLOCK} * {leaves}) == 0 "
                          f"(K = {K}); no segment may be padded")
    return sched


def segments(K: int, d_max: int = 1) -> int:
    """S over the GLOBAL K: ``d_max`` shards of the policy's G segments each (the leaves of the fixed tree)."""
    return d_max * schedule(K, d_max).G


def column_segments(K: int) -> int:
    """S for a GEMM over an unsharded K axis: the policy at d_max = 1."""
    return segments(K, 1)


def row_segments(K_global: int, d_max: int = DEFAULT_D_MAX) -> int:
    """S of a row-parallel weight over its global K (every TP degree d | d_max runs this one tree)."""
    return segments(K_global, d_max)


def rank_segments(K_global: int, tp_size: int, d_max: int = DEFAULT_D_MAX) -> tuple[int, int]:
    """``(m, segment_k)``: the adjacent segments one of ``tp_size`` ranks owns and their length."""
    S = row_segments(K_global, d_max)
    if tp_size < 1 or S % tp_size:
        raise RecipeError(f"hetero_gemm: tp_size = {tp_size} must divide the {S} row-parallel segments (declared "
                          f"d_max = {d_max}) so a rank's K shard is an aligned subtree")
    return S // tp_size, K_global // S


def schedule_inputs() -> dict:
    """Every number the schedule reads, for the bind-time comparison between engine and trainer."""
    return {"policy": schedule_policy.VERSION, "rule": 3, "block": REDUCER_BLOCK, "shortest": REDUCER_SHORTEST,
            "max_segments": REDUCER_MAX_SEGMENTS, "lanes": schedule_policy.lanes(REDUCER_ACCUMULATORS),
            "merge": "tree", "leaves": "fp32", "root": "bf16_rne"}


def schedule_digest() -> str:
    """Digest of :func:`schedule_inputs`; a peer whose digest differs runs another K schedule."""
    payload = json.dumps(schedule_inputs(), separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def constants() -> dict:
    return {
        "recipe": RECIPE_ID,
        "impl": IMPL_ID,
        "version": VERSION,
        "k_step": K_STEP,
        "k_align": K_ALIGN,
        "accumulator": "fp32",
        "merge": "balanced_adjacent_pair_tree.add_rn_f32.lower_index_left",
        "rounding": "one_rn_bf16_at_root",
        "segment_policy": SEGMENT_POLICY,
        "schedule": schedule_inputs(),
        "numerics_flags": list(NUMERICS_FLAGS),
        "upstream_table_digest": UPSTREAM_TABLE_DIGEST,
    }


@lru_cache(None)
def source_digest() -> str:
    """SHA-256 of the vendored kernel tree as it is on disk (both arches' sources; ``ops/_hetero_build``)."""
    from isoexec.ops._hetero_build import tree_digest

    return tree_digest(str(TREE))


@lru_cache(None)
def digest() -> str:
    """24 hex digits over the published constants and the vendored sources: what the two sides compare."""
    blob = json.dumps({"constants": constants(), "sources": source_digest()}, sort_keys=True,
                      separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:24]


def record() -> dict:
    """What a peer must match to claim the same ``mm`` (symmetric: names no side)."""
    return {"impl_id": IMPL_ID, "recipe": RECIPE_ID, "version": VERSION, "segment_policy": SEGMENT_POLICY,
            "schedule_digest": schedule_digest(), "schedule_policy_version": schedule_policy.VERSION,
            "recipe_digest": digest()}


_BOTH = frozenset({"sm90", "sm100"})

#: One declaration for both sides (the registry refuses a second impl of the same id on an op).
IMPLS: tuple[ImplSpec, ...] = (
    ImplSpec(op="mm", impl_id=IMPL_ID, version=VERSION, supported_archs=_BOTH),
)

__all__ = [
    "COLUMN_SEGMENTS",
    "DEFAULT_D_MAX",
    "IMPLS",
    "IMPL_ID",
    "K_ALIGN",
    "K_STEP",
    "MAX_SEGMENTS",
    "NUMERICS_FLAGS",
    "RECIPE_ID",
    "REDUCER_ACCUMULATORS",
    "REDUCER_BLOCK",
    "REDUCER_MAX_SEGMENTS",
    "REDUCER_SHORTEST",
    "ROW_LEAVES",
    "RecipeError",
    "SEGMENT_POLICY",
    "TWIN_CLASS",
    "UPSTREAM_TABLE_DIGEST",
    "VERSION",
    "column_segments",
    "constants",
    "digest",
    "rank_segments",
    "record",
    "row_segments",
    "schedule",
    "schedule_digest",
    "schedule_inputs",
    "segments",
    "source_digest",
]
