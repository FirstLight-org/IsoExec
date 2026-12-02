"""The GEMM recipe of the heterogeneous op class: the ONE module ``mm_sm90_100`` (Hopper) and ``mm_sm100_90``
(Blackwell) both bind. Import-light: no torch, no kernels.

Numerical program -- upstream ``hetero_gemm_segtree_v1`` (``hetero_gemm/kernels/RECIPE.md`` §1, §1.1):

  C[M, N] = A[M, K] . W[N, K]^T, bf16 operands, K % 8 == 0. The K axis is cut into S equal segments; each
  segment is one FP32 accumulator per output, ascending K, one K16 tensor-core update per 16 elements from
  zero (wgmma on sm90, tcgen05 kind::f16 on sm100, mma.sync in the shared decode / reference kernels; a K
  tail is zero-padded at the high end and only exists at S = 1); the S FP32 results are merged by the balanced
  adjacent-pair tree over the segment index (``add.rn.f32``, lower index left); ONE round-to-nearest-even to
  bf16 at the root. Tile shapes, clusters, pipelines, which CTA folds: ownership, never bits.

What IsoExec binds that upstream does not define (decisions; ``SEGMENT_POLICY`` names them and the digest
covers them):

  * Upstream's published S(K, N) (policy 1, digest ``UPSTREAM_TABLE_DIGEST``) reads N. In IsoExec the N a
    kernel sees depends on projection packing and on the column TP degree, which differ between the engine
    and the trainer, so the same weight would get different S, i.e. different bits. This class publishes a
    rule that reads the GLOBAL K and the weight's parallel kind only:
        column-parallel / replicated weight:  S = 1  (exactly ``hetero_gemm_chain_v1``)
        row-parallel weight:                  S = ROW_LEAVES over the global K
  * Row-parallel TP (K shards on d ranks, d | ROW_LEAVES): a rank owns m = ROW_LEAVES / d adjacent segments,
    an aligned subtree. It evaluates that subtree and emits the FP32 node (``rank_segments``); the d nodes are
    added by the same balanced tree in rank order (the upper log2 d levels; pik's ``combine_order``) and the
    root is rounded once. ``segtree.cuh`` states the decomposition is exact, so the bits equal the one-device
    S = ROW_LEAVES run at every d. No value is rounded below the root (pik's bf16-leaf plan is another program
    and is refused by the class).
  * Backward is not part of the recipe: each side keeps its arch family's GEMM backward on the saved (x, w).
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from isoexec.core.registry import ImplSpec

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

SEGMENT_POLICY = "isoexec_k_only_v1"
#: S of a GEMM whose K is not sharded (column-parallel, replicated, packed, lm_head).
COLUMN_SEGMENTS = 1
#: S of a row-parallel weight, over its global K: the deployment's largest row-parallel TP degree, and pik's
#: ``ISOEXEC_PIK_LEAVES`` (the fixed leaf count of the row-parallel reduction).
ROW_LEAVES = 8

#: The build profile (``ops/_hetero_build.NUMERICS_FLAGS`` is the same tuple; a CPU test keeps them equal).
NUMERICS_FLAGS = ("--fmad=false", "--ftz=false", "-prec-div=true", "-prec-sqrt=true")

#: Upstream's own S(K, N) table digest (gemm/segments.py, policy 1). Recorded for provenance; NOT the rule
#: this class runs (see the module docstring). A CPU test recomputes it from the vendored file.
UPSTREAM_POLICY_VERSION = 1
UPSTREAM_TABLE_DIGEST = "ec7679798c864bb3a19ce0fd"

TREE = Path(__file__).resolve().parent / "hetero_gemm"


class RecipeError(ValueError):
    """A GEMM the recipe does not define (shape or shard the published rule excludes)."""


def column_segments(K: int) -> int:
    """S for a GEMM over an unsharded K axis. Reads nothing but the rule: 1."""
    if K <= 0 or K % K_ALIGN:
        raise RecipeError(f"hetero_gemm: K = {K} must be a positive multiple of {K_ALIGN}")
    return COLUMN_SEGMENTS


def row_segments(K_global: int) -> int:
    """S of a row-parallel weight over its global K (every TP degree runs this one tree)."""
    S = ROW_LEAVES
    if K_global <= 0 or K_global % (K_STEP * S):
        raise RecipeError(f"hetero_gemm: a row-parallel weight needs K % ({K_STEP} * {S}) == 0 (K = {K_global}); "
                          f"no segment may be padded")
    return S


def rank_segments(K_global: int, tp_size: int) -> tuple[int, int]:
    """``(m, segment_k)``: the adjacent segments one of ``tp_size`` ranks owns and their length."""
    S = row_segments(K_global)
    if tp_size < 1 or S % tp_size:
        raise RecipeError(f"hetero_gemm: tp_size = {tp_size} must divide ROW_LEAVES = {S} so a rank's K shard is "
                          f"an aligned subtree")
    return S // tp_size, K_global // S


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
        "column_segments": COLUMN_SEGMENTS,
        "row_leaves": ROW_LEAVES,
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
            "row_leaves": ROW_LEAVES, "recipe_digest": digest()}


_BOTH = frozenset({"sm90", "sm100"})

#: One declaration for both sides (the registry refuses a second impl of the same id on an op).
IMPLS: tuple[ImplSpec, ...] = (
    ImplSpec(op="mm", impl_id=IMPL_ID, version=VERSION, supported_archs=_BOTH),
)

__all__ = [
    "COLUMN_SEGMENTS",
    "IMPLS",
    "IMPL_ID",
    "K_ALIGN",
    "K_STEP",
    "MAX_SEGMENTS",
    "NUMERICS_FLAGS",
    "RECIPE_ID",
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
    "source_digest",
]
