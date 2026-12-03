"""The GatedDeltaNet core recipe of the heterogeneous op class: the ONE module ``gdn_sm90_100`` (Hopper) and
``gdn_sm100_90`` (Blackwell) both bind. Import-light: no torch, no kernels.

Numerical program ``hetero_gdn_cpr_v1`` -- the chunk form of the gated delta rule that ``gdn_cpr_sm90`` and
``gdn_cpr_sm100`` state (``hetero_gdn/kernels/core*/recipe.cuh``; the executable statement is
``hetero_gdn/reference.py``). Its tensor-core unit is the K16 update of ``mma.sync.aligned.m16n8k16`` (bf16
operands, fp32 accumulate), which both generations execute. The tree holds two EXECUTIONS of the one program
(``EXECUTIONS``): ``kernels/core``, mma.sync only, compiled for sm_90a and sm_100a -- the Blackwell side's kernels
and a second path on Hopper -- and ``kernels/core_sm90``, the Hopper family's kernels, whose chunk form issues
the same K16 chains as ``wgmma.mma_async.m64nNk16`` (decode is mma.sync). Which execution serves a call is
ownership and never numerics: on an H100 both reproduce the literal reference bit for bit, and a battery holds
them equal on the shapes where the choice changes. The core owns the input l2 norm and the gates:

    per (sequence, value head h; key head h // (hv / hk)), tokens in chunks of BLOCK anchored at absolute
    position 0 of the sequence; row j of a chunk reads rows <= j of that chunk and the chunk-start state only

    k^_j = rn(k_j * inv_k),  q^_j = rn(q_j * (inv_q * scale)),  inv = rsqrt_rn(FOLD(x) + 1e-6)
    FOLD(x)      sum of squares of the head's 128 elements: L2_LANES lanes, lane l the fma chain over elements
                 [L2_LEAF l, L2_LEAF (l + 1)) from +0, lanes merged by the adjacent-pair tree
    lg_j         -(expf(A_log) * softplus(a_j + dt_bias)),  softplus(x) = x <= 20 ? log1pf(expf(x)) : x
    beta_j       1 / (1 + expf(-b_j))                       (div_rn)
    G_j          G_{j-1} + lg_j from +0 at the chunk start;  gam_j = expf(G_j);  dec_ji = expf(G_j - G_i)
    KK_ij, KQ_ij <k^_i, k^_j>, <k^_i, q^_j>: one fp32 accumulator, ascending K_STEP steps over the 128 elements
    L_ji         (KK_ij * beta_j) * dec_ji for i < j;  M_ji = rn(KQ_ij * dec_ji) for i <= j;  +0 elsewhere
    X            (I + L)^-1 by 16-row blocks: fma leaves of X_LEAF terms merged by adjacent-pair trees
    u_j          rn(CHAIN_i(rn(X_ji * beta_i), v_i)),  w_j = rn(CHAIN_i(rn(X_ji * beta_i * gam_i), k^_i))
                 CHAIN_i: ALL BLOCK / K_STEP ascending steps over the chunk rows at every row j; an operand a
                 row past j would supply is the literal +0 (no step is keyed on the row's position)
    d_j          rn(u_j - CHAIN_d(w_j, S^)),  S^ = rn(S) the chunk-start state narrowed to bf16
    o_j          rn(CHAIN_i(M_ji, d_i; seed = CHAIN_d(q^_j, S^) * gam_j))        (the output, bf16)
    S'           CHAIN_i(k^_i, rn(d_i * dec_{63,i}); seed = S * gam_63)           (fp32, at a chunk's end)

Every scalar operation is explicit round-to-nearest (``__fadd_rn`` / ``__fmul_rn`` / ``__fmaf_rn`` /
``__fdiv_rn`` / ``__frsqrt_rn``; build ``--fmad=false --ftz=false``); ``expf`` and ``log1pf`` are the CUDA
toolkit's libdevice routines, so the toolkit release is part of the recipe (``CUDA_TOOLKIT``).

Schedule: every number below is ``isoexec/ops/schedule_policy.py``'s output (version ``POLICY_VERSION``), and it is
ONE value for both devices. ``cuda_defines()`` is the only way the block, the lane count and the contraction
step reach the kernels (the source refuses to compile without them and the module reads them back);
``tests/test_hetero_gdn_recipe_cpu.py`` holds the comparison.

  * the recurrence over tokens has no merge (a state can only be continued): rule 1, ``no_merge(BLOCK)``;
  * a contraction (a dot over the head's 128 elements, or over the rows of a chunk) has no cost parameter:
    rule 3 gives one segment per shard, ``G = 1``, reduced by its reducer -- one tensor-core accumulation,
    a single accumulator, hence sequential (``lanes(None) == 1``), in blocks of ``K_STEP``;
  * the l2-norm sum of squares has no cost parameter either: one segment of 128. Its reducer keeps one
    accumulator per thread of the warp that shares the row, so it runs ``L = lanes(L2_ACCUMULATORS)`` lanes
    over leaves of ``L2_LEAF`` consecutive elements (one 8-byte load): lane l owns elements
    ``k * LEAF * L + LEAF * l + j`` for visit ``k < K = 128 / (LEAF * L) = 1`` and ``j < LEAF`` -- with one
    visit, elements ``[4 l, 4 l + 4)`` -- as the fp32 chain ``acc = fma_rn(x, x, acc)`` from +0, j ascending;
    the lanes combine by the butterfly ``acc[l] = add_rn(acc[l], acc[l ^ s])``, s = 1, 2, .., L / 2 (the
    adjacent-pair tree). This is the vocabulary of ``ops/norms/norms_sm100/schedule.py``;
  * the fp32 sums of the chunk-interior solve are the same kind of reducer: several fma chains of one thread
    (``lanes(X_BLOCK_ACCUMULATORS)`` over the 16 terms inside a block, ``lanes(X_ROW_ACCUMULATORS)`` over the
    64 earlier rows), leaves of ``X_LEAF`` consecutive terms (one 16-byte load), one visit per lane, combined
    by the adjacent-pair tree.

What the recipe does not cover: the backward (each side runs FLA's chunked backward on the forward's saved
intermediates; it is not bitwise), and execution choices (launch structure, CTA splits, plans), which a battery
gates bit-identical.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from isoexec.core.registry import ImplSpec
from isoexec.ops import schedule_policy as policy

RECIPE_ID = "hetero_gdn_cpr_v1"
#: Arch-neutral: the Hopper engine and the Blackwell trainer record the SAME string.
IMPL_ID = "hetero_gdn_cpr_v1"
VERSION = 1
TWIN_CLASS = "gdn.hetero_gdn_cpr_v1"
#: The ops the one kernel computes (``gdn.core`` owns the two preparation stages).
OPS = ("gdn.core", "gdn.l2norm", "gdn.gating")
OWNED = ("gdn.l2norm", "gdn.gating")

POLICY_VERSION = policy.VERSION

#: head_k_dim == head_v_dim: the only geometry the source is built for.
HEAD_DIM = 128
#: The recurrence blocks built from this source and checked bitwise. The upper end is the shared-memory bound of
#: this layout (one CTA holds the chunk's tiles; the same bound ``ops/kda/schedule.py`` records for its sibling).
BLOCKS = (64,)
BLOCK = max(BLOCKS)
#: One tensor-core update: the k extent of ``mma.sync.m16n8k16``.
K_STEP = 16
#: Independent accumulators the l2-norm reducer keeps for one row: one per thread of the warp sharing it.
L2_ACCUMULATORS = 32
#: Terms per l2-norm leaf (one lane's fma chain): ``HEAD_DIM / lanes``.
L2_LEAF = 4
#: Terms per leaf of the chunk-interior fp32 sums (``x_block``, ``p_entry``), and their accumulators: one per leaf.
X_LEAF = 4
X_BLOCK_ACCUMULATORS = 4     # a 16-term sum inside one 16-row block
X_ROW_ACCUMULATORS = 16      # a sum over the up-to-64 earlier rows of the chunk
L2_EPS = 1e-6
SOFTPLUS_THRESHOLD = 20.0

NUMERICS_FLAGS = ("--fmad=false", "--ftz=false", "-prec-div=true", "-prec-sqrt=true")
#: The CUDA toolkit release both sides build with. ``expf`` / ``log1pf`` are libdevice routines whose instruction
#: sequence belongs to the toolkit; the Hopper evidence and the twin bundle were produced with this release.
CUDA_TOOLKIT = "13.0.88"
TENSOR_CORE_INSTRUCTION = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
#: The executions of the program in ``hetero_gdn/kernels`` (directory, the arch tags it is built for, and the
#: tensor-core instructions it issues). All are under the tree digest, so under ``digest()`` on both sides.
EXECUTIONS = {
    "portable": {"dir": "core", "archs": ("sm90", "sm100"), "tensor_core": (TENSOR_CORE_INSTRUCTION,)},
    "hopper": {"dir": "core_sm90", "archs": ("sm90",),
               "tensor_core": ("wgmma.mma_async.sync.aligned.m64n{16,32,64,128}k16.f32.bf16.bf16",
                               TENSOR_CORE_INSTRUCTION)},
    # The Hopper execution's sources compiled for sm_100a with -DGDN_CHAINS_TCGEN05=1: every wgmma chain of the chunk
    # form is the same K16 chain on tcgen05 (seed stored into tensor memory, every step accumulating); the
    # record, decode, Gram rows and solve are the Hopper execution's. Written on a Hopper host; it runs on the
    # Blackwell host (gdn_sm100_90/tests/test_tcgen05_gpu.py).
    "tcgen05": {"dir": "core_sm90", "archs": ("sm100",),
                "tensor_core": ("tcgen05.mma.cta_group::1.kind::f16 (M 64, N {16,32,64,128}, K 16; fp32 accumulator "
                                "in tensor memory)", TENSOR_CORE_INSTRUCTION)},
}

TREE = Path(__file__).resolve().parent / "hetero_gdn"


class RecipeError(ValueError):
    """A geometry or build the recipe does not define on both devices."""


# ---------------------------------------------------------------------------------------- the schedule
def segments() -> policy.Segments:
    """Rule 1 for the recurrence: segments of its exact block anchored at position 0, one continued chain."""
    return policy.no_merge(BLOCK)


def contraction(n: int) -> policy.Segments:
    """Rule 3 for a tensor-core dot over ``n`` positions (128 head elements, or the 64 rows of a chunk): no cost
    parameter, so one segment; the reducer advances in blocks of ``K_STEP``."""
    return policy.reduce(n, b=K_STEP)


def contraction_lanes() -> int:
    """A tensor-core accumulation keeps one accumulator per output: sequential."""
    return policy.lanes(None)


def l2_segments() -> policy.Segments:
    """Rule 3 for the l2-norm sum of squares over the head's elements: one segment, whole leaves."""
    return policy.reduce(HEAD_DIM, b=L2_LEAF)


def l2_lanes() -> int:
    return policy.lanes(L2_ACCUMULATORS)


def x_lanes(terms: int) -> int:
    """Lanes of a chunk-interior fp32 sum over ``terms`` positions (16: inside a block; 64: over earlier rows)."""
    if terms not in (16, 64):
        raise RecipeError(f"the chunk-interior solve sums 16 or 64 terms, not {terms}")
    return policy.lanes(X_BLOCK_ACCUMULATORS if terms == 16 else X_ROW_ACCUMULATORS)


#: How decode realises a chain over the chunk's rows. The schedule's chain is its four K16 steps with +0 operands
#: past the output's row; the decode kernels of both executions run the K-step skip -- the schedule reference's
#: proved step program ``prog.chain64.prune`` (project-x ``isoexec_schedule/gdn/hardware.py``; finite operands):
#: steps ``0 .. row div 16`` (``decode_k16_steps``). A skipped step has all-zero products, step 0 always runs, an
#: executed step never returns -0 and a zero step leaves another accumulator unchanged, so the accumulator after
#: the last executed step is the one after step 3. The literal reference evaluates all four steps; the battery
#: holds both executions' decode to it bit for bit.
DECODE_STEP_PROGRAM = "prog.chain64.prune"


def decode_k16_steps(row: int) -> tuple[int, ...]:
    """The K16 steps of a chain over the chunk's rows that decode executes for an output at chunk row ``row``."""
    if not 0 <= row < BLOCK:
        raise RecipeError(f"chunk row {row} outside [0, {BLOCK})")
    return tuple(range(row // K_STEP + 1))


def schedule() -> dict:
    """The bound schedule, as plain data: what the loaded module's ``schedule()`` must read back, plus the
    reducer interiors a CPU test compares with the source."""
    seg, l2, dot_d, dot_i = segments(), l2_segments(), contraction(HEAD_DIM), contraction(BLOCK)
    for name, s, want in (("l2", l2, HEAD_DIM), ("dot over d", dot_d, HEAD_DIM), ("dot over rows", dot_i, BLOCK)):
        if (s.S, s.G, s.merge) != (want, 1, "tree"):
            raise RecipeError(f"policy {POLICY_VERSION} gives {name} {s}; this source reduces it as one segment")
    if l2_lanes() * L2_LEAF != HEAD_DIM:
        raise RecipeError(f"{l2_lanes()} lanes of {L2_LEAF}-term leaves do not tile {HEAD_DIM} elements")
    return {
        "policy": POLICY_VERSION,
        "recurrence": {"split": f"anchored({seg.S})", "combine": seg.merge, "block": seg.S},
        "l2": {"segment": l2.S, "segments": l2.G, "lanes": l2_lanes(), "leaf": L2_LEAF, "combine": "adjacent-pair tree"},
        "contraction": {"over_d": dot_d.S, "over_rows": dot_i.S, "segments": 1, "lanes": contraction_lanes(),
                        "k_step": K_STEP, "order": "ascending",
                        "steps_over_d": dot_d.S // K_STEP, "steps_over_rows": dot_i.S // K_STEP,
                        "past_the_row": "literal +0 operands", "decode_step_program": DECODE_STEP_PROGRAM},
        "solve": {"leaf": X_LEAF, "lanes_block": x_lanes(16), "lanes_rows": x_lanes(64), "combine": "adjacent-pair tree"},
    }


def module_schedule() -> dict:
    """What a module built from ``cuda_defines()`` reports through its ``schedule()`` binding."""
    return {"head_dim": HEAD_DIM, "chunk": segments().S, "l2_lanes": l2_lanes(), "l2_leaf": L2_LEAF, "k_step": K_STEP}


def cuda_defines() -> tuple[str, ...]:
    """The schedule as compiler definitions: the only place the kernels get it from."""
    s = schedule()
    return (f"-DGDN_HET_CHUNK={s['recurrence']['block']}", f"-DGDN_HET_L2_LANES={s['l2']['lanes']}",
            f"-DGDN_HET_K_STEP={s['contraction']['k_step']}")


# ---------------------------------------------------------------------------------------- geometry
def refuse_reason(num_k_heads: int, num_v_heads: int, head_k_dim: int, head_v_dim: int) -> str | None:
    """Why the class has no kernel for this GDN geometry; None if it has."""
    if (head_k_dim, head_v_dim) != (HEAD_DIM, HEAD_DIM):
        return (f"head dims ({head_k_dim}, {head_v_dim}): {RECIPE_ID} is defined and hashed at "
                f"head_k_dim = head_v_dim = {HEAD_DIM} only")
    if num_k_heads <= 0 or num_v_heads % num_k_heads:
        return f"{num_v_heads} value heads are not a multiple of {num_k_heads} key heads"
    return None


def check_geometry(num_k_heads: int, num_v_heads: int, head_k_dim: int, head_v_dim: int, *,
                   where: str = "hetero GDN") -> None:
    why = refuse_reason(num_k_heads, num_v_heads, head_k_dim, head_v_dim)
    if why is not None:
        raise RecipeError(f"{where}: {why}")


# ---------------------------------------------------------------------------------------- identity
def constants() -> dict:
    return {
        "recipe": RECIPE_ID,
        "impl": IMPL_ID,
        "version": VERSION,
        "ops": list(OPS),
        "head_dim": HEAD_DIM,
        "schedule": schedule(),
        "defines": list(cuda_defines()),
        "l2_eps": L2_EPS,
        "softplus_threshold": SOFTPLUS_THRESHOLD,
        "tensor_core": TENSOR_CORE_INSTRUCTION,
        "executions": {k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()}
                       for k, v in EXECUTIONS.items()},
        "numerics_flags": list(NUMERICS_FLAGS),
        "cuda_toolkit": CUDA_TOOLKIT,
    }


@lru_cache(None)
def source_digest() -> str:
    """SHA-256 of the source tree as it is on disk (``ops/_hetero_build``): both sides hash the same files, the
    other side's execution included."""
    from isoexec.ops._hetero_build import tree_digest

    return tree_digest(str(TREE))


@lru_cache(None)
def digest() -> str:
    """24 hex digits over the published constants and the sources: what the two sides compare."""
    blob = json.dumps({"constants": constants(), "sources": source_digest()}, sort_keys=True,
                      separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:24]


def record() -> dict:
    """What a peer must match to claim the same GDN core (symmetric: names no side)."""
    return {"impl_id": IMPL_ID, "recipe": RECIPE_ID, "version": VERSION, "block": BLOCK, "head_dim": HEAD_DIM,
            "policy": POLICY_VERSION, "cuda_toolkit": CUDA_TOOLKIT, "recipe_digest": digest()}


_BOTH = frozenset({"sm90", "sm100"})

#: One declaration for both sides. One impl id serves the engine and the trainer (the same kernel), so there is
#: nothing for a registry twin class to equate; ``TWIN_CLASS`` keys the batteries in ``core/registry.TWIN_PROOFS``.
IMPLS: tuple[ImplSpec, ...] = tuple(
    ImplSpec(op=op, impl_id=IMPL_ID, version=VERSION, supported_archs=_BOTH) for op in OPS
)

__all__ = [
    "BLOCK",
    "BLOCKS",
    "CUDA_TOOLKIT",
    "DECODE_STEP_PROGRAM",
    "EXECUTIONS",
    "HEAD_DIM",
    "IMPLS",
    "IMPL_ID",
    "K_STEP",
    "L2_ACCUMULATORS",
    "L2_LEAF",
    "NUMERICS_FLAGS",
    "OPS",
    "OWNED",
    "POLICY_VERSION",
    "RECIPE_ID",
    "RecipeError",
    "TREE",
    "TWIN_CLASS",
    "VERSION",
    "check_geometry",
    "constants",
    "contraction",
    "contraction_lanes",
    "cuda_defines",
    "digest",
    "l2_lanes",
    "l2_segments",
    "module_schedule",
    "record",
    "refuse_reason",
    "schedule",
    "segments",
    "source_digest",
    "x_lanes",
]
