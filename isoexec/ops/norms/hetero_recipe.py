"""The norm recipe of the heterogeneous op class: the ONE module ``norms_sm90_100`` (Hopper) and
``norms_sm100_90`` (Blackwell) both bind. Import-light: no torch, no kernels.

Operators: ``norms.rms.{pre_attn,pre_mlp,final}`` (RMSNorm), the fused residual join + RMSNorm on the same op
ids, and ``norms.gated_out`` (the GDN gated output norm). One kernel source for both devices: ``norms_sm90/csrc``
compiled for sm_90a and for sm_100a under the class profile (``ops/_hetero_source.py``). No tensor-core
instruction; every rounding point is an explicit ``__f*_rn`` intrinsic.

Numerical program, for a row of width N (all fp32, round-to-nearest-even, no fma):

    v        the exact fp32 value of the bf16 input; fused add: v = rn_bf16(add_rn(x, r)), which is also stored
    ssq      the schedule below
    rstd     = frsqrt_rn(add_rn(div_rn(ssq, N), eps))          correctly rounded 1/sqrt (libdevice sequence over
                                                                 rsqrt.approx.ftz.f32)
    y        = rn_bf16(mul_rn(mul_rn(v, rstd), g)),  g = w | add_rn(1, w)
    gated    y = rn_bf16(mul_rn(mul_rn(mul_rn(v, rstd), g), silu(z))),  silu(z) = div_rn(z, add_rn(1, expf(-z)))
             (libdevice expf of the pinned toolkit: fma / ex2.approx.ftz.f32)

Schedule of the sum of squares -- every number from :mod:`isoexec.ops.schedule_policy` (version 7.4):

  * segments: the hidden axis of a norm is not sharded (``HIDDEN_SHARDS = 1``) and the sum has no cost
    parameters, so rule 3 gives ONE segment, the row: ``policy.reduce(N) = (S = N, G = 1)``;
  * lanes: ``L`` = the largest power of two <= ``policy.lanes(ACCUMULATORS)`` that divides ``S / LEAF``.
    ``ACCUMULATORS`` is the hardware specification of the reducer and the class states ONE value for both
    devices, the deployment minimum: 32 (one warp shares a row). ``norms_sm90`` keeps 32 at every width;
    ``norms_sm100`` keeps 128 at its swept widths (5120 among them: 128 lanes x 5 visits, its recipe v2) and 32
    elsewhere. min(32, 128) = 32, so at 5120 the class runs 32 lanes x 20 visits. 128 was not chosen: it is
    measured on Blackwell only (never on Hopper), while the 32-lane kernel is the shipped, measured kernel of
    BOTH families (norms_sm90 everywhere; norms_sm100 recipe v1), so it is the value both architectures run.
    The GDN value-head width 128 gives 16 lanes x 1 visit on both families already.
  * reducer interior (fixed DAG, position-only): leaf = 8 consecutive columns; lane l owns columns
    ``k * 8L + 8l + j`` (k = 0..K-1, j = 0..7); lane chain from +0, k then j ascending,
    ``acc = add_rn(acc, mul_rn(v, v))``; combine = butterfly over the lanes with strides L/2, ..., 1,
    ``acc[l] = add_rn(acc[l], acc[l ^ s])``; the row's sum is lane 0's value.

The backward (weight-gradient sum over the rows of a call) has no engine twin and is not part of the recipe:
both sides run the same source's backward, compiled for their device.

The fused add + RMSNorm EPILOGUE of the row-parallel owner collective (``collectives/pik`` ``owner_lamport``)
reproduces this same 32-lane program at every N % 256 == 0. Under the class the collective's leaves are the class
GEMM's FP32 nodes (``ops/mm/hetero_recipe``), and ``pik.owner.fuses_norm_impl`` lists ``ADD_RMS_IMPL`` in its
class set (``_CLASS_NORM_IMPLS``, apart from the arch family's ``_NORM_IMPLS``): a pair fuses only after the
owner path's group-agreed live bit compare against the legacy tree followed by THIS standalone kernel, so the
standalone kernel stays the program and the reference; a refused class runs it unfused.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from isoexec.core.registry import ImplSpec, OneOf
from isoexec.ops import schedule_policy as policy

RECIPE_ID = "hetero_rms_lanes32_v1"
VERSION = 1
#: Arch-neutral impl ids: the Hopper engine and the Blackwell trainer record the same strings.
RMS_IMPL = "hetero_rms_v1"
ADD_RMS_IMPL = "hetero_add_rms_v1"
GATED_IMPL = "hetero_gated_v1"
IMPL_ID = RMS_IMPL
#: Key of the cross-device batteries in ``core/registry.TWIN_PROOFS`` (see ``ops/mm/hetero_recipe.py`` for why
#: the ImplSpecs carry no ``twin_class``: one impl id on both devices leaves the registry nothing to equate).
TWIN_CLASS = "norms.hetero_rms_lanes32_v1"

POLICY_VERSION = policy.VERSION
#: d_max of the hidden axis: it is not sharded.
HIDDEN_SHARDS = 1
#: Columns per leaf: one 16-byte load of bf16.
LEAF = 8
#: Independent accumulators for one row, the reducer's hardware specification: ONE value for both devices, the
#: deployment minimum (norms_sm90: 32 everywhere; norms_sm100: 128 at its swept widths, 32 elsewhere).
ACCUMULATORS = 32
#: What each arch family keeps at the 27B hidden width, for the record (not read by anything but the CPU test).
FAMILY_ACCUMULATORS_AT_5120 = {"sm90": 32, "sm100": 128}

#: The widths the 27B model normalizes: the residual stream and the GDN value head.
WIDTHS_27B = {"hidden": 5120, "gdn_value_head": 128}

#: The one source both devices compile, and the binding module both sides instantiate (``_hetero_source.rebind``).
CSRC = Path(__file__).resolve().parent / "norms_sm90" / "csrc"
SOURCES = ("host.cpp", "launch_fwd.cu", "launch_bwd.cu")
HEADERS = ("common.cuh", "fwd.cuh", "bwd.cuh", "plan.h", "launch.h")
BINDING = Path(__file__).resolve().parent / "norms_sm90" / "ops.py"
EXTRA_CUDA_FLAGS = ("-Xptxas=-warn-spills",)


class RecipeError(ValueError):
    """A width the recipe has no fold for."""


def supported(width: int) -> bool:
    return width > 0 and (width % 256 == 0 or width in (128, 384))


def segment(width: int) -> policy.Segments:
    """Rule 3 with no hardware specification: one segment per shard of the hidden axis."""
    return policy.reduce(width // HIDDEN_SHARDS)


def lanes(width: int) -> tuple[int, int]:
    """``(L, K)``: lanes and leaves per lane on the policy's segment of ``width``."""
    if not supported(width):
        raise RecipeError(f"{RECIPE_ID} has no fold for width {width} (N % 256 == 0, 128 or 384)")
    seg = segment(width)
    leaves, cap, L = seg.S // LEAF, policy.lanes(ACCUMULATORS), 1
    while L * 2 <= cap and leaves % (L * 2) == 0:
        L *= 2
    return L, leaves // L


def members(width: int, lane: int) -> tuple[int, ...]:
    """The columns of ``lane``, in the order its chain adds them."""
    L, K = lanes(width)
    return tuple(k * LEAF * L + LEAF * lane + j for k in range(K) for j in range(LEAF))


def strides(width: int) -> tuple[int, ...]:
    """The butterfly's strides, in order."""
    L, _ = lanes(width)
    return tuple(L >> i for i in range(1, L.bit_length()))


def constants() -> dict:
    return {
        "recipe": RECIPE_ID, "version": VERSION, "impls": [RMS_IMPL, ADD_RMS_IMPL, GATED_IMPL],
        "policy_version": POLICY_VERSION, "hidden_shards": HIDDEN_SHARDS, "leaf": LEAF,
        "accumulators": ACCUMULATORS, "lanes_27b": {k: list(lanes(n)) for k, n in sorted(WIDTHS_27B.items())},
        "lane_chain": "from +0, k then j ascending: add_rn(acc, mul_rn(v, v))",
        "combine": "butterfly strides L/2..1: add_rn(acc[l], acc[l^s]); lane 0",
        "rstd": "frsqrt_rn(add_rn(div_rn(ssq, N), eps))",
        "output": "rn_bf16(mul_rn(mul_rn(v, rstd), g)); gated: one more mul_rn by div_rn(z, add_rn(1, expf(-z)))",
        "fused_add": "v = rn_bf16(add_rn(x, r)), stored",
    }


def source_files() -> tuple[Path, ...]:
    return (*(CSRC / f for f in (*SOURCES, *HEADERS)), BINDING)


@lru_cache(None)
def source_digest() -> str:
    from isoexec.ops._hetero_source import files_digest

    return files_digest(source_files())


@lru_cache(None)
def digest() -> str:
    from isoexec.ops._hetero_source import recipe_digest

    return recipe_digest(constants(), source_digest())


_BOTH = frozenset({"sm90", "sm100"})
RMS_STAGES = ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final")
_CONV = {"convention": OneOf("rms", "rms_zero_centered")}

#: One declaration for both sides.
IMPLS: tuple[ImplSpec, ...] = (
    *(ImplSpec(op=s, impl_id=RMS_IMPL, version=VERSION, supported_archs=_BOTH, inputs=dict(_CONV)) for s in RMS_STAGES),
    *(ImplSpec(op=s, impl_id=ADD_RMS_IMPL, version=VERSION, supported_archs=_BOTH, inputs=dict(_CONV))
      for s in RMS_STAGES),
    ImplSpec(op="norms.gated_out", impl_id=GATED_IMPL, version=VERSION, supported_archs=_BOTH,
             inputs={"convention": OneOf("gated_rms_zero_centered")}),
)

__all__ = ["ACCUMULATORS", "ADD_RMS_IMPL", "GATED_IMPL", "HIDDEN_SHARDS", "IMPLS", "IMPL_ID", "LEAF", "RECIPE_ID",
           "RMS_IMPL", "RMS_STAGES", "RecipeError", "TWIN_CLASS", "VERSION", "WIDTHS_27B", "constants", "digest",
           "lanes", "members", "segment", "source_digest", "strides", "supported"]
