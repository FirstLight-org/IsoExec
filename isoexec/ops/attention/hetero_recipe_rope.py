"""The RoPE and fused q/k-norm + RoPE recipe of the heterogeneous op class: the ONE module ``rope_sm90_100``
(Hopper) and ``rope_sm100_90`` (Blackwell) both bind, for ``norms.qk`` and ``rope.apply``. Import-light.

One kernel source for both devices: ``rope_sm90/csrc`` (explicit round-to-nearest intrinsics; ``rope_sm100``'s
kernels state the same recipe, "bit-for-bit rope_sm90 v1", from an sm100-tuned copy) compiled for sm_90a and
sm_100a under the class profile. The source has no ``expf`` / libm call on a forward path.

**The cos/sin table is part of the recipe.** The arch families fill it on the device with the device libm's
double ``cos`` / ``sin``; two devices then depend on two libdevice builds agreeing in the last bit. The class
builds it on the CPU from a definition by correct rounding (``hetero_rope/table.py``):

    inv_j = RN64(1 / RN64(theta ** (2j / rotary_dim)));  angle = RN64(p * inv_j)
    T[p, j] = RN32(cos(angle));  T[p, h + j] = RN32(sin(angle))

and pins its SHA-256 for the 27B constants (``TABLE_SHA256``; every one of its 16,777,216 entries was checked
against multiprecision evaluation). The builder refuses a table whose digest differs from the pin.

q/k norm, per (token, head) row ``x[0..D)``, fp32, round-to-nearest, no fma:

    ss   = sum of x_i * x_i   -- schedule below
    inv  = div_rn(1, sqrt_rn(add_rn(div_rn(ss, D), eps32)))
    n_i  = mul_rn(mul_rn(x_i, inv), g_i),  g_i = add_rn(1, w_i) (rms_zero_centered)
    rotation of lanes j < rotary_dim / 2 (neox pairs (j, j + h)):
           y_j = sub_rn(mul_rn(n_j, c), mul_rn(n_{j+h}, s));  y_{j+h} = add_rn(mul_rn(n_{j+h}, c), mul_rn(n_j, s))
    one round to the operand dtype; lanes >= rotary_dim are the normalized values.

Schedule of ``ss``, from :mod:`isoexec.ops.schedule_policy` (version 7.4). The reduced axis is the head
dimension, which TP does not shard (TP shards heads; a head is a row), so rule 3 gives one segment:
``policy.reduce(D) = Segments(S = D, G = 1, "tree")``. The reducer's hardware specification is ONE value for
both sides: ``ACCUMULATORS = 256`` independent accumulators per row (128 threads x one adjacent element pair),
so ``L = min(policy.lanes(256), D)``: at the 27B head dimension 256, 256 lanes of ONE term each. The lanes
combine by the adjacent tree with ascending span (1, 2, 4, ..., L / 2), lower index on the left -- a balanced
binary tree over the D squares. Both families' kernels already evaluate exactly this tree.

Standalone ``rope.apply`` (rows without a q/k norm; not on the 27B path) is the same rotation on the operand.
Backward (trainer) is outside the recipe.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from isoexec.core.registry import ImplSpec, OneOf
from isoexec.ops import schedule_policy as policy

RECIPE_ID = "hetero_qk_norm_rope_v1"
VERSION = 1
ROPE_IMPL = "hetero_table_v1"
QK_IMPL = "hetero_qk_norm_rope_v1"
IMPL_ID = QK_IMPL
TWIN_CLASS = "attention.hetero_qk_norm_rope_v1"
POLICY_VERSION = policy.VERSION

#: The reducer's hardware specification, ONE value for both sides: independent accumulators per (token, head).
ACCUMULATORS = 256
FAMILY_ACCUMULATORS = {"sm90": 256, "sm100": 256}
HEAD_DIMS = (64, 128, 256)
HEAD_DIM_27B = 256
#: The gamma conventions the class declares (the 27B model's; ``rms`` is not claimed for the class).
CONVENTIONS = ("rms_zero_centered",)

#: 27B RoPE constants and the pinned table: (theta, rotary_dim, positions) -> SHA-256 (hetero_rope/table.sha256).
ROPE_27B = {"theta": 1e7, "rotary_dim": 64, "positions": 262144, "mrope_section": (11, 11, 10), "mrope_interleaved": True}
TABLE_SHA256: dict[tuple[float, int, int], str] = {
    (1e7, 64, 262144): "b7ad5974dda895c0a3aa04cce346ff06befeedd95101319531156e9a27267e31",
}
TABLE_DEFINITION = ("inv_j = RN64(1 / RN64(theta ** (2j / rot))); angle = RN64(p * inv_j); "
                    "T[p, j] = RN32(cos(angle)); T[p, h + j] = RN32(sin(angle))")

_HERE = Path(__file__).resolve().parent
CSRC = _HERE / "rope_sm90" / "csrc"
SOURCES = ("bindings.cpp", "rope.cu", "qknorm.cu")
HEADERS = ("common.cuh",)
PYTHON = (_HERE / "rope_sm90" / "ops.py", _HERE / "rope_sm90" / "reference.py", _HERE / "hetero_rope" / "table.py",
          _HERE / "hetero_rope" / "binding.py")


def segment(head_dim: int) -> policy.Segments:
    """Rule 3 on an unsharded axis with no hardware specification for the segment: one segment, the row."""
    return policy.reduce(int(head_dim))


def lanes(head_dim: int) -> tuple[int, int]:
    """``(L, K)``: the largest power of two ``<= policy.lanes(ACCUMULATORS)`` dividing the segment; K terms each."""
    s = segment(head_dim).S
    L = 1
    while 2 * L <= policy.lanes(ACCUMULATORS) and s % (2 * L) == 0:
        L *= 2
    return L, s // L


def members(head_dim: int, lane: int) -> tuple[int, ...]:
    L, K = lanes(head_dim)
    return tuple(lane + L * i for i in range(K))


def spans(head_dim: int) -> tuple[int, ...]:
    """The lane combine: adjacent tree, ascending span; ``lane[g] = add_rn(lane[g], lane[g + span])``."""
    L, _ = lanes(head_dim)
    out, span = [], 1
    while span < L:
        out.append(span)
        span *= 2
    return tuple(out)


def constants() -> dict:
    return {"recipe": RECIPE_ID, "version": VERSION, "rope_impl": ROPE_IMPL, "qk_impl": QK_IMPL,
            "policy": POLICY_VERSION, "accumulators": ACCUMULATORS, "conventions": list(CONVENTIONS),
            "lanes_27b": list(lanes(HEAD_DIM_27B)), "lane_combine": "adjacent tree, ascending span, lower left",
            "table": TABLE_DEFINITION,
            "table_sha256": {f"{t!r}|{r}|{p}": d for (t, r, p), d in sorted(TABLE_SHA256.items())}}


def source_files() -> tuple[Path, ...]:
    return (*(CSRC / f for f in (*SOURCES, *HEADERS)), *PYTHON)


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
    ImplSpec(op="rope.apply", impl_id=ROPE_IMPL, version=VERSION, supported_archs=_BOTH),
    # The fused kernel spans the q/k norm and the rotation: declared on both ops under one impl id.
    ImplSpec(op="norms.qk", impl_id=QK_IMPL, version=VERSION, supported_archs=_BOTH,
             inputs={"convention": OneOf(*CONVENTIONS)}),
    ImplSpec(op="rope.apply", impl_id=QK_IMPL, version=VERSION, supported_archs=_BOTH),
)

__all__ = ["ACCUMULATORS", "CONVENTIONS", "IMPLS", "IMPL_ID", "QK_IMPL", "RECIPE_ID", "ROPE_IMPL", "TABLE_SHA256",
           "TWIN_CLASS", "VERSION", "constants", "digest", "lanes", "members", "segment", "source_digest", "spans"]
