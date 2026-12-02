"""The GQA attention recipe of the heterogeneous op class: the ONE module ``gqa_sm90_100`` (Hopper) and
``gqa_sm100_90`` (Blackwell) both bind. Import-light: no torch, no kernels.

Numerical program -- upstream ``hetero_attn_segtree_v1`` (``hetero_attn/kernels/RECIPE.md`` §2, §2.6):
forward causal GQA attention at head dim 128, bf16 in and out. Per row: its valid keys are a prefix
``[0, border)``; they are cut into segments of ``SEG_KEYS`` keys anchored at key 0; a segment is one online
softmax over the global 128-key tiles in ascending order from a fresh state (FP32, exp variant
``mufu``); the segments' ``(M, L, O)`` are merged by the canonical adjacent-pair tree (lower index left) and the
root is finalized once (``out`` rounded to bf16, ``lse`` natural-log FP32). A row's bits are a function of its
query row, its keys/values ``[0, border)``, the scale and SEG: never of the batch, the query count of the call,
the key count of the call, the head packing or which kernel served it.

What IsoExec binds that upstream does not define (decisions; the digest covers the constants):

  * Upstream takes one dense rectangle per call (``q [B, Sq, Hq, 128]``, ``k, v [B, Sk, Hkv, 128]``,
    bottom-right causal). IsoExec's packed (trainer) and paged (engine) calls are mapped onto rectangles by
    ``hetero_attn/plan.py`` -- ownership only: sequence ``b`` with ``q_b`` queries right-aligned to ``k_b`` keys
    sits at row offset ``(k_b - q_b) - (Sk - Sq)`` of a rectangle with ``Sk >= k_b``, where each of its rows has
    exactly its own border. K and V rows at and past ``k_b`` are written as +0 (what the kernels' out-of-bounds
    TMA fill gives a standalone call, RECIPE §2.1).
  * ``SEG_KEYS`` is upstream's deployment constant (policy 2: 8192 at head dim 128). IsoExec's schedule
    policy (target batch, longest context) does not apply to this class.
  * Geometry both devices can run: head dim 128 only (the 27B model's 256 has no kernel on either device);
    ``Hq / Hkv`` in ``GROUP_RATIOS`` (the Blackwell prefill kernel's set; the Hopper kernels accept more, and
    refuse here so that a ratio only one side can run is not silently Hopper-only).
  * The softmax scale is a host value: ``scale_log2 = fp32(fp32(scale) * fp32(log2 e))`` (``scale_log2_bits``).
  * Backward is not part of the recipe: each side runs its arch family's GQA backward on the saved
    ``(q, k, v, out, lse)``.
"""

from __future__ import annotations

import hashlib
import json
import struct
from functools import lru_cache
from pathlib import Path

from isoexec.core.registry import ImplSpec

RECIPE_ID = "hetero_attn_segtree_v1"
#: Arch-neutral ids: the Hopper engine and the Blackwell trainer record the SAME strings.
IMPL_ID = "hetero_attn_segtree_v1"
TRAINER_IMPL = "hetero_attn_segtree_v1_varlen"
PAGED_IMPL = "hetero_attn_segtree_v1_paged"
VERSION = 1
TWIN_CLASS = "attention.gqa_hetero_attn_segtree_v1"

HEAD_DIM = 128
#: The numerical KV tile (every tile boundary is a max / rescale point).
KEY_TILE = 128
#: Segment span in keys (upstream ``attention/segments.py`` policy 2). A CPU test reads it back from the vendored file.
SEG_KEYS = 8192
SEG_POLICY = 2
#: Production exp variant A (``mufu``); the extension argument is 0.
VARIANT = "mufu"
VARIANT_ARG = 0
#: ``Hq / Hkv`` both devices' kernels serve at every call shape.
GROUP_RATIOS = (1, 2, 4, 8, 16)

NUMERICS_FLAGS = ("--fmad=false", "--ftz=false", "-prec-div=true", "-prec-sqrt=true")

TREE = Path(__file__).resolve().parent / "hetero_attn"

_LOG2E_F32 = struct.unpack("<f", struct.pack("<I", 0x3FB8AA3B))[0]


class RecipeError(ValueError):
    """An attention geometry the recipe does not define on both devices."""


def _f32(x: float) -> float:
    """Round a double to FP32 (round-to-nearest-even), returned as the double that equals it."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


@lru_cache(64)
def scale_log2_bits(softmax_scale: float) -> int:
    """RECIPE §2: ``fp32(fp32(scale) * fp32(log2 e))`` as a uint32 bit pattern.

    The product of two FP32 values is exact in a double (48 significant bits), so rounding it once to FP32 is
    the IEEE single-precision product upstream computes with numpy; a CPU test compares the two.
    """
    return struct.unpack("<I", struct.pack("<f", _f32(float(softmax_scale)) * _LOG2E_F32))[0]


def refuse_reason(head_dim: int, num_q_heads: int, num_kv_heads: int, head_dim_v: int | None = None) -> str | None:
    """Why the class has no kernel for this attention geometry (on at least one device); None if it has."""
    dv = head_dim if head_dim_v is None else head_dim_v
    if head_dim != HEAD_DIM or dv != HEAD_DIM:
        return (f"head dim {head_dim} (V {dv}): {RECIPE_ID} is defined and hashed at head dim {HEAD_DIM} only, on "
                f"both devices. A {head_dim}-wide kernel is a recipe extension (key tile, shared-memory budget, a new "
                f"reference and new hash bundles from both devices), not a binding")
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads:
        return f"{num_q_heads} query heads are not a multiple of {num_kv_heads} kv heads"
    ratio = num_q_heads // num_kv_heads
    if ratio not in GROUP_RATIOS:
        return (f"Hq / Hkv = {ratio}: the Blackwell prefill kernel is built for {GROUP_RATIOS} only, so the class "
                f"refuses the ratio on both devices")
    return None


def check_geometry(head_dim: int, num_q_heads: int, num_kv_heads: int, head_dim_v: int | None = None, *,
                   where: str = "hetero GQA") -> None:
    why = refuse_reason(head_dim, num_q_heads, num_kv_heads, head_dim_v)
    if why is not None:
        raise RecipeError(f"{where}: {why}")


def segment_count(border: int) -> int:
    return 0 if border <= 0 else -(-border // SEG_KEYS)


def constants() -> dict:
    return {
        "recipe": RECIPE_ID,
        "impl": IMPL_ID,
        "version": VERSION,
        "head_dim": HEAD_DIM,
        "key_tile": KEY_TILE,
        "seg_keys": SEG_KEYS,
        "seg_policy": SEG_POLICY,
        "variant": VARIANT,
        "group_ratios": list(GROUP_RATIOS),
        "causal": "bottom_right",
        "pad_kv": "+0",
        "scale": "fp32(fp32(scale)*0x3FB8AA3B)",
        "numerics_flags": list(NUMERICS_FLAGS),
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
    """What a peer must match to claim the same GQA core (symmetric: names no side)."""
    return {"impl_id": IMPL_ID, "recipe": RECIPE_ID, "version": VERSION, "seg_keys": SEG_KEYS, "head_dim": HEAD_DIM,
            "variant": VARIANT, "recipe_digest": digest()}


_BOTH = frozenset({"sm90", "sm100"})

#: One declaration for both sides: the trainer's packed core and the engine's paged core, one twin class.
IMPLS: tuple[ImplSpec, ...] = (
    ImplSpec(op="attention.core.gqa", impl_id=TRAINER_IMPL, version=VERSION, supported_archs=_BOTH,
             twin_class=TWIN_CLASS),
    ImplSpec(op="attention.core.gqa", impl_id=PAGED_IMPL, version=VERSION, supported_archs=_BOTH,
             twin_class=TWIN_CLASS),
)

__all__ = [
    "GROUP_RATIOS",
    "HEAD_DIM",
    "IMPLS",
    "IMPL_ID",
    "KEY_TILE",
    "NUMERICS_FLAGS",
    "PAGED_IMPL",
    "RECIPE_ID",
    "RecipeError",
    "SEG_KEYS",
    "TRAINER_IMPL",
    "TWIN_CLASS",
    "VARIANT",
    "VARIANT_ARG",
    "VERSION",
    "check_geometry",
    "constants",
    "digest",
    "record",
    "refuse_reason",
    "scale_log2_bits",
    "segment_count",
    "source_digest",
]
