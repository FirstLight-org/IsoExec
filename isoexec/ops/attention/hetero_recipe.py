"""The GQA attention recipe of the heterogeneous op class: the ONE module ``gqa_sm90_100`` (Hopper) and
``gqa_sm100_90`` (Blackwell) both bind. Import-light: no torch, no kernels.

Numerical program -- ``hetero_attn_segtree_v2`` (``hetero_attn/v2/kernels/RECIPE.md`` §2, §2.6, §2.8): forward
causal GQA attention at head dim 128 or 256, bf16 in and out. Per row: its valid keys are a prefix
``[0, border)``; they are cut into segments of SEG keys anchored at key 0; a segment is one online softmax over
the global key tiles (``KEY_TILES``: 128 keys at head dim 128, 64 keys at head dim 256) in ascending order from a
fresh state (FP32, exp variant ``mufu``); the segments' ``(M, L, O)`` are merged by the canonical adjacent-pair
tree (lower index left) and the root is finalized once (``out`` rounded to bf16, ``lse`` natural-log FP32). A
row's bits are a function of its query row, its keys/values ``[0, border)``, the scale and SEG: never of the
batch, the query count of the call, the key count of the call, the head packing (any ``Hq / Hkv``) or which
kernel served it.

v2 is upstream's ``hetero_attn_segtree_v1`` at head dim 128, bit for bit (the committed B200 bundle validates
it), extended by IsoExec to head dim 256. The tile width there is a numerical decision both devices must
share: **64 keys** (RECIPE §2.8: Hopper's shared memory rules out 128 and 96; FA3's 80 is not a width the
Blackwell 2-CTA instruction accepts and would force 640-key pages and segments; 64 divides 128, so one page
multiple and one SEG granularity serve both head dims).

What IsoExec binds that upstream does not define (decisions; the digest covers the constants):

  * Upstream takes one dense rectangle per call (``q [B, Sq, Hq, 128]``, ``k, v [B, Sk, Hkv, 128]``,
    bottom-right causal). IsoExec's kernels (``hetero_attn/v2``: modified copies, each file's reason in
    ``v2/SOURCES.json``) take the packed (trainer) and paged (engine) calls themselves: sequence ``b`` has
    ``q_b`` queries right-aligned to its ``k_b`` keys, so query ``i`` has the border
    ``clamp(k_b - q_b + i + 1, 0, k_b)``; lengths, borders and the K/V tile addresses (through the engine's
    block table) are read on the device. Ownership only: a row's program is still §2 on (its query, its keys
    ``[0, border)``, scale, SEG). K/V rows at and past ``k_b`` inside the last tile are whatever the memory
    holds (finite); their scores are replaced by -inf and their P is +0 (§2.1, §2.2), so they are never
    observed -- tests compare against the literal reference, which writes them as +0.
  * A paged cache is read in place when a page holds whole key tiles (``PAGE_MULTIPLE``); any other page goes
    through the original mapping onto dense rectangles (``hetero_attn/plan.py``, the vendored v1 kernels:
    head dim 128 and power-of-two ``Hq / Hkv`` only).
  * ``SEG_KEYS`` is upstream's deployment constant (policy 2: 8192 at head dim 128). IsoExec's schedule
    policy (target batch, longest context) does not apply to this class.
  * Geometry both devices can run: head dims ``HEAD_DIMS``; ``Hq / Hkv`` in ``GROUP_RATIOS`` (packing is
    ownership: the decode kernel and Hopper's unpacked prefill take any ratio, Blackwell's prefill serves a
    ratio that is not a power of two as several launches over the same KV head; the set is the ratios the
    batteries cover).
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

RECIPE_ID = "hetero_attn_segtree_v2"
#: Arch-neutral ids: the Hopper engine and the Blackwell trainer record the SAME strings.
IMPL_ID = "hetero_attn_segtree_v2"
TRAINER_IMPL = "hetero_attn_segtree_v2_varlen"
PAGED_IMPL = "hetero_attn_segtree_v2_paged"
#: 2: head dim 256 (key tile 64) and every ``Hq / Hkv`` of ``GROUP_RATIOS``; head dim 128 is v1 bit for bit.
VERSION = 2
TWIN_CLASS = "attention.gqa_hetero_attn_segtree_v2"
#: The upstream recipe v2 equals at head dim 128 (its B200 hash bundle is this recipe's cross-device oracle).
UPSTREAM_RECIPE_ID = "hetero_attn_segtree_v1"

#: Head dims the recipe defines. Q, K and V share the head dim.
HEAD_DIMS = (128, 256)
#: The numerical KV tile per head dim, in keys (every tile boundary is a max / rescale point). 64 at head dim
#: 256 is the decision of RECIPE §2.8.
KEY_TILES = {128: 128, 256: 64}
#: Upstream's head dim and tile (the vendored v1 kernels, the rectangle path, the B200 bundle).
HEAD_DIM = 128
KEY_TILE = KEY_TILES[HEAD_DIM]
#: Segment span in keys (upstream ``attention/segments.py`` policy 2). A CPU test reads it back from the vendored file.
SEG_KEYS = 8192
SEG_POLICY = 2
#: Production exp variant A (``mufu``); the extension argument is 0.
VARIANT = "mufu"
VARIANT_ARG = 0
#: ``Hq / Hkv`` the class serves (ownership; 6 is the 27B model's: 24 / 4, and 12 / 2 or 6 / 1 on a TP rank).
GROUP_RATIOS = (1, 2, 3, 4, 6, 8, 16)
#: The ratios the vendored v1 kernels pack (the rectangle path's).
V1_GROUP_RATIOS = (1, 2, 4, 8, 16)

NUMERICS_FLAGS = ("--fmad=false", "--ftz=false", "-prec-div=true", "-prec-sqrt=true")

#: A paged KV cache is read in place (TMA boxes straight from the pages) when its page is a multiple of this:
#: a key tile (of either head dim) then never crosses a page. Ownership, not part of the program.
PAGE_MULTIPLE = 128

TREE = Path(__file__).resolve().parent / "hetero_attn"
#: The kernels the class runs (IsoExec-modified copies of ``TREE``'s; ``v2/SOURCES.json``).
TREE_V2 = TREE / "v2"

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


def key_tile(head_dim: int) -> int:
    """The numerical key tile at ``head_dim`` (keys)."""
    try:
        return KEY_TILES[head_dim]
    except KeyError:
        raise RecipeError(f"hetero GQA: no key tile at head dim {head_dim} (recipe head dims: {HEAD_DIMS})") from None


def refuse_reason(head_dim: int, num_q_heads: int, num_kv_heads: int, head_dim_v: int | None = None) -> str | None:
    """Why the class has no kernel for this attention geometry (on at least one device); None if it has."""
    dv = head_dim if head_dim_v is None else head_dim_v
    if head_dim not in KEY_TILES or dv != head_dim:
        return (f"head dim {head_dim} (V {dv}): {RECIPE_ID} is defined at head dims {HEAD_DIMS} (Q, K and V "
                f"alike), on both devices. Another width is a recipe extension (key tile, shared-memory budget, "
                f"a new reference and new hash bundles from both devices), not a binding")
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads:
        return f"{num_q_heads} query heads are not a multiple of {num_kv_heads} kv heads"
    ratio = num_q_heads // num_kv_heads
    if ratio not in GROUP_RATIOS:
        return (f"Hq / Hkv = {ratio}: the class's batteries cover {GROUP_RATIOS} on both devices, so it refuses "
                f"another ratio rather than run one that only one side has shown")
    return None


def rectangle_refuse_reason(head_dim: int, num_q_heads: int, num_kv_heads: int) -> str | None:
    """Why the rectangle path (the vendored v1 kernels) cannot run a geometry the recipe serves; None if it can."""
    if head_dim != HEAD_DIM:
        return f"head dim {head_dim}: the vendored dense kernels are head dim {HEAD_DIM} only"
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads or num_q_heads // num_kv_heads not in V1_GROUP_RATIOS:
        return f"Hq / Hkv = {num_q_heads}/{num_kv_heads}: the vendored dense kernels pack {V1_GROUP_RATIOS} only"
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
        "upstream_recipe": UPSTREAM_RECIPE_ID,
        "head_dims": list(HEAD_DIMS),
        "key_tiles": {str(d): t for d, t in sorted(KEY_TILES.items())},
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
    """SHA-256 over the two kernel trees as they are on disk (both arches' sources; ``ops/_hetero_build``): the
    vendored upstream tree (the dense kernels, the comparator) and the v2 tree (the kernels the class runs)."""
    from isoexec.ops._hetero_build import tree_digest

    return hashlib.sha256(f"{tree_digest(str(TREE))}:{tree_digest(str(TREE_V2))}".encode()).hexdigest()


@lru_cache(None)
def digest() -> str:
    """24 hex digits over the published constants and the vendored sources: what the two sides compare."""
    blob = json.dumps({"constants": constants(), "sources": source_digest()}, sort_keys=True,
                      separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:24]


def record() -> dict:
    """What a peer must match to claim the same GQA core (symmetric: names no side)."""
    return {"impl_id": IMPL_ID, "recipe": RECIPE_ID, "version": VERSION, "seg_keys": SEG_KEYS,
            "head_dims": list(HEAD_DIMS), "key_tiles": {str(d): t for d, t in sorted(KEY_TILES.items())},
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
    "HEAD_DIMS",
    "IMPLS",
    "IMPL_ID",
    "KEY_TILE",
    "KEY_TILES",
    "NUMERICS_FLAGS",
    "PAGED_IMPL",
    "PAGE_MULTIPLE",
    "RECIPE_ID",
    "RecipeError",
    "SEG_KEYS",
    "TRAINER_IMPL",
    "TWIN_CLASS",
    "UPSTREAM_RECIPE_ID",
    "V1_GROUP_RATIOS",
    "VARIANT",
    "VARIANT_ARG",
    "VERSION",
    "check_geometry",
    "constants",
    "digest",
    "key_tile",
    "rectangle_refuse_reason",
    "record",
    "refuse_reason",
    "scale_log2_bits",
    "segment_count",
    "source_digest",
]
