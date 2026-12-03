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
  * SEG is IsoExec's schedule policy's (``isoexec.ops.schedule_policy`` rule 3; RECIPE §2.9), not upstream's
    constant: ``segment_span(head_dim)`` = the policy's S at ONE reducer specification for both devices (below:
    the deployment's minimum SM count, one ``min_segment``, one ``max_segments``, one occupancy) and the
    declarations (longest context, the optional ``ISOEXEC_TARGET_BATCH``), bound once at import. The recipe's
    SEG tree IS the policy's merge: equal segments anchored at key 0, adjacent-pair tree, lower index left.
    ``SEG_KEYS`` (upstream's policy 2: 8192) stays reachable as a test binding (``bound_span``), so upstream's
    B200 bundle keeps validating the cores.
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

from contextlib import contextmanager

from isoexec.core.registry import ImplSpec
from isoexec.ops import schedule_policy
from isoexec.ops.attention import target_batch as _target_batch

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
#: Upstream's segment span (``attention/segments.py`` policy 2; a CPU test reads it back from the vendored file).
#: NOT what the cores run: that is ``segment_span(head_dim)``, the schedule policy's. Kept as a test binding
#: (``bound_span(SEG_KEYS)``), under which the committed B200 bundle's SEG-8192 records validate the cores.
SEG_KEYS = 8192
SEG_POLICY = 2

# --- the softmax reducer's schedule: isoexec.ops.schedule_policy rule 3 ---------------------------------------
# One reducer: the online softmax over a row's keys (blocks = key tiles; a segment = one fresh-state chain of
# tiles; merge = adjacent tree; inside a tile the row sum runs on 8 interleaved lanes, §2.3 step 7).
# ONE specification for both sides of the class: a Hopper engine and a Blackwell trainer must cut every row in
# the same places, so nothing here may be per-arch. The policy: "the deployment takes the minimum over its
# devices".

#: SMs per device generation the class runs on (H100, B200). Hardware.
DEVICE_SMS = {"sm90": 132, "sm100": 148}
#: The deployment's worker count: the minimum over its devices.
SMS = min(DEVICE_SMS.values())
#: min_segment, in keys: the shortest segment worth a partial result of its own, one value for both devices.
#: H100, the shared decode kernel on a lone 10240-key row (hetero-attn-run/logs/gpu_seg_sweep_v1.log): 512 and
#: 640 run equal (17 us), 256 is 1.1-1.3x slower, 128 is 1.6-2.1x slower. B200: ``gqa_sm100`` measured the same
#: 512 for its own kernels (256 equal, 128 slower); NOT measured for this class's kernels there.
SOFTMAX_SHORTEST_SEGMENT = 512
#: max_segments: the most segments of one output in flight, one value for both devices (``gqa_sm100``'s B200
#: cap; on H100 it does not bind at the declared context: 10240 // 512 = 20 -> 16 either way).
SOFTMAX_SEGMENT_CAP = 16
#: SMs one work item of a single-position call occupies: the shared decode kernel runs one CTA per
#: (sequence, kv head, segment) at both head dims, on both devices.
SMS_PER_ITEM = 1
#: Accumulators of one row sum inside a tile: the eight streams of §2.3 step 7 (``schedule_policy.lanes``).
SOFTMAX_LANES = 8

# --- declarations (fixed when the schedule is bound, never per call) --------------------------------------------
#: The declared longest context, in keys (the production ``max_model_len`` the arch families declare too).
#: Longer rows are served exactly, with more segments.
LONGEST_CONTEXT = 10240
#: KV heads of the MODEL (never a rank's): the smallest of the release models' attention layers. Read only when
#: a target batch is declared (the occupancy).
MODEL_KV_HEADS = 2
#: The optional target batch of the launch (``ISOEXEC_TARGET_BATCH``; ``attention/target_batch.py``). ``None``:
#: p = 1, one segment per ``LONGEST_CONTEXT`` keys, the schedule for throughput.
TARGET_BATCH: int | None = _target_batch.declared()
#: ``target_batch=DECLARED``: take the launch's declaration.
DECLARED = "declared"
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


def occupancy(kv_heads: int, batch: int) -> int:
    """SMs that one segment of every output of a single-position call occupies: one work item per request and
    MODEL kv head."""
    if batch < 1 or kv_heads < 1:
        raise ValueError(f"occupancy needs batch >= 1 and kv_heads >= 1 (got {batch}, {kv_heads})")
    return batch * kv_heads * SMS_PER_ITEM


def schedule_for(head_dim: int, max_context: int | None = None, *, target_batch: int | None | str = DECLARED,
                 kv_heads: int | None = None) -> schedule_policy.Segments:
    """The policy's schedule of the key axis (rule 3) at this class's ONE specification:
    ``G = pow2floor(min(p, max_segments, n // min_segment))`` segments of ``S = b * ceil(n / (b * G))`` keys,
    adjacent tree; ``n`` the declared longest context, ``b`` the key tile, ``p = workers(SMS, occupancy)``."""
    if isinstance(target_batch, str):
        if target_batch != DECLARED:
            raise ValueError(f"target_batch must be a batch, None or DECLARED (got {target_batch!r})")
        target_batch = TARGET_BATCH
    kv_heads = MODEL_KV_HEADS if kv_heads is None else kv_heads
    occupied = None if target_batch is None else occupancy(kv_heads, target_batch)
    return schedule_policy.reduce(int(LONGEST_CONTEXT if max_context is None else max_context), b=key_tile(head_dim),
                                  min_segment=SOFTMAX_SHORTEST_SEGMENT, p=schedule_policy.workers(SMS, occupied),
                                  max_segments=SOFTMAX_SEGMENT_CAP)


#: The span per head dim, evaluated ONCE when the schedule is bound (import, or ``bind_schedule`` after a
#: declaration changed). The per-call paths read this dict and never call the policy.
_BOUND_SPAN: dict[int, int] = {}


def bind_schedule() -> dict[int, int]:
    """Evaluate the schedule policy at the specification and declarations above and bind ``{head_dim: span}``."""
    spans = {d: schedule_for(d).S for d in HEAD_DIMS}
    _bind(spans)
    return dict(spans)


def _bind(spans: dict[int, int]) -> None:
    for d, span in spans.items():
        if span <= 0 or span % key_tile(d):
            raise RecipeError(f"segment span {span} at head dim {d} is not whole {key_tile(d)}-key tiles")
    _BOUND_SPAN.clear()
    _BOUND_SPAN.update(spans)
    digest.cache_clear()


def segment_span(head_dim: int) -> int:
    """The recipe's SEG at ``head_dim``, in keys: what every call of this process hands the kernels."""
    try:
        return _BOUND_SPAN[head_dim]
    except KeyError:
        raise RecipeError(f"hetero GQA: no segment span at head dim {head_dim} (recipe head dims: {HEAD_DIMS})") from None


@contextmanager
def bound_span(span: int):
    """TEST binding: run with SEG = ``span`` at every head dim instead of the policy's (``bound_span(SEG_KEYS)``
    is upstream's policy 2, the configuration the committed B200 bundle was hashed at). The digest and the
    record change with it, so nothing bound this way can pass for the deployment's schedule."""
    saved = dict(_BOUND_SPAN)
    _bind({d: int(span) for d in HEAD_DIMS})
    try:
        yield
    finally:
        _bind(saved)


def policy_spans(head_dim: int = HEAD_DIM, batches=(None, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512)) -> tuple[int, ...]:
    """Every span the policy yields at ``head_dim`` over the target batches a launch may declare (ascending):
    what the twin bundles are written for."""
    return tuple(sorted({schedule_for(head_dim, target_batch=tb).S for tb in batches}))


def schedule() -> dict:
    """The schedule this process bound and what it was bound from, as plain data (the two sides compare it)."""
    return {
        "policy": schedule_policy.VERSION,
        "sms": SMS,
        "min_segment": SOFTMAX_SHORTEST_SEGMENT,
        "max_segments": SOFTMAX_SEGMENT_CAP,
        "sms_per_item": SMS_PER_ITEM,
        "lanes": schedule_policy.lanes(SOFTMAX_LANES),
        "merge": "tree",
        "longest_context": LONGEST_CONTEXT,
        "model_kv_heads": MODEL_KV_HEADS,
        "target_batch": TARGET_BATCH,
        "seg_keys": {str(d): _BOUND_SPAN[d] for d in sorted(_BOUND_SPAN)},
    }


def segment_count(border: int, seg: int = SEG_KEYS) -> int:
    """Segments of a row with ``border`` valid keys at span ``seg`` (anchored at key 0)."""
    return 0 if border <= 0 else -(-border // seg)


def constants() -> dict:
    return {
        "recipe": RECIPE_ID,
        "impl": IMPL_ID,
        "version": VERSION,
        "upstream_recipe": UPSTREAM_RECIPE_ID,
        "head_dims": list(HEAD_DIMS),
        "key_tiles": {str(d): t for d, t in sorted(KEY_TILES.items())},
        "schedule": schedule(),
        "upstream_seg_keys": SEG_KEYS,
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
    return {"impl_id": IMPL_ID, "recipe": RECIPE_ID, "version": VERSION,
            "seg_keys": {str(d): _BOUND_SPAN[d] for d in sorted(_BOUND_SPAN)},
            "head_dims": list(HEAD_DIMS), "key_tiles": {str(d): t for d, t in sorted(KEY_TILES.items())},
            "variant": VARIANT, "recipe_digest": digest()}


def numerics_record() -> dict:
    """The part of ``record()`` that no launch declaration moves (recipe, tile widths, both kernel trees): what a
    hash bundle written for several spans is tied to."""
    return {"recipe": RECIPE_ID, "version": VERSION, "head_dims": list(HEAD_DIMS),
            "key_tiles": {str(d): t for d, t in sorted(KEY_TILES.items())}, "variant": VARIANT,
            "sources": source_digest()[:24]}


bind_schedule()

_BOTH = frozenset({"sm90", "sm100"})

#: One declaration for both sides: the trainer's packed core and the engine's paged core, one twin class.
IMPLS: tuple[ImplSpec, ...] = (
    ImplSpec(op="attention.core.gqa", impl_id=TRAINER_IMPL, version=VERSION, supported_archs=_BOTH,
             twin_class=TWIN_CLASS),
    ImplSpec(op="attention.core.gqa", impl_id=PAGED_IMPL, version=VERSION, supported_archs=_BOTH,
             twin_class=TWIN_CLASS),
)

__all__ = [
    "DECLARED",
    "DEVICE_SMS",
    "LONGEST_CONTEXT",
    "MODEL_KV_HEADS",
    "SMS",
    "SMS_PER_ITEM",
    "SOFTMAX_LANES",
    "SOFTMAX_SEGMENT_CAP",
    "SOFTMAX_SHORTEST_SEGMENT",
    "TARGET_BATCH",
    "bind_schedule",
    "bound_span",
    "numerics_record",
    "occupancy",
    "policy_spans",
    "schedule",
    "schedule_for",
    "segment_span",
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
