"""Import-light declarations for SM90 GQA attention: vendored FlashAttention-3 (hopper), segmented as the schedule policy states.

The trainer core (packed THD varlen, forward + FA3's own backward) and the engine core (paged KV) run the
same FA3 kernels, built from ``fa3/`` with the profile below, under recipe ``sm90_fa3_policy_v3``
(``RECIPE_VERSION`` 4): the KV reduction is cut as ``schedule_policy.reduce`` (rule 3) states for the
softmax reducer, from H100's measured specifications (``schedule.py``: 132 SMs, min_segment 640 keys,
max_segments 16, one SM per work item) and the declarations below (``LONGEST_CONTEXT``, ``MODEL_KV_HEADS``
and the deployment's optional ``TARGET_BATCH``). Without a target batch (the default) the policy gives
p = 1, G = 1: one segment of the declared longest context, i.e. one FA3 online-softmax pass over every row
of at most ``LONGEST_CONTEXT`` keys. A declared target batch T gives G = pow2floor(min(132 // (2 T), 16,
10240 // 640)): G > 1 only for T <= 33 (T = 1..4: G = 16 segments of 640 keys; T = 16: 4 of 2560). Every
batch size runs the same segments under one declaration. Segments merge by the policy's adjacent tree
(``fa3/seg_merge.h``). The two cores form one twin class: ``tests/test_seam_gpu.py`` and
``tests/test_segsplit_gpu.py`` prove trainer rows == paged prefill == chunked prefill == decode rows bitwise.
Version 2 (``sm90_fa3_segsplit_v1``) cut every row at a fixed 2560 keys and right-folded the segments; version
3 ran one pass per row whatever its length; version 4 binds the policy's S (rows longer than the declared
longest context are now segmented; a declared target batch now segments every row).

The numerical identity is FA3 at the pinned commit + ``BUILD_DEFINES`` + ``NVCC_FLAGS`` + the pinned
CUTLASS headers + ``fa3/seg_merge.h`` + the policy's S (``schedule.py`` of the declarations below). A change to
any of them is a recipe version bump; a different ``TARGET_BATCH`` is a different program (the trainer and the
engine compare it before they start: ``target_batch.require_same_schedule``).
"""

from __future__ import annotations

from isoexec.core.registry import ImplSpec
from isoexec.ops.attention import target_batch as _target_batch

#: One KV-reduction split (FA3 ``num_splits=1``): the ns1 recipe, and absorbed MLA's pin. The C++ refuses FA3's
#: proportional split (``num_splits > 1`` or its heuristic ``0``); a negative value selects the segment split.
NUM_SPLITS = 1

#: Segment split (recipe ``SEG_RECIPE``): every row's KV axis is cut into FIXED logical segments of ``SEG_TOKENS``
#: keys anchored at key 0, ``[s*SEG, (s+1)*SEG)``. Each segment is one FA3 online-softmax pass (the unsplit
#: mainloop restricted to the segment's 128/80-key tiles, newest tile first, state reset per segment) ending in
#: FA3's finalized fp32 ``(O_s, lse_s)``; a row's ``n = ceil(border / SEG)`` results are merged by the
#: policy's ADJACENT TREE (pairs (0,1), (2,3), ..., the unpaired last carried up) with the one merge of
#: ``fa3/seg_merge.h``. Two execution
#: paths run that program and are interchangeable per call: FOLD (the unsplit kernel walks a work tile's
#: segments and folds each into an L2-resident per-CTA slot -- the saturated path) and SPLIT (one work tile
#: per segment, partials in HBM, ``fa3/seg_combine.cu``). ``n == 1`` is the ns1 kernel's bits exactly (same
#: mainloop, same rounding of the same fp32 value). SEG is a constant of the recipe:
#: it never depends on batch, packing, chunk boundary, page layout, grid or SM count. It must be a multiple of
#: the KV tile of the call's head dim (80 keys at head dim 256, 128 at 64/128; the kernel refuses anything else).
SEG_TOKENS = 2560
SEG_RECIPE = "sm90_fa3_segtree_v3"
#: Head dims the segment split is built for (Q/K == V); the HDIMDIFF64 MLA kernels stay one-split.
SEG_HEAD_DIMS = (64, 128, 256)
# --- declarations the schedule policy reads (schedule.py) --------------------------------------------------------
#: The declared longest context, in keys: the production ``max_model_len`` the seam batteries name, and the same
#: declaration as ``gqa_sm100.spec.LONGEST_CONTEXT``. Longer rows are served exactly, with more segments.
LONGEST_CONTEXT = 10240
#: The optional target batch (``ISOEXEC_TARGET_BATCH``, attention/target_batch.py), bound at import. ``None``: no
#: target batch, p = 1, one segment per row of up to ``LONGEST_CONTEXT`` keys.
TARGET_BATCH: int | None = _target_batch.declared()
#: KV heads of the MODEL (never a rank's): the smallest of the release models' attention layers (Qwen3.5-35B-A3B:
#: 2; Qwen3.8-27B: 4). Read only when a target batch is declared (the occupancy).
MODEL_KV_HEADS = 2
CORE_RECIPE = "sm90_fa3_policy_v3"
#: The most segments the kernel serves per row (fa3/flash_api_stable.cpp refuses more; the split count is a byte).
#: The paged core plans by the block table's capacity, so an engine whose ``max_model_len`` exceeds
#: ``MAX_ROW_SEGMENTS * S`` keys is refused when its workspace is reserved (integration.paged_segments).
MAX_ROW_SEGMENTS = 255
#: fp32 elements of the engine workspace kept for split partials beyond the per-call regions: covers
#: n_seg * Hq * B * (Dv + 1) for decode up to e.g. B=256, Hq=6, Dv=256 at 40 segments (~100k keys). A call
#: needing more runs the fold path (same bits).
PAGED_PARTIAL_FLOATS = 16 << 20

#: The FA3 commit ``fa3/`` was copied from (fa3/PROVENANCE.json states the same).
FA3_COMMIT = "e81a70ce92d6dd96e213c08adbadd7c7e3d17f01"

#: Feature switches of the build. bf16 SM90 only; head dims 64/128/256 plus the HDIMDIFF64 (64, 256)
#: and (64, 512) forward kernels for absorbed MLA; varlen and paged KV kept; fp16/fp8/local/softcap/
#: sm80 out. Split-KV is built for the segment split only (block.h replaces FA3's proportional split
#: boundaries with the fixed segment; fa3/seg_combine.cu replaces FA3's combine).
BUILD_DEFINES = (
    "FLASHATTENTION_DISABLE_LOCAL",
    "FLASHATTENTION_DISABLE_SOFTCAP",
    "FLASHATTENTION_DISABLE_FP16",
    "FLASHATTENTION_DISABLE_FP8",
    "FLASHATTENTION_DISABLE_HDIM96",
    "FLASHATTENTION_DISABLE_HDIM192",
    "FLASHATTENTION_DISABLE_SM8x",
    "FLASHATTENTION_DISABLE_HDIMDIFF192",
)

#: FA3's own nvcc flags (hopper/setup.py at FA3_COMMIT), in its order. ``--use_fast_math`` is FA3's
#: recipe; IsoExec's ``NUMERICS_FLAGS`` do not apply to this vendored kernel.
NVCC_FLAGS = (
    "-O3",
    "-std=c++17",
    "--ftemplate-backtrace-limit=0",
    "--use_fast_math",
    "--resource-usage",
    "-lineinfo",
    "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
    "-DCUTLASS_ENABLE_GDC_FOR_SM90",
    "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
    "-DNDEBUG",
    "-gencode=arch=compute_90a,code=sm_90a",
)
#: Host flags for flash_api_stable.cpp (setup.py: ``cxx`` args, torch-stable-ABI target 2.9).
CXX_FLAGS = ("-O3", "-std=c++17", "-DPy_LIMITED_API=0x03090000", "-DTORCH_TARGET_VERSION=0x0209000000000000")

#: Q/K head-dim kernels built (``round_up_headdim``); V may be wider only through HDIMDIFF64.
HEAD_DIMS = (64, 128, 256)
#: (Q/K, V) forward kernels with a V wider than Q/K.
HDIMDIFF64 = ((64, 256), (64, 512))
#: FA3 compiles its deterministic backward only below head dim 256 (flash_bwd_launch_template.h:
#: ``Deterministic_ && kHeadDim < 256``; flash_api refuses ``deterministic`` at 256). Above it the
#: backward is FA3's atomic kernel, or torch's FA2 deterministic one when determinism is required (ops.py).
DETERMINISTIC_BWD_MAX_HEAD_DIM = 128
#: IsoExec's deterministic head-dim-256 backward (fa3/flash_bwd_launch_template.h ``run_iso_bwd``; mainloop
#: ``IsoMode``), run when determinism is required (ops.varlen_bwd). No atomics and no partial buffers: the
#: schedule policy at G = 1 (each reduction one continued chain in one CTA, in a fixed order):
#:   dV[n], dK[n] (per key tile n, KV head): sum over (query head of the group, query tile m), heads outer, m ascending;
#:   dQ[m] (per query tile m, query head): sum over key tiles ascending;
#:   dPsum[row] (FA3's preprocess): rowsum(dO * O) per row, one fixed per-thread-then-shuffle order.
#: Serves causal bf16 self-attention at Q/K and V head dim 256: every SEQUENCE whose query and key lengths are equal,
#: decided per sequence from the boundary VALUES (ops.backward_runs; never tensor identity or addresses). So a
#: sequence no context-parallel cut crosses runs the kernel, and has the gradient bits, it has at CP=1, on every
#: rank and whatever shares its call. A sequence with a key prefix (a cut crosses it) is the one fallback:
#: FA2-deterministic for that sequence alone, logged and counted (ops.BACKWARD_PATHS).
ISO_BWD = {
    "head_dim": 256,
    "tiles": (64, 80),  # (kBlockM, kBlockN): FA3's sm90 hd256 backward tiles (the dQ grid's; the query tile is 64)
    "passes": ("dKdV", "dQ"),
    # The dK / dV grid layout, chosen per call by how many SMs one grid at key tile 80 would fill (n80 =
    # ceil(total_k / 80) * h_k): (fill limit, dK key tile, dV key tile, one CTA owns both). A layout only chooses
    # which CTA owns which keys' outputs, never a chain: every layout gives the same bits.
    "kv_layouts": (("n80 <= num_sm / 2", 48, 48, False), ("n80 <= num_sm", 64, 64, True), ("else", 80, 80, True)),
    "chains": {
        "dKdV": "per (key tile, KV head): (query head in group, query tile) heads outer, tiles ascending",
        "dQ": "per (query tile, query head): key tiles ascending",
    },
    "G": 1,
}

TRAINER_IMPL = "sm90_fa3_policy_v3_varlen"
PAGED_IMPL = "sm90_fa3_policy_v3_paged"
TWIN_CLASS = "attention.gqa_sm90_policy_v3"
#: 1 was the ns1 recipe (``sm90_fa3_varlen_ns1`` / ``sm90_fa3_paged_ns1``, twin class ``attention.gqa_sm90_ns1``);
#: 2 the fixed 2560-key segment split with a right fold (``sm90_fa3_segsplit_v1``); 3 one pass per row (policy
#: G = 1 without hardware specifications). 4 binds the policy's S from H100's specifications and the declared
#: target batch (no declaration: version 3's bits for every row of at most LONGEST_CONTEXT keys).
RECIPE_VERSION = 4
_SM90 = frozenset({"sm90"})

IMPLS: tuple[ImplSpec, ...] = (
    ImplSpec(op="attention.core.gqa", impl_id=TRAINER_IMPL, version=RECIPE_VERSION, supported_archs=_SM90,
             twin_class=TWIN_CLASS),
    ImplSpec(op="attention.core.gqa", impl_id=PAGED_IMPL, version=RECIPE_VERSION, supported_archs=_SM90,
             twin_class=TWIN_CLASS),
)

HAZARDS = (
    "head_dim_fallthrough",  # a compiled-out head dim silently runs a wider kernel (forward_kernel refuses it)
    "split_kv_query_length_dependence",  # FA3's proportional split (refused by the C++; only 1 or -SEG pass)
    "segment_boundary_anchor",  # a segment anchored on anything but logical key 0 (block.h, seg_combine.cu)
    "pack_gqa_heuristic",  # FA3 chooses PackGQA per launch; per-row arithmetic must not depend on it
    "hdim256_backward_nondeterminism",  # FA3 has no deterministic backward at 256 (atomic dQ/dK/dV); ISO_BWD
    "paged_vs_packed_kv",  # TMA vs non-TMA paged loads vs contiguous varlen
)
