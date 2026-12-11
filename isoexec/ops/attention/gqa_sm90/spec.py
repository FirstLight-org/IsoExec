"""Import-light declarations for SM90 GQA attention: vendored FlashAttention-3 (hopper), segmented as the schedule policy states.

The trainer core (packed THD varlen, forward + FA3's own backward) and the engine core (paged KV) run the
same FA3 kernels, built from ``fa3/`` with the profile below, under recipe ``sm90_fa3_policy_v3``
(``RECIPE_VERSION`` 3): the KV reduction is cut as ``schedule_policy.reduce`` (rule 3) states for the
softmax reducer. gqa_sm90 declares no hardware specifications for that reducer on sm90 (no measured
min_segment / max_segments / occupancy), so the policy gives G = 1 at every deployment: ONE segment of the
declared longest context (S = 80 * ceil(n / 80) >= every legal row), i.e. one FA3 online-softmax pass over
each row's keys, no merge. (Even sm100-style specifications would give p = 1, hence G = 1, at the production
target batches 512 / 256: the batch fills the device.) The segment split (``SEG_*`` below, adjacent-tree merge)
stays built for G > 1 and is exercised by explicit ``seg_tokens`` calls; it gives the one-pass bits for rows
of at most SEG keys. The two cores form one twin class: ``tests/test_seam_gpu.py`` and
``tests/test_segsplit_gpu.py`` prove trainer rows == paged prefill == chunked prefill == decode rows bitwise.
Version 2 (``sm90_fa3_segsplit_v1``) cut every row at a fixed 2560 keys and right-folded the segments: rows of
more than 2560 keys change bits in version 3.

The numerical identity is FA3 at the pinned commit + ``BUILD_DEFINES`` + ``NVCC_FLAGS`` + the pinned
CUTLASS headers (+ ``SEG_TOKENS`` and ``fa3/seg_merge.h`` under the segment split). A change to any of
them is a recipe version bump.
"""

from __future__ import annotations

from isoexec.core.registry import ImplSpec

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
#: every KV tile it serves (80 keys at head dim 256, 128 at 64/128) -> a multiple of 640.
SEG_TOKENS = 2560
SEG_RECIPE = "sm90_fa3_segtree_v3"
#: Head dims the segment split is built for (Q/K == V); the HDIMDIFF64 MLA kernels stay one-split.
SEG_HEAD_DIMS = (64, 128, 256)
#: The engine/trainer cores run the schedule policy's segmentation: G = 1 (False: one pass over each row's keys;
#: the release recipe ``sm90_fa3_policy_v3``) -- no sm90 hardware specifications are declared for the softmax
#: reducer. True runs the segment split at SEG_TOKENS (G > 1 by a fixed segment; tests and A/B only).
CORE_USES_SEGMENT_SPLIT = False
CORE_RECIPE = "sm90_fa3_policy_v3"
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

TRAINER_IMPL = "sm90_fa3_policy_v3_varlen"
PAGED_IMPL = "sm90_fa3_policy_v3_paged"
TWIN_CLASS = "attention.gqa_sm90_policy_v3"
#: 1 was the ns1 recipe (``sm90_fa3_varlen_ns1`` / ``sm90_fa3_paged_ns1``, twin class ``attention.gqa_sm90_ns1``);
#: 2 the fixed 2560-key segment split with a right fold (``sm90_fa3_segsplit_v1``). 3 follows schedule_policy:
#: G = 1 (the one-pass bits of version 1 for every legal row), adjacent tree when segmented.
RECIPE_VERSION = 3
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
    "hdim256_backward_nondeterminism",  # FA3 has no deterministic backward at 256 (atomic dQ/dK/dV)
    "paged_vs_packed_kv",  # TMA vs non-TMA paged loads vs contiguous varlen
)
