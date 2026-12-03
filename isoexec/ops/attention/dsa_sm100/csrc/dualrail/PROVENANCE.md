# Vendored: FlashMLA (DeepSeek), MIT

Source: https://github.com/deepseek-ai/FlashMLA at commit `395cb3a` (2026-10-26, upstream HEAD on 2026-11-17; first
vendored at `2e5429f`), license `LICENSE-FlashMLA.txt`. Every vendored kernel-side file is identical at the two commits
except `head64/kernel.cuh`, whose only change is #241 (change 6 below); vllm-project/FlashMLA `b18ed74` (fork HEAD on
2026-11-17) carries the same head64 kernel. Re-vendor: `git diff <old>..<new> -- csrc/cuda_kernels/{defines.h,
kv_cache_format.h,sm100/{common_subroutine.h,kv_cache_utils.cuh,helpers.h,dequant_utils.cuh,decode/sparse/head64}}
csrc/params.h csrc/3rdparty/kerutils/include` and apply it under the changes listed here.

| here | upstream | change |
|---|---|---|
| `kerutils/include/**` | `csrc/3rdparty/kerutils/include/**` | verbatim, without `kerutils/supplemental/` (upstream's torch-tensor helpers for its API layer; IsoExec's host code is its own) |
| `flashmla/cuda_kernels/defines.h` | `csrc/cuda_kernels/` | verbatim |
| `flashmla/cuda_kernels/kv_cache_format.h` | `csrc/cuda_kernels/` | verbatim (the FP4 format `V41_FP4`, 288 B, removed at first vendoring, restored from `2e5429f` for the low-bit recipe, 2026-12-02) |
| `flashmla/cuda_kernels/sm100/{common_subroutine.h,kv_cache_utils.cuh}` | `csrc/cuda_kernels/sm100/` | verbatim |
| `flashmla/cuda_kernels/sm100/{helpers.h,dequant_utils.cuh}` | `csrc/cuda_kernels/sm100/` | verbatim (the FP4 branches and the e2m1 / fp4-scale conversions, removed at first vendoring, restored from `2e5429f`, 2026-12-02) |
| `flashmla/params.h` | `csrc/params.h` | stripped to `bf16`, `stream_t`, `ModelType` (no scheduler metadata, no param structs, no Ascend); `ModelType::V41_FP4` (removed at first vendoring) restored 2026-12-02 |
| `lowbit.cuh` | vllm-project/FlashMLA `e2afa5fd` (vLLM 0.33's pin) `csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.cuh` (`apply_rope`, `store_o` / `finish_tile`), MIT (same license text) | ported, see "Low-bit recipe" below |
| `leaf.cuh` | `csrc/cuda_kernels/sm100/decode/sparse/head64/{config.h,kernel.cuh}` | rewritten, see below |
| `dualrail.cu` | `.../head64/kernel.cuh` `run()` | rewritten host side (+ the split plan's two launches, PDL) |
| `persist.cuh` | `csrc/cuda_kernels/sm100/prefill/sparse/fwd/head64/{config.h,phase1.cuh}`, `csrc/cuda_kernels/utils.h` (`RingBufferState`) | the persistent execution plan, see "Changes in persist.cuh" |
| `split.cuh` | `leaf.cuh` (above) | the split execution plan: the leaf's QK path per tile and its softmax / PV / epilogue per column block (dsa_sm100 README "Dual-rail split plan") |

Changes in `leaf.cuh` (each one a determinism / contract requirement of IsoExec):
1. Split-KV removed entirely: no `DecodingSchedMeta`, no `num_splits`, no partial `o_accum` / `lse_accum`, no combine;
   grid = one CTA per query row (`blockIdx.x`), the row's whole list. FlashMLA's split path depends on the batch
   (its scheduler balances requests over SMs); the no-split path does not, and is the only one kept.
2. Lazy-rescale decision per ROW (`cur_max - m > 6`), not `__any_sync` over a warp (32 heads): a head's bits do not
   depend on the CTA's other heads, so ranks with < 64 heads equal the 64-head run per head. The warp-collective
   TMEM correction runs when any row of the warp rescales; other rows multiply by exactly 1.0f.
3. The extra (compressed-KV) cache is a second V4.1 FP8 cache (`Leaf<false, EXTRA = true>`, its own tensor map and
   list); with the low-bit recipe (`LOWBIT`) it is upstream's FP4 format (`V41_FP4`, 288 B), read by upstream's
   `KVBlockDequantizer` FP4 path with upstream's raw row stride (`RAW_TOKEN_SMEM_STRIDE`: fp4 = the 288 B record).
3b. bf16-kv mode (new): the dequant warpgroup issues the tile's 128 TMA gather4s into the SW128 tile, three tile
   buffers, the UMMA warp waits the gather transactions.
4. Flat token coordinates (`idx` = cache row; paging resolved by the caller); IsoExec output / lse strides; lse
   sink-inclusive with an empty row's lse = sink (dsa_sm100 README.md convention); no PDL trigger.
5. Built under the dsa_sm100 numerical profile (`--fmad=false --ftz=true --prec-div=false`, no `--use_fast_math`);
   measured bit-identical to the upstream fast-math build of the unmodified no-split kernel.
6. Upstream fix ported (FlashMLA #241, commit `395cb3a`, 2026-10-26, "Fix a race on rowwise_max_buf before the li
   exchange"): one `NamedBarrier::arrive_and_wait(128, wg0_sync)` before the softmax warpgroup writes `li` into
   `rowwise_max_buf`, in `leaf.cuh` and in the split plan's PV kernel (`split.cuh`). Without it the partner thread
   (`idx ^ 64`, another warp) could read `li` as the last tile's row max (run-to-run nondeterminism). Synchronisation
   only: no arithmetic changes. Stress relation: `tests/test_dualrail_repeat_gpu.py`. This is the only head64 kernel
   change between `2e5429f` and upstream HEAD `395cb3a` (= vllm-project/FlashMLA `b18ed74` for this kernel).

Changes in `persist.cuh` (upstream's sparse prefill head64 kernel = what `flash_mla_sparse_fwd` runs at h_q <= 64;
kept: the CLC-persistent schedule, warp roles, 3-slot K/V ring shared with Q and the O staging, the two-half QK, the
per-tile subroutines, the epilogue's store path):
P1. Lazy-rescale decision per ROW instead of `__any_sync` over a warp (as change 2): a head's bits never depend on the
    CTA's other heads.
P2. K/V source: bf16 rows through upstream's TMA gather4 producer, or the V4.1 FP8 528 B records of one or two caches
    (window | compressed, two lists in list order): warp 11 (idle upstream) runs ahead over the ring and TMA-gathers a
    tile's raw records (the one-CTA leaf's raw-record maps, coordinates and 576 B rows) into the top 36 KB of the tile's
    own slot once the slot is free; the producer warpgroup reads them into registers, syncs, and writes the swizzled
    bf16 tile over the slot with `fp8x2_to_bf16x2_with_scale` (`KVBlockDequantizer`'s mapping). No separate raw buffer,
    so the 3-slot ring fits and the load latency is hidden by the ring depth. Upstream's prefill reads only bf16 (vLLM
    gathers and dequantizes into a workspace first).
P3. The leaf's per-row tile structure and validity rule (window tiles `max(ceil(len/64), 1)`, then the extra tiles; valid
    iff index >= 0 and position < length; an invalid slot's row is zero; no TMA skipping of all-invalid tiles), so a
    row's tile sequence is the one-CTA leaf's.
P4. The leaf's epilogue (sink-inclusive lse, empty row out 0 / lse = sink, O always read from TMEM, no max_logits),
    IsoExec strides, flat token rows, the last output store drained before exit.
P5. PDL wait before any global access.
P6. The leaf's fused RoPE (IsoExec `fused_rope.cuh`, fp8 launches): warp 10 (idle upstream) rotates the Q tile's tail in
    its ring slot between the Q TMA and the UTCCP (new barrier `bar_q_roped`, warp 10 joins the CLC worker count);
    the epilogue applies the inverse rotation to each bf16 output chunk before the store. The rotating warp (here and
    in `leaf.cuh` / `split.cuh`) loads its table pair before it waits for the Q tile and maps lane j to pair j of
    every head (conflict-free rows): the same per-pair arithmetic, off the row's critical path (2026-12-02; R = 4096
    prefill: 578 -> 529 us paged, 504 -> 445 us bf16-kv, low-bit recipe).
Per row the result is bit-identical to `leaf.cuh` (relation `tests/test_dualrail_persist_gpu.py`, also the prefill
row-invariance relation: chunking, order, one-row decode launches). Built under the same profile (change 5).

Audit: no global / floating-point atomics (SASS gate `tests/test_dualrail_sass_cpu.py`; integer shared
atomics only in the TMEM allocator); approximate intrinsics in the numerical path: `exp2f`, `__fdividef`, `logf`
(declared in the recipe; engine decode and trainer replay run this one kernel).

Host binding (`dualrail.cu`, 2026-11-20, defect 13b): the FP8 caches are accepted at any whole number of 528 B records,
not only whole 64-token pages. `quant_kv_map` builds the same 2-D gather map `{token words, rows}` (box height 1) with
`rows = tokens` instead of `pages * 64`; for whole pages the call and the map are unchanged. Every slot is a single-row
gather and an invalid slot's coordinate is -1 (out of bounds, zero fill) either way, so the bytes at every valid
coordinate and the zero fill are unchanged; no kernel source (`leaf.cuh`, `split.cuh`, `persist.cuh`) changes.
Needed by an engine pipeline stage whose vLLM allocation ends within a page after a layer's last record
(`models/deepseek_v4_1_flash/engine.record_rows`).

Low-bit recipe (`sm100_dsa_sparse_dualrail_lowbit_v1`, 2026-12-02, lane L7 of docs/v41-lowbit-plan.md): the leaf's
per-row program (no split-KV, per-row lazy rescale, rails, list order, every plan) with the precision of vLLM 0.33's
`FLASHMLA_MEGA_ATTN_DSV41` (docs/v41-native-precision.md rows 22a-22i). A template flag (`Leaf<.., LOWBIT>`,
`Persist<.., LOWBIT>`, `QK<.., LOWBIT>`, `PV<.., LOWBIT>`); the BF16 recipe's instantiations are unchanged.
L1. Extra cache: `V41_FP4` (above); the persistent plan gathers the 288 B record into its 576 B raw rows (box 576 B, the
    rest zero-filled, as the fp8 record) and converts it with `KVBlockDequantizer`'s fp4 instructions (`fp4x8_to_bf16x2x4`,
    the e4m3 scale as bf16x2, `__hmul2`: exact) in P2's thread mapping.
L2. Softmax / normalization in the mega kernel's forms WITHOUT FTZ (its build has no fast math; this extension builds
    `--ftz=true`): `exp2f` -> `ex2.approx.f32`, `__fdividef(1, x)` -> `div.approx.f32`, the rest `.rn` without `.ftz`,
    as inline PTX (`lowbit.cuh` `Ar<true>`, `get_max_nf`). Same operations in the same order as the BF16 recipe.
L3. Q RoPE in the mega kernel's FMA form (`apply_rope`: `fma(a, c, (-b) * s)`, `fma(a, s, b * c)`, BF16 RNE),
    `RopeParams::fma`; always fused in the low-bit leaf (the input q is not rotated).
L4. Epilogue = the mega kernel's `finish_tile` (MIT): per 32-dim tile of one head, inverse RoPE in FP32 on the
    unnormalized O, `amax = max(1e-4, max|o| * os)`, `sf = amax / 448` (IEEE), `e` = ceil from the bits, codes
    `cvt.rn.satfinite.e4m3x2(o * (os * 2^-e))`, UE8M0 byte `e + 127`; the `[T, groups, 4096]` code layout and the
    MN-major int32 scale words of `alloc_mega_attn_output`. Stores are per-thread global stores (32 B codes + 1 scale
    byte per tile; upstream: `KU_STG_256` + one byte), no bf16 staging / TMA store.
L5. Host scale: `float(sm_scale * double(1.44269504f))` (FlashMLA api `LOG_2_E`), not `sm_scale * M_LOG2E` (equal for
    V4.1's `512^-0.5`; they differ for 16% of other scales).
Relations: `tests/test_dualrail_lowbit_gpu.py` (kernel == `lowbit_reference.leaf_lowbit_emul` bit for bit; every plan
and the bf16-kv (trainer) form == the one-CTA leaf; == the mega kernel on every head where the per-warp and per-row lazy
decisions give the same running max); `tests/test_dualrail_lowbit_cpu.py` (each rounding point of `lowbit_reference` against
an independent exact reference); `tests/test_dualrail_sass_cpu.py` (the low-bit instantiations: no float or global atomics).
