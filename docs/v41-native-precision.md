# DeepSeek V4.1 Flash: native vLLM 0.33 precision contract on SM100, and IsoExec's gap

Status: research and GPU probes, written 2026-12-02 on `v4.1_lowbit`. No kernel was written. Probe scripts and
outputs are under `/raid/user_data/akj2/v41-lowbit-bench/probes/` (abbreviated `PR/` below); they ran on GPU 5 only.

**The rule (user, 2026-12-02).** IsoExec low-bit uses exactly native's precision: the same storage formats, the same
quantization points, the same scale rules, and the same places where values round to BF16 / FP8 / FP4. Only the
reduction schedule (which terms are accumulated together and in which order) may differ. "Native" is vLLM 0.33's
default backend for the official checkpoint on SM100, not the official reference program and not an opt-in backend.
A point where IsoExec keeps more precision than native is a gap too.

Path tags are those of `docs/v41-lowbit-plan.md` (`S`, `V`, `M41`, `M4`, `FM`, `LQ`, `KL`, `DG`, `FI`, `CKPT`, `OLD`,
`GLM`). New tags: `VC` = vLLM C++ source at the venv's commit, read with `git -C /home/akj2/vllm show 4ba787ec9:<path>`;
`IX` = `isoexec/` on this branch; `CA` = `IX/ops/attention/deepseek_v41_cache_sm100`; `DSA` = `IX/ops/attention/dsa_sm100`;
`MOE` = `IX/ops/moe/deepseek_v41_sm100`; `MD` = `IX/models/deepseek_v4_1_flash`; `FMLA` = `vllm-project/FlashMLA` at
`e2afa5fd`, the revision vLLM 0.33 pins (`VC:cmake/external_projects/flashmla.cmake:21-22`), cloned to
`PR/flashmla/src/vllm-flashmla`; `K` = `FMLA/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.cuh`.
`TB` = `S/flashinfer_cubin/cubins/8ee504560a86b6c72b8c941d3003e8fb1804b1b6/batched_gemm-fdba669-16ba8ed/include/trtllmGen_bmm_export`
(the exported headers of the TRT-LLM-gen cubins).

## 0. Summary

- The contract is stated at TP = 1, EP = 1 (section 1.3 explains why TP / EP artefacts are schedule, not contract).
- Native's low-bit program has **three activation scale rules**, one per producing kernel family:
  `q_fi`, FlashInfer `mxfp8_quantize`'s rule (no amax floor), before every `mm_mxfp8` and the routed FC1, and inside
  TRT-LLM-gen's FC1 epilogue on the FP32 SwiGLU for FC2's input; the mega attention's output cast (amax floor 1e-4,
  IEEE division by 448, the softmax normalization folded into the scale, O never rounded to BF16) for `wo_a`'s input;
  and DeepGEMM's `QuantizeToFP8` epilogue (exponent floored at 2^-22, on the BF16-rounded accumulator) for `wo_b`'s
  input. The NVFP4 compressed-KV writer is a fourth rule (E4M3 scale per 16, no global scale).
- **Routed experts (TRT-LLM-gen, probe a):** FC1 and the clamped SwiGLU stay FP32 with no BF16 step; FC2's input is
  the **unweighted** SwiGLU quantized by `q_fi`'s rule on FP32 values; FC2 rounds to BF16 per (token, expert); the
  routing weight enters only in the finalize, an FP32 FMA chain over the six BF16 rows, rounded once. The shared
  expert is a separate dense MXFP8 chain, and the MoE output is `bf16(bf16(routed) + bf16(shared))`.
- The FlashMLA mega attention source is public (`FMLA`, pinned by vLLM 0.33); probe (b) matched the shipped binary
  on every rounding point (section 2.2). Native attention is batch-invariant at decode but **not prefill / decode
  invariant**: prefill orders the selected keys [compressed ; window], decode [window ; compressed], and the BF16
  rounding of P relative to a running max makes the order visible (34 codes in 5 of 16 tokens).
- Two places round **twice** where the official model rounds once: the shared expert's SwiGLU (`bf16(bf16(silu(g)) * u)`)
  and the MoE output (`bf16(bf16(routed) + bf16(shared))` outside the fused all-reduce path).
- Places where IsoExec today keeps **more** precision than native: every projection (no activation quantization),
  the attention output and `wo_a` (BF16 vs FP8), the compressed KV (MXFP8 528 B vs NVFP4 288 B), the routed FC2 input
  (BF16 vs FP8), the shared expert chain, the MoE output (one rounding vs two), the mHC mix GEMM (FP32 `fn` vs `fn`
  rounded RN-even to TF32), and the head (FP32 logits vs BF16). Two places keep **less**: the ratio-1 compressor
  rounds its GEMM to BF16 where native keeps FP32, and the routed FC1 rounds gate and up to BF16 where TRT-LLM-gen keeps
  FP32 into the SwiGLU. The routing weight sits before FC2 in IsoExec and after it in native.
- Probe (c) settled `mm_mxfp8`'s small-M path: FP32 accumulator (FP16 is ruled out), bit-exact emulation in section 2.3.
  A fourth probe settled the mHC mix GEMM: the tensor core rounds the FP32 `fn` to TF32 with RN-even (row 2).

## 1. The contract, one decoder layer in forward order

Columns: **in** = input format; **MMA / compute** = instruction kind and accumulator; **out / rounds** = output format
and the point where it rounds; **scale** = granularity, amax domain, UE8M0 rounding, E4M3 clamp, global scale;
**src** = citation; **o/c** = open or closed source; **st** = status (S = verified from source, P = verified by probe,
U = unverified).

### 1.1 Embedding, mHC, norms, attention projections

| # | op / site | in | MMA / compute | out / rounds | scale | src | o/c | st |
|---|---|---|---|---|---|---|---|---|
| 1 | embed | token ids | gather | BF16 row, broadcast to 4 BF16 hc streams | - | `M41/nvidia/model.py:527-530`, `:944-945` | o | S |
| 2 | mHC pre: mix GEMM | residual 4 x BF16 streams [T, 20480]; `fn` FP32 [24, 20480] | `SM100_MMA_TF32_TS` (kind::tf32), FP32 accum; sum of squares FP32 | FP32 mixes (not rounded) | `fn` is rounded to TF32 **RN-even** by the MMA's B-operand read (FP32 in smem, both kernels); BF16 `x` is exact in TF32 | `DG/include/deep_gemm/impls/sm100_tf32_hc_prenorm_gemm.cuh:165-172`; `sm100_mega_mhc.cuh:234-238,268-274` | o | S (kind); P (`PR/mhc_tf32/probe.log`: one-hot x, crafted low 13 bits: RN-even 1536/1536, RZ 924, RNA 1404, exact 264) |
| 3 | mHC coefficients | FP32 mixes | sigmoid, softmax, 20 Sinkhorn iterations, FP32; `rsqrtf` | FP32 pre / post / comb | - | `DG/include/deep_gemm/epilogue/sm100_mega_mhc.cuh:24-43` | o | S |
| 4 | mHC collapse + RMSNorm (attn_norm / ffn_norm) | 4 BF16 streams | FP32 FMA chain over the 4 routes; sumsq FP32 on the BF16-rounded collapse; `rsqrtf` (approx) | collapse -> **BF16**; `y = bf16((x * rs) * w)` | - (MXFP8 of `y` is row 6) | `sm100_mega_mhc.cuh:185-220`, `:112-114` | o | S |
| 5 | mHC post (residual update) | sublayer out BF16, streams BF16 | `post * out + comb . streams`, FP32 | **BF16** per hc stream | - | `M41/nvidia/ops/mhc.py:191-322`; `mhc_post_tilelang` | o | S |
| 6 | act. quant before every `mm_mxfp8` (`fused_wqa_wkv`, shared expert w13 / w2, Engram `wkv`) | BF16 row | FlashInfer CuTe-DSL `mxfp8_quantize` (linear or 128x4 layout) | E4M3 codes + UE8M0 per 1x32 | `nm = fl(amax * fl(1/448))`; `e = min(biased_exp(nm) + (mantissa != 0), 254)` (no bump for subnormal `nm <= 2^-127`); `nm <= 0` -> e = 0 and codes 0; `code = cvt.rn.satfinite.e4m3(clamp(fl(x * 2^(127-e)), +-448))`; **no amax floor**; `-0` kept (0x80) | `FI/quantization/kernels/mxfp8_quantize.py:359-366`; `FI/quantization/quantization_cute_dsl_utils.py:159-235`, `:294-336` | o | S, **P** (4382 blocks, scale bytes and codes 100 %; `PR/mm_mxfp8/emulate.log`) |
| 7 | dense W8A8 GEMM `mm_mxfp8` (cute-dsl) | E4M3 x E4M3, UE8M0 1x32 (weight 32x32 broadcast to rows) | M <= 16, K <= 5120: warp split-K (row 2.3); M <= 32: cluster split-K {2, 4}; else tcgen05 `mxf8f6f4.block_scale` chain; **FP32 accum in all** | **BF16** once at the store | weight scales = release bytes (`M41/quant_config.py:221-243`) | `FI/gemm/gemm_base.py:6646-6707`, `:7008-7127` | o (DSL compiler closed) | S; small-M path **P** |
| 8 | `fused_wqa_wkv` [1280 + 512, 5120] | row 6 | row 7 | BF16 `qr`, `kv` | row 6 | `M41/attention.py:961-970` | o | S |
| 9 | `q_norm` (1280) + MXFP8 of `qr` (fused) | BF16 `qr` | Triton: FP32 sumsq, `tl.rsqrt`, `x * rr * w` FP32 | **BF16** (materialized boundary kept), then E4M3 + UE8M0 1x32 | FlashInfer rule of row 6 re-implemented bit for bit ("Match FlashInfer's UE8M0 conversion"); store via `cvt.rn.satfinite` | `M41/common/ops/query_quant.py:16-89` | o | S |
| 10 | `kv_norm` (512) | BF16 `kv` | same Triton kernel, FP32 | **BF16** | - | `query_quant.py:90-92` | o | S |
| 11 | `wq_b` [32768, 1280] and indexer `wq_b` [4096, 1280] | row 9 (shared quantized `qr`) | row 7 | BF16 `q` (mega attention takes it unnormed, unroped) | row 9 | `M41/attention.py:883-886`, `:972-979`, `:1366-1370` | o | S |
| 12 | window KV writer (528 B) | BF16 `kv` (normed) | CUDA `fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert`, GPT-J RoPE FP32 | E4M3 512 + UE8M0 per 32 over post-RoPE dims | power-of-two ceil, floor 1e-4 (IsoExec CACHE-SPEC) | `M41/attention.py:1131-1155`; `/home/akj2/project-x/reviews/v41-release-dev/port/CACHE-SPEC.md:15-43` | o | S (same writer for every backend) |

### 1.2 Compressor, indexer, attention, output projection

| # | op / site | in | MMA / compute | out / rounds | scale | src | o/c | st |
|---|---|---|---|---|---|---|---|---|
| 13 | compressor `[wkv | wgate]` GEMM (both ratios) | BF16 hidden x BF16 weight | cuBLAS `torch.mm(..., out_dtype=float32)` | **FP32, not rounded** | - | `M41/attention.py:1003-1008` | c (cuBLAS) | S |
| 14 | compressor pool (ratio 2) and state ring | FP32 | Triton softmax over the pair, FP32 (`tl.exp`, divide); ring FP32 | FP32 pooled | - | `M41/common/ops/fused_compress_quant_cache.py:157-232`; `M41/compressor.py:306-313` | o | S |
| 15 | compressor RMSNorm (both ratios) | FP32 pooled (ratio 1: the raw FP32 GEMM row) | FP32 sumsq, `tl.rsqrt` | **BF16** latent | - | `fused_compress_quant_cache.py:225-232`, `:286-293` | o | S |
| 16 | **compressed KV writer, NVFP4 288 B** (default with mega attention) | BF16 latent | Triton: GPT-J RoPE in FP32 on dims 448-511, **not rounded to BF16** | 256 B E2M1 (`cvt.rn.satfinite.e2m1x2.f32`) + 32 E4M3 scales | per 16 dims: `s = e4m3_rn(clamp(fl(amax * fl(1/6)), 2^-9, 448))`; codes `e2m1(div_rn(x, s))`; **no global scale**; NaN -> 0 only with `SANITIZE_CACHE_NANS` | `fused_compress_quant_cache.py:480-531`; `M4/common/ops/fused_indexer_q.py:36-50` | o | S |
| 17 | indexer `weights_proj` [32, 5120] | BF16 | unquantized `ReplicatedLinear` (BF16 GEMM) | BF16, then x q_scale x 128^-0.5 x 32^-0.5 in FP32 | - | `M41/attention.py:1371-1377`; `M4/common/ops/fused_indexer_q.py:186-200` | o | S |
| 18 | index key (`wk` [128, 512] BF16, `k_norm`, RoPE) | BF16 latent | BF16 GEMM; FP32 norm / RoPE | E4M3 + one power-of-two scale per 128 | ceil, floor 1e-4 | `M41/attention.py:1459-1489`; `M41/common/ops/indexer_k_store.py:215-266` | o | S |
| 19 | index query (RoPE + quant) | BF16 `q` (row 11) | Triton FP32 RoPE, **rounded to BF16** before amax | E4M3 per (token, head), scale folded into the weights | `exp2(ceil(log2(div_rn(max(amax, 1e-4), 448))))` | `M4/common/ops/fused_indexer_q.py:140-185` | o | S |
| 20 | index logits | E4M3 q, E4M3 k | DeepGEMM `fp8_fp4_(paged_)mqa_logits`, block-scaled MMA, FP32 | per head `relu`, weighted sum over heads in DeepGEMM's fold | - | `V/model_executor/layers/sparse_attn_indexer.py:728-737`, `:880-889` | o | S (IsoExec uses the same kernel) |
| 21 | top-512 / candidate blocks | logits | vLLM `top_k_per_row_*` / `get_indexer_topk` | indices | - | `V/model_executor/layers/indexer_topk.py:236-277` | o | S (ties: see gap G-T) |
| 22a | mega attention: Q in | BF16 `q` from `wq_b` (row 11) | no q norm (`enable_q_norm=False`; the reference has none either) | BF16 | - | `M41/nvidia/flash_mla_mega_attn.py:385`; `CKPT/inference/model.py:773-775` | o | S |
| 22b | Q RoPE (dims 448-511, GPT-J pairs) | BF16 q, FP32 cos / sin table | FP32: `y.x = fma(x, cos, fl(-y * sin))`, `y.y = fma(x, sin, fl(y * cos))` | **BF16** (the QK operand) | - | `K:26-33`, `:598-614` | o | S, P (lse 2048 / 2048; FP32 Q 0 / 2048) |
| 22c | KV decode | window 528 B (row 12); compressed NVFP4 288 B (row 16) | in-kernel decode | BF16, exact | record scales | `FMLA:csrc/cuda_kernels/kv_cache_format.h:20-43`; `K:184-300`; `FMLA:csrc/cuda_kernels/sm100/helpers.h:91-115` | o | S, P (= vLLM's Triton dequant, 0 diffs) |
| 22d | QK | BF16 x BF16 | tcgen05 `kind::f16`, FP32; two rails over the interleaved 64-dim tiles {0,2,4,6} / {1,3,5,7}, `fl(r0 + r1)` | FP32 scores | - | `FMLA:.../config.h:204-209`, `:251-255`; `common_subroutine.h:130-136` | o | S |
| 22e | softmax | FP32 scores | `sc = fl(512^-0.5 * 1.44269504f)`; `s = exp2f(fma(p, sc, -m))` (MUFU.EX2, no FTZ); running max `m` and the O rescale update only when a row max grows by more than 6.0 (log2 units) within a 64-key block; `li = fmaf(li, exp2f(m_old - m), sum(s))` on the **unrounded** FP32 `s`, two slices added | **P -> BF16 (RN)** before PV; `li` FP32 | - | `K:950-978`, `:665`; `common_subroutine.h:205-224` | o | S, P (0 mismatches; FP32 P: 5060, `li` from BF16 P: 2173); threshold S only |
| 22f | PV | BF16 P x BF16 V | `kind::f16`, FP32 in TMEM; rescale = FP32 multiply in TMEM | FP32 O, unnormalized | - | `K` | o | S |
| 22g | sink + normalization | FP32 sink per head | `os = __fdividef(1, li + exp2f(sink * L2E - m))` (MUFU.RCP); the sink is not in lse | FP32 factor, folded into row 22h's cast | - | `K:675-676` | o | S, P (0 mismatches, sinks in [-3, 3]) |
| 22h | inverse RoPE + **FP8 output cast** | FP32 unnormalized O | inverse RoPE in FP32 on the unnormalized O; then per 32 consecutive dims of one head: `amax = max(fl(max|o| * os), fl(1e-4))`, `sf = amax / 448` (IEEE, RN), `e = ceil(log2 sf)` from the bits, `code = cvt.rn.satfinite.e4m3(fl(o * fl(os * 2^-e)))` | **E4M3 + UE8M0 per 32; O is never rounded to BF16** | floor 1e-4; IEEE division; UE8M0 up (equal to the `fl(amax * fl(1/448))` form for normal amax); `-0` kept (0x80) | `K:18`, `:729-797` | o | S, P (0 / 1.57M codes, 0 / 49k scale bytes per test; BF16-rounded O: 24k-56k code mismatches; RN scale: ~700k) |
| 22i | layout handed to `wo_a` | | | `[T, 8 groups, 4096]`, (head h of the group, dim 32c + j) at `c * 256 + h * 32 + j`; UE8M0 packed 4 per int32, MN-major `[T, 8, 32]`, byte `h + 8c`; `wo_a` columns permuted at load to match | - | `K:785-797`; `flash_mla_mega_attn.py:107-138`, `:192-195` | o | S |
| 23 | `wo_a` (8 groups, `bhr,hdr->bhd`, r = 4096, d = 1024) | E4M3 attention output + UE8M0 per 32 (row 22h); weight E4M3 32x32 broadcast to (1, 32) | DeepGEMM `fp8_einsum`, recipe (1, 1, 32): `sm100_fp8_fp4_gemm_1d1d` block-scaled chain, FP32 accum | accumulator -> **BF16**, then the epilogue quantizes to E4M3 + UE8M0 per 32 in the 128x4 layout = `wo_b`'s input | DeepGEMM `get_ue8m0_sf_exp`: exact ceil of `amax / 448` on the BF16 amax, **exponent floored at 2^-22** (the 1e-4 clamp); codes `e4m3(bf16(x) * bf16(2^-e))`, satfinite | `M41/nvidia/flash_mla_mega_attn.py:214-265`; `DG/include/deep_gemm/epilogue/operators.cuh:64-95`; `DG/include/deep_gemm/common/math.cuh:105-145`; `DG/include/deep_gemm/epilogue/sm100_store_cd.cuh:144-160` | o | S |
| 24 | `wo_b` [5120, 8192] | row 23 (MXFP8 from the epilogue) | row 7 (`mm_mxfp8`) | **BF16** (TP > 1: per-rank BF16 partial, then all-reduce; section 1.3) | - | `M41/attention.py:764-777` | o | S |

### 1.3 MoE, Engram, head

| # | op / site | in | MMA / compute | out / rounds | scale | src | o/c | st |
|---|---|---|---|---|---|---|---|---|
| 25 | router GEMM | BF16 x BF16 [384, 5120] | CuTe-DSL `ll_bf16` (M <= 16, split-K) or cuBLAS, FP32 out | **FP32** logits | - | `FM/router/gate_linear.py:20-200`; `M4/nvidia/model.py:268-274` | o / c | S |
| 26 | scoring, top-6, renorm, routed scale 1.5 | FP32 logits, FP32 bias | Triton `dsv4_topk`: sqrtsoftplus, + bias for selection, renormalize, x 1.5 | FP32 weights (scale inside the weights; the runner's factor is 1.0) | - | `FM/router/dsv4_topk.py:47-160`; `FM/layer.py:317-324`, `:458-464` | o | S |
| 27 | routed FC1 input | BF16 `ffn_norm` output (row 4) | FlashInfer `mxfp8_quantize` (CuTe-DSL, linear SF layout, alignment 256) | E4M3 + UE8M0 per 32 along H | row 6 (`q_fi`) | `FM/experts/trtllm_mxfp4_moe.py:368-410`; `LQ/utils/mxfp8_utils.py:185-227` | o | S (arguments); the rule P by probe (c) |
| 28 | FC1 GEMM (gate w1, up w3) | E4M3 x E2M1, UE8M0 1x32 | tcgen05 `kind::mxf8f6f4`, K32, FP32 in TMEM, one K chain per row (exception, a schedule: T = 1 with 384 local experts tunes a split-K-2 tile, `fl(fl(p0 + 0) + p1)`) | FP32 gate and up, **not rounded** | weight scales = release bytes | `TB/trtllm/gen/MmaDecl.h:36-62`; `PR/trtllm_moe/fc1_t128x8x256_s3.sass` | c | S (cubin metadata, SASS) |
| 29 | FC1 epilogue: clamped SwiGLU | FP32 accumulators (x0 = up, x1 = gate) | FP32 only: `g = min(gate, 10)` (-inf -> -FLT_MAX); `silu = fl(g * rcp.approx(fl(ex2.approx(-fl(g * log2e)) + 1)))`; `u = fl(clamp(up, +-10) + 0.0)`; `h = fl(u * silu)`; no bias, no alpha | **FP32 `h`, no BF16 step, unweighted** | - | `TB/GemmGatedActOptions.h:60-155`; SASS | c | P (811,008 / 811,008) |
| 30 | FC2 input requant | FP32 `h` | amax over 32 along I in FP32; `e8 = cvt.rp.satfinite.ue8m0(fl(amax * fl(1/448)))`; `code = cvt.rn.satfinite.e4m3(h * 2^-e)` (exact power-of-two scale) | E4M3 + UE8M0 per 32 | **row 6's rule applied to the FP32 values; no amax floor** (a zero block gets the scale of 448, unobservable: its codes are 0) | SASS at 0x3140-0x3490 | c | P (FP32 amax 540 / 540, BF16 amax 0 / 540) |
| 31 | FC2 GEMM | E4M3 `h` x E2M1 w2 | `kind::mxf8f6f4`, FP32 | **BF16 RN per (token, expert) row** (`gemm2_output`); no bias, no output scale | - | `FI/data/csrc/trtllm_fused_moe_kernel_launcher.cu:5026`, `:5232-5235`; `FI/data/csrc/trtllm_fused_moe_runner.cu:686-800` | c | P (RN 100 %, RZ 74 %) |
| 32 | routing weight | FP32 `w` of row 26, passed unpacked (`mDtypeExpW = Fp32`), never rewritten | - | - | applied **only in the finalize**; the activation is never pre-scaled | `trtllm_fused_moe_kernel_launcher.cu:5075-5077` | o | P (finalize only: 100 %; `q(w * h)`: 10-14 %) |
| 33 | finalize (routed combine) | BF16 rows, FP32 `w` | `acc = fma(w_k, float(bf16_k), acc)` from 0 in slot order k = 0..5 (VecLoad, T >= 60); T <= 59: two FMA chains {0, 2, 4} and {1, 3, 5}, then `acc0 + acc1` (SmallBatch); slots of non-local experts skipped | **BF16 RN** routed output | - | `FI/data/csrc/fused_moe/trtllm_backend/trtllm_fused_moe_dev_kernel.cu:854-950`, `:976-1075`, `:1142-1194`; `FI/data/include/flashinfer/trtllm/fused_moe/DevKernel.h:131-164` | o | S + SASS (probe weak: 100 % at T = 64, 256) |
| 34 | shared expert w13 | row 6 | row 7 | **BF16** gate / up | row 6 | `M4/nvidia/model.py:126-183` | o | S |
| 35 | shared expert SwiGLU | BF16 | CUDA `silu_and_mul_with_clamp`: `g' = min(g, 10)`, `u' = clamp(u, +-10)` in FP32; `silu = g' / (1 + expf(-g'))` FP32, **rounded to BF16**; then `bf16(float(silu_bf16) * u')` | **BF16 twice** | - | `VC:csrc/activation_kernels.cu` (`packed_compute`, act_first + HAS_CLAMP; `packed_silu_kernel`) | o | S |
| 36 | shared expert w2 | row 6 on the SwiGLU output | row 7 | **BF16** | row 6 | as row 34 | o | S |
| 37 | shared + routed | BF16 routed (row 33), BF16 shared (row 36) | runner: `shared_output + fused_output` in BF16 | **BF16** (second rounding of the MoE output) | - | `FM/runner/moe_runner.py:782-792` | o | S |
| 37b | same, TP 4 FULL-graph decode <= 16 tokens (deferred finalize) | per-expert BF16 FC2 rows, FP32 weights, BF16 shared | CuTe-DSL `AllReduceMHC.finalize`: `acc += float(row_k) * w_k` FP32 over k = 0..5, `+ float(shared)` | **BF16** once per rank, then Lamport all-reduce + mHC post | - | `M41/nvidia/ops/cute_dsl/all_reduce_mhc.py:345-520`; `M41/nvidia/model.py:156-184`; `ops/mhc.py:59-72` | o | S |
| 38 | Engram table rows | FP8 rows + UE8M0 1x32 | gather (packed MXFP8, or exact BF16 decode) | - | release bytes | `M41/common/engram.py:663-728` | o | S |
| 39 | Engram `wkv` [25600, 6144] | table rows as the MXFP8 activation | row 7 | **BF16** kv | (already MXFP8; requantizing the decode gives the same values) | `engram.py:1750-1760` | o | S |
| 40 | Engram gate + residual inject | BF16 streams, BF16 kv | Triton FP32 (normalized dot, signed sqrt, sigmoid) | **BF16** per stream | - | `engram.py:1587-1600`, `:1770-1800` | o | S |
| 41 | final collapse + norm | 4 BF16 streams | as row 4 (`hc_collapse_triton` + RMSNorm) | BF16 | - | `M41/nvidia/model.py:1228-1230` | o | S |
| 42 | head (`lm_head`) | BF16 x BF16 [129280, 5120] | cuBLAS BF16 GEMM, FP32 accum | **BF16 logits**; the sampler upcasts to FP32 for logprobs | - | `M41/nvidia/model.py:1649-1652`, `:1689`; `V/model_executor/layers/logits_processor.py:185-194`; `V/v1/sample/sampler.py:155-158` | c (cuBLAS) | S |

**TP / EP artefacts are schedule, not contract.** At TP 4 without EP, native rounds per-rank partial sums to BF16
before a BF16 all-reduce (`wo_b`, routed and shared experts), and the routed experts' FC2 input is quantized over each
rank's 576-wide slice of I. These points move with TP, so no TP-invariant program can keep them; they belong to the
reduction schedule (IsoExec's FP32 segment roots and tree). The contract above is native at TP = 1, EP = 1. Row 37b
(the fused finalize, TP 4 only) is a second native program for the same MoE output with one rounding instead of two;
the contract takes row 37, the TP-free one.

## 2. Probes

### 2.1 TRT-LLM-gen routed experts (probe a)

**Call.** vLLM 0.33 serves V4.1's routed experts with `trtllm_fp4_block_scale_routed_moe` (MXFP8 activations x MXFP4
weights) with `Renormalize`, `routed_scaling_factor = None`, `gemm1_alpha = gemm1_beta = gemm1_bias = gemm2_bias =
None`, `output1_scale_scalar = output2_scale_scalar = None` and a clamp tensor of 10.0 per expert
(`FM/experts/trtllm_mxfp4_moe.py:368-410`; `FM/oracle/mxfp4.py:2129-2138`). The router's ids and FP32 weights go in
precomputed; the routing kernel only builds the permutation (its `atomicAdd` places rows, never orders a sum;
`FI/data/include/flashinfer/trtllm/fused_moe/RoutingKernel.cuh:340-370`). FC1 / FC2 are closed cubins; the finalize
kernel's source ships with FlashInfer.

**Probe** (`PR/trtllm_moe/`: `probe_gpu.py`, `probe_amax.py`, `rcp_probe.py`, `tactics.py`; analyses `analyze*.py`;
SASS `fc1_t128x8x256_s3.sass`, `sass_all.txt`). The FC1 epilogue instruction sequence is the same in all 12 FC1 tiles
native uses. Results against CPU models:

| question | accepted model | rejected (match rate) |
|---|---|---|
| FC1 epilogue (811,008 values) | FP32 accumulators, DeepSeek clamp (gate above only, up both sides), FP32 `h`, UE8M0 rounded up: **100 %** (all SiLU forms tie) | BF16 SwiGLU inputs 96.2 %; BF16 `h` before the quant 97.2 %; no clamp 70.4 %; symmetric gate clamp 89.8 %; floor / OCP scale 99.69 %; round-to-nearest power-of-two scale 97.7 %; gate and up swapped 14.2 % |
| amax domain (540 discriminating blocks) | FP32 amax: **540 / 540** | BF16 amax: 0 / 540 |
| where the routing weight enters (73,728 + 147,456 + 589,824 values) | finalize only: **100 %** | `q(w * h)` before FC2: 10-14 %; no weight: ~5 % |
| FC2 output rounding | RN: 100 % | RZ: 74 % |
| finalize order (two experts) | VecLoad sequential: 100 % at T = 64 and 256 | other orders miss 1-10 values (weak discrimination) |

On B200 `rcp.approx(448) == fl(1/448)` and `fl(448 * fl(1/448)) = 1`, so every ceiling formulation of the scale gives
the same byte. Tiles per T (tuned cache, profiler): split-K appears only at T = 1 with 384 local experts; every other T
runs one K chain (8x512 / 8x256 at small T up to 192x256 at T = 8192). The finalize is SmallBatch for T <= 59 and VecLoad
for T >= 60, for 384 and for 48 local experts.

**Consequence for the contract (rows 27-37).** The routed chain is: `q_fi` on the BF16 row; FC1 in FP32; the clamped
SwiGLU in FP32 with no BF16 step and **no weight**; FC2's input quantized by `q_fi`'s rule on the FP32 values (amax in
FP32, no floor); FC2 rounded to BF16 per (token, expert); the weight applied in the finalize as an FP32 FMA chain over
the six BF16 rows, rounded once to BF16; then `bf16(routed) + bf16(shared)` rounds a second time (row 37). The shared
expert is not part of this kernel: it is the dense MXFP8 chain of rows 34-36, whose SwiGLU rounds twice in BF16, unlike
the routed one. Split-K at T = 1, the two finalize chains at T <= 59 and the slot order are schedule.

DeepGEMM 2.8.1's `sm100_fp8_fp4_mega_moe` (native's opt-in backend) has different semantics in its L1 epilogue
(`DG/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh:1110-1152`): it rounds gate and up to BF16 before the SwiGLU,
multiplies the routing weight in before FC2, and quantizes with `get_ue8m0_sf_exp` (exact ceiling, exponent floor).
Its sibling `sm100_nvfp4_mega_moe.cuh` already has TRT-LLM-gen's weight placement: weights are not dispatched and the
combine applies them on the source rank (`:697`), the routed intermediate is unweighted (`:1256`), the shared slot has
unit weight (`:1751`), and the combine multiplies each routed BF16 output by its weight and accumulates in FP32
(`DG/mega/nvfp4.py:98-121`).

**Open.** A bit-exact emulator of the SiLU needs the GPU's `ex2.approx.ftz` / `rcp.approx.ftz` results (inline PTX or a
bit model); the probe data did not separate SiLU forms. Which K half of the T = 1 split-K lands in which slot is inferred
from SASS. The CuTe-DSL `mxfp8_quantize` kernel was probed in section 2.3, not here.

### 2.2 FlashMLA mega attention (probe b)

**Source.** The kernel is public: vLLM 0.33 builds `FLASHMLA_MEGA_ATTN_DSV41` from `vllm-project/FlashMLA` at
`e2afa5fd` (`VC:cmake/external_projects/flashmla.cmake:21-22`). Rows 22a-22i cite it. V4.1 Flash runs the 1-CTA
`h_q = 64` instance with 64-key blocks at every TP. The SASS of the shipped production instance (decode, V41 + V41_FP4
caches, `h_q` 64, no q norm; `PR/flashmla/sass/dec_v41fp4_h64_nonorm.sass`) agrees with the source: only BF16 MMAs
(`UTCHMMA.WS`), `MUFU.EX2`, `MUFU.RCP`, one IEEE division by 448, `F2FP.SATFINITE.E4M3`, `HMUL2.BF16`, and no FTZ.
`flashmla.cmake` lists `--use_fast_math`, but the SASS shows IEEE division and `exp2f` without FTZ; the SASS is taken
as authoritative.

**Probe** (`PR/flashmla/probe_mega.py`, results `probe_mega.json`, log `probe_mega.log`; one GPU-5 job). Q is zero, or
nonzero on one dim or one RoPE pair, and the KV exponents span a narrow range, so every MMA sum is exact and only the
rounding points are tested. `ex2` / `rcp` are emulated with inline PTX; `ex2.approx` equals `torch.exp2` bitwise.

| test | what it isolates | result |
|---|---|---|
| A, B, C | output cast (22h), sinks (22g) | 0 of 1.57M codes and 0 of 49k scale bytes per test; O rounded to BF16 before the cast: 24k-56k code mismatches; a round-to-nearest scale: ~700k |
| D | P and `li` (22e) | 0 mismatches; P kept FP32: 5060; `li` summed from BF16 P: 2173 |
| E | Q RoPE (22b) | lse 2048 / 2048 with BF16 Q after FP32 RoPE; FP32 Q: 0 / 2048 |
| F | schedule | a token alone and in a batch of 16: identical; prefill kernel on decode's key order: equal to decode; prefill on vLLM's prefill order: 34 codes in 5 of 16 tokens differ |

**Schedule facts (not contract).** There is no split-KV (`FMLA:.../config.h:66`): one CTA runs one continued chain per
query token over the whole selected list, so decode is batch-invariant. Decode orders the keys [128 window slots,
padded ; compressed]; vLLM's prefill orders them [compressed ; window] (`M41/common/ops/cache_utils.py:1100-1126`).
Because P is rounded to BF16 relative to a lazily updated running max, the order changes bits, so native is not
prefill / decode invariant for the same token. The two rails of QK and the lazy-rescale threshold are part of the
reducer, as is the key order.

**Open.** The internal accumulation of tcgen05 `kind::f16` was kept exact by construction and is not characterized here
(QK: 256 dims per rail; PV: 64 keys per block). FMA vs separate multiply in the RoPEs, `rcp.approx` vs IEEE division and
`ex2.approx` vs exact `exp2` are read from source and SASS; at BF16 / FP8 output resolution the probe could not
separate them. The threshold 6.0 and the two-rail split are source only (each probe used one KV block).

### 2.3 `mm_mxfp8` small-M warp split-K (probe c)

Source (`FI/gemm/kernels/dense_mxfp8_gemm_warp_splitk.py:1-20`, `:158-193`, `:730-915`): E4M3 is unpacked exactly to
FP16 and each K32 block runs as two `mma.sync.m16n8k16.row.col.f32.f16.f16.f32` into a zeroed **FP32** accumulator
(K 0-15, then K 16-31 with C = the first result). The block is folded as
`acc = fma.rn(block, mul.rn(sw, sx), acc)`. Four compute warps own interleaved K quarters of each K tile (k_tile 256:
2 blocks per warp per tile; 512: 4), each in ascending order; the four FP32 partials are summed `((p0 + p1) + p2) + p3`
and rounded once to BF16 (RN).

Probe (`PR/mm_mxfp8/gpu_run.py`, `emulate.py`, log `emulate.log`): every warp split-K tactic of `autotune_tactics`
(37 / 9 / 29 / 17 per shape) on 5 cases (M 5-16, N 256-512, K 1280-5120; normal, wide-range log-normal, and all-ones
data), BF16 and FP16 outputs, against CPU emulations:

| emulation of the HMMA K16 step | BF16 match | FP16 match |
|---|---|---|
| FP32 accumulator, products aligned to the largest exponent, **25-bit window, truncation, RZ** (the tcgen05 K32 step of `OLD/isoexec/ops/mm/checkpoint_tc_sm100/reference.py:58-69`) | **18432 / 18432** | **18432 / 18432** |
| FP32, exact sum then RN / RZ; or 23-27 bit windows | 18431-18432 | 18427-18432 |
| **FP16 accumulator** | 69 / 18432 (0 on three cases; the all-ones case overflows FP16) | 874 / 18432 |

So the small-M accumulator is FP32, and the arithmetic is: 25-bit truncating HMMA steps per K16, software promotion
per K32 block, four K-quarter partials, one BF16 rounding. Tactics with the same k_tile give identical bits; the
untuned `mm_mxfp8` default equals the warp kernel. Same probe, quantizer: FlashInfer `mxfp8_quantize` bytes equal the
row 6 rule on all 4382 blocks (powers of two, `448 * 2^k`, `224 * 2^k`, subnormal BF16, zeros, `-0`); for BF16 inputs
the `fl(amax * fl(1/448))` rule and the exact `ceil(log2(amax / 448))` rule never differ (a BF16 amax cannot sit within
2^-24 of `448 * 2^k` unless it equals it).

**Consequence for the contract.** The warp split-K path is a reduction schedule (K quarters, software promotion), not a
precision point: same operands, FP32 accumulation, one BF16 rounding at the output. IsoExec's one tcgen05 chain per row
meets the contract at every M.

## 3. Gap list: native contract vs IsoExec `v4.1` today vs the lanes

Only the points where IsoExec `v4.1` differs from the contract are listed. Embedding, mHC coefficients and post,
the norms, the window KV record, the index key / query / logits, top-k, the router logits, the Engram tables and gate,
and the final collapse already match (rows 1, 3-5, 10, 12, 17-21, 25, 38, 40, 41; CACHE-SPEC and the per-op CPU
oracles). Engram `wkv` (row 39) is also equal in precision: its activation is the FP8 table row itself and its weight
an exact decode, so IsoExec's BF16 GEMM sees the same operand values; moving it to the FP8 kernel is for speed only.
**more** = IsoExec keeps more precision than native, **less** = less. Every lane modifies an existing kernel; the base
is named with its revision. "7.4" says whether Policy 7.4 (`GLM:isoexec/ops/schedule_policy.py`) covers the lane's
schedule as written.

| # | contract rows | native | IsoExec `v4.1` today | gap | lane: base, edits, BF16-release reuse | 7.4 |
|---|---|---|---|---|---|---|
| N1 | 2 | `fn` RN-even to TF32, BF16 `x` exact, FP32 accumulation | `fn` FP32, consumed as three exact BF16 pieces (`IX/ops/residual/deepseek_mhc_sm100/spec.py:25-29`) | more | **L0.** Round `fn` to TF32 (RN-even) once at load and feed the existing kernel with `FN_PIECES = 2` (a TF32 value is exactly `hi + lo` in BF16). No kernel edit. | yes, unchanged (32 h-slices, chains, trees) |
| N2 | 6, 9 | `q_fi` (FlashInfer `mxfp8_quantize`) on the BF16 row before every `mm_mxfp8`; `q_norm` output materialized in BF16 first | no activation quantization | more | **L0** names `q_fi`; **L1** fuses it into the producers IsoExec already fuses (the mHC boundary row kernel's RMSNorm, the `q_norm` row) after the BF16 rounding, as native does. | n/a (per-row function; design-gaps G1 holds) |
| N3 | 7, 8, 11, 34, 36 | E4M3 x E4M3, UE8M0 1x32 (weight 32x32), FP32 accumulation, BF16 once | BF16 x BF16 on the exact weight decode | more (activation only: the weight decode is exact) | **L1.** Base: `sm100_fp8_fp4_gemm_1d1d.cuh` at DeepGEMM `5081f85` with IsoExec's segment tree, as on `GLM` (`272c0302`, `isoexec/ops/_vendor/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh:24-129`), re-added to the release's vendored copy (same revision; the BF16 pruning dropped it). Edits: V4.1's (1, 32) activation SF and 32x32 weight SF broadcast (A2's packing); host plumbing shared with the release `bf16_gemm`'s leaf count (`GemmDesc.num_leaves`, layout filter). Reuse: `ops.mm(..., split=, root_fp32=)` call sites, the weight cache, `detreduce`. Note: a BF16 GEMM on `decode(q_fi(x))` would already meet the precision rule (the decode is exact); the FP8 kernel is needed for speed. | yes: rule 3, `G = 1` (unsharded K) |
| N4 | 13, 15 (ratio 1) | FP32 GEMM root into the norm | GEMM rounded to BF16, then the norm (`CA/paged.py:603-604`, `CA/cache.py:233-234`, `:363-364`, `CA/ops.py:621`, `CA/ced.py:458`) | **less** | **L1 (small).** `ops.mm(..., root_fp32=True)` as the ratio-2 path already does (`CA/cache.py:240`), and an FP32-input norm (the ratio-2 `pool_norm` at `r = 1`, or an FP32 variant of `ROW_LATENT_NORM`). | yes, unchanged |
| N4b | 14, 15 (ratio 2) | the softmax-pooled value stays FP32 into the RMSNorm (`fused_compress_quant_cache.py` `_store_latent`: `pooled * rsqrt(sum(pooled^2) / 512 + eps) * w`, BF16 once) | pooled value rounded to BF16, then the norm (`CA/csrc/rows.cu` `pool_norm_kernel`, `CA/csrc/paged.cu` `pool_varlen*` / `comp_post`) | **less** | **L1 (small)**, found by the integration lane (not in the original list). The pool + norm kernels take `fp32_pool` (the low-bit recipe: no BF16 step); the BF16 recipe is unchanged. | yes, unchanged |
| N5 | 16 | NVFP4 288 B: FP32 RoPE (not rounded), E4M3 scale per 16 `e4m3_rn(clamp(fl(amax * fl(1/6)), 2^-9, 448))`, `div_rn`, `cvt.rn.satfinite.e2m1x2` | MXFP8 528 B second record (`CA/spec.py:28`, `ROW_COMPRESSED_KV` in `rows.cu`) | more | **L7.** Writer: `ROW_COMPRESSED_KV` emits the 288 B record by row 16's rule (vLLM's Triton writer `fused_compress_quant_cache.py:480-531` is the oracle). Reader: below (N6). Reuse: the cache program, page tables, state ring, the CED path. | n/a (per-16 function) |
| N6 | 22a-22i | section 2.2: BF16 Q (FMA RoPE), exact KV decode incl. NVFP4, dual-rail QK, BF16 P, FP32 O, inverse RoPE in FP32 on the unnormalized O, FP8 cast with the normalization folded in, `fp8_einsum` layout | release dual-rail leaf (`DSA/csrc/dualrail/leaf.cuh`, from `deepseek-ai/FlashMLA` `395cb3a` head64): same Q / QK / P / PV / sink program, but `out = bf16(O * os)`, then inverse RoPE on the BF16 values, BF16 again (`DSA/csrc/dualrail/fused_rope.cuh:8-10`); compressed cache FP8 | more (two BF16 roundings instead of one FP8 cast); Q RoPE is `mul` + `add` where native fuses one FMA | **L7.** Base: that leaf. Edits: (1) restore the `V41_FP4` extra-cache format that the vendoring removed (`kv_cache_format.h`, the FP4 branches of `helpers.h` / `dequant_utils.cuh`, `ModelType::V41_FP4`; `DSA/csrc/dualrail/PROVENANCE.md` lists each removal) and set `ExtraKVFormat` to it; (2) replace the epilogue by the mega kernel's (`K:729-797`, MIT): inverse RoPE in FP32 on the unnormalized O, the per-32 cast of row 22h written in explicit non-FTZ PTX (as `fused_rope.cuh` already does; the leaf builds with `--ftz=true`), the (1, 1, 32) layout of row 22i; (3) Q RoPE prologue in native's FMA form. Keep: no split-KV, the per-row lazy rescale (threshold 6.0 = native's constant; per row instead of per warp so heads per rank do not matter), the two rails, the key order [window ; compressed] = native's decode order, for prefill, decode and the trainer. Reuse: the whole leaf (TMA gathers, rails, softmax, PV, sinks), its persistent and split plans, the indexer. | yes: **rule 1**, one continued chain per (query token, head) over the selected keys in one fixed order, 64-key blocks, `G = 1`. Not FlashMLA's split-KV, and nothing pinned. Design-gaps G3 asks the text to name the key order and the lazy policy as part of the reducer. |
| N7 | 23 | `fp8_einsum` (1, 1, 32) on the FP8 attention output; FP32 -> BF16 -> `q_dg` (DeepGEMM `QuantizeToFP8`, exponent floor 2^-22) -> MXFP8 for `wo_b` | BF16 grouped GEMM on the decode, BF16 out (`CA/ops.py:1400-1410`) | more (input and output) | **L7**, on L1's kernel. Base: DeepGEMM `fp8_einsum` at `5081f85` (`OLD/isoexec/ops/_vendor/deep_gemm/csrc/apis/einsum.hpp:251`; dropped from the release copy). Edit: port 2.8.1's `QuantizeToFP8` epilogue (`kWithOutputSF`: `DG/include/deep_gemm/epilogue/operators.cuh:64-95`, `sm100_store_cd.cuh:144-160`, host plumbing); `5081f85` does not have it. Reuse: `_grouped_out`'s call site, the grouped weight cache with the column permutation of row 22i. | yes: per group K = 4096 unsharded, `G = 1` |
| N8 | 24 | MXFP8 input (`q_dg` bytes), FP32, BF16 once | BF16 input; 8 FP32 leaves, tree, `detreduce` | more (input) | **L1.** Same kernel as N3 with `kNumSegments = 8` (the GLM `o_proj` program), FP32 roots into the existing TP tree. | yes: rule 3 with the declared target batch, `d_max = 8` as today |
| N9 | 26 | `w_k = s_k * fl(1.5 / sum)` (sum over the six selected, no epsilon; `FM/router/dsv4_topk.py:104-107`); the divide is Triton's fp32 `/`, i.e. `div.full.f32` = `fl(1.5 * MUFU.RCP(sum))` with range scaling, not round-to-nearest (PTX of the served kernel; 11 % of rows differ from an IEEE divide) | `fl(fl(s_k / fl(sum + 1e-20)) * 1.5)` (`IX/ops/moe/router_sm100/csrc/select.cuh:20-21`, `:286-300`; `MD/reference.py:424-427`) | different rounding (one FP32 op order for another) | **L2 (small).** Change the weight formula in `select.cuh` (shared by the select-only and fused router kernels) and the reference. The order of the six-term sum is schedule. | yes, rule 2 unchanged |
| N10 | 27-33 | section 2.1: `q_fi` -> FC1 FP32 (not rounded) -> clamped SwiGLU FP32, unweighted -> `q_fi`'s rule on FP32 -> FC2 -> BF16 per (token, expert) -> finalize `acc = fma(w_k, float(bf16_k), acc)` -> BF16 | canonical BF16 MegaMoE: BF16 FC1 on the decode, **rounded to BF16**, `h = bf16((silu(min(g, 10)) * clamp(u, +-10)) * w)` (weight before FC2), BF16 FC2, FP32 `__fadd_rn` combine in ascending expert id with the shared expert last, one BF16 rounding (`MOE/mega.py:1-14`) | more (no activation quant; BF16 `h` vs FP8) **and less** (BF16 gate / up vs FP32); weight on the wrong side of FC2 | **L2**: base and edits in the plan's L2 (DeepGEMM `sm100_fp8_fp4_mega_moe` at `5081f85` with the release's canonical edits; weight placement ported from `sm100_nvfp4_mega_moe`; L1 epilogue: FP32 gate / up, native's clamps, FP32 SwiGLU without weight, `q_fi`'s rule on FP32 `h`; FC2 rows rounded to BF16; combine an FMA chain of `w_k * float(bf16_k)` from +0 in ascending expert id). | yes: rule 1 per FC row (`G = 1`); rule 2 for the combine (one segment per expert, chain) |
| N11 | 34-36 | dense MXFP8 path: `q_fi` -> w13 -> BF16; SwiGLU `bf16(float(bf16(silu(min(g, 10)))) * clamp(u, +-10))`; `q_fi` -> w2 -> BF16 | inside MegaMoE as a weight-1 slot: BF16 decode, one-rounding SwiGLU, FP32 into the combine | more | **L1 + L2.** Either two L1 GEMMs and an elementwise SwiGLU with native's two roundings outside MegaMoE, or MegaMoE's shared phases with the same casts (FC1 / FC2 E4M3 x E4M3, the double-rounding SwiGLU, the FC2 output rounded to BF16). Both meet the contract; choose by time. | yes (N3's schedule) |
| N12 | 37 | `bf16(bf16(routed) + bf16(shared))` | one FP32 chain over routed and shared, one rounding | more | **L2.** The combine rounds the routed sum to BF16 and then adds the BF16 shared output in FP32, rounding again. | yes: rule 2 (the casts are expression) |
| N13 | 42 | BF16 logits; the sampler upcasts to FP32 | FP32 logits (`MD/model.py:86`, `LMHead(logits_dtype="fp32")`) | more | **L1 (small).** `logits_dtype="bf16"` (the class default) and FP32 logprobs from the BF16 logits, as native's sampler does; the `fp32_root` logprob provider (`MD/providers.py:373`) goes. | yes, unchanged |

**Not rounding points, open for a decision.** Elementwise function implementations differ without moving any BF16 /
FP8 / FP4 rounding point: `rsqrtf` (approx) vs exact in the norms, `expf` / `tl.exp` / `__expf` in SwiGLU and the
compressor pool, the router score as `tl.sqrt(tl.log(1 + tl.exp(x)))` in native's Triton (`FM/router/dsv4_topk.py:85`) vs
`sqrtf(log1pf(expf(x)))` in IsoExec's (`select.cuh:11`; it can move a selection and the FP32 weights), FMA vs `mul` + `add` (Q RoPE, above), and FTZ (the leaf's `exp2f` flushes P below 2^-126; native does
not). IsoExec owns both sides, so trainer == rollout holds either way; matching native's bits there needs each one
copied. This doc recommends copying them where the change is local (RoPE form, FTZ in the new epilogue) and leaving the
rest as named implementation choices.
