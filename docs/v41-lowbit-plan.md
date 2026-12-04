# DeepSeek V4.1 Flash in its official low-bit format: IsoExec assessment and plan

Status: research and plan only, written 2026-12-02 on branch `v4.1_lowbit` (base `3f00cf50`). No kernel was
written and no GPU was used; every number below is either read from source, computed on the CPU, or quoted from an
earlier measured report that is cited. Claims that could not be checked are marked UNVERIFIED.

**Revised the same day for the native-precision rule** (user, 2026-12-02): IsoExec low-bit uses exactly native vLLM
0.33's precision (formats, quantization points, scale rules, BF16 / FP8 / FP4 rounding places); only the reduction
schedule may differ, and keeping more precision than native is a gap too. The contract and the gap list are in
`docs/v41-native-precision.md` (GPU-probed); what the design must add is in `docs/v41-lowbit-design-gaps.md`. Sections
0 (Q5), 3.2, 4.2-4.4, 5 and 6 below are updated; where an older sentence disagrees, the contract doc wins.

Use case: RL with rollout in vLLM 0.33 and training in Megatron through SkyRL, on B200 (SM100) only, with IsoExec's
contract (bitwise equality between trainer and rollout, invariance to batch and parallel layout), against the native
baseline of stock vLLM 0.33 plus upstream SkyRL Megatron.

## 0. Summary

- **Q1, format.** The release stores attention projections, the indexer query projection, the shared expert,
  Engram `wkv` and the MTP dense weights as FP8 E4M3 with one UE8M0 scale per 32x32 block, and stores the routed
  experts as packed E2M1 (FP4) with one UE8M0 scale per 1x32 row block. Router, embedding, head, compressor, indexer
  `wk` / `weights_proj`, norms and vision are BF16; mHC and sinks are FP32; Engram tables are FP8 rows with 1x32
  scales. The official inference quantizes every FP8 / FP4 GEMM input to E4M3 per token per 32 with a power-of-two
  scale, keeps an FP8 window KV cache, an FP4 (E2M1 + E4M3 per 16) compressed KV cache and MXFP4 indexer keys.
- **Q2, native kernels.** vLLM 0.33 serves the release as **MXFP8 W8A8 dense GEMMs on FlashInfer CuTe-DSL**
  (`mm_mxfp8`), **routed experts as MXFP4 x MXFP8 on FlashInfer TRT-LLM-gen cubins** (closed binaries),
  **FlashMLA "mega attention"** with an NVFP4 compressed cache and FP8 attention output, and **DeepGEMM** only for
  `wo_a` (`fp8_einsum`), indexer logits and mHC. DeepGEMM MegaMoE (FP8 x FP4) is an opt-in backend. Native SkyRL
  trains in **BF16** (exact decodes, no fake-quant, no TE FP8) and re-quantizes FP8 32x32 / MXFP4 1x32 at sync with
  fresh scales, accepting a mean |dlogp| of about 0.25 between trainer and rollout.
- **Q3, gap.** IsoExec `v4.1` already runs the low-bit KV / indexer records that one native backend writes and the
  Engram FP8 rows. Missing: the FP8 projections, the FP8 x FP4 MoE, the activation quantizers, the trainer's low-bit
  forward with a straight-through backward, and deterministic requantization at sync. All have prior IsoExec code:
  the GLM FP8 branch (segment-tree DeepGEMM kernel and policy 7.4), the flash-stack checkpoint kernels and canonical
  FP8 x FP4 MegaMoE (untracked files), and the paused trainer lane (lprl).
- **Q4, schedule.** Policy 7.4 applies as-is: each block-scaled tcgen05 MMA is one step of a chain reducer, so every
  unsharded projection and every expert GEMM is one segment (`G = 1`), and `wo_b` is `d_max = 8` segments with the
  FP32 adjacent-pair tree. Native's FlashInfer GEMMs are batch-dependent (warp split-K on FP16 HMMA for M <= 16,
  autotuned cluster split-K for M <= 32), and so is TRT-LLM-gen's finalize. IsoExec fixes this by forking the open
  DeepGEMM kernels with a declared `G`. One segment can equal native bits only where native runs a single tcgen05 K
  chain. The reducer naming covers FP8 x FP8 and FP8 x FP4 as two instances of `mxchain32`. Of section 4.4's items,
  only three bear on determinism or invariance (`docs/v41-lowbit-design-gaps.md`): a batch-spanning quantization block
  and stochastic rounding (V4.1 native uses neither), and a rounding inside a reduction that depends on the running
  partial (the attention's BF16 P, which native uses and 7.4 rule 1 already expresses).
- **Q5, plan (revised).** Eight lanes: L0 the definition (native's quantizers by name, the small precision fixes) and
  the policy port; L0b the native profile; L1 dense FP8; L2 the FP8 x FP4 MoE with TRT-LLM-gen's semantics (unweighted
  FC2 input, weight in the combine, `bf16(bf16(routed) + bf16(shared))`); **L7, now required**: NVFP4 compressed KV,
  the mega attention's FP8 output and FP8 `wo_a`; L3 the trainer forward and the STE backward; L4 requantization and
  sync; L5 the model gates. L6 (NVFP4 experts) stays deferred. Every lane modifies an existing kernel, named with its
  revision, and every schedule is Policy 7.4 as written. The estimate is about 45-63 engineer-days plus GPU time. The
  gates are bitwise CPU oracles, every quantizer byte-equal to native's producer, trainer == rollout logprob diff 0
  across TP / EP / batch / graphs, and per-op and end-to-end speed within 10 % of native.

Path abbreviations used below:

| tag | path |
|---|---|
| `CKPT` | `/raid/user_data/akj2/isoexec-dsv41-full-restore/checkpoint` (HF `deepseek-ai/DeepSeek-V4.1-Flash`, revision `2cba9e42`, restore verified) |
| `S` | `/raid/user_data/akj2/isoexec-runtime-release-20261120/venv/lib/python3.12/site-packages` (the release venv) |
| `V`, `M41`, `M4` | `S/vllm` (0.33.0, commit `4ba787ec9`), `V/models/deepseek_v41`, `V/models/deepseek_v4` |
| `FM`, `LQ`, `KL` | `V/model_executor/layers/fused_moe`, `V/model_executor/layers/quantization`, `V/model_executor/kernels/linear` |
| `DG` | `V/third_party/deep_gemm` (DeepGEMM 2.8.1 as bundled by vLLM) |
| `FI` | `S/flashinfer` (flashinfer-python 0.7.2.post1, a fork carrying the V4.1 kernels) |
| `FIU` | `/home/akj2/flashinfer` (upstream FlashInfer, `25fab9d95`, Apache-2.0) |
| `SK` | SkyRL `upstream/main` = `30535cef` in `/raid/user_data/akj2/SkyRL-IsoExec-release` (read with `git show 30535cef:<path>`; the clone's HEAD `1a6182b0` predates the V4.1 low-bit commits) |
| `GLM` | IsoExec-FL branch `pr/glm53-fp8-kernels` (`272c0302`) |
| `OLD` | `/home/akj2/IsoExec`, branch `blackwell` (`944cbdc5`); the low-bit packages there are **untracked** working-tree files |
| `LPRL` | `/raid/user_data/akj2/isoexec-phased-qual/lanes` (paused trainer lane, 2026-11-06) |
| `PAPER` | `/home/akj2/OSDI_ISOEXEC_PAPER/osdi_isoexec/sections` |

## 1. The official release format (Q1)

`CKPT/config.json:12-20`: `quantization_config = {quant_method: "fp8", activation_scheme: "dynamic",
weight_block_size: [32, 32], scale_fmt: "ue8m0", expert_dtype: "fp4"}`. The official inference code fixes the same
constants (`CKPT/inference/model.py:26-30`: storage `float8_e4m3fn`, `fp8_block_size = 32` "one fp8 scale per 32x32
weight block / 32 activations", `fp4_block_size = 32`, `scale_fmt = "ue8m0"`, `scale_dtype = float8_e8m0fnu`).
Dtypes and shapes below are from the 48 safetensors headers (CPU, header only; the per-class summary is
`docs/v41-lowbit-inventory.json`).

### 1.1 Weights

| weight class (per layer) | stored | scale | official inference runs it as | evidence |
|---|---|---|---|---|
| attention `wq_a` [1280, 5120], `wq_b` [32768, 1280], `wkv` [512, 5120], `wo_b` [5120, 8192] | F8_E4M3 | F8_E8M0, one per 32x32 block, `[ceil(N/32), K/32]` | FP8 x FP8 GEMM | headers; `model.py:640-650`, `:181-207`, `:225-233` |
| attention `wo_a` [8192, 4096] (8 groups, block-diagonal) | F8_E4M3 | E8M0 32x32 | **dequantized to BF16 by `convert.py`**, BF16 einsum | `convert.py:157-171`; `model.py:645-649`, `:785-787` |
| indexer `wq_b` [4096, 1280] (index-source layers) | F8_E4M3 | E8M0 32x32 | FP8 GEMM | headers; `model.py:514` |
| indexer `weights_proj` [32, 5120], `wk` [128, 512], `k_norm` | BF16 | - | BF16 | `model.py:515`, `:518` |
| compressor `wkv`, `wgate` [512, 5120] | BF16 | - | BF16 at ratio 1; FP32 at ratio > 1 | `model.py:446-448` |
| shared expert `w1`, `w3` [2304, 5120], `w2` [5120, 2304] | F8_E4M3 | E8M0 32x32 | FP8 GEMM | headers; `model.py:887` |
| routed experts `w1`, `w3` [2304, 5120], `w2` [5120, 2304] (384 per layer) | packed E2M1, stored `I8` `[N, K/2]`, low nibble = even k | E8M0 **1x32 along K per row**, `[N, K/32]` | FP8-activation x FP4-weight GEMM | headers; `model.py:219-224`, `:872`; `convert.py:181` |
| router `gate.weight` [384, 5120]; `bias`, `bias_vl` | BF16; F32 | - | FP32 GEMM | `model.py:806-811` |
| `embed`, `head` [129280, 5120] | BF16 | - | gather; FP32 GEMM | headers; `model.py:1006-1012` |
| Engram tables (layers 1, 14) [384006168, 256], [384016682, 256] | F8_E4M3 rows | E8M0 1x32 per row | dequantized on lookup | `model.py:296-324` |
| Engram `wkv` [25600, 6144] | F8_E4M3 | E8M0 32x32 | FP8 GEMM | headers; `model.py:345` |
| mHC `hc_*` [24, 20480] and friends; `attn_sink` | F32 | - | FP32 | headers; `model.py:938-946` |
| norms; Engram `q_weight`, `k_weight` | BF16 | - | FP32 math | headers |
| MTP / DSpark (3 layers): attention, shared expert, `main_proj` [5120, 15360] | F8_E4M3 | E8M0 32x32 | FP8 GEMM | headers |
| MTP routed experts (128 per layer) | packed E2M1 | E8M0 1x32 | FP4 GEMM | headers |
| MTP `markov_head`, `confidence_head`; vision tower, aligner | BF16 | - | BF16 / FP32 | headers |

### 1.2 Activation quantization in the official inference

- Every FP8 and FP4 projection quantizes its input to **E4M3 per token per 32 channels with a UE8M0 scale**:
  `linear()` calls `act_quant(x, 32, "ue8m0", float8_e8m0fnu)` for FP8 and FP4 weights alike (`model.py:181-207`).
  Rule (`CKPT/inference/kernel.py:20-37`, `:74-78`): `amax = max(|x|_block, 1e-4)`,
  `s = 2^ceil(log2(fl(amax * fl(1/448))))` taken exactly from the FP32 bits, codes `e4m3_rn(x / s)`.
- The reference GEMMs (`fp8_gemm`, `fp4_gemm`) run each K = 32 block into a fresh FP32 fragment and promote it on
  CUDA cores, `acc += dot * sa * sb` (`kernel.py:252-270`, `:535-554`); `fp4_gemm` first casts E2M1 to E4M3 in shared
  memory (`:538-540`). Serving kernels instead apply the scales inside the block-scaled tensor-core instruction. On
  B200 the two agree on 99.84-99.98 % of BF16 outputs and differ in most FP32 accumulators
  (`OLD/isoexec/ops/mm/checkpoint_tc_sm100/README.md:96-99`, table `:184-200`). **The release format does not fix
  the GEMM rounding; the serving kernel does.**
- MoE: `up` clamped to [-10, 10], `gate` to <= 10, the routing weight multiplies the SwiGLU output *before* `w2`,
  whose `linear()` quantizes again per 32 (`model.py:840-851`); the combine is an FP32 sum, shared expert last
  (`model.py:893-904`).

### 1.3 KV cache, indexer and attention output

| state | official reference | native vLLM 0.33, SM100 default (`FLASHMLA_MEGA_ATTN_DSV41`) | native vLLM with `FLASHMLA_SPARSE_DSV41` (SkyRL's BF16 recipe) | IsoExec `v4.1` |
|---|---|---|---|---|
| window KV (128 tokens) | FP8 E4M3, UE8M0 per 32 over all 512 post-RoPE dims (`model.py:704-707`) | 528 B record: 512 E4M3 + 16 UE8M0 | same 528 B | same 528 B (`isoexec/ops/attention/deepseek_v41_cache_sm100/spec.py:24`, `:33-36`) |
| compressed KV | **E2M1 + one E4M3 scale per 16, no global scale** (`model.py:758-760`; `kernel.py:160-163`; `CKPT/README.md:49`) | **`nvfp4_ds_mla`, 288 B**: 256 B E2M1 + 32 E4M3 scales, scale `clamp(amax/6, 2^-9, 448)`, no global scale (`M41/attention.py:515-527`; `M41/common/ops/fused_compress_quant_cache.py:481-531`); the default because only the mega kernel reads it (`M41/nvidia/flash_mla_mega_attn.py:203-207`) | 528 B MXFP8 record | 528 B MXFP8 record (`spec.py:28`) |
| indexer keys / queries | MXFP4 (E2M1 + UE8M0 per 32) (`model.py:546`, `:552`) | FP8 E4M3, one power-of-two scale per 128-value key; FP8 queries per head (MXFP4 opt-in) (`M41/common/ops/indexer_k_store.py:215-266`; `M4/common/ops/fused_indexer_q.py:57-76`) | same | same (`spec.py:29-30`, `:42`) |
| attention output into `wo_a` | BF16, `wo_a` BF16 | FP8 per 32 cast inside the mega kernel, `wo_a` = DeepGEMM `fp8_einsum` (1,1,32) whose epilogue writes `wo_b`'s MXFP8 input (`flash_mla_mega_attn.py:214-265`) | CuTe-DSL `fused_wo_a` (inverse RoPE + MXFP8) then DeepGEMM `fp8_einsum` (`M41/nvidia/ops/o_proj.py:22-102`) | BF16 output, BF16 grouped `wo_a` on the exact decode |

The native SM100 default is chosen in `M41/nvidia/model.py:250-258` ("Mega attention is the SM100 default ... the
288 B NVFP4 compressed record -- the format the reference implementation itself stores"), whenever every `wo_a`
group keeps 8 heads (TP 1/2/4/8). IsoExec's records are byte-equal to vLLM's `FLASHMLA_SPARSE_DSV41` writers
(`/home/akj2/project-x/reviews/v41-release-dev/port/CACHE-SPEC.md:15-43`), not to the default backend. The error
string at `isoexec/models/deepseek_v4_1_flash/engine.py:191` and the README's "FP4 records" (`README.md:161-162`)
describe the compressed rail as FP4. That wording is stale, because the records are FP8.

## 2. Native kernels (Q2)

### 2.1 vLLM 0.33 on B200, official checkpoint, all backends `auto`

The release maps to `M41.DeepseekV4FP8Config` (`LQ/__init__.py:119-127`, `:178`). Dense `[32, 32]` + E8M0 layers get
`ModelOptLinearMethod(weight=kMxfp8Static, activation=kMxfp8Dynamic)`; the 32x32 scale is replicated to 1x32 rows, so
weight bytes are the release's, never requantized (`M41/quant_config.py:221-243`; `LQ/modelopt.py:2309-2330`).
Routed experts get `Mxfp4MoEMethod(activation_key=kMxfp8Dynamic)` (`M41/quant_config.py:244-263`).

| op | native kernel (TP 4, no EP) | library; open source; license | DeepGEMM? | batch-dependent? | evidence |
|---|---|---|---|---|---|
| activation quantizer before every MXFP8 GEMM | FlashInfer `mxfp8_quantize` (CuTe-DSL): 1x32, `e = ceil(log2(fl(amax * fl(1/448))))` clamped to 254, `cvt.rn.satfinite` E4M3; Triton fused RMSNorm + MXFP8 for `q_norm`/`wq_b` ("Match FlashInfer's UE8M0 conversion") | FlashInfer, Apache-2.0 source; needs `nvidia-cutlass-dsl` (NVIDIA proprietary license) to compile; vLLM Triton | no | no (per row) | `FI/quantization/kernels/mxfp8_quantize.py:359-366`; `LQ/utils/mxfp8_utils.py:187-219`; `M41/common/ops/query_quant.py:36-87` |
| dense FP8: `fused_wqa_wkv`, `wq_b`, indexer `wq_b`, `wo_b`, shared expert, Engram `wkv` | FlashInfer `mm_mxfp8(backend="cute-dsl")`, first in the CUDA list | FlashInfer (Apache-2.0; kernel files BSD-3, ported from TRT-LLM / CUTLASS); proprietary DSL compiler | no | **yes**: for M <= 16, K <= 5120, a **warp split-K kernel on FP16 HMMA** (E4M3 unpacked to FP16, scales applied in software per 32-block, 4 K-quarters reduced through shared memory); for M <= 32, autotuned cluster split-K {2, 4}; above, tcgen05 block-scaled tiles chosen per M bucket by timing | `KL/__init__.py:568-578`; `FI/gemm/gemm_base.py:6646-6707`, `:7008-7127`; `FI/gemm/kernels/dense_mxfp8_gemm_warp_splitk.py:1-20` |
| `wo_a` (8 groups) | DeepGEMM `fp8_einsum("bhr,hdr->bhd", recipe=(1,1,32))` on the mega kernel's FP8 output; epilogue rounds to BF16 then quantizes `wo_b`'s input (UE8M0 ceil) | DeepGEMM 2.8.1 (MIT upstream; no LICENSE file in the bundle) | **yes** | tile / swap-AB / multicast by M; split-K use UNVERIFIED | `flash_mla_mega_attn.py:214-265`; `DG/include/deep_gemm/epilogue/operators.cuh:64-95` |
| sparse attention core (SWA + compressed KV, sinks) | FlashMLA mega kernel `fused_norm_rope_attn_rope_cast_decode` / `_fwd`: Q RoPE, attention, inverse RoPE, FP8 cast | FlashMLA (MIT), compiled into `vllm/_flashmla_C.abi3.so`; source of this kernel not shipped | no | internal split-KV UNVERIFIED; no BI flag | `M41/nvidia/flash_mla_mega_attn.py:56-69`, `:360-495` |
| KV insert (window); compressor + compressed insert | vLLM CUDA `fused_deepseek_v4_kv_rope_insert`; cuBLAS BF16 compressor GEMM; Triton `fused_compress_quant_cache` | vLLM (Apache-2.0); cuBLAS (proprietary); Triton (MIT) | no | per token | `M41/attention.py:556-569`, `:718-729`; `M41/compressor.py:245-416` |
| indexer Q / K quant, logits, top-512 | Triton quantizers; DeepGEMM `fp8_fp4_(paged_)mqa_logits`; vLLM `top_k_per_row_*` / `get_indexer_topk` | Triton; DeepGEMM; vLLM `_C` | logits: **yes** | logits schedule by batch and SM count; top-k backend by row count | `V/model_executor/layers/sparse_attn_indexer.py:728-737`, `:880-889`; `V/model_executor/layers/indexer_topk.py:236-277` |
| router gate (BF16) and routing | CuTe-DSL `ll_bf16` (split-K) for M <= 16, else cuBLAS; Triton `dsv4_topk` | vLLM, cuBLAS, Triton | no | **yes** (M <= 16 switch) | `FM/router/gate_linear.py:20-200`; `FM/router/dsv4_topk.py:9-35` |
| **routed experts** (384, I = 2304) | FlashInfer `trtllm_fp4_block_scale_routed_moe` (`FLASHINFER_TRTLLM_MXFP4_MXFP8`, first in the MXFP4 list): MXFP8 activations (linear SF layout) x MXFP4 weights, FC1 output requantized to MXFP8 inside the cubin (rule UNVERIFIED), clamp 10, finalize inside FlashInfer (routed scale 1.5) | launcher / routing / finalize: FlashInfer C++ source; **FC1 / FC2 GEMMs are TRT-LLM-gen cubins only** (`S/flashinfer_cubin`, no source) | no (DeepGEMM MXFP4 is second in the list) | **yes**: tile_N from tokens per local expert, config autotuned per bucket, the finalize switches to a split top-k sum for T <= 59 at H = 5120, routing permutation placed by `atomicAdd` | `FM/oracle/mxfp4.py:436-484`; `FM/experts/trtllm_mxfp4_moe.py:277-477`; `FI/data/csrc/fused_moe/trtllm_backend/trtllm_fused_moe_dev_kernel.cu:1160-1194` |
| routed experts, opt-in `moe_backend=deep_gemm_mega_moe` | DeepGEMM `fp8_fp4_mega_moe` + `bf16_mega_gate`; requires EP (`M4/nvidia/model.py:828-831`) | DeepGEMM (MIT upstream) | **yes** | `block_m` from token count and EP (ownership) | `FM/deep_gemm_mega_moe.py:126-186`, `:652-666`; `V/config/kernel.py:166-170` |
| mHC (hc = 4) | DeepGEMM `mega_mhc`; for <= 16 tokens in FULL graphs at TP 4, DeepGEMM `tf32_hc_prenorm_gemm` + CuTe-DSL `AllReduceMHC` | DeepGEMM; vLLM CuTe-DSL | **yes** | **yes** (prenorm split 1/4/16 by tokens) | `M41/nvidia/ops/mhc.py:37-186`; `M41/nvidia/ops/mega_mhc.py:17-97` |
| TP all-reduce | FlashInfer `allreduce_fusion` (mnnvl / Lamport) under the size cap, else custom AR / NCCL | FlashInfer, vLLM, NCCL | no | backend by size | `V/distributed/device_communicators/cuda_communicator.py:60-75`, `:362-430` |
| embedding, `lm_head` | gather; cuBLAS BF16 | PyTorch, cuBLAS | no | cuBLAS heuristics | `M41/nvidia/model.py:1645-1651` |
| `specialized_decode` (`routed_expert_gemm*`) | **not used on B200**: requires SM103, TP 4, DSpark, `FLASHINFER_MLA_SPARSE_DSV41` | - | - | - | `M41/nvidia/specialized_decode/__init__.py:75-150` |

Under `VLLM_BATCH_INVARIANT=1` vLLM rejects the TRT-LLM, DeepGEMM and Marlin MXFP4 experts and falls to a BF16
activation path (Humming W4A16, inferred), leaves the MXFP8 dense GEMMs untouched (only the unquantized `apply` is
batch-invariant, `V/model_executor/layers/linear.py:238-241`), and has no switch for the mega attention kernel.
DeepGEMM's `use_deterministic_algorithms` exists (`DG/_C.py:636`) but vLLM never calls it. **Native vLLM has no
batch-invariant mode for the official low-bit program.**

The vLLM-bundled `sm100_fp8_fp4_gemm_1d1d.cuh` (sha `88dd2177`) differs from the upstream file IsoExec-FL pins
(`f567031e`) by 46 diff lines of epilogue plumbing (`EpilogueOperatorArgs` to `epilogue_operator_t`, `kWithOutputSF`);
the MMA selection and K loop are unchanged. The bundled `sm100_fp8_fp4_mega_moe.cuh` differs from the old IsoExec
canonical copy by 140 diff lines (IsoExec's canonical edits plus upstream drift). The bundle also carries
`sm100_fp8_fp4_mega_moe_situ`, `sm100_nvfp4_mega_moe` and `sm100_fp4_fp4_mega_moe`.

### 2.2 Native trainer: upstream SkyRL + Megatron

**Native SkyRL does not train V4.1 in low precision.** It decodes every FP8 and MXFP4 tensor to BF16 at load,
computes the whole model in BF16 (indexer scoring in FP32), and re-quantizes only at weight sync. Abbreviations:
`BR` = `SK:skyrl/backends/skyrl_train/patches/megatron/deepseek_v41/bridge.py`, `ATT` = `.../deepseek_v41/attention.py`,
`QU` = `S/megatron/bridge/models/conversion/quantization_utils.py`.

| op | trainer storage | trainer forward | backward | sync export | evidence |
|---|---|---|---|---|---|
| FP8 projections (`wq_a`, `wq_b`, `wkv`, `wo_b`, indexer `wq_b`, Engram `wkv`), shared expert | BF16 = exact decode of FP8 x E8M0 32x32; FP32 main params (distributed optimizer) | **BF16** TE linear (cuBLASLt); no activation quantization ("is not reproduced", `ATT:19`) | BF16 | FP8 + E8M0 32x32, fresh scale `2^ceil(log2(amax/448))`, PyTorch RNE cast | `BR:147-211`; `QU:59-65`, `:122-192`, `:253-275` |
| `wo_a` | BF16 parameter | BF16 `torch.einsum` | BF16 | FP8 32x32 | `S/megatron/core/transformer/experimental_attention_variant/deepseek_v4_hybrid_attention.py:211-219`, `:494-497` |
| routed experts | BF16 = exact decode of MXFP4 | **BF16** TE `GroupedLinear` (cuBLASLt multi-stream by default; binary only) | BF16 | MXFP4 + E8M0 1x32, fresh scale `2^ceil(log2(amax/6))`, codes by `torch.bucketize` (ties toward the smaller magnitude, `-0` to `+0`) | `QU:317-350`, `:368-441` |
| router | BF16 weight, FP32 bias | FP32 | FP32 | unscaled | `SK:skyrl/train/config/config.py:639` |
| indexer scoring / top-k | - | BF16 `wq_b`, FP32 q.k, no FP8 emulation | none | - | `ATT:341-373`, `:418-421` |
| KV cache | - | BF16; optional `SKYRL_DSV41_FAKE_QUANT` (off) imitates the V3.2 584 B record or the reference records, straight-through | STE | - | `ATT:75-116`, `:400-428` |
| Engram tables | frozen FP8 buffers | exact dequant per lookup | none | not synced | `SK:.../deepseek_v41/engram.py:6-11` |

- **No low-bit knob applies to V4.1.** `fp8=None`, `expert_nvfp4=False`, `kv_cache_qat=False` by default
  (`config.py:662`, `:745`, `:795`). `expert_nvfp4` (NVFP4 W4A16 / W4A4, FlashInfer quantizers, a CuTe-DSL grouped
  GEMM) is wired for Qwen / GLM names only (`SK:.../weight_sync/nvfp4.py:36-58`); `kv_cache_qat` hooks
  `AbsorbedMLASelfAttention`, not V4.1's attention (`SK:.../quantization/fake_kv_cache_qat.py:319-326`); Megatron's TE
  `fp8` recipes have no V4.1 sync spec. No trainer kernel is DeepGEMM; none is a low-bit GEMM.
- **The sync export is deterministic and layout-independent but not byte-exact with the release.** The trainer runs
  TP = CP = PP = 1 for V4.1 (`ATT:292-301`), experts are all-gathered whole before quantizing, and the only reduction
  is a max. On the CPU, load-then-export of layers 0 and 20 is value-exact but changes 0.2-4.6 % of FP8 bytes (every
  block whose largest released code is 224 gets half the scale and code 448) and about 5.9 % of FP4 nibbles (`-0` to
  `+0`). Export quantizes the BF16 parameter, not the FP32 master (`S/megatron/bridge/models/conversion/model_bridge.py:2009`).
  The wire keeps FP8 and E8M0 dtypes (`SK:.../weight_sync/sources.py:64-77`, fix `3a35628c`).
- **Mismatch accepted natively.** No V4.1 recipe exists in upstream `examples/`. The 6-layer slice test reports a
  mean |dlogp| of 0.251 before sync and 0.262 after (`b1920c06`, `ada2697c`; metric at
  `SK:tests/backends/skyrl_train/gpu/gpu_ci/megatron/test_megatron_models.py:1166-1175`).

**Consequence.** The native RL pairing is a BF16 trainer with a W8A8 / W4A8 rollout. IsoExec's target, a trainer
forward bitwise equal to the low-bit rollout, changes the trainer's arithmetic. There is no native low-bit trainer
kernel to fork, so the trainer's speed bar is SkyRL's BF16 step.

## 3. IsoExec gap per op (Q3)

### 3.1 What exists

| asset | where | state | what it gives |
|---|---|---|---|
| A1 GLM FP8 kernels + policy 7.4 | `GLM` (`272c0302`; commits `7d21f9b0`, `4835dab5`, `ad896d10`), also `glm53-fp8-kernel` `d9844c80` | GPU-validated on GLM release weights; in the paper | DeepGEMM `sm100_fp8_fp4_gemm_1d1d` with the IsoExec segment tree (`kNumSegments` <= 8); m-grouped launcher; activation quantizer; FP8 expert program with EP and backward (`moe/glm_checkpoint_sm100`); `isoexec/ops/schedule_policy.py`; deployment declaration naming the reducer (`isoexec/ops/mm/glm_fp8_sm100/deployment.py:23-52`) |
| A2 flash-stack checkpoint kernels | `OLD`: `isoexec/ops/mm/checkpoint_tc_sm100`, `isoexec/ops/moe/deepseek_v41_sm100`, `isoexec/ops/quant/{checkpoint_sm100,fp8_act_sm100}`, vendored DeepGEMM with `fp8_fp4_mega_moe_isoexec` (`csrc/apis/mega_moe.hpp:403`); **all untracked** | GPU-validated (B200 batteries; 40-layer forward on PP2; canonical MegaMoE 0 byte mismatches at 512-2048 tokens, `OLD/isoexec/ops/_vendor/deep_gemm/PROVENANCE.md:25-75`) | V4.1 (1,32) FP8 and FP4 block-scale GEMMs bitwise equal to DeepGEMM (`checkpoint_tc_sm100/README.md:82-83`); `tc05_step` CPU oracle (`reference.py:58-69`); canonical FP8 x FP4 MegaMoE; fused RMSNorm -> FP8 and SiLU-mul -> FP8 quantizers |
| A3 trainer lane lprl | `LPRL/{lprl-SPEC.md, lprl-REPORT.md, lprl-1.diff, ws-lprl}` | CPU-tested only; **no GPU gate ran** | requantizer `ue8m0_pow2_sticky_v1` (reproduces release bytes, 0 mismatches over layers 0-3, 14, 20); FP8 projection and MoE autograd seams (STE); weight push in checkpoint layout; gate scripts |
| A4 release line `v4.1` | `isoexec/models/deepseek_v4_1_flash`, `isoexec/ops/*` | shipped BF16 actor (`config.py:33` `RECIPE = "sm100_bf16_actor"`) | cache / indexer records byte-equal to `FLASHMLA_SPARSE_DSV41`; Engram FP8 rows; canonical BF16 MegaMoE, router, EP; `detreduce` TP tree; every BF16 backward kernel an STE backward needs |
| A5 FlashInfer batch-invariant GEMM | `FIU/flashinfer/gemm/batch_invariant` (Apache-2.0, CuTe-DSL) | upstream | `gemm.mxfp8.kfold / kchunk[C]` and `gemm.mxfp4w8a.kfold / kchunk[C]` classes (`blocks/blockscaled.py`, `blocks/blockscaled_mx_mixed.py`): the batch-invariant sibling of native's own FlashInfer GEMM, and an independent step oracle; its batch-invariant FP4 MoE covers NVFP4 and MXFP4 x MXFP4 only, not W4A8 |

### 3.2 Per-op gap

(a) rollout in the official format; (b) trainer forward bitwise equal to the rollout; (c) minimal backward; (d)
deterministic requantization at sync.

| op | have (`v4.1`) | (a) rollout | (b) trainer fwd | (c) backward | (d) requant | base to fork | effort | perf risk |
|---|---|---|---|---|---|---|---|---|
| FP8 `wq_a`+`wkv` (fused), `wq_b`, indexer `wq_b`, Engram `wkv` | BF16 decode, `mm_sm100` | FP8 x FP8 block-scaled GEMM, weight 32x32 scale broadcast to (1,32) rows, activations `q_fi` (FlashInfer's rule, contract row 6); one segment (no K sharding) | same kernel and quantizer from the trainer's provider; quantizer fused where the actor fuses (RMSNorm -> `q_fi`) | STE: dgrad on `W_deq` (exact BF16 decode), wgrad on the pre-quantization BF16 input, existing `mm_sm100` | `requant_fp8_32x32` (native SkyRL's export rule) on the block's owner | DeepGEMM `sm100_fp8_fp4_gemm_1d1d` `5081f85` + segment tree (A1) with A2's (1,32) SF packing; FlashInfer `gemm.mxfp8.kfold` (A5) as fallback | L1, 7-9 d | low at M >= 64; **medium at M <= 32**, where native switches to split-K kernels |
| `wo_b` (K = 8192, row-parallel) | BF16, segments + `detreduce` | FP8 on `wo_a`'s `q_dg` bytes (contract rows 23-24, from L7), `d_max = 8` segments of 1024, FP32 adjacent-pair tree, FP32 roots into the TP tree | same | as above | as above | same | in L1 | GLM: two segments run at 1.04-1.08x native speed at decode, 0.92-0.96x at M = 8192 (`PAPER/experiments.tex:36-38`) |
| `wo_a` | BF16 grouped `sm100_tcgen05_v1` on the decode | **FP8 (L7, required)**: `fp8_einsum` (1,1,32) on the attention's FP8 output, BF16 accumulator rounding, then DeepGEMM `QuantizeToFP8` for `wo_b`'s input (contract row 23) | same | STE: BF16 grouped backward on the weight decode | codes are the version | DeepGEMM `fp8_einsum` (`5081f85`) on L1's kernel + 2.8.1's `QuantizeToFP8` epilogue | in L7 | low (FP8 reads half of BF16's bytes) |
| shared expert | BF16 in canonical BF16 MegaMoE | native's dense MXFP8 chain (contract rows 34-36): `q_fi` -> w13 -> BF16, SwiGLU rounded twice in BF16, `q_fi` -> w2 -> BF16; outside MegaMoE on L1's kernel, or in MegaMoE's shared phases with the same casts | same | STE, actor's expert backward | `requant_fp8_32x32` | L1 kernel, or the MegaMoE shared phases | in L1 / L2 | low |
| routed experts FC1 / FC2 | BF16 canonical MegaMoE | TRT-LLM-gen's semantics (contract rows 27-33): `q_fi` at FC1; FC1 FP32 into the clamped SwiGLU, **unweighted**; `q_fi`'s rule on the FP32 `h` at FC2; FC2 rounded to BF16 per (token, expert); E4M3 x E2M1 one K chain per row (`mxchain32.e4m3_e2m1.ue8m0`); combine `fma(w_k, float(bf16_k), acc)` by rule 2, BF16, then `+ shared` and BF16 again | the same MegaMoE in the trainer (residency as the actor) or A2's authored grouped path, proven bitwise to it | lprl `ckpt_training` with the weight moved after FC2 (L3) | `requant_fp4_1x32` (native's export: `-0` becomes `+0`) | DeepGEMM `sm100_fp8_fp4_mega_moe` at `5081f85` (the release's vendored revision) with the release's canonical edits; weight placement from 2.8.1's `sm100_nvfp4_mega_moe` | L2, 9-13 d | **R1**: native default is a closed cubin |
| router, routing | FP32 `router_sm100` | weights `s_k * fl(1.5 / sum)` as native (today `(s_k / (sum + 1e-20)) * 1.5`) | same | unchanged | none | `router_sm100/csrc/select.cuh` | in L2 | none |
| attention, indexer, KV records | FP8 records, FP8 index keys / queries | **L7 (required)**: NVFP4 288 B compressed record, the mega attention's rounding points (BF16 P, inverse RoPE in FP32, FP8 output cast with the normalization folded in; contract rows 16, 22a-22i); window KV and indexer unchanged | the same writer and leaf | STE through the NVFP4 and FP8 casts (L3) | none | IsoExec `dsa_sm100` dual-rail leaf + `deepseek_v41_cache_sm100` writer | L7, 8-11 d | **R4** |
| Engram tables; embed, norms | as released | unchanged | unchanged | unchanged | none | - | 0 | none |
| mHC mix, compressor ratio 1, head | FP32 `fn`; BF16 ratio-1 GEMM root; FP32 logits | `fn` rounded RN-even to TF32 (existing kernel, two pieces); FP32 ratio-1 root into the norm; BF16 logits (contract N1, N4, N13) | same | unchanged | none | existing kernels | in L0 / L1 | none |
| MTP / DSpark, vision | not served | out of scope (no speculative decoding in the RL recipe; text only) | - | - | - | - | - | - |

Notes:

- **(b) uses the rollout kernel, not an emulation.** The trainer calls the same IsoExec FP8 / FP8 x FP4 kernels
  with the same quantizers. A BF16 fake-quant forward (`W_deq @ deq(q(x))` in BF16) is *not* bitwise equal to the
  block-scaled chain, because the chain truncates per step (section 4.1). STE autograd wraps the low-bit forward.
- **(c)** follows the backward rule: no atomics, replicated gradients identical, BF16 kernels
  that exist. Megatron's own `fp8*` options stay refused (`isoexec/integrations/skyrl/megatron.py:53-55`): the
  low-bit forward is IsoExec's program, not a TE recipe.
- **(d)** The trainer requantizes exactly the masters that changed after each optimizer step (GLM "decision A":
  operands registered beside the BF16 masters, identified by digest) and ships codes + scales in checkpoint layout.
  The engine writes bytes and re-derives its swizzled layouts in place (stable addresses for CUDA graphs); it never
  quantizes weights. At step 0 the shipped bytes are the release's.

## 4. Schedule applicability (Q4)

### 4.1 The step

Every block-scaled tensor-core GEMM in scope on SM100 issues `tcgen05.mma.kind::mxf8f6f4.block_scale` with
`scale_vec::1X`: **K = 32 per instruction, one UE8M0 scale per row of each operand for those 32 positions**. FP8 x FP4
(V4.1's experts) uses the same kind, with E2M1 unpacked to 8-bit containers by TMA; only FP4 x FP4 uses `kind::mxf4`
with K = 64 (`GLM:isoexec/ops/_vendor/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh:143-160`). The
DeepGEMM K tile is fixed by element width, never by M (`GLM:.../csrc/jit_kernels/heuristics/sm100.hpp:31-32`).

The scales are applied inside the instruction. The 32 products `a_k b_k 2^(sa+sb)` and the incoming accumulator are
aligned to the largest exponent, truncated to a 25-bit window, summed and rounded toward zero to FP32. IsoExec fitted
this step on B200 and verified it bit for bit, E2M1 operands included (`OLD/isoexec/ops/mm/checkpoint_tc_sm100/reference.py:58-69`;
README `:66-80`). FlashInfer's batch-invariant spec models each instruction kind and operand pair as its own fold
(`mxfp8` K32, `mxfp4w8a` K32, `mxfp4` K64, `nvfp4` K64 with E4M3 scales per 16) and records that the mixed step folds
differently from MXFP8 on the same values re-coded to E4M3 (`FIU/flashinfer/gemm/batch_invariant/spec.py:44-80`;
`blocks/blockscaled_mx_mixed.py:1-10`).

So a chain of these steps over ascending K from `+0` is exactly the design's chain reducer ("updates it sequentially,
one block of terms at a time, with a hardware intrinsic", `PAPER/design.tex:311-314`). Scale blocks never straddle a
segment if `b` is a multiple of 32. DeepGEMM adds BLOCK_K = 128 and UTCCP scale loads in groups of four K blocks
(`kSegmentsHoldWholeSFLoads`, `sm100_fp8_fp4_gemm_1d1d.cuh:466-472`), so `b = 128` as in GLM
(`GLM:isoexec/ops/mm/glm_fp8_sm100/deployment.py:24`). Every V4.1 K (1280, 2304, 4096, 5120, 6144, 8192) and `wo_b`'s
`8192 / 8 = 1024` are multiples of 128, so no deployment is refused.

### 4.2 Policy 7.4 per family

Policy 7.4 is `isoexec/ops/schedule_policy.py` on `GLM` and `staging/glm53-bf16-perf`, and it is **absent on `v4.1`**.
Its rules:

- **Rule 1.** A reducer without a merge chains over blocks of `b`.
- **Rule 2.** A data-selected sum gets one segment per coordinate, merged by chain.
- **Rule 3.** `G = pow2floor(min(p, max_segments, n // min_segment))` and `S = b * ceil(n / (b * G))`, with a tree
  merge. `p` comes from the declared target batch; with none declared, `G = 1` (`PAPER/design.tex:494-495`).

| family | reduced axis | reducer, merge | G | native, batch-dependent part | IsoExec fix |
|---|---|---|---|---|---|
| unsharded FP8 projections (K 1280-6144) | K | `mxchain32.e4m3_e4m3.ue8m0`; FP32 adjacent-pair tree | 1 | FlashInfer: warp split-K on FP16 HMMA (M <= 16), autotuned cluster split-K {2, 4} (M <= 32), tile per M bucket | one chain at every M; tile, swap-AB, cluster and multicast only change ownership (DeepGEMM has no split-K) |
| `wo_b` (K 8192, TP-sharded) | K, across TP ranks | same; tree | `d_max = 8` | per-rank chain over K / TP, BF16 partial, all-reduce by size-selected backend | 8 fixed segments of 1024 and a fixed tree independent of TP (the paper's GLM `o_proj` program) |
| expert FC1 (K 5120), FC2 (K 2304) | K per (token, expert) row | `mxchain32.e4m3_e2m1.ue8m0` | 1 | TRT-LLM-gen: tile_N from tokens per expert, autotuned config, split-K 2 at T = 1 with 384 local experts (probe a) | one chain per row; `block_m` from the rank's token count is ownership only, with EP slices padded to one width (`LPRL/moe-4.md`) |
| MoE combine (6 routed, then the shared output) | contributions of a token | rule 2: one segment per expert, FP32 FMA chain `fma(w_k, float(bf16_k), acc)` from +0 in ascending expert id, BF16; then `+ shared` and BF16 (two casts, contract rows 33, 37) | - | TRT-LLM-gen finalize: slot order, two chains for T <= 59 | the combine of L2 |
| sparse attention (selected keys of a query) | keys | rule 1: one continued chain over the selected keys in the fixed order [window ; compressed], 64-key blocks, two rails for QK, per-row lazy rescale (threshold 6), BF16 P | 1 | none at decode (no split-KV); the key order differs between native prefill and decode | the release dual-rail leaf as is (L7 changes records and epilogue only) |
| activation quantizers, weight requantization | 32 channels; 32x32 or 1x32 blocks; 16 for NVFP4 KV | max (exact) | - | none (per-row / per-block functions) | the named native quantizers (L0) |

**Can 7.4 apply to the native kernels?**

- **DeepGEMM-based kernels (`1d1d`, MegaMoE): yes, exactly.** Their K loop is one chain of the step and every
  M-dependent choice is an ownership choice. Rule 3 with `G = 1` describes them as they are, and `G > 1` is the IsoExec
  segment-tree template parameter on the same kernel (`sm100_fp8_fp4_gemm_1d1d.cuh:24-41`, `:129`, `:197-198`).
- **FlashInfer's CuTe-DSL MXFP8 GEMM: only by owning the tactic.** Its default runner set is batch-dependent by design
  (split-K for latency at small M). The upstream batch-invariant classes `gemm.mxfp8.kfold` / `kchunk[C]` (A5) are
  that fix, made by the same library.
- **TRT-LLM-gen cubins: no.** They cannot be modified, so IsoExec forks the open DeepGEMM MegaMoE, which vLLM ships
  as an opt-in native backend for this model.

**Fixing the small-M latency without a batch-dependent schedule.** If the decode tail (few live sequences, M <= 32)
misses the bar, the remedy is a larger declared `G` for the affected weight shapes. That `G` is a function of the
weight shape and the deployment, never of M. It is the same mechanism as `wo_b`, and its cost at large M is the
GLM two-segment figure (0.92-0.96x at M = 8192).

### 4.3 Can the result equal native bits at one segment?

Yes, where native runs one tcgen05 K chain, under three conditions:

1. **Same operand bytes.** The weight codes and scales are the release's, or the requantizer's, which are identical
   on both sides. The activation codes come from the same quantize function: IsoExec's `q_fi` equals FlashInfer's
   `mxfp8_quantize` bytes (probe c: 4382 blocks, 100 %). The official `1e-4` amax floor is absent there, so it
   differs from the reference only on blocks with amax < 1e-4.
2. **One segment is upstream's program.** The segment-tree kernel runs upstream's K loop when `kNumSegments == 1`
   (`sm100_fp8_fp4_gemm_1d1d.cuh:24-29`). The earlier checkpoint kernels were bitwise equal to DeepGEMM
   `fp8_fp4_gemm_nt` with (1, 32) UE8M0 recipes for FP8 and FP4 weights (`OLD/.../checkpoint_tc_sm100/README.md:82-83`).
   The paper states the same for GLM (`PAPER/experiments.tex:33-34`).
3. **The same output rounding.** The FP32 accumulator is rounded once to BF16 with RNE.

Per family:

- **Dense FP8 vs FlashInfer: only at M where native picks a non-split tcgen05 tactic.** Two block-scaled K chains
  from zero over ascending K should give the same bits; this needs a GPU check and is the first L1 gate. At M <= 32
  native runs split-K, and at M <= 16 the HMMA promote arithmetic. Native's own bits there differ from its bits at
  large M, so no fixed program can match all of them; IsoExec defines one.
- **`wo_b` under TP: never, by construction** (fixed segments and tree vs per-rank chains and an all-reduce).
- **Expert GEMMs vs DeepGEMM MegaMoE (opt-in): yes, per expert.** The combine differs.
- **Expert GEMMs vs TRT-LLM-gen (default): per row, where TRT-LLM-gen runs one K chain** (every T but T = 1 with 384
  local experts). Probe (a) settled the FC1 epilogue, the FC2-input requantization and the finalize
  (`docs/v41-native-precision.md` section 2.1); the remaining unknown is the bit-exact `ex2.approx` / `rcp.approx` of
  the SiLU, which an emulator needs and IsoExec's kernel gets by using the same instructions.

### 4.4 Reducer coverage and what the design does not cover

**Rescoped (2026-12-02).** The eight items below were re-examined against what the abstraction exists for
(determinism and invariance) in `docs/v41-lowbit-design-gaps.md`. Items 1, 2, 4, 6, 7 and 8 are not design gaps
(constants, weight versioning, expression or reducer choices, placement-only atomics); item 3 is G1 there, item 5 is
G2, and a new G3 covers the attention's BF16 P rounded against a running max. The list is kept for its facts.

| case | instruction | reducer | covered? |
|---|---|---|---|
| dense FP8 (E4M3 x E4M3, UE8M0; weights 32x32, activations 1x32) | `mxf8f6f4.block_scale`, `scale_vec::1X`, K32 | `mxchain32.e4m3_e4m3.ue8m0` (GLM's, `deployment.py:23`) | yes; the 32x32 weight scale broadcast to rows changes only the scale operand |
| routed experts (E4M3 x E2M1, UE8M0 1x32) | same kind, K32, E2M1 unpacked by TMA | **new instance** `mxchain32.e4m3_e2m1.ue8m0` | yes, as a distinct reducer with its own oracle (a different step fold) |
| MXFP4 W4A4 (E2M1 x E2M1) | `kind::mxf4`, `scale_vec::2X`, K64 | `mxchain64.e2m1_e2m1.ue8m0x2` | step not characterized in IsoExec; `b` multiple of 64 |
| NVFP4 (E2M1 x E2M1, E4M3 per 16, FP32 global scale) | `kind::mxf4nvf4`, `scale_vec::4X`, K64 | `nvchain64.e2m1_e2m1.ue4m3x4` + `alpha` | **not covered** (items 3-5) |

The design text says only that "the expression states which elements form a block and writes the scale as their
maximum magnitude" (`design.tex:107-111`). That leaves the following uncovered.

1. **The quantize function is under-specified.** Bitwise agreement needs every constant of the scale rule. The rules
   in play differ:
   - **Amax floor:** official `1e-4` for E4M3 and `6 * 2^-126` for E2M1 (`kernel.py:76`, `:165`); FlashInfer has none.
   - **Normalisation:** `fl(amax * fl(1/448))` in the official kernel, in FlashInfer and in IsoExec's canonical
     MegaMoE; DeepGEMM's `get_ue8m0_sf_exp` takes the exact integer ceiling of `amax / 448`
     (`OLD/isoexec/ops/_vendor/deep_gemm/include/deep_gemm/common/math.cuh:121-153`); vLLM's compressed-KV writer uses
     `log2f` + `ceilf` (`isoexec/ops/quant/checkpoint_sm100/reference.py:4-13`).
   - **Scale form and rounding:** UE8M0 rounded up throughout here. NVFP4 KV uses a non-power-of-two E4M3 scale,
     `clamp(amax/6, 2^-9, 448)`.
   - **Saturation and the sign of a zero code** (`fma(x, inv, +0)` turns `-0` into `+0`). FlashInfer's `mx_spec.py`
     enumerates these switches (`FIU/flashinfer/batch_invariant/quantization/mx_spec.py:60-130`).
2. **Weight requantization after an update has state.** The released FP8 blocks cannot be reproduced from the decoded
   values alone. 4.6 % of projection blocks and 1.4 % of shared-expert blocks have a largest code of 224, so the pure
   rule picks a scale one step smaller (`LPRL/lprl-SPEC.md` section 1; native SkyRL's export changes exactly these
   blocks). The design should say that the quantized weights (codes and scales) are part of the weight version and are
   not recomputed by each side.
3. **Global scales that span rows.** NVFP4's per-tensor FP32 scale is harmless for weights (an exact max per expert).
   A dynamic per-tensor *activation* scale is a reduction over the batch and violates independence. The admissible
   forms are a per-token global scale (SkyRL W4A4, vLLM `kNvfp4DynamicToken`) or a static scale.
4. **Placement of the epilogue scalar `alpha`.** It is applied on each segment root before the tree, or once on the
   root. Only the second keeps one segment equal to native.
5. **Stochastic rounding and "4/6" scaling** (SkyRL `expert_nvfp4`) are quantizers too. Stochastic rounding is
   admissible only with a random stream keyed by (weight version, element coordinate). SkyRL's activation stream is
   keyed by the rank's CUDA generator and local row, so it is not admissible.
6. **The step semantics are empirical and per architecture.** The 25-bit-window truncation is undocumented. sm_107
   parts have K64 MX steps (`FIU/.../spec.py:58-64`), so mixed generations must refuse unless the kernels agree
   (`design.tex:326-327`).
7. **One op, two arithmetic programs.** Native's FlashInfer GEMM uses software promotion per 32-block on HMMA at small
   M, and the in-MMA block-scaled step at large M. The design picks one program per op (here, the tcgen05 step) and
   states it in the declaration.
8. **Integer atomics that only assign placement.** DeepGEMM MegaMoE allocates pool slots with `atomicAdd_block`
   (`isoexec/ops/_vendor/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_moe.cuh:344`, `:360`, already in the
   release BF16 MegaMoE). Values are unaffected, but a strict reading of "no atomics on the forward path" forbids them.
   This plan keeps the status quo and flags it.

## 5. Work plan (Q5)

Recipe `sm100_ckpt_actor` (the lprl name), arithmetic id `deepseek_v41_ckpt_actor_v2`. `sm100_bf16_actor` stays the
default until L5 passes. The precision target is native vLLM 0.33 (`docs/v41-native-precision.md`; rows `N1`-`N13` of
its section 3 are cited below as `N#`).

**Rules for every lane** (user, 2026-12-02). Modify what exists; nothing is written from scratch, attention included.
Each lane names the kernel it modifies (file and revision), its edits, and what it reuses from the BF16 release.
Determinism comes from a declared schedule (Policy 7.4), never from pinning one of native's dynamic choices.

**Vendored base.** Stay on the release's vendored DeepGEMM `5081f85` (`isoexec/ops/_vendor/deep_gemm`, which carries the
canonical BF16 MegaMoE, the leaf tree and the mega gate) and re-add the upstream `5081f85` files that the BF16 pruning
dropped (`sm100_fp8_fp4_gemm_1d1d` with `GLM`'s segment tree at the same revision, `fp8_einsum`,
`sm100_fp8_fp4_mega_moe`). Port from 2.8.1 only what `5081f85` lacks: the `QuantizeToFP8` epilogue (`kWithOutputSF`) and
the weight-in-combine pattern of `sm100_nvfp4_mega_moe`. A full re-vendor to 2.8.1 would redo the release's canonical
edits for no precision or speed need.

```
L0 definition + policy port ──┬─> L1 dense FP8 ──────────┬─> L3 trainer fwd + STE bwd ─┬─> L5 model gates
L0b native profile (GPU) ─────┤                          │                             │   (diff 0, perf)
                              ├─> L2 MoE FP8 x FP4 ──────┤                             │
                              ├─> L7 NVFP4 KV, FP8 attn ─┘  (wo_a on L1's kernel)      │
                              └─> L4 requant + sync ───────────────────────────────────┘
                                  L6 NVFP4 experts: deferred
```

**L0: definition, quantizers, declaration (3-4 d, CPU; prerequisite).**
- Preserve A2 first: the `OLD` packages and the vendored DeepGEMM are untracked files on a flash-stack checkout.
  Commit them to a dedicated branch before anything else touches that tree. This needs the user's go-ahead.
- Port `isoexec/ops/schedule_policy.py` (7.4) from `GLM` to the release line.
- Write the V4.1 definition as named functions with every constant, one per native producer:
  - `q_fi` (contract row 6: FlashInfer `mxfp8_quantize`; dense inputs, the routed FC1 input, and on FP32 values the
    routed FC2 input, row 30);
  - `q_attn` (row 22h: the mega attention's output cast; 1e-4 floor, IEEE division, normalization folded in);
  - `q_dg` (row 23: DeepGEMM `QuantizeToFP8` on the BF16-rounded accumulator, exponent floor 2^-22);
  - `q_nvfp4_kv` (row 16);
  - `requant_fp8_32x32` and `requant_fp4_1x32` (native SkyRL's export rule, `quant/deepseek_v41_native/requant.py`);
  - the reducers `mxchain32.e4m3_e4m3.ue8m0`, `mxchain32.e4m3_e2m1.ue8m0` with CPU step oracles (port `tc05_step`), and
    the attention reducer of rule 1 (key order [window ; compressed], 64-key blocks, two rails, per-row lazy rescale).
- The small precision fixes as definitions: `fn` rounded RN-even to TF32 and fed to the existing mHC kernel as two
  BF16 pieces (N1); router weights `s_k * fl(1.5 / sum)` (N9).
- Write the deployment declaration: `b = 128`, `G = 1` except `wo_b` (`d_max = 8`), experts local, the target batch
  as the release declares it.
- Gates:
  - `requant(master) ==` native SkyRL's export bytes on every class of weight (L4 gate a);
  - every named quantizer byte-equal to its native producer on recorded activations (the probe scripts under
    `/raid/user_data/akj2/v41-lowbit-bench/probes/` are the oracles' starting point).
- 7.4: this lane ports it.

**L0b: native profile on the official checkpoint (1-2 d GPU).** Measurement only.
- Per-op times for native vLLM 0.33 at batch 1-512 decode and 8192 prefill, at TP 4 and TP 8.
- Configurations: (i) the default (mega attention, TRT-LLM MoE, FlashInfer MXFP8); (ii) `FLASHMLA_SPARSE_DSV41`;
  (iii) `moe_backend=deep_gemm_mega_moe` with EP. This sets the bars for L1, L2 and L7.

**L1: dense FP8 forward (7-9 d).**
- **Base:** `sm100_fp8_fp4_gemm_1d1d.cuh` at DeepGEMM `5081f85` with IsoExec's segment tree, as on `GLM` (`272c0302`),
  re-added to the release's vendored copy. **Edits:** V4.1's (1, 32) activation SF and 32x32 weight SF broadcast (A2's
  packing); host plumbing shared with the release `bf16_gemm`'s leaf count (`GemmDesc.num_leaves`, the layout filter),
  so one leaf / segment API serves both. **Reuse:** `ops.mm(..., split=, root_fp32=)` call sites, the weight cache,
  `detreduce`. **Fallback** if it trails native by more than 10 % at large M: FlashInfer upstream `gemm.mxfp8.kfold`
  (A5).
- **Sites:** fused `wq_a`+`wkv`, `wq_b`, indexer `wq_b`, the shared expert's w13 / w2 if it runs outside MegaMoE (N11;
  with an elementwise SwiGLU that rounds twice in BF16, as native), and `wo_b` (8 segments, one launch, FP32 roots into
  `detreduce` at TP > 1). Engram `wkv` is precision-equal already (N3 note); move it only for speed.
- **Quantizer:** `q_fi`, fused after the BF16 rounding where the actor already fuses a norm (N2).
- **Small fixes:** ratio-1 compressor with an FP32 GEMM root into an FP32-input norm (N4, five call sites); head
  logits in BF16, logprobs in FP32 from them (N13).
- **Gates:**
  - bitwise against the CPU reducer oracle on every compiled config;
  - one segment == FlashInfer's non-split tactic on identical operands (M >= 64);
  - `q_fi` bytes == FlashInfer `mxfp8_quantize` on the GPU;
  - rows invariant across batch 1/16/64/1024 and CUDA graphs; `wo_b` bitwise across TP 1/2/4/8;
  - SASS has no float atomics;
  - per-site time within 10 % of native at the L0b batches.
- **7.4:** covered as is: rule 3, `G = 1` for unsharded K; `wo_b` `d_max = 8` with the declared target batch.

**L2: MoE FP8 x FP4 forward (9-13 d).** Runs in `/tmp/akj2-v41-lowbit-moe` (`lane/v41-lowbit-moe`).
- **Base:** upstream DeepGEMM `sm100_fp8_fp4_mega_moe` at `5081f85` (the release's vendored revision; dropped by the
  BF16 pruning), re-added with the canonical edits the release made to `sm100_bf16_mega_moe.cuh`: launch-epoch tags,
  the canonical combine order, integer-atomic pool placement only. `5081f85` is the better base than 2.8.1 because those
  edits, the binding and the release's MegaMoE integration already live there.
- **Edits, to TRT-LLM-gen's semantics (contract rows 27-33, 37):**
  - FC1 input `q_fi` (the bytes the shared expert's w13 also reads);
  - L1 epilogue: gate and up kept FP32 (upstream rounds them to BF16), `g = min(gate, 10)`, `u = clamp(up, +-10) + 0`,
    SwiGLU in FP32 with native's `ex2.approx` / `rcp.approx` form, **no routing weight**, then `q_fi`'s rule on the FP32
    `h` (amax in FP32, no floor; upstream uses `get_ue8m0_sf_exp` and multiplies the weight in);
  - FC2 output rounded to BF16 per (token, expert) row;
  - weight placement ported from 2.8.1's `sm100_nvfp4_mega_moe.cuh` (`:697`, `:1256`) and `mega/nvfp4.py:98-121`:
    weights stay on the source rank and the combine applies them, `acc = fma(w_k, float(bf16_k), acc)` from +0 in
    ascending expert id, rounded to BF16; then the BF16 shared output is added in FP32 and rounded again (N12);
  - router weight formula (N9) in `router_sm100/csrc/select.cuh`.
- **Shared expert:** either L1's dense path, or MegaMoE's shared phases with native's casts (E4M3 x E4M3, the SwiGLU
  rounded twice, FC2 output BF16, added after the routed rounding). Choose by time; both meet the contract (N11).
- **Do not reuse A2's binding:** A2's old canonical FP8 x FP4 MegaMoE aborted in the smoke run with a torch
  `intrusive_ptr` refcount assert in `_isoexec_deep_gemm_C` (`/raid/user_data/akj2/v41-lowbit-bench/logs/smoke_moe.log:51`).
  The new kernel goes through the release BF16 MegaMoE's binding and buffer management.
- **TP without EP:** the same kernel without the symmetric-memory exchange, or A2's grouped path.
- **Gates:**
  - per-expert FC1 / `h` codes / FC2 bytes == the CPU oracle of contract rows 27-31;
  - against TRT-LLM-gen on recorded inputs at T >= 2: FC2-input bytes and the routed output bitwise where the SiLU's
    approximate instructions agree (they are the same instructions);
  - whole MoE == the authored grouped path bitwise; EP 1/2/4/8 and batch prefixes bitwise; graph replay;
  - time vs native TRT-LLM-gen and vs native DeepGEMM MegaMoE at 64-2048 tokens.
- **7.4:** covered as is: rule 1 per FC row (one chain, `G = 1`), rule 2 for the combine; the integer slot atomics
  assign placement only (`requirements.tex:54` requires the combine order to be independent of placement).

**L7: NVFP4 compressed KV, FP8 attention output, FP8 `wo_a` (8-11 d; required).**
- **Writer.** Base: the release cache program `isoexec/ops/attention/deepseek_v41_cache_sm100`, row kernel
  `ROW_COMPRESSED_KV` (`csrc/rows.cu`, `spec.py:28`). Edit: emit the 288 B record by contract row 16 (FP32 RoPE not
  rounded, E4M3 scale per 16 `e4m3_rn(clamp(fl(amax * fl(1/6)), 2^-9, 448))`, `div_rn`, `cvt.rn.satfinite.e2m1x2`);
  vLLM's Triton writer is the oracle. Reuse: page tables, the state ring, the CED path; the window record and the
  indexer are unchanged.
- **Attention leaf.** Base: the release dual-rail leaf `isoexec/ops/attention/dsa_sm100/csrc/dualrail/leaf.cuh`
  (from `deepseek-ai/FlashMLA` `395cb3a` head64). Edits:
  1. restore the `V41_FP4` extra-cache format the vendoring removed (`kv_cache_format.h`, the FP4 branches of
     `helpers.h` / `dequant_utils.cuh`, `ModelType::V41_FP4`; each removal is listed in `dualrail/PROVENANCE.md`) and
     set `ExtraKVFormat` to it;
  2. replace the epilogue (`bf16(O * os)`, then inverse RoPE on BF16 values) by the mega kernel's
     (`vllm-project/FlashMLA` `e2afa5fd`, `core_attn/kernel.cuh:729-797`, MIT): inverse RoPE in FP32 on the
     unnormalized O, the per-32 FP8 cast of row 22h in explicit non-FTZ PTX (the leaf builds with `--ftz=true`;
     `fused_rope.cuh` already writes non-FTZ PTX), the (1, 1, 32) layout of row 22i;
  3. Q RoPE prologue in native's FMA form (row 22b).
  Keep: no split-KV, the per-row lazy rescale (threshold 6.0, native's constant), the two rails, and the key order
  [window ; compressed] (native's decode order) for prefill, decode and the trainer. Reuse: the whole leaf (TMA gathers,
  rails, softmax, PV, sinks), its persistent and split execution plans.
- **`wo_a`.** Base: upstream `fp8_einsum` at `5081f85` (as in `OLD/isoexec/ops/_vendor/deep_gemm/csrc/apis/einsum.hpp:251`)
  on L1's `1d1d` kernel. Edit: port 2.8.1's `QuantizeToFP8` epilogue (`operators.cuh:64-95`, `sm100_store_cd.cuh:144-160`,
  host plumbing), which `5081f85` does not have, so `wo_a` writes `wo_b`'s MXFP8 input directly (row 23). Reuse:
  `_grouped_out`'s call site and the grouped weight cache, with the column permutation of row 22i.
- **Gates:** 288 B records byte-equal to vLLM's writer; leaf outputs (codes, scale bytes, lse) == the CPU oracle built
  from contract rows 22a-22i; equal to native mega attention at decode on recorded inputs; invariance across batch and
  TP head counts; time vs native mega attention. Prefill against decode is three engine checks on the six-layer slice
  (`/raid/user_data/akj2/v41-lowbit-bench/int/cu130/slice_pd.py`): (a) under the `full_decoder` CED program, a
  whole-sequence prefill of a prompt and its first k generated tokens samples decode step k's token with the same
  log-prob bits; (b) under the release program (`bounded_replay`), the decode rows are bitwise the same at prefill chunk
  budgets 64, 256 and 2048; (c) the trainer's logprobs equal the engine's on every response token, including prompts
  longer than the 128-token replay window. On the slice at `23a0b205` with CUDA 13.2, (a) passes 24/24, (b) gives
  bit-identical decode rows for all 8 prompts (9 to 700 tokens) at budgets 64 and 2048 against 256, and (c) matches
  3072/3072 tokens with prompts of 170 to 226 tokens. Check (a) is not defined under `bounded_replay`. There the decoder
  runs from `s = max(0, prompt_len - 128)`, so its bits are a function of the token prefix and `s`, and prefilling a
  prompt and k generated tokens as a new request moves `s` and changes every check whose sequence passes 128 tokens.
  `slice_pd.py` therefore runs (a) under `full_decoder` and refuses the release program.
- **Multi-turn.** `s` comes from each turn's prompt length, so multi-turn RL, where a later turn's prompt holds earlier
  generated tokens, has to pass the trainer `s` per turn. Single-turn GSM8K does not depend on it, but a multi-turn
  recipe must.
- **7.4:** covered as is: rule 1, one continued chain per (query token, head) over the selected keys in one fixed
  order, `G = 1`; not FlashMLA's split-KV, nothing pinned. `wo_a`: rule 3, K = 4096 per group unsharded, `G = 1`.
  Design-gaps G3 asks the design text to name the key order and the lazy policy as part of the reducer.

**L3: trainer forward + straight-through backward (8-10 d; after L1, L2, L7 forward).**
- **Port the lprl seams to the release providers.** `linear` gets the FP8 provider with an autograd node;
  `moe_forward` gets the FP8 x FP4 forward with lprl's `ckpt_training` backward, changed as below.
- **Backward rule (unchanged):** STE at every quantizer (dgrad on `W_deq`, wgrad on the pre-quantization BF16
  operand), the existing BF16 kernels (`mm_sm100`, `moe_sm100` grouped, k-grouped wgrad), fixed-order sums for
  replicated parameters, no TP-invariant gradient requirement (lprl decision 1). Megatron's `fp8*` stays refused.
- **What the native-precision forward changes:**
  - **MoE seam.** The weight now sits after FC2: `y = sum_k w_k * bf16(FC2_k(q(h_k)))`, `h_k` the unweighted SwiGLU.
    So `dW2_k` uses the unweighted pre-quantization `h_k` with the gradient `w_k * g`, `dh_k = w_k * (g W2_k)`, and
    `d w_k = <g, bf16 FC2_k output>`. lprl's `ckpt_training` seam assumed the weight before FC2 (`h = w * SwiGLU`,
    `d w` from the SwiGLU side); that graph is rewritten.
  - **NVFP4 KV and the FP8 attention output.** The trainer forward runs the same writer and leaf (the quantize-dequantize
    is the real one). STE through both casts: the attention backward runs on the exact BF16 decode of the records, the
    latent's gradient passes the NVFP4 quantizer as identity, and the output cast passes `dO` as identity. The backward
    needs O in the attention frame: rotate the incoming gradient back by the forward RoPE and take O from a side output
    written only in grad mode (forward bits unchanged).
  - **`wo_a`.** Backward on its BF16 weight decode with the existing grouped BF16 kernels; wgrad on the decoded FP8
    attention output (the forward never materializes a BF16 one).
- **Atomics.** The release's BF16 backward kernels have no float atomics. The only atomics on the V4.1 path are
  integer: tile counters (`mm_sm100_leaf.cuh:1161`, `:1198`), routing counts (`moe_sm100/csrc/route.cu:579`, `:708`,
  `:801`), CTA counts (`detreduce.cu:150`, `:749`, `:1034`), an error-claim CAS (`tp_exchange.cu:306`), forward
  histograms / max (`dsa_sm100/csrc/topk/topk.cu`, `mqa/gather.cu`) and MegaMoE slot placement
  (`sm100_bf16_mega_moe.cuh:344`, `:353`, `:360`, `:388`). The attention backward, mHC, norms, Engram and the vendored
  `bf16_gemm` (grouped dgrad / wgrad) have none.
- **Gate:** trainer logprobs == rollout logprobs, diff 0, on the 6-layer slice.
- **7.4:** n/a (backward; fixed-order sums).

**L4: requantization and sync (4-6 d; code after L0, integration after L3).**
- The requantizer is native SkyRL's export rule (user decision): megatron-bridge `quantize_fp8_e4m3fn_like_scale`
  (32 x 32 blocks) for every scaled weight but the routed experts, `quantize_mxfp4_e2m1_like_scale` for those, run as
  the same torch program (`quant/deepseek_v41_native/requant.py`; `reference.py` states it exactly on the CPU). It is
  deterministic and layout-independent but not the release's own encoding, so the trainer requantizes only the masters
  that changed since their operand was set (`requant.Operands`, digest per master), after the step's parameter
  all-gather; untouched weights keep the release's bytes. The wire carries codes + E8M0 in checkpoint layout with FP8 /
  E8M0 dtypes preserved.
- The engine writes the shipped bytes and never quantizes. Its routed experts live only in the packed MegaMoE
  operands, so each released holder names its rows there (`mega_lowbit.RoutedSlot`, the runtime's
  `_isoexec_update_target`) and the update writes them in place; the shared expert's operands, the FP8 providers and
  every other derived weight re-derive in place at the commit (`refresh_derived_weights`).
- **Gates:** (a) requant bytes == native export bytes; (b) a step-0 update leaves the engine bit-identical; (c) an
  update with moved masters == a fresh engine on a checkpoint holding the requantized bytes (EP 1, EP 2); (d) no
  compile after the serve seal, graphs replay without recapture; (e) sync time against native SkyRL's. Gates (a)-(e)
  pass at EP 1 and EP 2 on B14 (EP 4 runs with the 4-node rehearsal); the protocol, the gate numbers and the
  per-step timing against native are in `v41-lowbit-sync.md`.

**L5: model gates (5-8 d + GPU time).**
1. Trainer (no-grad and grad-enabled) logprobs == rollout logprobs with **diff 0**, on the 6-layer slice and the full
   checkpoint, across TP 1/2/4, EP 1/2/4/8, batch 1/8/128/1024, CUDA graphs on/off and prefix caching on/off.
2. After one optimizer step and sync, rollout v1 == trainer v1 with diff 0.
3. Gradients are bitwise run to run, dx and expert grads are EP-invariant, and the SASS gate finds no float atomics.
4. Precision audit: every row of the contract doc's section 3 closed, each quantizer byte-equal to native's producer.
5. Performance against native vLLM 0.33 on the official checkpoint (the fastest L0b configuration): per-op, decode
   step and end-to-end tok/s within 10 % at batch >= 128, with the small-M tail reported separately. Trainer step is
   reported against SkyRL's BF16 step.

**L6 (deferred, needs a decision): NVFP4 experts.** Applies only if the RL recipe adopts NVFP4 experts
(`moe_quant_algo: "NVFP4"` checkpoints or SkyRL `expert_nvfp4`, which is not wired for V4.1). It needs a characterized
`nvchain64` step and a base kernel (DeepGEMM `sm100_nvfp4_mega_moe`, bundled, or FlashInfer's batch-invariant
`moe.nvfp4`); design-gaps G1 / G2 decide which global scales and roundings are admissible.

| lane | effort | base (open source, revision) | 7.4 | perf risk vs native |
|---|---|---|---|---|
| L0 | 3-4 d | - | ports it | none |
| L0b | 1-2 d GPU | - | - | - |
| L1 | 7-9 d | DeepGEMM `sm100_fp8_fp4_gemm_1d1d` `5081f85` + `GLM` segment tree (MIT); fallback FlashInfer `gemm.mxfp8.kfold` (Apache-2.0) | as is (rule 3) | low at M >= 64; medium at M <= 32 |
| L2 | 9-13 d | DeepGEMM `sm100_fp8_fp4_mega_moe` `5081f85` + release canonical edits; 2.8.1 `sm100_nvfp4_mega_moe` weight placement (MIT) | as is (rules 1, 2) | medium (closed TRT-LLM-gen default) |
| L7 | 8-11 d | release dual-rail leaf (FlashMLA `395cb3a`) + `V41_FP4` restored + `vllm-project/FlashMLA` `e2afa5fd` epilogue (MIT); `fp8_einsum` `5081f85` + 2.8.1 `QuantizeToFP8` | as is (rule 1; rule 3 for `wo_a`) | medium (mega attention fuses more) |
| L3 | 8-10 d | existing BF16 backward kernels | n/a | trainer only |
| L4 | 4-6 d | - | n/a | sync time only |
| L5 | 5-8 d + GPU | - | - | - |
| L6 | deferred | DeepGEMM NVFP4 MegaMoE | - | - |
| total | **45-63 d** + GPU | | | |

## 6. Risks

| # | risk | mitigation |
|---|---|---|
| R1 | **The native routed-expert kernel is a closed TRT-LLM-gen cubin**, possibly faster than the open DeepGEMM base. Its precision is now known (probe a: FC1 epilogue, FC2-input requantization, finalize), except the bit-exact `ex2.approx` / `rcp.approx` results of its SiLU. IsoExec's earlier open FP8 x FP4 MoE took 1.08x its time at 256 tokens, 1.06x at 1024, 1.04x at 4096 and 0.98x at 16384 (`OLD/isoexec/ops/mm/checkpoint_tc_sm100/README.md:141-143`), so it is close but behind at decode sizes. | L0b measures both native backends before kernel work; the remedy for a gap is a better schedule of the open kernel, never pinning. L2 uses the same approximate instructions as the cubin's SASS. |
| R2 | **Quantizer and step bit-exactness.** The amax floor, `rcp` vs exact ceil, `log2f`, `-0` and saturation differ between the reference, DeepGEMM, vLLM's Triton / CUDA writers and FlashInfer, and FP8 x FP4 is its own step. | L0's named quantizers and CPU oracles. IsoExec owns both sides, so engine == trainer holds even where a constant differs from native. |
| R3 | **Assets are untracked, paused or never GPU-run.** A2 is untracked on the flash stack; lprl's trainer seams never ran on a GPU; MegaMoE residency in the trainer, in-place re-derivation under CUDA graphs and EP backward recompute are new on the release line. | Preserve A2 first; per-lane GPU gates; reuse the release BF16 MegaMoE integration. |
| R4 | **Native attention for this checkpoint is FlashMLA mega attention** (NVFP4 compressed cache, FP8 output into an FP8 `wo_a`). Its source is public (`vllm-project/FlashMLA` `e2afa5fd`) and probe (b) matched every rounding point; it fuses Q RoPE, attention, inverse RoPE and the FP8 cast in one kernel, so IsoExec's leaf plus separate writer may trail it. | L7 is required by the precision rule; it ports the mega kernel's epilogue into the release leaf, so the fused work is the same. L0b sets the bar. |
| R5 | **Small-M dense GEMMs.** Native uses split-K kernels below M = 32. A one-chain IsoExec GEMM may trail there (the RL decode tail). | A declared, shape-only `G` for the affected weights (4.2). |
| R6 | **Integer atomics** in MegaMoE slot allocation. | Not a design gap: the requirement is a combine order independent of placement (`requirements.tex:54`), which the canonical combine keeps. |
| R7 | **NVFP4 is not in the design.** | L6 deferred; design-gaps G1 / G2 state what an NVFP4 activation path must satisfy. The NVFP4 KV record (L7) has no global scale and is a per-16 function, already expressible. |
| R8 | **Elementwise implementations** (`rsqrtf` approx, `expf` / `tl.exp` / `__expf`, FMA forms, FTZ, the router's `tl.log(1 + tl.exp)`) are not rounding points but change bits relative to native. | IsoExec owns both sides, so trainer == rollout holds either way. Copy native's form where the edit is local (L7's RoPE and epilogue, L2's SiLU); the rest is a recorded decision (contract doc, section 3 note). |
| R9 | **The CUDA toolkit changes compiled bits.** The 4-node cluster has CUDA 13.0, while the lanes build with 13.5 (`/usr/local/cuda`). CUDA 13.0's ptxas fuses a packed `mul.rn.f32x2` that feeds an `add.rn.f32x2` into one FFMA2 even under `--fmad=false`, which 13.1 through 13.5 do not, and the leaf's `cvt.rn.bf16x2.e4m3x2` needs PTX ISA 9.2 (CUDA 13.2). Under 13.0 the indexer's two-row blocks fused their score pairs while its one-row blocks did not, so a row's score depended on its pairing, which differs between prefill, decode and the trainer. | The DSA indexer and the BF16-KV leaf compute each multiply-then-add pair as scalar `__fmul_rn` / `__fadd_rn`, which no toolkit fuses, and below 13.2 the leaf converts E4M3 to BF16 through FP16 and FP32 as dual-rail does. Every V4.1 extension and DeepGEMM kernel then compiles to the same floating-point operations under 13.0 and 13.2, the six-layer slice gives the same bits under both as before the change, and the trainer's logprobs equal the engine's on every token under both. The extensions also compile to the same packed operations under 13.5. For the 4-node runbook, set `CUDA_HOME` to the cluster's toolkit on every node, put `$CUDA_HOME/bin` on `PATH` and build the prebuilt store under it. The store is keyed by the nvcc version, so a store built with another toolkit misses every extension and DeepGEMM kernel. Triton and CuTe DSL use their bundled compilers whatever `CUDA_HOME` is. |

## 7. Evidence index

- Release: `CKPT/config.json`, `CKPT/inference/{model.py, kernel.py, convert.py}`, `CKPT/README.md`, safetensors
  headers (summarized in `docs/v41-lowbit-inventory.json`, field `checkpoint_classes`).
- vLLM: `M41/quant_config.py`, `M41/attention.py`, `M41/nvidia/{model.py, flash_mla_mega_attn.py}`,
  `M41/common/ops/*`, `KL/__init__.py`, `KL/mxfp8/flashinfer.py`, `FM/oracle/mxfp4.py`,
  `FM/experts/trtllm_mxfp4_moe.py`, `FM/deep_gemm_mega_moe.py`, `FI/gemm/gemm_base.py`,
  `FI/gemm/kernels/dense_mxfp8_gemm_warp_splitk.py`, `DG/include/deep_gemm/impls/*`.
- Trainer: SkyRL `30535cef` (`bridge.py`, `attention.py`, `engram.py`, `weight_sync/*`, `config.py`), megatron-bridge
  0.8.0 `quantization_utils.py`, megatron-core 0.21.0.
- IsoExec: this branch (`3f00cf50`), `GLM` (`272c0302`), `staging/glm53-bf16-perf` (`13919192`), `OLD` (`944cbdc5`,
  untracked packages), `LPRL`, `/home/akj2/project-x/reviews/v41-release-dev/port/CACHE-SPEC.md`.
- Paper: `PAPER/design.tex:107-111`, `:311-314`, `:326-327`, `:384`, `:494-495`; `PAPER/experiments.tex:29-38`.
- Native precision contract and probes: `docs/v41-native-precision.md`; `/raid/user_data/akj2/v41-lowbit-bench/probes/`
  (`mm_mxfp8/`, `mhc_tf32/`, `trtllm_moe/`, `flashmla/`); design items: `docs/v41-lowbit-design-gaps.md`.
- Upstream FlashInfer `FIU` (`25fab9d95`): `flashinfer/gemm/batch_invariant/{spec.py, schedule.py, blocks/*}`.
