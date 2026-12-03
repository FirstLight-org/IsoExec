# V4.1 low-bit: what the IsoExec design must add to express and guarantee it

Status: written 2026-12-02 on `v4.1_lowbit`, alongside `docs/v41-native-precision.md` (the native contract) and
`docs/v41-lowbit-plan.md` (the lanes), whose path tags (`FM`, `DG`, ...) it uses. The paper is not edited;
`D` = `/home/akj2/OSDI_ISOEXEC_PAPER/osdi_isoexec/sections/design.tex`.

**Scope.** The abstraction exists to enforce determinism (run-to-run) and execution invariance (batch, TP / EP / CP,
prefill vs decode, graphs). An item belongs here only if the low-bit program would break one of those two, or could
not be expressed by regions, expressions, contracts, reducers, merges and Policy 7.4. Matching native's bits is
engineering and is recorded in the contract doc, not here.

## 1. Not design gaps (why plan section 4.4's items drop out)

| plan 4.4 item | why it is not a design gap |
|---|---|
| 1. quantize constants (amax floor, reciprocal vs exact ceil, UE8M0 direction, E4M3 scale clamp, saturation, `-0`) | A quantizer is a pure function of one block whose membership the expression fixes (`D:107-111`); the amax is an exact max, so no order enters. The constants decide whether IsoExec equals native's bytes, not whether it is deterministic. They are recorded per site in the contract doc (rows 6, 9, 16, 19, 23 and the FC2-input rule). |
| 2. requantization after an update has state | The quantized weight (codes and scales) is a region input like any other weight; the expression consumes it. Which bytes the trainer publishes is a weight-update protocol choice (plan L4), not a schedule. |
| 4. placement of the epilogue scalar `alpha` | V4.1 native has none (`gemm1_alpha` / `output*_scale_scalar` are `None`). Where it exists it is an elementwise factor the expression writes; the merge order of `D:331-341` is unchanged. |
| 6. step semantics are empirical and per architecture | Already in the design: a reducer fixes every rounding its intrinsic needs, and two generations share a schedule only if their kernels return the same bits for the reducer (`D:321-327`). The fitted step is that reducer's specification. |
| 7. one op, two arithmetic programs in native | The schedule picks one reducer per op (`D:307-321`); native's M-dependent switch is the kind of choice the design removes. |
| 8. integer atomics that only assign placement | The paper never forbids atomics; it requires the combine order to be independent of placement (`requirements.tex:54`, same directory as `D`). Pool-slot `atomicAdd` assigns placement only. |
| new: several rounding points inside one fused region (mega attention, TRT-LLM-gen FC1 epilogue) | The expression already writes every cast (`D:75-79`); one kernel may evaluate a region with several casts in it (`D:52-54`). |
| new: the MoE combine's per-expert BF16 rounding and native's second rounding (`bf16(bf16(routed) + bf16(shared))`) | Casts of the terms and of the intermediate sum are expression; rule 2 (`D:473-478`) gives the order. |
| new: which program's casts the expression copies (native serving vs the official reference) | A choice of expression, made by the user's rule; the design is indifferent. |

## 2. Items that would break determinism or invariance

| # | item | why it breaks | does V4.1 native use it? | what the design needs |
|---|---|---|---|---|
| G1 | **A quantization block that spans the batch**: a dynamic per-tensor activation scale (one amax over all tokens of a call), e.g. NVFP4 activations with a per-tensor global scale computed per step | The scale of a token's codes depends on the other tokens of the call, so it violates `independent` on the token axis (`D:128-171`, Table `tab:axes` at `D:139-142`). A max is order-free, so determinism holds; invariance does not. | **No.** Every V4.1 activation block is within one token: MXFP8 1x32 (contract rows 6, 9, 23), the FC2 input 1x32, index queries per (token, head), the FP8 attention output per 32; the NVFP4 KV record has no global scale (row 16). `trtllm_fp4_block_scale_routed_moe` is called with `output1_scale_scalar = output2_scale_scalar = None` (`FM/experts/trtllm_mxfp4_moe.py:257-259`, `:387-389`). | A rule in the expression section: a quantization block must lie inside one coordinate of every `independent` axis (one token, one head). A global scale is admissible only if it is static (a weight-side or calibrated constant) or per token (vLLM `kNvfp4DynamicToken`). Refuse the region otherwise. |
| G2 | **Stochastic rounding** without a stream keyed by (weight version, element coordinate) | The rounding of an element depends on the RNG state, which depends on launch order and rank layout. | **No** on the forward. DeepGEMM carries `StochasticRoundToBF16` (`DG/include/deep_gemm/epilogue/operators.cuh:33-62`, keyed by a hash of the values and the quartet index, so admissible) but no V4.1 site uses it; SkyRL's `expert_nvfp4` is not wired for V4.1. | The expression may write a stochastic cast only with its key: a counter-based generator over (weight version, element coordinate). |
| G3 | **A rounding inside a reduction whose operand depends on the running partial**: the attention P rounded to BF16 relative to a running max `m` that is updated lazily (only when a row max grows by more than 6.0 within a 64-key block), or a block-scaled requantization of a split-K partial | The rounded value, and so the result, depends on where the reduction is cut and in which order the terms arrive. Deterministic once cut and order are fixed; invariant only if both are functions of the region, never of the call. | **Yes.** The mega attention rounds P this way (contract rows 22e-22f, probe D). Native itself breaks prefill / decode invariance with it: prefill orders the selected keys [compressed ; window], decode [window ; compressed], and 34 codes in 5 of 16 tokens differ (contract section 2.2, probe F). No V4.1 site requantizes a GEMM partial (TRT-LLM-gen and DeepGEMM requantize complete FC1 rows). | Expressible today: the rounding belongs to the reducer (a reducer "fixes every rounding that its intrinsics need", `D:321`), and Policy 7.4 rule 1 gives the sparse attention one chain over the selected keys. The design text should say three things explicitly: the order of the selected keys (window and compressed) is part of the region, fixed across prefill, decode and the trainer; the lazy-rescale policy and the key block are part of the reducer; and such a reducer's segmentation cannot change (no `G > 1`) without declaring a new reducer. |

## 3. What the lanes found the abstraction cannot express

Nothing that the three items above do not cover. Every V4.1 native-precision point maps onto the existing
primitives:

- block-scaled MMA chains (FP8 x FP8, FP8 x FP4) are reducers with their fitted step (plan 4.1);
- an operand cast implied by an instruction kind (the mHC mix GEMM reads `fn` as TF32) is a cast of a region input,
  written in the expression;
- the MoE combine is rule 2 with casts on the terms and on the routed partial;
- the sparse attention with NVFP4 / FP8 records, sinks, BF16 P and an FP8 output is rule 1 (one continued chain over
  the selected keys in one fixed order) with casts on the decoded records, on P (inside the reducer, G3) and on the
  output, whose scale folds the softmax normalization.

The NVFP4 compressed-KV scale (`e4m3_rn(amax / 6)`, a non-power-of-two scale with an RN division) is a quantize
function like the others: a pure function of a 16-element block, so it is constants, not design.
