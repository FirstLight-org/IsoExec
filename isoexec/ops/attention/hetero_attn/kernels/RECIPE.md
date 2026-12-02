# Heterogeneous kernels: the common numerical programs

**Goal.** One GEMM and one causal/non-causal GQA attention forward whose outputs are **bitwise
identical on H100 (sm_90a) and B200 (sm_100a)**, **batch-invariant** (a row's bits never depend on
batch size, sequence packing, grid, tile height, SM count or which CTA ran it), and **within a few
percent of the per-architecture SOTA** (cuBLAS on both; FA3 on H100, FA4 on B200).

**Why this is possible** (established in `alloy-portable-numerics/results`):
- A2-B: BF16 `wgmma` K16 (H100) and `tcgen05.mma.kind::f16` K16 (B200, cta_group 1 and 2) are the same
  bit function on ~2.47 M seeded K16 updates; `mma.sync m16n8k16` matches both.
- SFU-X: every MUFU op (`ex2/lg2/rcp/rsqrt/...approx`) and libdevice sequence is identical on all 2^32 inputs.
- IEEE FP32 add/mul/fma with an explicit rounding/FTZ modifier are exact operations by definition.

So cross-device equality is a **schedule property**: fix every reduction order, every rounding point
and every instruction choice, and let only *ownership* (tiles, warps, CTAs, pipelines) differ.

Build profile for every kernel and both arches: `--fmad=false --ftz=false -prec-div=true -prec-sqrt=true`,
explicit PTX for every op whose modifier matters. CUDA 13.2 on both hosts (MUFU lowering can change
with the toolchain; the SFU-X sweep was CUDA 13.2.51).

---

## 1. GEMM: `hetero_gemm_chain_v1`

`C[M,N] = A[M,K] · B[N,K]^T`, A and B BF16, both K-major (row-major A, `B = W` as stored by
`nn.Linear`). Output BF16 (default) or FP32.

| item | fixed value |
|---|---|
| accumulation | one FP32 accumulator per output element, **ascending K**, one K16 tensor-core update per 16 elements (`wgmma ...k16` / `tcgen05.mma.kind::f16` / `mma.sync.m16n8k16` in the reference), first update with the accumulate flag clear |
| K tail | `K % 16 != 0`: the last K16 step is zero-padded **at the high end** (TMA OOB zero fill). Same on both arches. `K % 8 == 0` required (16 B TMA stride alignment). |
| split-K / stream-K | **forbidden**, except the published per-weight segment split of §1.1. Stream-K is always forbidden. Within a segment, each output's K chain is computed by one accumulator, start to end. |
| rounding | exactly one: FP32 → BF16 round-to-nearest-even (`cvt.rn.bf16x2.f32`) in the epilogue; FP32 output is the raw accumulator. |
| epilogue | no alpha/beta/bias in v1 (alpha = 1, beta = 0). |
| free (ownership) | tile M/N, K block per pipeline stage (must be a multiple of 16), cluster shape, 1-CTA vs 2-CTA UMMA, multicast, raster, persistence, swizzle, pipeline depth, warp specialization. |

### 1.1 `hetero_gemm_segtree_v1` (per-weight K split; adopted 2026-11-10 for decode parallelism)
`S = S(K, N)`, a power of two, is a **published function of the weight shape only** (`gemm/segments.py`;
never M, the phase, the grid or the SM count, so it is the same on H100 and B200). `S = 1` is exactly
`hetero_gemm_chain_v1`. For `S > 1`: `K % (16·S) == 0` is required (no padding inside a segment) and
`segment_k = K / S`. Each segment `[s·segment_k, (s+1)·segment_k)` is an independent §1 chain from zero
(accumulate flag clear on its first K16 step). The FP32 segment results are merged by the **balanced
adjacent-pair tree** over the segment index (level 0 pairs `(0,1),(2,3),…`, lower index the left operand,
`add.rn.f32`, no FTZ; an unpaired node is carried verbatim), then **one** RNE rounding to BF16.
**`S(K,N)` applies at every M**: a weight with `S > 1` uses the tree for prefill and decode alike
(otherwise a row's bits would depend on M). Where the tree is evaluated (on chip, a combine kernel,
the last CTA to arrive) is free. Same definition as IsoExec `mm_sm100` §1.1.
Published rule: **policy 1** (`gemm/segments.py`, digest `ec7679798c864bb3a19ce0fd`): `S = 2` if
(N ≤ 2048 and K ≥ 4096) or (N ≤ 4096 and K ≥ 6144), else `S = 1`; S is halved until `K % (16·S) == 0`.
(S = 4 was measured and rejected: the large-M tile it forces costs 3–15 % at M ≥ 2048 on B200.)
`gemm/segtree.cuh` is the only implementation of the tree. Integer arrival counters that never carry
data are allowed. Segments per CTA, K splits across CTAs and where the upper tree levels run are free.
Changing the policy is a recipe bump (new policy id + digest).

## 2. Attention: `hetero_attn_v1` (variants **A** = `mufu`, **B** = `emu25`)

**Production exp variant: A (`mufu`)**, decided 2026-11-10 from both devices' numbers: on H100, B is
3–25 % slower than A (the FMA emulation competes with FP32 work instead of relieving MUFU), while on
B200 A costs ~11 % per KV tile vs B. Variant B stays implemented and tested but is not the default.

Forward only. `Q [B, Sq, Hq, 128]`, `K, V [B, Sk, Hkv, 128]` BF16, `Hq % Hkv == 0`, head dim **128**
(256 later). Output `O [B, Sq, Hq, 128]` BF16 and `lse [B, Hq, Sq]` FP32. `scale_log2` is computed
**on the host**: `s32 = fp32(softmax_scale)` (one RN rounding from double; default `fp32(1/sqrt(128))`), then
`scale_log2 = fp32(s32 * fp32(log2 e) = 0x3FB8AA3B)` with one RN rounding, passed as a float bit pattern
(`kernels/attention/api.py::scale_log2_bits`).

### 2.1 Coordinates and masking
Logical row `(b, h, i)`, key `j`. Causal is bottom-right aligned (FlashAttention convention): key `j` is
valid iff `j < Sk` and (not causal or `j <= i + Sk - Sq`). Invalid scores are replaced by `-inf`
**before** the max (replacement, not `+ -inf`). Value rows `j >= Sk` read as `+0` (TMA OOB zero fill), never
as cache garbage; key rows `j >= Sk` may hold any finite value or zero (their scores are replaced).
NaN/Inf inputs are out of scope for v1.

### 2.2 KV tiles
Tile `t` covers keys `[128 t, 128 t + 128)` — **the tile width 128 is numerical** (every tile boundary
is a max / rescale point). Row `r` processes tiles `0 .. T_r` **in ascending order**, where `T_r` is the
last tile containing a valid key for `r`. An implementation may additionally process tiles after `T_r`
whose keys are all invalid for `r` (e.g. the upper wave of a 256-row CTA); this is a proven no-op
(alpha = 1, P = +0, L + 0 = L, O + 0·V with finite V) and is permitted. It may **never** process a
fully-masked tile before `T_r`'s predecessor set, and never split or reorder tiles. Rows with no valid
key output `+0` and `lse = -inf`.

### 2.3 Per tile, per row (state `M` raw-frame running max, `L`, `O[128]`; initially `M = -inf`, `L = 0`)

1. `S[c] = Q·K^T` for the 128 columns `c` of the tile: FP32, ascending K16 chain over the 128 features
   (8 updates) from zero. Then mask (2.1).
2. `mx = max(M, max_c S[c])` — `fmaxf`, order free (exact).
3. `safe = (mx == -inf) ? 0 : mx`; `shift = __fmul_rn(__fsub_rn(M, safe), scale_log2)`;
   `keep = shift >= -8.0f`; if `keep`: `mx = M; safe = M`.
   `alpha = keep ? 1.0f : ex2.approx.ftz.f32(shift)`; `M = mx`.
4. `bias = __fmul_rn(-safe, scale_log2)` (negation is a sign flip; equivalently `0 - safe` — the two differ only in
   the sign of a zero bias, which no later op observes); `x[c] = fma.rn.ftz.f32(S[c], scale_log2, bias)`.
5. `p[c] = E(c, x[c])`, `c` = tile-local column (`key - 128 t`):
   - **variant A (`mufu`)**: `ex2.approx.ftz.f32(x)` for every column.
   - **variant B (`emu25`)**: the FA4 degree-3 emulation `poly_exp2(x)` (below) for columns with
     `((c >> 3) & 3) == 1` (c/8 ∈ {1, 5, 9, 13}: 32 of 128 columns, the **same 8-column groups in every
     quad lane on Hopper**, so no warp divergence), `ex2.approx.ftz.f32` for the rest.
     The predicate may read only `c >> 3` (Hopper layout constraint). Changing the set is a recipe bump.
6. `P[c] = cvt.rn.bf16(p[c])` (the PV operand).
7. Row sum (FP32 `p`, not the BF16 `P`): eight streams `s_k`, `k = c mod 8`; `s_k` = left-to-right
   `add.rn.ftz.f32` over `p[k], p[k+8], ..., p[k+120]` (start from `p[k]`, 15 adds).
   `T = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))` (all `add.rn.ftz.f32`).
   `L = add.rn.ftz.f32(mul.rn.ftz.f32(L, alpha), T)`.
   *Hopper:* quad lane `q` owns streams `2q, 2q+1` (columns `8j + 2q`, `8j + 2q + 1`): `u = s_2q + s_2q+1`,
   then `u + shfl_xor(u, 1)`, then `v + shfl_xor(v, 2)` — commutativity makes all four lanes equal.
   *Blackwell:* one thread owns the row; four `add.rn.ftz.f32x2` accumulators over column pairs `8j + 2q`.
8. O rescale: `O[d] = mul.rn.f32(O[d], alpha)` (**non-FTZ**, so multiplying by 1.0 is an exact no-op and
   an implementation may rescale a whole warp/warpgroup when any row needs it). At a row's first tile the
   PV is issued with accumulate **off** (O starts from the instruction's zero seed), not as `O*0 + PV`.
   (`mma.sync` has no accumulate-off; the reference seeds C = +0. Probe: m16n8k16 returns +0 for all-(−0)
   products even with C = −0, so a +0 seed ≡ accumulate-off; tcgen05 accumulate-off / wgmma scale-d=0 with
   all-(−0) products is an open cross-check.)
9. `O += P · V` over the tile's 128 keys: ascending K16 chain (8 updates) into the same FP32 accumulator.

`poly_exp2(x)` (FA4 `ex2_emulation_2`, coefficients bit-exact):
```
x  = fmaxf(x, -127.0f)
r  = add.rm.ftz.f32(x, 12582912.0f)            // 2^23 + 2^22
f  = sub.rn.ftz.f32(x, sub.rn.ftz.f32(r, 12582912.0f))
y  = fma.rn.ftz(fma.rn.ftz(fma.rn.ftz(0.077119089663028717041015625f, f, 0.227564394474029541015625f),
                f, 0.695146143436431884765625f), f, 1.0f)
p  = bits( (bits(r) << 23) + bits(y) )         // integer shl.b32 + add.s32
```

### 2.4 Finalization (once per row)
`inv = (L > 0) ? __fdiv_rn(1.0f, L) : 0.0f`; `out[d] = (L > 0) ? cvt.rn.bf16(mul.rn.f32(O[d], inv)) : +0`;
`lse = (L > 0) ? __fmul_rn(__fadd_rn(__fmul_rn(M, scale_log2), lg2.approx.ftz.f32(L)), 0.693147180559945309f) : -inf`.

### 2.5 What is free
Query tile height (64/128/256 rows), GQA head packing into rows, CTA→work mapping, persistence,
scheduler order, wave count, warp specialization, pipeline depth, TMEM/register/SMEM placement,
which warp performs the rescale, and the exp/sum instruction *packing* (`f32x2` vs scalar) — never the
per-element operation, operand order, or reduction tree.

**No split-KV in v1**, which makes the program trivially batch-invariant.

### 2.6 `hetero_attn_segtree_v1` (split-KV with a fixed tree; adopted 2026-11-10 for decode)
`SEG` (keys, a multiple of 128) is a **deployment constant**. **SEG policy 2 (2026-11-11): `SEG = 8192`
for head dim 128, at every context length, with no upper limit** (`attention/segments.py::seg_for()`).
It never depends on batch, Sq, Sk, the grid, the SM count or the deployment's max context, so raising
a context limit never changes any row's bits, and rows of ≤ 8192 keys have exactly their v1 bits.
`SEG = ∞` (passed as 0) is exactly v1. The kernels accept any SEG that is a multiple of 128 (tests use
small SEG to exercise many-segment trees); only the deployment value is fixed.
*Policy 1 (superseded):* IsoExec `gqa_sm100` §1.3 table (16 segments at the max context, 2048→128 …
131072→8192, refusing past 131072). Dropped because it ties bits to the declared max context and small
SEG costs prefill (SEG2048: B200 +10–19%, H100 +16–22% on 8k rows; SEG8192 ≈ 2%), while decode at
B ≥ 64 is as fast or faster at 8192 (`results/b200/R6-decode-bigbatch`).

1. **Segments, anchored at key 0.** For row `r` with border `B_r` (= index of its last valid key + 1;
   valid keys of a row are always a prefix `[0, B_r)`), `n_r = ceil(B_r / SEG)` segments
   `[k·SEG, min((k+1)·SEG, B_r))`. Every one holds ≥ 1 valid key, so its `M` is finite. Rows with
   `B_r = 0` output `+0` / `lse = -inf` as in v1.
2. **Leaf.** Each segment runs §2.3 verbatim on its own tiles (tile `t` of the segment covers keys
   `[k·SEG + 128 t, …+128)`, i.e. the same global 128-key tiles, since SEG % 128 == 0), from a **fresh
   state** (`M = -inf, L = 0`, first PV accumulate-off). The leaf yields `(M_k, L_k, O_k[128])` FP32,
   unnormalized, `M` in the raw frame (the last committed lazy max).
3. **Merge**, canonical adjacent-pair tree over `k` (level 0 pairs `(0,1),(2,3),…`, an unpaired node is
   carried verbatim, `n − 1` merges; lower index always left):
   ```
   M  = fmaxf(a.M, b.M)
   sa = ex2.approx.ftz.f32(__fmul_rn(__fsub_rn(a.M, M), scale_log2))
   sb = ex2.approx.ftz.f32(__fmul_rn(__fsub_rn(b.M, M), scale_log2))
   O[d] = add.rn.f32(mul.rn.f32(a.O[d], sa), mul.rn.f32(b.O[d], sb))       // non-FTZ, as §2.3 step 8
   L    = add.rn.ftz.f32(mul.rn.ftz.f32(a.L, sa), mul.rn.ftz.f32(b.L, sb))  // FTZ, as §2.3 step 7
   ```
4. **Root** = §2.4 finalization applied to the tree root `(M, L, O)`. With `n_r = 1` the root is the
   leaf, so a row shorter than SEG has **exactly its v1 bits**.
5. Like `S(K,N)` for GEMM, SEG applies to **every** call of a deployment (prefill and decode alike), so a
   row's bits never depend on Sq, batch or which kernel served it. Which work item computes which
   segment, and where the tree's levels are evaluated (in-CTA fold, a combine kernel), is free.

## 3. Change control
Any change to a row of §1–§2 is a recipe version bump and must be landed in this file, in the
reference kernels (`gemm/reference`, `attention/reference`) and in both arch kernels in the same commit.
