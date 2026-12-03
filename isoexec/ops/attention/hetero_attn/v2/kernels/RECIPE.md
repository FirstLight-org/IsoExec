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
(256: §2.8, IsoExec's `hetero_attn_segtree_v2`; variable-length and paged calls: §2.7). Output `O [B, Sq, Hq, 128]` BF16 and `lse [B, Hq, Sq]` FP32. `scale_log2` is computed
**on the host**: `s32 = fp32(softmax_scale)` (one RN rounding from double; default `fp32(1/sqrt(128))`), then
`scale_log2 = fp32(s32 * fp32(log2 e) = 0x3FB8AA3B)` with one RN rounding, passed as a float bit pattern
(`kernels/attention/api.py::scale_log2_bits`).

### 2.1 Coordinates and masking
Logical row `(b, h, i)`, key `j`. Causal is bottom-right aligned (FlashAttention convention): key `j` is
valid iff `j < Sk` and (not causal or `j <= i + Sk - Sq`). Invalid scores are replaced by `-inf`
**before** the max (replacement, not `+ -inf`). Value rows `j >= Sk` read as `+0` (TMA OOB zero fill), never
as cache garbage; key rows `j >= Sk` may hold any finite value or zero (their scores are replaced).
NaN/Inf inputs are out of scope for v1. (A variable-length call reads finite garbage there: §2.7.)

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

### 2.7 Variable-length calls (IsoExec, 2026-12-02; ownership, no recipe bump)
The kernels of this tree take a batch of sequences instead of one dense rectangle
(`hetero_attn_fwd_varlen`, `attention/common/hetero_varlen.cuh`): sequence `b` brings `q_b` query rows,
packed token-major in `Q [T, Hq, D]`, and `k_b` keys; its queries are right-aligned to its keys, so query
`i` (0-based in the sequence) has the border `B = clamp(k_b − q_b + i + 1, 0, k_b)` (causal) or `k_b`
(non-causal): §2.1 with `Sq = q_b`, `Sk = k_b`. K/V are addressed either *packed*
(`[Tk, Hkv, D]`, key `j` of sequence `b` at row `cu_k[b] + j`) or *paged* (`[blocks, page, Hkv, D]`, key `j`
at token `j mod page` of block `table[b][j / page]`; `page` a multiple of the key tile, so a tile is one
contiguous run). Lengths, borders and block ids are read on the device; the host passes upper bounds only
(they size grids and workspaces and change no bit; a sequence whose key count exceeds the bound it was
given is written as NaN, never truncated, by every kernel: out and lse of all its rows, the other
sequences of the call unchanged. Tested on Hopper (prefill and decode kernels); the sm_100a prefill kernel
has the same rule as code that compiles and has not run), so a call is recordable in a CUDA graph. `lse` is `[T, Hq]`.

A row's program is §2 on (its query, its keys `[0, B)`, `scale_log2`, SEG), unchanged. What changes is the
memory behind the columns of a row's last tile at and past `k_b`: §2.1 lets a dense call read value rows
`j ≥ Sk` as `+0`; a variable-length call reads **whatever finite values the page or the next sequence
holds** there. Their scores are replaced by `−inf` before the max (§2.1), so `P = +0` for those columns and
their PV terms are `(+0)·V = ±0` instead of `+0`. Only a K16 update whose products are all signed zeros
could show the difference (the open cross-check of §2.3 step 8):
- *Hopper, measured 2026-12-02*: `wgmma` with scale-d = 0 returns `+0` for a column of all-(−0) products,
  as `mma.sync` does with a `+0` seed, so no kernel changes a bit (value columns entirely `−0` under
  all-negative garbage, borders of 1 and 2 keys: `battery.in_kernel`, `corpus.signed_zero_values`,
  `corpus.paged(garbage="hostile")`).
- *Blackwell, measured 2026-12-03*: `tcgen05.mma.kind::f16` returns `+0` for every exactly-zero K16 result,
  accumulate off or on, any seed (`+0`, `−0`, finite), as `mma.sync` does: the B200 kernels' two PV forms
  (`A` = P from TMEM, `B` = V MN-major, `M = 128`, `N = 128` and `N = 256`) gave the same bits with the tail
  keys' value rows holding finite garbage (either sign, magnitudes to ~1e36) or `+0`, and the same bits as
  `mma.sync` with its `+0` seed, on 59 M outputs (22 M of them zero; tail widths 0..16 keys of a step,
  value columns of `+0` / `−0`, probabilities underflowing to `+0`). So no kernel changes a bit and the
  sm_100a kernels read the tail as it is (they no longer zero it in shared memory); the battery above with
  hostile garbage and signed-zero columns covers it end to end.
The literal reference keeps writing `+0` rows (it gathers each tile), so every kernel that reads garbage is
tested against the dense semantics. NaN/Inf in K/V memory that a tile load can touch is out of scope, as
NaN/Inf inputs are (§2.1).

### 2.8 `hetero_attn_segtree_v2`: head dim 256 (IsoExec, 2026-12-02; recipe bump)
v2 = v1 at head dim 128 (bit for bit: every v1 hash bundle validates v2 at head dim 128) + head dim 256.
Nothing but the tile width and the two chain lengths depends on the head dim:

| head dim `D` | key tile `T(D)` (numerical) | QK chain (step 1) | PV chain (step 9) | row-sum stream (step 7) |
|---|---|---|---|---|
| 128 | 128 keys | 8 K16 updates over 128 features | 8 K16 updates over 128 keys | 16 terms |
| 256 | **64 keys** | 16 K16 updates over 256 features | 4 K16 updates over 64 keys | 8 terms |

At head dim 256, §2.2–§2.3 read with `T = 64`: tile `t` covers keys `[64 t, 64 t + 64)`; `S[c]` for the 64
columns is the ascending K16 chain over the 256 features (16 updates) from zero; the variant-B predicate is
`((c >> 3) & 3) == 1` on the tile-local column `c ∈ [0, 64)` (c/8 ∈ {1, 5}: 16 of 64 columns, the same
25 %); the eight row-sum streams are `k = c mod 8`, each left to right over `p[k], p[k+8], …, p[k+56]`
(7 adds), then the same `((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7))`; `O[256] += P·V` is the ascending K16 chain
over the tile's 64 keys (4 updates). Steps 2–4, 6, 8, §2.4 and §2.6 are unchanged (state `O[256]`; SEG a
multiple of 64; a segment's tiles are the global 64-key tiles). The literal program is
`attention/reference/ext.cu`, one template on `(D, T)` whose `(128, 128)` instantiation reproduces the v1
reference.

**Why 64 (decision).** The tile width is numerical, and both architectures must run the same one.
1. *Shared memory binds on both.* The FA3-derived Hopper kernel holds a 128-row Q tile and two pipeline
   stages of K and of V: `128·256·2 + 4·N·256·2 = 65536 + 2048 N` bytes of the 232448 a CTA has (the
   Blackwell kernel has the same three tenants). `N = 128` (327680) and `N = 96` (262144) do not fit;
   FA3's own `N = 80` (229376) and `N = 64` (196608) do.
2. *80 is not a width every fast form accepts.* tcgen05 needs `N % 16 == 0` at `M = 128` and
   `N % 32 == 0` for the 2-CTA `M = 256` instruction (the form `gqa_sm100` uses at head dim 256); 80
   admits only the single-CTA form, 64 both.
3. *64 divides 128*: one page multiple (128) and one SEG granularity serve both head dims, and a tile
   never crosses a page. 80 would force `lcm(80, 128) = 640`-key pages and segments.
4. *Nothing else in §2.3 needs a special case at 64*: eight streams of eight terms, four K16 PV updates,
   the variant-B column groups; a 64-key tile at head dim 256 is the same 32 KiB as a 128-key tile at
   128, so the decode kernel's ring and the TMA boxes carry over.
Cost: 25 % more max / rescale points per key than FA3's 80 on Hopper (the measured cost against
`gqa_sm90` is in the integration's STATUS).

GQA packing stays ownership (§2.5) at every `Hq / Hkv`: a ratio that is not a power of two (the 27B
model's 6) runs the same per-row program. The decode kernel takes any ratio; Hopper's prefill kernel packs
any ratio 2…16 into its 128-row work tiles through a row map (or runs unpacked: a switch, same bits); the
Blackwell prefill kernel serves a ratio as head-group launches over the same KV head (6 = 4 + 2).

### 2.9 SEG is the schedule policy's (IsoExec, 2026-12-02; part of `hetero_attn_segtree_v2`)
In an IsoExec deployment SEG is not §2.6's policy 2 constant. It is the output of IsoExec's numerical
schedule policy (`isoexec/ops/schedule_policy.py`, rule 3) for the softmax reducer, evaluated once per
process from **one reducer specification shared by both architectures** and the launch's declarations
(`isoexec/ops/attention/hetero_recipe.py`); the kernels still take SEG as a parameter and are unchanged.

| reducer specification (both devices) | value | why |
|---|---|---|
| block `b` | the key tile `T(D)` (128; 64 at head dim 256) | the unit of §2.3 |
| workers | **132 SMs** = min(H100 132, B200 148) | the policy: "the deployment takes the minimum over its devices" |
| `min_segment` | 512 keys | H100, decode kernel, lone 10240-key row: 512 and 640 equal, 256 1.1–1.3× slower, 128 1.6–2.1× slower; B200: `gqa_sm100`'s measured value for its own kernels (not measured for this class there) |
| `max_segments` | 16 | `gqa_sm100`'s B200 cap; does not bind on H100 at the declared context |
| occupancy | `target batch × model KV heads × 1 SM` | the decode kernel runs one CTA per (sequence, KV head, segment) |
| lanes | 8 | the row sum's eight streams (§2.3 step 7) |
| merge | adjacent tree | §2.6 step 3 is that tree (CPU test: the counter's parenthesization == the level tree, n = 1…129) |

Declarations: longest context `n = 10240` keys, model KV heads 2 (the smallest release model), and the
optional target batch (`ISOEXEC_TARGET_BATCH`). Then `p = max(1, 132 // occupancy)` (1 with no target
batch), `G = pow2floor(min(p, 16, n // 512))`, `SEG = b · ceil(n / (b·G))`:

| target batch | none, or ≥ 64 (deployment: 512) | 32 | 16 | 8 | 1–4 |
|---|---|---|---|---|---|
| G | 1 | 2 | 4 | 8 | 16 |
| SEG (both head dims) | 10240 | 5120 | 2560 | 1280 | 640 |

Rows longer than the declared context are served exactly, with more segments of the same SEG (§2.6 step
1). The bound SEG is in the recipe digest and the op-class record, so an engine and a trainer launched
with different declarations refuse each other instead of disagreeing in bits. What §2.6 gave as the
reason for a constant (raising a context limit never changes bits) is given up deliberately: the
declared context and target batch are now part of what two parties must agree on, as for every other
IsoExec reducer. `SEG = 8192` stays reachable as a test binding (`hetero_recipe.bound_span(8192)`), under
which upstream's B200 bundle validates the kernels and cores; no B200 has hashed the policy spans yet
(the H100-written twin bundle `oracle/h100_attn_isoexec.json` holds every span of the table and 8192).

## 3. Change control
Any change to a row of §1–§2 is a recipe version bump and must be landed in this file, in the
reference kernels (`gemm/reference`, `attention/reference`) and in both arch kernels in the same commit.
IsoExec's copy of this file (`hetero_attn/v2/kernels/RECIPE.md`) adds §2.7–§2.9; the upstream text is
`hetero_attn/kernels/RECIPE.md`, byte for byte.
