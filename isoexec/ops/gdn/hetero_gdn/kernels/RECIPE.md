# Heterogeneous GDN kernels: the common numerical programs

Two programs, bound by `gdn_sm90_100` / `conv_sm90_100` on Hopper (sm_90a) and by `gdn_sm100_90` /
`conv_sm100_90` on Blackwell (sm_100a):

| recipe | ops | source | built for | origin |
|---|---|---|---|---|
| `hetero_gdn_cpr_v1` | `gdn.core` (owns `gdn.l2norm`, `gdn.gating`) | `core/` (portable execution: `mma.sync` only) | sm_90a, sm_100a | `ops/gdn/gdn_cpr_sm100/csrc` |
| | | `core_sm90/` (chunk-form execution: the chunk chains on `wgmma` for sm_90a, on `tcgen05` for sm_100a (`-DGDN_CHAINS_TCGEN05=1`, `core_sm90/tc.cuh`); `mma.sync` decode, Gram rows and solve) | sm_90a, sm_100a | `ops/gdn/gdn_cpr_sm90/csrc` at branch `sm90-policy-gdn`; the tcgen05 alternatives and `tc.cuh` are written here |
| | | `core_sm100/` (Blackwell only: pass 1 `wy.cu` and the sequential sweep `pass2.cu`, built in place of `core_sm90/wy.cu` and `sweep.cu`; their chains on `mma.sync`) | sm_100a | written here |
| `hetero_conv_v1` | `conv.short` | `conv/` | sm_90a, sm_100a | `ops/gdn/conv_sm90/csrc` at branch `sm90-policy-gdn` |

The program is ONE per operator. `hetero_gdn_cpr_v1` has three executions (§1, "Executions"): the Hopper side
runs `core_sm90/` with the chunk chains on `wgmma`, the Blackwell side runs the SAME sources with the chunk
chains on `tcgen05` except pass 1 and the sequential sweep, which it runs from `core_sm100/` on `mma.sync`, and
`core/` (portable, `mma.sync` only) is the witness both sides compare against and never the deployed path.
`../SOURCES.json` records the commit and hash of every origin file and the edits made to it (`../_derive.py`).

`reference/prims.cu` holds the primitives of the literal reference (`../reference.py`), which is the executable
form of §1 and §2 and shares no code with the fast kernels. The recipe modules (`ops/gdn/hetero_recipe.py`,
`ops/gdn/hetero_recipe_conv.py`) bind every schedule number below to `isoexec/ops/schedule_policy.py` 7.4.

Build profile, both arches: `--fmad=false --ftz=false -prec-div=true -prec-sqrt=true`, CUDA toolkit **13.0.88**
(part of both recipe digests: `expf` / `log1pf` are the toolkit's libdevice code and `__fdividef` is lowered by
the compiler; `_extension.require_toolkit` refuses another release).

The programs are stated for **finite** inputs. §4 says what holds otherwise.

---

## 1. `hetero_gdn_cpr_v1`

Inputs per token: `q, k` bf16 `[hk, 128]`, `v` bf16 `[hv, 128]`, `a, b` bf16 `[hv]`; parameters `A_log, dt_bias`
`[hv]` fp32 (a bf16 parameter is widened exactly). Value head `h` reads key head `h // (hv / hk)`. Output `o`
bf16 `[hv, 128]` per token; state `S` fp32 `[hv, 128 v, 128 d]` per sequence.

A sequence is cut in chunks of **64** tokens anchored at its position 0. Row `j` of a chunk reads rows `<= j`
of that chunk and the chunk-start state `S` only: every operand a later row would supply is the literal `+0`.
The schedule's chain over the rows of a chunk is its 4 K16 steps at every row, the steps past row `j`'s own
16-row block on `+0` operands; the literal reference evaluates exactly that. The decode kernels of both
executions run the K-step skip, the schedule reference's proved step program `prog.chain64.prune` (project-x
`isoexec_schedule/gdn/hardware.py`; finite operands): steps `0 .. j div 16` only
(`hetero_recipe.decode_k16_steps`). A skipped step has all-zero products, step 0 always runs, an executed step
never returns `-0` and a zero step leaves another accumulator unchanged, so the skip is the literal chain bit for
bit; the literal four-step decode was built (this tree's history, `sm90-policy-gdn` d1c4892d) and gave the same
bits, slower. That causality is what makes one-shot prefill, chunked prefill, token-by-token decode and
continuation one function.

`rn` = fp32 to bf16 round-to-nearest-even. Every fp32 operation is one explicitly rounded IEEE operation
(`add_rn`, `sub_rn` as `add_rn` of the negation, `mul_rn`, `fma_rn`, `div_rn`, `rsqrt_rn`). `K16(acc, a, b)` is
one `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` update of one fp32 accumulator with 16 bf16 products;
`CHAIN` is K16 steps in ascending index order on ONE accumulator. In every chain the first-named operand is
the instruction's A operand (row) and the second its B operand (column).

1. **l2 norm.** `ss = FOLD(x)`: 32 lanes, lane `l` = `fma_rn(x_e, x_e, acc)` over `e = 4l .. 4l+3` from `+0`;
   lanes merged by the adjacent-pair tree `((l0 + l1) + (l2 + l3)) + ...`. `inv = rsqrt_rn(ss + 1e-6)`.
   `k^ = rn(k * inv)`, `q^ = rn(q * (inv * 128^-1/2))`.
2. **gates.** `x = a + dt_bias`; `sp = x <= 20 ? log1pf(expf(x)) : x`; `lg = -(expf(A_log) * sp)`;
   `beta = div_rn(1, 1 + expf(-b))`.
3. **cumulative gate.** `G_j = G_{j-1} + lg_j` from `+0` at the chunk start. `gam_j = expf(G_j)`,
   `dec_ji = expf(G_j - G_i)`, `lam_i = expf(G_63 - G_i)`.
4. **Gram rows.** `KK_ij = CHAIN_d(k^_i, k^_j)`, `KQ_ij = CHAIN_d(k^_i, q^_j)`: 8 steps over the 128 elements
   from `+0`. `L_ji = (KK_ij * beta_j) * dec_ji` for `i < j`; `M_ji = rn(KQ_ij * dec_ji)` for `i <= j`; `+0`
   elsewhere.
5. **solve.** `X = (I + L)^-1`, by 16-row blocks. `T4(CH4)` = sixteen products in four 4-term `fma_rn` leaves
   from `+0`, adjacent-pair tree. Row `j` in block `B`, `r = j - 16B`:
   own block: `X_jm = -T4(CH4(L_{j,16B+e} ; X_{16B+e,m}))` for `m < j` (terms `e >= r` are `+0 * +0`), `1` at
   `m = j`, `+0` past it; earlier blocks (`m < 16B`): `P_jm = T16(CH4(L_{j,i} ; X_{i,m}))` over `i < 16B` (leaves
   past `4B` are `+0`), then `X_jm = -T4(CH4(X_{j,16B+e} ; P_{16B+e,m}))` with the `P` rows past `j` read as `+0`.
6. **u, w.** `xu_ji = rn(X_ji * beta_i)`, `xw_ji = rn((X_ji * beta_i) * gam_i)`.
   `u_j = rn(CHAIN_i(xu_j, v_i))`, `w_j = rn(CHAIN_i(xw_j, k^_i))`: the 4 steps over the chunk rows `i`, from
   `+0`; the coefficients `xu_ji`, `xw_ji` for `i > j` are the literal `+0`.
7. **delta.** `S^ = rn(S)`. `d_j = rn(u_j - CHAIN_d(w_j, S^[v]))` (8 steps from `+0`).
8. **output.** `o_j = rn(CHAIN_i(M_j, d_i ; seed = CHAIN_d(q^_j, S^[v]) * gam_j))`, the 4 steps over `i` as in 6
   (`M_ji = +0` for `i > j`).
9. **boundary** (when the chunk completes): `S'[v][d] = CHAIN_i(k^_i[d], rn(d_i[v] * lam_i) ; seed = S[v][d] *
   gam_63)`, 4 steps. `S'` is the next chunk's `S`: one continued chain per sequence, never merged.

### Schedule (policy 7.4; one value for both devices, `hetero_recipe.schedule()`)

| reduction | policy call | bound |
|---|---|---|
| recurrence over tokens | rule 1, `no_merge(64)` | chunks anchored at 64, combine = continued |
| contractions over `d` (128) and over chunk rows (64) | `reduce(n, b=16)`, `lanes(None)` | 1 segment, 1 accumulator, ascending K16 steps |
| l2 sum of squares | `reduce(128, b=4)`, `lanes(32)` | 1 segment, 32 lanes of one 4-element leaf, adjacent-pair tree |
| solve sums | `lanes(4)` over 16 terms, `lanes(16)` over 64 rows | 4-term leaves, adjacent-pair tree |

The chunk (64), the lane count (32) and the K step (16) reach the kernels only as `-DGDN_HET_CHUNK`,
`-DGDN_HET_L2_LANES`, `-DGDN_HET_K_STEP` from `hetero_recipe.cuda_defines()`; neither execution compiles
without them and each loaded module reports them back (`schedule()`).

### Executions

| | Hopper side: `core_sm90/`, sm_90a | Blackwell side: `core_sm90/` with `-DGDN_CHAINS_TCGEN05=1` and `core_sm100/`, sm_100a | witness: portable `core/`, both arches |
|---|---|---|---|
| chunk chains (prefill, chunked and stateful prefill, trainer forward) | `wgmma.mma_async.m64nNk16.f32.bf16.bf16` (N = 16, 32, 64, 128): one instruction is one K16 step for a 64 x N accumulator held in registers | `tcgen05.mma.cta_group::1.kind::f16`, M = 64, the same N: one instruction is the same K16 step for the same 64 x N accumulator held in tensor memory (`core_sm90/` sites); `mma.sync.m16n8k16` K16 steps on register accumulators (`core_sm100/`: the `w` and `u` chains of pass 1, which the two-pass and prepared plans share, and the delta and boundary chains of the two-pass sweep) | `mma.sync.m16n8k16`, one K16 step per instruction |
| Gram rows, solve | `mma.sync.m16n8k16`, `fma_rn` trees | the same source lines | the same recipe |
| decode | `mma.sync.m16n8k16`; K-step skip (steps `0 .. j div 16`), coefficients past the row stored as literal `+0` | the same source lines | the same form |
| engine state record | format 3: `S` as its bf16 rounding, low 16 bits and a tie bit (exact), open-chunk rows as wide tiles | the same bytes (`state.cuh` is one file) | fp32 `S` and its bf16 image |

All three state the same recipe header (`recipe.cuh`: every scalar operation, FOLD32, the solve, the placement
of `rn`). The Blackwell execution is the Hopper execution's source: the tcgen05 form of each chain is an
`#if GDN_CHAINS_TCGEN05` alternative beside the wgmma statements it stands for (`../_derive.py::TC_EDITS`), with the
same operand tiles, the same descriptors' meaning, the same step order and the same fragment layout on return.

**`core_sm100/` (Blackwell only).** Pass 1 (`wy.cu`, shared by the two-pass and prepared plans) and the
two-pass plan's sequential sweep (`pass2.cu`) are rewritten for sm_100a and replace `core_sm90/wy.cu` and
`sweep.cu` in the Blackwell build (`../_extension.py::TC_SOURCES`; the sm_90a build never reads them). They run
the chains, trees and rounding points `recipe.cuh` states, on the same operands; only the execution differs.
Their chains are the recipe's own `mma.sync.m16n8k16` K16 steps on register accumulators, so they need no
tensor-memory fact. A pair of `rn` is one packed `cvt.rn.bf16x2.f32`, which equals two scalar `rn` on every
fp32 input (`../tc_facts`: `cvt.bf16x2_is_two_rn`, all 2^32 words on a B200). The sweep splits a head's 16-row
slabs over warps and CTAs (`ms_sweep<WPS, NS>`, chosen per call by an estimate of its length). FOLD32 keeps four
of its 32 leaves in a lane, whose first two levels are the lane's own adds of the same pairs. The solve evaluates
the earlier-block entries per column (a column of X depends on that column only) and skips their leading `+0`
block sums only when every L entry it reads is finite; otherwise it evaluates them, keeping a NaN where the
stated sum has one.

**How each chunk chain starts.** The recipe's chains start from a register seed. `wgmma` realises a `+0` seed
as a first step with scale-d = 0 (the origin's form; equal to the seeded `mma.sync` chain on H100 by the
battery). The tcgen05 form does NOT use the accumulate-off first step anywhere: every chain stores its seed
into tensor memory (`tcgen05.st`) and runs EVERY step with the accumulate predicate set, so the only device
fact it needs is "an accumulating tcgen05 step is the `mma.sync` step on the same accumulator". Whether
accumulate-off equals a stored `+0` (in particular when every product of the first step is `-0`, which GDN
reaches through the `+0` coefficients past a row) is measured by `../tc_facts/run.py --report` and relied on
by nothing.

| chain (site in `core_sm90/`) | A, B (majors) | steps | seed | wgmma first step | tcgen05 |
|---|---|---|---|---|---|
| `w`, `u` = `CHAIN_i(xw / xu, k^ / v)` (`wy_chunk.cuh`) | K, MN; N = 128 | 4 | `+0` | scale-d 0 | `+0` stored, 4 accumulating steps |
| `CHAIN_d(w, S^)` (`sweep.cu`, `fused.cu`) | K, K; N = 16/32/64 | 8 | `+0` | scale-d 0 | `+0` stored, 8 accumulating steps |
| boundary `S'` (`sweep.cu`, `fused.cu`), two `d` blocks | MN, K; N = 16/32/64 | 4 each | computed `S (*) e(G_63)` | accumulate | the computed seed stored, 4 accumulating steps each |
| output seed `CHAIN_d(q^, S^)` (`sweep.cu`, `fused.cu`) | K, K; N = 64 | 8 | `+0` | scale-d 0 | `+0` stored, 8 accumulating steps |
| output `CHAIN_i(M, d; seed)` (`sweep.cu`, `fused.cu`) | K, K; N = 64 | 4 | computed `CHAIN_d(q^, S^) (*) e(G_j)` (or `+0` at a zero start) | accumulate | the computed seed stored, 4 accumulating steps |

That `wgmma`'s K16 step is the `mma.sync` K16 step is a fact about H100 (held by the battery: the Hopper and
the portable execution each reproduce the literal reference on the whole corpus and each other on every entry
of the side). That `tcgen05`'s accumulating K16 step is the `mma.sync` K16 step is a fact about B200, measured
there by `../tc_facts` (every fact passes); the Blackwell battery then requires the tcgen05 execution to equal
the literal reference, the portable source and the Hopper-written bundle (`gdn_sm100_90/tests/test_tcgen05_gpu.py`).

## 2. `hetero_conv_v1`

`x` bf16 `[T, D]`, weight `[D, 4]` (tap 0 the oldest), per channel, per packed sequence with a carried window of
the three previous inputs (`+0` before position 0):

`acc = +0; acc = add_rn(acc, mul_rn(w0, x_{t-3})); .. w1 x_{t-2}; .. w2 x_{t-1}; .. w3 x_t` (+ bias),
`y = rn(__fdividef(acc, add_rn(1, expf(-acc))))`.

Schedule: `reduce(4)`, one segment, one accumulator, oldest tap first, seeded with the reducer's neutral term
`+0`. This is `conv_sm90`'s source as the schedule policy states it (that family's recipe v2). The pre-policy
chain started from its first product; the two differ exactly when all four products are `-0` (then: `-0`
before, `+0` here). `conv_sm100`'s source is not portable (`mul.f32x2` / `add.f32x2` do not assemble for
sm_90a).

## 3. What is free

Launch structure (stateless / stateful / prepared plans, per-head CTA splits of decode, CTAs per SM), which warp
or CTA owns a row, which execution of §1 serves a call on Hopper (a fixed function of the call's shape, never
of its values), the record layout of the engine state, workspace sizes, whether the VALUES of rows past `j`
are present in the call (facing a `+0` coefficient) or absent. Each is gated bit-identical by
`../battery.py::invariance`, for every execution a side binds.

Not part of either recipe: the backward of both operators (not bitwise across devices).

## 4. Why the two devices compute the same bits, and what that rests on

The claim per instruction class, with the evidence that exists. "Committed" = in this repository before this
tree; "this tree" = produced by `../battery.py` on an H100 and written to `../oracle/h100_gdn_isoexec.json`.

| class | where | argument | evidence |
|---|---|---|---|
| `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` | every `CHAIN` | the instruction of the literal reference, of decode, the Gram rows and the solve on both sides, and of every chain of the portable witness; the same PTX on both arches | Committed: `ops/mm/hetero_gemm/oracle/b200_gemm_bitwise.json` holds 557 records written on a B200, each with the hash of the `mma.sync` K16-chain reference (`gemm/reference/ref_gemm.cu`, this exact instruction) run there; `ops/mm/mm_sm90_100/tests/test_b200_oracle_gpu.py` requires the sm_90a build of that reference to reproduce every one on Hopper (kinds: 489 normal, 34 wide, 34 zeros_neg). `ops/attention/hetero_attn/oracle/b200_attn_bitwise.json` (152 records) does the same for the attention reference and decode kernels. `ops/mm/hetero_gemm/kernels/RECIPE.md` cites A2-B (wgmma = tcgen05 on ~2.47 M seeded K16 updates; `mma.sync` matches both). |
| `wgmma.mma_async.sync.aligned.m64nNk16.f32.bf16.bf16` | chunk-form `CHAIN`s of the Hopper execution | Hopper only: never compared across devices. It must equal the `mma.sync` chain it stands for ON H100 | This tree: the Hopper execution and the portable execution each reproduce the literal reference (which executes `mma.sync`) on the whole corpus on an H100, and each other on every entry of the side (`battery.cross_execution`). Committed: the hetero GEMM's sm_90a `wgmma` kernel and its `mma.sync` reference agree with each other and with the B200 records on Hopper (`ops/mm/mm_sm90_100/tests/test_b200_oracle_gpu.py`). |
| `tcgen05.mma.cta_group::1.kind::f16` (M 64, N 16/32/64/128, accumulating; `tcgen05.st` / `tcgen05.ld` 16x256b) | chunk chains of the Blackwell execution | Blackwell only. It must equal the `mma.sync` chain it stands for ON B200; the Hopper side's `wgmma` chain equals the same `mma.sync` chain on H100, and `mma.sync` is the instruction with cross-device evidence | This tree, on a B200: `../tc_facts/run.py` (lane map, fragment layout, three descriptor forms, accumulating step == `mma.sync` step on five operand kinds and four seed kinds, swap, zero pair, zero step, no `-0`) passes every fact, and `gdn_sm100_90/tests/test_tcgen05_gpu.py` holds the tcgen05 execution equal to the literal reference on the corpus and to the portable source on every entry of the side, with its invariance matrix at the full tier. Committed precedent for the instruction itself: the hetero GEMM and attention sm100 kernels issue `tcgen05.mma kind::f16` K16 steps (accumulate-off first step) and agree with their `mma.sync` references on a B200 |
| fp32 `add_rn` / `mul_rn` / `fma_rn` / `div_rn`, bf16 narrowing | scalar steps | IEEE operations with an explicit rounding mode: one correct result. `--fmad=false` (no contraction), no FTZ, `-prec-div=true` | by definition (`div_rn` is lowered through `MUFU.RCP` plus a correction and is also swept, as the sigmoid) |
| `__frsqrt_rn`, `expf`, `log1pf`, `__fdividef` | l2 norm, gates, decays, SiLU | not IEEE operations: compiler / libdevice sequences over `MUFU.RSQ`, `MUFU.EX2`, `MUFU.RCP` plus IEEE operations; the sequence is the toolkit's, the units are the device's | Committed outside this repository (`project-x-het/alloy-portable-numerics/results/SFU-X/report.md`): 56 of 56 functions, among them `rsqrt`, libdevice `expf` / `log1pf`, `__fdividef`, identical on H100 and B200 on all 2^32 inputs, at CUDA 13.2.51. This tree: exhaustive 2^32 sweeps of `exp`, `log1p`, `rsqrt`, softplus, sigmoid, SiLU, reciprocal and a paired `__fdividef`, fingerprints in the oracle for the Blackwell host to reproduce. |

What the Blackwell host runs, in this order (`gdn_sm100_90/tests/test_h100_twin_gpu.py`,
`conv_sm100_90/tests/test_h100_twin_gpu.py`): the K16 instruction alone on integer-generated operand classes
against the Hopper fingerprints; the scalar sweeps against the Hopper fingerprints; the fast kernels against the
literal reference on that device; the fast kernels against the Hopper hashes; the invariance matrix.

### Not covered

1. **The B200 evidence is the Blackwell battery's.** The tcgen05 execution, the Blackwell side's deployed path,
   was written from the pinned CUTLASS headers and the vendored sm100 GEMM / attention kernels: its
   tensor-memory lane map for M = 64, the 16x256b fragment layout, the three descriptor forms and the chain
   protocol (seed stores of four warps, one issuing thread, a commit barrier, loads of four warps). `tc.cuh`
   lists them (A1-A5); `../tc_facts/run.py` measures each on a B200 and the Blackwell battery
   (`gdn_sm100_90/tests`) holds the kernels to the literal reference, the portable source and the invariance
   matrix there. The protocol as first written hung every chunk-form launch on its first B200 run (the commit's
   full-warp elect reached by one thread; a completion barrier re-initialised for every chain): it now commits
   from the issuing thread and carries each warpgroup's barrier phase. One tensor-memory store and load per
   chain, and a 256-column allocation per chunk CTA, are correctness-first.
2. **Operand classes of the K16 evidence.** The committed cross-device records are GEMM and attention operands
   (dense, a few zero / wide-exponent kinds). GDN adds seeded chains on arbitrary fp32 accumulators, triangular
   operands with many exact `+0`, subnormal bf16 operands and cancelling products. On H100 these are exercised
   and fingerprinted (`../battery.py::mma_probe`); their B200 values are unknown until the probe runs there.
3. **Toolkit.** The SFU-X sweeps ran CUDA 13.2.51; this recipe pins 13.0.88. Libdevice code and MUFU lowerings
   can change between releases, so SFU-X is evidence about the hardware units and about 13.2's sequences, not
   about 13.0.88's. The sweeps of this tree are the check, and they exist for H100 only.
4. **Two-operand `__fdividef`.** Swept exhaustively as the SiLU composite and as a reciprocal, and on one
   pseudo-random second operand per first operand (2^32 pairs of 2^64).
5. **Non-finite inputs.** Outside the stated domain. What the battery proves on a device is isolation (a
   sequence or value head holding inf / NaN changes no bit elsewhere). The bits of the affected rows are not
   claimed equal across call shapes or devices; the instruction probe's class `raw-any` measures the
   instruction alone on such operands.
6. **Sign of zero** (inference, never observed): where later rows are present in the call, the chunk form
   multiplies their values by the `+0` coefficient (a product whose sign follows the value); the literal
   reference takes `+0` on both sides and decode skips those steps. The forms can differ only if an accumulator
   is exactly `-0` when such a step runs. A chain from `+0`
   cannot be at `-0`, and K16 returned `+0` for all-`-0` products in the GEMM probe
   (`ops/mm/hetero_gemm/kernels/RECIPE.md`); the output chain's seed can be `-0` (a negative `CHAIN_d` times a
   gate that underflowed to `+0`), and stays `-0` only while every product of rows `<= j` is a zero too. No
   input reaching that is known; the invariance battery (zeros, subnormal and extreme-gate kinds) finds none.
7. **No scalar model of K16.** The literal reference executes the instruction (one live row and column). It
   proves order, placement, pruning and launch structure given a device's K16; it cannot detect a K16 that is
   wrong the same way in the reference and the kernel.

## 5. Change control

Any edit under `kernels/` changes the tree digest and both recipe digests, and is a recipe change on both
devices: the oracle must be rewritten on Hopper and reproduced on Blackwell. `core/`, `core_sm90/` and `conv/`
are derived (`../_derive.py`); edit the derivation, not the files. `core_sm100/` is written here (no origin).
