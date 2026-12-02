/**
 * @file hetero_attn_sm100.cuh — B200 (sm_100a) forward attention, recipe `hetero_attn_v1`
 * (kernels/RECIPE.md §2), variants A (`mufu`) and B (`emu25`).
 *
 * Derived from TileFoundry `experiments/dtir_cuda/gqa/fa4_port/d128_prologue` (a CUDA port of
 * FlashAttention-4's SM100 forward). Portions Copyright (c) 2025, Tri Dao, Siyu Wang, Shengbin Di,
 * Yuxi Chi, Johnsonms, Linfeng Zheng, Haoyan Huang, Lanbo Li, Yun Zhong, Man Yuan, Minmin Sun,
 * Yong Li, Wei Lin, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani.
 * Distributed under LICENSE.FA4 (BSD-3-Clause, see AUTHORS.FA4 in this directory).
 *
 * Schedule (free, RECIPE §2.5): one CTA = 2 "waves" x 128 GQA-packed rows of one (batch, KV head)
 * — row r of a wave is (token r / G, query head r % G), G = Hq / Hkv. 384 threads: warps 0-3 softmax
 * of wave 0, 4-7 of wave 1, warp 8 MMA issuer, warp 10 TMA submitter, warp 11 completion publisher.
 * TMEM: S/P of wave w at column 128 w, O of wave w at 256 + 128 w. Per KV tile the issuer runs
 * PV(w0), QK(w0, next), PV(w1), QK(w1, next). A wave whose first token is past Sq is not run.
 * Recipe `hetero_attn_segtree_v1` (§2.6): kOptSeg -- per-segment row-state reset + accumulate-off PV,
 * leaves folded in-CTA by the row's softmax thread (SegFold: SegTreeCounter + L2 backing slots).
 * Variant A (production, round 5): P announced after 96 and 128 keys with each announcement tied
 * ahead of the next quarter's ex2s (kOptTiePub: ptxas otherwise sinks it below most of the tile's
 * exp work), and non-causal calls with Sk <= 4096 run the persistent kernel (ext.cu).
 * Round 8 (R8, ownership/scheduling only, bit-identical): variant A causal calls run the persistent
 * kernel with a cluster-launch-control schedule (ext.cu persist_causal rule; non-causal calls keep
 * the R7 persistent kernel, hetero_attn_sm100_persistent_kernel_nc); in that kernel's causal G = 1
 * items wave 0 (whose 128 tokens end one KV tile before wave 1's) skips that fully masked tail tile
 * (§2.2; compiled out of the grid kernel, where it measured slower). Params::cta_trace: %globaltimer item trace (diagnostic, null = off).
 * kOptCorr (switch, default off): FA4's four roles at 512 threads -- softmax warps 0-7, a
 * correction warpgroup (warps 8-11: O rescale + epilogue), producer warps 12-15 (MMA 12, TMA 14,
 * publisher 15).
 *
 * Numerics (fixed, RECIPE §2.3/2.4): every per-element operation comes from
 * attention/common/hetero_softmax.cuh or an element-wise-identical packed (f32x2) form below.
 * Differences from the foundation (all forced by the recipe): eight column-mod-8 sum streams and a
 * fixed tree with L = L*alpha + T (not seeded into a stream); exp emulation on the column set
 * selected by the `EMU` mask (c>>3 based for variant B); non-FTZ O rescale and epilogue multiply;
 * IEEE 1/L; explicit +0 for rows without a valid key; lse output.
 */
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cstdint>
#include <type_traits>
#include "hetero_softmax.cuh"
#include "hetero_segtree.cuh"

namespace hetero_sm100 {

using namespace hetero_attn;

// ------------------------------------------------------------------------------------ options
// Experiment toggles (template parameter OPT). 0 = the recipe. Non-zero values are NOT the recipe
// and exist only to price each recipe deviation (ext.cu only instantiates them under
// HETERO_SM100_EXPERIMENTS).
enum : uint64_t {
  kOptFa4Sum = 1u << 0,      // foundation/FA4-style denominator: L*alpha seeded into 4 c%4 streams
  kOptFtzRescale = 1u << 1,  // mul.rn.ftz for the O rescale and the epilogue multiply
  kOptDescending = 1u << 2,  // KV tiles in descending order (FA4)
  kOptFastFinal = 1u << 3,   // inv = rcp.approx.ftz(L), no +0 special case
  kOptNoLse = 1u << 4,       // skip the lse store
  // Schedule-only toggles (numerically identical to the recipe):
  kOptSumAfter = 1u << 5,    // row sum after all P stores (p kept in registers)
  kOptComputeAll = 1u << 6,  // all 128 exps before the first P store
  kOptLateArrive = 1u << 7,  // first-half P announced after the third quarter's exps
  kOptMax8 = 1u << 8,        // eight max chains instead of four
  kOptProfile = 1u << 9,     // clock64 wait counters into Params::prof (diagnostics)
  kOptSeq = 1u << 10,        // the two waves' exp phases alternate per SMSP warp pair
  kOptSplit96 = 1u << 11,    // P announced after 96 and 128 keys (FA4 split_P_arrive)
  kOptSplit4 = 1u << 12,     // P announced after every 32 keys
  kOptSplit3 = 1u << 25,     // P announced after 64, 96, 128 keys (barriers [0], [2], [3]);
                             // kOptReload only
  kOptSpin = 1u << 13,       // poll mbarriers without the suspend-time hint (softmax + MMA)
  kOptAhead1 = 1u << 14,     // single-wave CTAs: two S/P slots, QK two tiles ahead
  kOptNoMaxnreg = 1u << 15,  // no setmaxnreg register redistribution
  kOptLateVote = 1u << 19,   // rescale vote + "no rescale" arrival after the first P quarter
  kOptSplitLoad = 1u << 20,  // max over the first 64 scores while the last 64 are still loading
  kOptNoKVLoad = 1u << 18,   // TIMING ONLY (wrong results): skip K/V TMA after the first stages
  kOptPair = 1u << 26,       // 2-CTA cluster over adjacent query blocks of one (batch, kv head):
                             // K/V tiles both CTAs run are TMA-multicast (each CTA loads one
                             // 64-feature chunk for both). Ownership only; launched with cluster 2.
  // cta_group::2 UMMA (FA4's non-causal hdim-128 configuration), non-causal only. A 2-CTA cluster
  // owns adjacent query blocks of one (batch, kv head); wave w of both CTAs is ONE M = 256 MMA
  // issued by the rank-0 CTA. The MMA N axis is split across the pair (QK: rank r holds keys
  // 64r..64r+63 of the tile; PV: rank r holds features 64r..64r+63 of V), so each CTA stores half
  // of every K/V tile and runs 4 K/V stages in the same shared memory. Every output element is
  // still one K16-step chain of the same MMA kind in the same order and every row's softmax runs
  // on its own CTA unchanged: ownership/scheduling only. Both CTAs always run two waves (an empty
  // wave reads zero-filled Q and stores nothing). Measured (B200, 16k Hq32/Hkv8, full load):
  // ~80 MHz higher clock but 5-7% more cycles than production (the lock-step coupling of the two
  // CTAs' softmax adds to the issuer's critical path), net ~2% slower. Off by default.
  kOpt2Cta = 1u << 27,
  // The exp phase re-reads each 32-column S quarter from TMEM after the max (the max pass's 128
  // score registers die there; quarter q + 1 is prefetched while quarter q is exponentiated).
  // Only two quarters are live, so the softmax fits 168 registers without setmaxnreg, and ptxas
  // schedules each quarter as a unit (P quarter q is stored and announced before quarter q + 1's
  // exps instead of all four P stores sinking to the end). P quarter q (cols 16q..16q+15) never
  // overlaps an S quarter > q, so the re-reads never see P.
  kOptReload = 1u << 21,
  // Branch-free rescale vote: vote.any + predicated arrive in one asm, so the tile body stays one
  // basic block up to the (rare) O correction and ptxas can schedule exps across the vote.
  kOptFlatVote = 1u << 24,
  kOptRegShift = 16,         // bits 16-17: register split 0: 224/56, 1: 208/88, 2: 192/120, 3: 184/136
  // FA4's four roles (512 threads): the softmax warpgroups produce only P and the per-row stats
  // (alpha per tile, final L and M, through shared memory and stats_ready / final_ready); a
  // correction warpgroup (threads 256-383) performs every O *= alpha (RECIPE §2.3 step 8, the same
  // non-FTZ mul.rn on the same elements) and the epilogue (§2.4); the producer warpgroup moves to
  // threads 384-511. Ownership only: every per-element operation and reduction order is unchanged.
  // Persistent kernel: item it's epilogue runs in the correction while item it + 1's first tile
  // computes. Measured (B200, round 4; ext.cu set_corr): NOT a win, off by default.
  //  * idle per-tile slope (Hq8/Hkv2): variant B +3.6% (2736 vs 2641 clk), A +0.3%; intercept
  //    +0.5-0.9 us (one warpgroup writes both waves' epilogues, as IsoExec found).
  //  * why: the softmax sub-partitions are issue-bound in variant B (two softmax warps issue
  //    ~80% of the slots), so every instruction the co-resident correction warp issues per tile
  //    is paid ~1:1 (kOptCorrIdle -- same layout and budgets, correction idle -- is +0%; stopping
  //    the correction loop recovers most of the loss; its polling, fence and arrival latency do
  //    not matter). The first build's loop (~60 instr per tile and wave, spilled loop state) cost
  //    ~125 clk/tile; the tight loop below ~26 instr.
  //  * cta_group::2 on top: worse than plain kOpt2Cta (the hypothesis that the decoupling removes
  //    its latency sensitivity does not hold).
  //  * full load, Hq32/Hkv8 variant B vs production: grid kernel +2.5..3.8% (causal and not);
  //    persistent +2.5% (b1 s16k) .. -0.4% (b4 s4k); with kOpt2Cta +2.2..3.2%.
  kOptCorr = 1u << 28,
  kOptCorrRegs = 1u << 22,   // kOptCorr registers softmax/correction/producer 176/88/72 (else 192/80/48)
  // kOptCorr hybrid (set_corr(2)): the softmax keeps FA4's flat vote and itself arrives "O ready"
  // for a warp that needs no rescale; at the END of every non-first tile (where the rescale used to
  // run) it hands alpha to the correction (stats_ready, back-pressured by stats_free), and the
  // correction warp of the same 32 rows rescales and arrives only for a warp whose vote said
  // rescale. Persistent: o_free[w] (the epilogue read O) gates an item's first PV. Idle per tile:
  // B +1.8%, A +2.0%. Full load (B): grid +1.6..2.5%; persistent +1.5% (b1 s16k), +0.8% (b1 s8k),
  // -0.6% (b4 s4k, within noise); with kOpt2Cta +3.9..4.5%.
  kOptCorrHybrid = 1u << 29,
  kOptCorrIdle = 1u << 30,   // DIAGNOSTIC: kOptCorr thread layout and budgets, but the softmax rescales
                             // as without kOptCorr and the correction warpgroup idles
  // kOptCorr, grid kernel: each softmax warpgroup writes its own wave's epilogue (in parallel) and
  // the correction only rescales (IsoExec's GQA_W2_SOFTMAX_EPILOGUE finding).
  kOptCorrSoftEpi = 1u << 31,
  // ---- Round 5 (variant A, production since 2026-11-10); bits 32+ (OPT is 64-bit). Every
  // option below is ownership/scheduling only (same per-element ops, same reduction orders) unless
  // marked TIMING ONLY. Idle per-KV-tile costs (experiments.inc) are clock64 spans of the MMA
  // issuer's loop; A's production schedule went 2768 -> 2625 clk with kOptTiePub + kOptSplit96.
  kOptCycles = 1ull << 32,   // DIAGNOSTIC: MMA-issuer clock64 span only (prof[0], prof[4] = tiles)
  kOptTrace = 1ull << 33,    // DIAGNOSTIC: CTA 0 per-tile clock64 trace (softmax warp, MMA issuer)
  // Software-pipelined exp phase (non-kOptReload path): the 64 column pairs form one stream; pair
  // i's two ex2 are issued before pair i - lag is packed, summed and (at a quarter's end) stored and
  // published. lag = bits 35-39 (pairs). Measured: no gain (ptxas re-interleaves the stream).
  kOptPipe = 1ull << 34,
  kOptLagShift = 35,
  // kOptPipe + a warp sync every `lag` pairs (a ptxas scheduling fence). Measured: worse.
  kOptPipeSync = 1ull << 40,
  // QK as two N = 64 MMAs (keys 0-63 -> S columns 0-63, keys 64-127 -> 64-127). Each S element is
  // the same eight-step K16 chain. Measured: +325 clk/tile (an N = 64 MMA re-reads the whole Q
  // tile from shared memory: ~1.3x the time per FLOP).
  kOptQkHalves = 1ull << 41,
  // kOptPipe: before pair d = i - lag is packed/summed, p[d] = fma(p[i], z, p[d]) with z an opaque
  // +0 register (p[i] finite >= 0, so a bitwise no-op) to keep `lag` pairs of ex2 in flight.
  // Measured: worse (the lone warp's exp phase is not ex2-latency bound).
  kOptFakeDep = 1ull << 42,
  kOptNoExp = 1ull << 43,    // TIMING ONLY (wrong results): p = x instead of ex2(x) (MUFU-free)
  // Two MMA issuers (two-wave CTAs): warp 8 issues wave 0's MMAs (QK, PV), the idle warp 9 wave
  // 1's. tcgen05.commit tracks the issuing thread's MMAs and the two waves' MMAs touch disjoint
  // TMEM; K/V slots are released per wave as before. Measured: +20-60% (the tensor pipe
  // interleaves the waves' MMAs arbitrarily and the waves stop alternating on MUFU).
  kOptTwoIssuers = 1ull << 44,
  // kOptSplit4 (plain path): quarter q < 3's publish (wait::st, fence, arrive) is deferred until
  // after pair `defer` (bits 46-49) of quarter q + 1. Measured: no gain without a tie (ptxas
  // moves the arrive anyway; see kOptTiePub).
  kOptDeferPub = 1ull << 45,
  kOptDeferShift = 46,
  kOptIssuer9 = 1ull << 50,  // the MMA issuer runs in warp 9 (sub-partition 1); measured: neutral
  kOptMmaPoll = 1ull << 51,  // the MMA issuer polls P barriers with test_wait; measured: +8%
  // ptxas ordering ties. asm volatile orders only memory operations, so ptxas hoists a tile's
  // independent ex2/affine work above the "no rescale" vote arrival and above the P-part arrivals
  // (and the tcgen05.wait::st in front of them): in production A the first P half was announced
  // only after ~105 of the tile's 128 ex2s. A tie makes the exp bias data-dependent on the
  // arrive: x' = fma.rn(-(state & 1), +0, x) with `state` the arrive's returned barrier state, a
  // bitwise identity for every x (-(0|1) * +0 = -0, x + -0 = x) that ptxas cannot fold (an
  // identity mov would be deleted). Every ex2 that uses the tied bias is ordered after the arrival.
  //  kOptTieVote: the flat vote's arrive precedes every ex2 of the tile (measured: worse).
  //  kOptTiePub (plain and kOptReload paths): P part q's publish is placed in the next quarter at
  //  pair `defer` (bits 54-57): the pairs before it overlap the TMEM-store wait, the ones after
  //  it are tied behind the arrival. A production (with kOptSplit96, defer 8): -5.2% per tile.
  //  (kOpt2Cta: the remote arrive returns no state; the tie goes through a local arrive on
  //  seq[w][3], which only kOptSeq uses.)
  kOptTieVote = 1ull << 52,
  kOptTiePub = 1ull << 53,
  kOptTieShift = 54,
  // P announced after 112 and 128 keys (plain path; the last quarter is stored as two 8-column
  // halves), or with kOptSplit96 after 96, 112 and 128 (barriers [0], [2], [3]): one K16 step of
  // PV left after the last P part. Measured: worse than kOptSplit96 alone (2689-2939 clk).
  kOptSplit112 = 1ull << 58,
  // Split QK (two-wave grid kernel, plain softmax path): P moves to S/P columns 64-127 (FA4's
  // tmem_p_offset) and QK(u + 1) is issued as two N = 64 MMAs: keys 0-63 into columns 0-63 as
  // soon as the softmax has loaded S(u) (s_loaded[w]), keys 64-127 after PV(u) has read P.
  // Measured: +480 clk/tile (two N = 64 QKs cost ~1.5x one N = 128 in the tensor pipe).
  kOptQkSplit = 1ull << 59,
  // kOptSplit96 plain path: every P quarter stored as two 8-column halves, the first as soon as
  // its 8 pairs are packed. Measured: worse.
  kOptHalfStore = 1ull << 60,
  kOptTraceSm = 1ull << 61,   // DIAGNOSTIC: kOptTrace's softmax stamps only
  kOptTraceMma = 1ull << 62,  // DIAGNOSTIC: kOptTrace's MMA-issuer stamps only
  // Recipe `hetero_attn_segtree_v1` (RECIPE §2.6; THE RECIPE, not an experiment): segments of
  // Params::seg_tiles KV tiles anchored at key 0. At a segment's first tile the row state is reset
  // (M = -inf, L = 0, that tile is the vote's "first" tile) and the PV is issued accumulate-off;
  // the finished leaf (M, L, O in TMEM) is folded in-CTA by the row's own softmax thread with
  // hetero_segtree.cuh's SegTreeCounter (see SegFold). Production grid kernel (both variants,
  // causal and not) and persistent kernel (variant A, non-causal) only. Cost (B200, Hq32/Hkv8, A):
  // each boundary stores a 64 KiB FP32 node per wave and each merge reads one back; the SM's store
  // path drains ~25 B/clk (microbenchmark), so a boundary costs ~1.5-2 tiles: SEG 2048 is +10-19 %
  // at 16 tiles per segment, SEG 8192 (b1 s16k: one boundary per long row) within noise.
  kOptSeg = 1ull << 63,
};
template <uint64_t OPT> constexpr int regs_softmax() {
  constexpr int sel = (OPT >> kOptRegShift) & 3;
  return sel == 0 ? 224 : sel == 1 ? 208 : sel == 2 ? 192 : 184;
}
template <uint64_t OPT> constexpr int regs_other() { return 504 - 2 * regs_softmax<OPT>(); }
// kOptCorr budgets (4 warps per sub-partition at 512 threads: 2 x softmax + correction + other = 512).
template <uint64_t OPT> constexpr int corr_regs_softmax() { return (OPT & kOptCorrRegs) ? 176 : 192; }
template <uint64_t OPT> constexpr int corr_regs_correction() { return (OPT & kOptCorrRegs) ? 88 : 80; }
template <uint64_t OPT> constexpr int corr_regs_other() {
  return 512 - 2 * corr_regs_softmax<OPT>() - corr_regs_correction<OPT>();
}
static_assert(corr_regs_other<0>() == 48 && corr_regs_other<kOptCorrRegs>() == 72);
template <uint64_t OPT> constexpr int threads_of() { return (OPT & kOptCorr) ? 512 : 384; }
/** First thread of the producer warpgroup (MMA issuer = +0, TMA submitter = +64, publisher = +96). */
template <uint64_t OPT> constexpr int producer_base() { return (OPT & kOptCorr) ? 384 : 256; }

/** Round-2 schedule (production for both variants until round 3; kept as the experiment
 *  baseline): P published every 32 keys, and single-wave CTAs double-buffer S/P with QK two tiles
 *  ahead. */
constexpr uint64_t kScheduleOpt = kOptSplit4 | kOptAhead1;
/** Production schedules (numerically identical to OPT = 0). Variant B (round 3, experiments.inc
 *  config 150) re-reads S per quarter (kOptReload), so it needs no setmaxnreg. Variant A (round 5,
 *  config 468): P in two parts (96 / 128 keys), each publish tied into the next quarter at pair 8
 *  (kOptTiePub), single-wave CTAs QK two tiles ahead; 2625 clk per idle KV tile (round 4: 2768). */
constexpr uint64_t kScheduleA_r4 = kScheduleOpt | kOptFlatVote | kOptSplitLoad | kOptNoMaxnreg;
constexpr uint64_t kScheduleA = kOptAhead1 | kOptFlatVote | kOptSplitLoad | kOptNoMaxnreg |
                                kOptSplit96 | kOptTiePub | (uint64_t(8) << kOptTieShift);
constexpr uint64_t kScheduleB = kOptAhead1 | kOptReload | kOptSplitLoad | kOptFlatVote |
                                kOptSplit3 | kOptNoMaxnreg;

// Exp column sets as a mask over the 64 column PAIRS of a tile (bit p: columns 2p, 2p+1 emulated).
constexpr uint64_t kEmuNone = 0;
/** Recipe variant B: ((c >> 3) & 3) == 1, i.e. pair p with ((p >> 2) & 3) == 1. */
constexpr uint64_t kEmuRecipeB = 0x00F000F000F000F0ull;

__host__ __device__ constexpr bool emu_pair(uint64_t mask, int pair) { return (mask >> pair) & 1; }

/** 8-column-group mask (bit g: columns 8g..8g+7) -> pair mask (pairs 4g..4g+3). */
constexpr uint64_t groups_to_pairs(uint32_t groups) {
  uint64_t m = 0;
  for (int g = 0; g < 16; ++g)
    if ((groups >> g) & 1) m |= 0xFull << (4 * g);
  return m;
}
static_assert(kEmuRecipeB == groups_to_pairs(0x2222), "recipe B = group mask 0x2222");

/** The column set the variant-1 slot runs: the recipe-B set, unless a test build overrides the group
 *  mask with -DHETERO_EMU_MASK (R7b/R9 exp-variant sweep; hetero_softmax.cuh, default 0x2222). The
 *  reference oracle reads the same define, so the predicate check below holds in every build. */
constexpr uint64_t kEmuVariantB = groups_to_pairs(HETERO_EMU_MASK);
static_assert(kEmuVariantB == kEmuRecipeB || HETERO_EMU_MASK != 0x2222, "default build: variant B");
static_assert([] {
  for (int c = 0; c < 128; ++c)
    if (emu_pair(kEmuVariantB, c / 2) != hetero_attn::emulated(c)) return false;
  return true;
}(), "variant-1 pair mask must equal the oracle's predicate");

constexpr int kThreads = 384;
constexpr int kKV = 2;  // KV pipeline stages
constexpr int kKVMax = 4;  // barrier array size (kOpt2Cta: 4 half-tile stages)
template <uint64_t OPT> constexpr int kv_stages() { return (OPT & kOpt2Cta) ? 4 : kKV; }
constexpr int kRegsSoftmax = 224, kRegsOther = 56;  // 2 x 208 + 88 = 504 = 3 x 168

struct Params {
  int B, Sq, Sk, Hq, Hkv;
  int m_blocks;        // CTAs per (batch, kv head)
  float scale_log2;
  __nv_bfloat16* out;  // [B, Sq, Hq, 128] contiguous
  float* lse;          // [B, Hq, Sq] contiguous
  unsigned long long* prof;  // kOptProfile only: 16 counters per CTA
  int no_multicast;  // kOptPair diagnostic: keep the pair protocol but load K/V tiles per CTA
                     // (kOptTrace experiments: the traced warp of each wave)
  // kOptSeg only: SEG / 128, backing slots per (SM, wave), and the backing workspace
  // [%nsmid][wave 2][seg_depth][feature quad 32][row 128][4] FP32 (see SegFold).
  int seg_tiles;
  int seg_depth;
  float4* seg_ws;
  // DIAGNOSTIC (ext.cu set_cta_trace; null in production): 16 slots per work item, %globaltimer
  // ns: 0 start, 1 end, 2 smid, 3 tiles, 4 Q0+K0 landed (issuer), 8 issuer done, wave w (5 w ahead):
  // 5 softmax done, 6 output ready, 7 epilogue done (grid kernel, v1 path).
  unsigned long long* cta_trace = nullptr;
};
__device__ __forceinline__ unsigned long long global_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(t));
  return t;
}

// ------------------------------------------------------------------------------------ PTX helpers
struct FloatPair { float lo, hi; };

__device__ __forceinline__ FloatPair add_pair_ftz(FloatPair a, FloatPair b) {
  FloatPair c;
  asm("{ .reg .b64 x,y,z; mov.b64 x,{%2,%3}; mov.b64 y,{%4,%5}; "
      "add.rn.ftz.f32x2 z,x,y; mov.b64 {%0,%1},z; }"
      : "=f"(c.lo), "=f"(c.hi) : "f"(a.lo), "f"(a.hi), "f"(b.lo), "f"(b.hi));
  return c;
}
/** x = fma.rn.ftz(s, scale, bias) on a pair (RECIPE §2.3 step 4). */
__device__ __forceinline__ FloatPair affine_pair(float lo, float hi, float scale, float bias) {
  FloatPair c;
  asm("{ .reg .b64 x,y,z,w; mov.b64 x,{%2,%3}; mov.b64 y,{%4,%4}; "
      "mov.b64 z,{%5,%5}; fma.rn.ftz.f32x2 w,x,y,z; mov.b64 {%0,%1},w; }"
      : "=f"(c.lo), "=f"(c.hi) : "f"(lo), "f"(hi), "f"(scale), "f"(bias));
  return c;
}
/** O rescale / epilogue multiply: mul.rn.f32x2, non-FTZ (recipe) or FTZ (experiment). */
template <bool FTZ>
__device__ __forceinline__ void multiply_pair(float& lo, float& hi, float alpha) {
  if constexpr (FTZ)
    asm("{ .reg .b64 a,b,c; mov.b64 a,{%2,%3}; mov.b64 b,{%4,%4}; "
        "mul.rn.ftz.f32x2 c,a,b; mov.b64 {%0,%1},c; }"
        : "=f"(lo), "=f"(hi) : "f"(lo), "f"(hi), "f"(alpha));
  else
    asm("{ .reg .b64 a,b,c; mov.b64 a,{%2,%3}; mov.b64 b,{%4,%4}; "
        "mul.rn.f32x2 c,a,b; mov.b64 {%0,%1},c; }"
        : "=f"(lo), "=f"(hi) : "f"(lo), "f"(hi), "f"(alpha));
}

__device__ __forceinline__ FloatPair fma_pair(FloatPair a, FloatPair b, float c) {
  FloatPair out;
  asm("{ .reg .b64 x,y,z,w; mov.b64 x,{%2,%3}; mov.b64 y,{%4,%5}; mov.b64 z,{%6,%6}; "
      "fma.rn.ftz.f32x2 w,x,y,z; mov.b64 {%0,%1},w; }"
      : "=f"(out.lo), "=f"(out.hi)
      : "f"(a.lo), "f"(a.hi), "f"(b.lo), "f"(b.hi), "f"(c));
  return out;
}
template <uint64_t OPT> __device__ __forceinline__ FloatPair exp_pair(FloatPair x);
/** c + a * z (fma.rn.ftz.f32x2), z broadcast. */
__device__ __forceinline__ FloatPair add_product_pair(FloatPair c, FloatPair a, float z) {
  FloatPair out;
  asm("{ .reg .b64 x,y,z,w; mov.b64 x,{%2,%3}; mov.b64 y,{%4,%4}; mov.b64 z,{%5,%6}; "
      "fma.rn.ftz.f32x2 w,x,y,z; mov.b64 {%0,%1},w; }"
      : "=f"(out.lo), "=f"(out.hi) : "f"(a.lo), "f"(a.hi), "f"(z), "f"(c.lo), "f"(c.hi));
  return out;
}
__device__ __forceinline__ FloatPair add_down_pair(FloatPair a, float c) {
  FloatPair out;
  asm("{ .reg .b64 x,y,z; mov.b64 x,{%2,%3}; mov.b64 y,{%4,%4}; "
      "add.rm.ftz.f32x2 z,x,y; mov.b64 {%0,%1},z; }"
      : "=f"(out.lo), "=f"(out.hi) : "f"(a.lo), "f"(a.hi), "f"(c));
  return out;
}
__device__ __forceinline__ FloatPair sub_pair(FloatPair a, FloatPair b) {
  FloatPair out;
  asm("{ .reg .b64 x,y,z; mov.b64 x,{%2,%3}; mov.b64 y,{%4,%5}; "
      "sub.rn.ftz.f32x2 z,x,y; mov.b64 {%0,%1},z; }"
      : "=f"(out.lo), "=f"(out.hi) : "f"(a.lo), "f"(a.hi), "f"(b.lo), "f"(b.hi));
  return out;
}
__device__ __forceinline__ FloatPair sub_bcast_pair(FloatPair a, float c) {
  FloatPair out;
  asm("{ .reg .b64 x,y,z; mov.b64 x,{%2,%3}; mov.b64 y,{%4,%4}; "
      "sub.rn.ftz.f32x2 z,x,y; mov.b64 {%0,%1},z; }"
      : "=f"(out.lo), "=f"(out.hi) : "f"(a.lo), "f"(a.hi), "f"(c));
  return out;
}
__device__ __forceinline__ float combine_exponent(float rounded, float fraction) {
  float out;
  asm("{ .reg .b32 a,b,c; mov.b32 a,%1; mov.b32 b,%2; shl.b32 c,a,23;"
      " add.s32 c,c,b; mov.b32 %0,c; }"
      : "=f"(out) : "f"(rounded), "f"(fraction));
  return out;
}
/** RECIPE §2.3 poly_exp2 on a pair: element-wise identical to hetero_attn::poly_exp2. */
__device__ __forceinline__ FloatPair poly_exp2_pair(float lo, float hi) {
  constexpr float magic = 12582912.0f;
  const FloatPair clamped = {max_f32(lo, -127.0f), max_f32(hi, -127.0f)};
  const FloatPair rounded = add_down_pair(clamped, magic);
  const FloatPair fraction = sub_pair(clamped, sub_bcast_pair(rounded, magic));
  FloatPair value = {0.077119089663028717041015625f, 0.077119089663028717041015625f};
  value = fma_pair(value, fraction, 0.227564394474029541015625f);
  value = fma_pair(value, fraction, 0.695146143436431884765625f);
  value = fma_pair(value, fraction, 1.0f);
  return {combine_exponent(rounded.lo, value.lo), combine_exponent(rounded.hi, value.hi)};
}

/** §2.3 step 5A on a pair (kOptNoExp: identity, diagnostic). */
template <uint64_t OPT> __device__ __forceinline__ FloatPair exp_pair(FloatPair x) {
  if constexpr (OPT & kOptNoExp) return x;
  else return FloatPair{ex2(x.lo), ex2(x.hi)};
}

__device__ __forceinline__ uint32_t shared_address(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

/** UMMA shared descriptor: 128B swizzle, 1024 B eight-row stride (FA4's HD128 descriptor). */
__device__ __forceinline__ uint64_t descriptor(const void* p, bool mn) {
  // Start address is a 14-bit field (address bits 4..17). In a cluster launch the shared::cta
  // address of a CTA with nonzero rank carries high bits that must not spill into the LBO field.
  return uint64_t((shared_address(p) >> 4) & 0x3FFFu) | (uint64_t(mn ? 1024 : 1) << 16) |
         (uint64_t(64) << 32) | (uint64_t(1) << 46) | (uint64_t(2) << 61);
}

__device__ __forceinline__ void wait(uint64_t* barrier, int phase) {
  asm volatile("{ .reg .pred p; WAIT: mbarrier.try_wait.parity.shared::cta.b64 "
               "p,[%0],%1,10000000; @!p bra WAIT; }"
               :: "r"(shared_address(barrier)), "r"(phase) : "memory");
}
// ---- kOptCorr correction-loop primitives on precomputed 32-bit shared addresses (the loop runs
// on the softmax's sub-partitions, which are issue-bound: every instruction here costs a cycle).
__device__ __forceinline__ void wait_at(uint32_t address, uint32_t phase) {
  asm volatile("{ .reg .pred p; WAIT: mbarrier.try_wait.parity.shared::cta.b64 "
               "p,[%0],%1,10000000; @!p bra WAIT; }" :: "r"(address), "r"(phase) : "memory");
}
__device__ __forceinline__ float load_shared_f32(uint32_t address) {
  float v;
  asm volatile("ld.shared.f32 %0,[%1];" : "=f"(v) : "r"(address) : "memory");
  return v;
}
/** One elected lane arrives (relaxed) on a barrier of this CTA (`cluster` false) or, given a
 *  shared::cluster address, of the leader CTA. */
template <bool CLUSTER>
__device__ __forceinline__ void arrive_warp_at(uint32_t address) {
  if constexpr (CLUSTER)
    asm volatile("{ .reg .pred e; elect.sync _|e,0xffffffff; "
                 "@e mbarrier.arrive.shared::cluster.b64 _,[%0]; }" :: "r"(address) : "memory");
  else
    asm volatile("{ .reg .pred e; elect.sync _|e,0xffffffff; "
                 "@e mbarrier.arrive.relaxed.cta.shared::cta.b64 _,[%0]; }"
                 :: "r"(address) : "memory");
}
template <uint64_t OPT>
__device__ __forceinline__ void wait_opt(uint64_t* barrier, int phase) {
  if constexpr (OPT & kOptSpin) {
    asm volatile("{ .reg .pred p; WAIT: mbarrier.try_wait.parity.shared::cta.b64 "
                 "p,[%0],%1; @!p bra WAIT; }"
                 :: "r"(shared_address(barrier)), "r"(phase) : "memory");
  } else {
    wait(barrier, phase);
  }
}
/** MMA issuer's wait for P parts (kOptMmaPoll: test_wait spin, never suspends). */
template <uint64_t OPT>
__device__ __forceinline__ void wait_issuer(uint64_t* barrier, int phase) {
  if constexpr (OPT & kOptMmaPoll) {
    asm volatile("{ .reg .pred p; WAIT: mbarrier.test_wait.parity.shared::cta.b64 "
                 "p,[%0],%1; @!p bra WAIT; }"
                 :: "r"(shared_address(barrier)), "r"(phase) : "memory");
  } else {
    wait_opt<OPT>(barrier, phase);
  }
}
__device__ __forceinline__ void arrive_local(uint64_t* barrier) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _,[%0];"
               :: "r"(shared_address(barrier)) : "memory");
}
__device__ __forceinline__ void arrive_warp_local(uint64_t* barrier) {
  asm volatile("{ .reg .pred e; elect.sync _|e,0xffffffff; "
               "@e mbarrier.arrive.relaxed.cta.shared::cta.b64 _,[%0]; }"
               :: "r"(shared_address(barrier)) : "memory");
}
/** R8 wave-0 tail skip (causal, persistent kernel): the P arrivals of a tile the wave does not run
 *  (production kOptSplit96 schedule: barrier [0] gets the vote and P part 0, [1] P part 1, per
 *  warp), so the barriers' phases stay in step with the update index. The caller first waits for
 *  the previous tile's PV (see there). */
__device__ __forceinline__ void skip_tile_arrivals(uint64_t* prob) {
  arrive_warp_local(&prob[0]);
  arrive_warp_local(&prob[0]);
  arrive_warp_local(&prob[1]);
}
/** The wave-0 tail skip applies to G = 1 (where wave 0's 128 tokens always end one KV tile before
 *  wave 1's when Sq = Sk; for G > 1 it needs Sk - Sq % 128 != 0 and is left out so the G > 1 kernels
 *  keep their R7 code) and these schedules (production A shape, no pairing/roles). */
template <int G, uint64_t OPT> constexpr bool skip_wave0_ok() {
  return G == 1 && (OPT & kOptSplit96) && !(OPT & (kOptSplit112 | kOptSplit3 | kOptSplit4 | kOptQkSplit |
                                         kOptDescending | kOptTwoIssuers | kOptPair | kOpt2Cta |
                                         kOptCorr | kOptLateArrive | kOptSeq | kOptTrace |
                                         kOptTraceMma | kOptTraceSm));
}

/** rescale = not_first && any(not_keep) over the warp; if !rescale, one elected lane arrives. */
__device__ __forceinline__ bool vote_and_arrive(uint64_t* barrier, bool not_keep, bool not_first) {
  uint32_t r;
  asm volatile("{ .reg .pred k, f, a, e, n; setp.ne.b32 k,%1,0; setp.ne.b32 f,%2,0;\n\t"
               "vote.sync.any.pred a,k,0xffffffff; and.pred a,a,f;\n\t"
               "elect.sync _|e,0xffffffff; not.pred n,a; and.pred e,e,n;\n\t"
               "@e mbarrier.arrive.relaxed.cta.shared::cta.b64 _,[%3];\n\t"
               "selp.u32 %0,1,0,a; }"
               : "=r"(r) : "r"(uint32_t(not_keep)), "r"(uint32_t(not_first)),
                 "r"(shared_address(barrier)) : "memory");
  return r != 0;
}
/** kOptCorr stats handoff: one elected lane arrives with RELEASE semantics (after __syncwarp, so
 *  the whole warp's shared-memory stats are covered); returns x through the asm so nothing that
 *  consumes the result can be scheduled above the arrive. */
__device__ __forceinline__ float arrive_warp_release_tied(uint64_t* barrier, float x) {
  float y;
  asm volatile("{ .reg .pred e; elect.sync _|e,0xffffffff; "
               "@e mbarrier.arrive.release.cta.shared::cta.b64 _,[%1]; mov.b32 %0,%2; }"
               : "=f"(y) : "r"(shared_address(barrier)), "f"(x) : "memory");
  return y;
}
__device__ __forceinline__ void arrive_warp_release(uint64_t* barrier) {
  asm volatile("{ .reg .pred e; elect.sync _|e,0xffffffff; "
               "@e mbarrier.arrive.release.cta.shared::cta.b64 _,[%0]; }"
               :: "r"(shared_address(barrier)) : "memory");
}
__device__ __forceinline__ void commit_one(uint64_t* barrier) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :: "r"(shared_address(barrier)) : "memory");
}
/** Completion of this thread's prior tcgen05 ops arrives once on the barrier (same shared
 *  offset) in every cluster CTA of `mask`. */
__device__ __forceinline__ void commit_multicast(uint64_t* barrier, uint16_t mask) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster"
               ".b64 [%0],%1;" :: "r"(shared_address(barrier)), "h"(mask) : "memory");
}
// ---- kOpt2Cta helpers
/** shared::cluster address of the same shared variable in the rank-0 (MMA leader) CTA. */
__device__ __forceinline__ uint32_t leader_address(const void* p) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0,%1,0;" : "=r"(r) : "r"(shared_address(p)));
  return r;
}
__device__ __forceinline__ void arrive_warp_leader(uint64_t* barrier) {
  asm volatile("{ .reg .pred e; elect.sync _|e,0xffffffff; "
               "@e mbarrier.arrive.shared::cluster.b64 _,[%0]; }"
               :: "r"(leader_address(barrier)) : "memory");
}
__device__ __forceinline__ bool vote_and_arrive_leader(uint64_t* barrier, bool not_keep,
                                                       bool not_first) {
  uint32_t r;
  asm volatile("{ .reg .pred k, f, a, e, n; setp.ne.b32 k,%1,0; setp.ne.b32 f,%2,0;\n\t"
               "vote.sync.any.pred a,k,0xffffffff; and.pred a,a,f;\n\t"
               "elect.sync _|e,0xffffffff; not.pred n,a; and.pred e,e,n;\n\t"
               "@e mbarrier.arrive.shared::cluster.b64 _,[%3];\n\t"
               "selp.u32 %0,1,0,a; }"
               : "=r"(r) : "r"(uint32_t(not_keep)), "r"(uint32_t(not_first)),
                 "r"(leader_address(barrier)) : "memory");
  return r != 0;
}
// kOptTie*: x' = fma.rn(-(state & 1), +0, x) where `state` is the arrive's returned barrier state
// (undefined but integer in non-elected lanes). -(0 or 1) * +0 = -0 and x + (-0) = x for every x
// including +-0, so x' == x bitwise; ptxas cannot fold it (it does not know the state), so every
// consumer of x' is ordered after the arrive. (An identity mov is not enough: ptxas deletes it.)
#define HETERO_TIE_TAIL                                                                     \
  "cvt.u32.u64 lo, st; and.b32 lo, lo, 1; cvt.rn.f32.u32 g, lo; neg.f32 g, g;\n\t"         \
  "fma.rn.f32 %1, g, 0f00000000, %5; }"
/** vote_and_arrive (local barrier) that also returns `x` tied to the arrive (kOptTieVote). */
__device__ __forceinline__ bool vote_and_arrive_tied(uint64_t* barrier, bool not_keep, bool not_first,
                                                     float& x) {
  uint32_t r;
  asm volatile("{ .reg .pred k, f, a, e, n; .reg .b64 st; .reg .b32 lo; .reg .f32 g;\n\t"
               "setp.ne.b32 k,%2,0; setp.ne.b32 f,%3,0;\n\t"
               "vote.sync.any.pred a,k,0xffffffff; and.pred a,a,f;\n\t"
               "elect.sync _|e,0xffffffff; not.pred n,a; and.pred e,e,n; mov.b64 st,0;\n\t"
               "@e mbarrier.arrive.relaxed.cta.shared::cta.b64 st,[%4];\n\t"
               "selp.u32 %0,1,0,a;\n\t" HETERO_TIE_TAIL
               : "=r"(r), "=f"(x) : "r"(uint32_t(not_keep)), "r"(uint32_t(not_first)),
                 "r"(shared_address(barrier)), "f"(x) : "memory");
  return r != 0;
}
/** One elected lane arrives (relaxed, local barrier); returns `x` tied to the arrive. */
__device__ __forceinline__ float arrive_warp_tied(uint64_t* barrier, float x) {
  float y;
  uint32_t dummy = 0;
  asm volatile("{ .reg .pred e; .reg .b64 st; .reg .b32 lo; .reg .f32 g;\n\t"
               "elect.sync _|e,0xffffffff; mov.b64 st,0; mov.b32 %0,%2;\n\t"
               "@e mbarrier.arrive.relaxed.cta.shared::cta.b64 st,[%4];\n\t" HETERO_TIE_TAIL
               : "+r"(dummy), "=f"(y) : "r"(dummy), "r"(0), "r"(shared_address(barrier)), "f"(x)
               : "memory");
  return y;
}
/** Completion of the leader's prior cta_group::2 MMAs arrives on the barrier in both CTAs. */
__device__ __forceinline__ void commit_pair(uint64_t* barrier) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster"
               ".b64 [%0],%1;" :: "r"(shared_address(barrier)), "h"(uint16_t(3)) : "memory");
}
/** TMA tile into this CTA's shared memory, completion signalled on the leader's barrier. */
__device__ __forceinline__ void load_tile_pair(const CUtensorMap& map, uint16_t* target,
                                               uint64_t* barrier, int feature_chunk, int head,
                                               int token, int batch) {
  asm volatile("cp.async.bulk.tensor.5d.cta_group::2.shared::cluster.global.mbarrier::complete_tx"
               "::bytes [%0],[%1,{%2,%3,%4,%5,%6}],[%7];"
               :: "r"(shared_address(target)), "l"(reinterpret_cast<uint64_t>(&map)),
                  "r"(0), "r"(feature_chunk), "r"(head), "r"(token), "r"(batch),
                  "r"(leader_address(barrier)) : "memory");
}

__device__ __forceinline__ void init_barrier(uint64_t* barrier, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"
               :: "r"(shared_address(barrier)), "r"(count));
}
__device__ __forceinline__ void expect_tx(uint64_t* barrier, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"
               :: "r"(shared_address(barrier)), "r"(bytes) : "memory");
}

/** One K16 PV step: B (V) descriptor offset in 16 B units, A (P) TMEM column offset. */
#define HPV_STEP_CG(cg, bo, ao, pred)                                                \
  "add.u64 b,%2," #bo ";\n"                                                          \
  "add.s32 a,%1," #ao ";\n"                                                          \
  "tcgen05.mma.cta_group::" #cg ".kind::f16 [%0],[a],b,%3," #pred ";\n"

#define HPV_BLOCK_CG(name, steps)                                                    \
__device__ __forceinline__ void name(uint32_t dst, uint32_t a, uint64_t b,           \
                                     uint32_t instruction, bool accumulate) {        \
  asm volatile("{ .reg .b64 b; .reg .b32 a; .reg .pred p,q,leader;\n"                \
               "elect.sync _|leader,1; @!leader bra PVDONE;\n"                       \
               "setp.ne.b32 p,%4,0;\n"                                               \
               "setp.ne.b32 q,1,0;\n" steps "PVDONE: }\n"                            \
               :: "r"(dst), "r"(a), "l"(b), "r"(instruction),                        \
                  "r"(int(accumulate)) : "memory");                                  \
}
// Ascending K16 chain over the tile's keys (RECIPE §2.3 step 9); the first step carries the
// accumulate flag (off at a row's first tile). Suffix _2: the cta_group::2 form (kOpt2Cta).
#define HPV_DEFINE(cg, sfx)                                                                       \
HPV_BLOCK_CG(pv_keys_0_63##sfx, HPV_STEP_CG(cg, 0, 0, p) HPV_STEP_CG(cg, 128, 8, q)               \
             HPV_STEP_CG(cg, 256, 16, q) HPV_STEP_CG(cg, 384, 24, q))                             \
HPV_BLOCK_CG(pv_keys_64_127##sfx, HPV_STEP_CG(cg, 512, 32, q) HPV_STEP_CG(cg, 640, 40, q)         \
             HPV_STEP_CG(cg, 768, 48, q) HPV_STEP_CG(cg, 896, 56, q))                             \
HPV_BLOCK_CG(pv_keys_0_95##sfx, HPV_STEP_CG(cg, 0, 0, p) HPV_STEP_CG(cg, 128, 8, q)               \
             HPV_STEP_CG(cg, 256, 16, q) HPV_STEP_CG(cg, 384, 24, q)                              \
             HPV_STEP_CG(cg, 512, 32, q) HPV_STEP_CG(cg, 640, 40, q))                             \
HPV_BLOCK_CG(pv_keys_96_127##sfx, HPV_STEP_CG(cg, 768, 48, q) HPV_STEP_CG(cg, 896, 56, q))        \
HPV_BLOCK_CG(pv_keys_0_31##sfx, HPV_STEP_CG(cg, 0, 0, p) HPV_STEP_CG(cg, 128, 8, q))              \
HPV_BLOCK_CG(pv_keys_32_63##sfx, HPV_STEP_CG(cg, 256, 16, q) HPV_STEP_CG(cg, 384, 24, q))         \
HPV_BLOCK_CG(pv_keys_64_95##sfx, HPV_STEP_CG(cg, 512, 32, q) HPV_STEP_CG(cg, 640, 40, q))  \
HPV_BLOCK_CG(pv_keys_0_111##sfx, HPV_STEP_CG(cg, 0, 0, p) HPV_STEP_CG(cg, 128, 8, q)              \
             HPV_STEP_CG(cg, 256, 16, q) HPV_STEP_CG(cg, 384, 24, q)                              \
             HPV_STEP_CG(cg, 512, 32, q) HPV_STEP_CG(cg, 640, 40, q) HPV_STEP_CG(cg, 768, 48, q)) \
HPV_BLOCK_CG(pv_keys_96_111##sfx, HPV_STEP_CG(cg, 768, 48, q))                                    \
HPV_BLOCK_CG(pv_keys_112_127##sfx, HPV_STEP_CG(cg, 896, 56, q))
HPV_DEFINE(1, )
HPV_DEFINE(2, _2)

/** QK: eight K16 updates ascending over the 128 features, first with accumulate off (§2.3 step 1).
 *  `kc` = descriptor offset (16 B units) of K's second 64-feature chunk: 1024 for a 128-key K
 *  tile, 512 for the 64-key half tile of kOpt2Cta. */
#define QK_DEFINE(name, cg, kc)                                                           \
__device__ __forceinline__ void name(uint32_t dst, uint64_t q, uint64_t k,                \
                                     uint32_t instruction) {                              \
  asm volatile(                                                                           \
    "{ .reg .b64 a,b; .reg .pred p,leader; elect.sync _|leader,1; @!leader bra DONE;\n"   \
    "setp.ne.b32 p,0,0;\n"                                                                \
    "add.u64 a,%1,0;\n" "add.u64 b,%2,0;\n"                                               \
    "tcgen05.mma.cta_group::" #cg ".kind::f16 [%0],a,b,%3,p;\n"                           \
    "setp.ne.b32 p,1,0;\n"                                                                \
    "add.u64 a,%1,2;\n" "add.u64 b,%2,2;\n"                                               \
    "tcgen05.mma.cta_group::" #cg ".kind::f16 [%0],a,b,%3,p;\n"                           \
    "add.u64 a,%1,4;\n" "add.u64 b,%2,4;\n"                                               \
    "tcgen05.mma.cta_group::" #cg ".kind::f16 [%0],a,b,%3,p;\n"                           \
    "add.u64 a,%1,6;\n" "add.u64 b,%2,6;\n"                                               \
    "tcgen05.mma.cta_group::" #cg ".kind::f16 [%0],a,b,%3,p;\n"                           \
    "add.u64 a,%1,1024;\n" "add.u64 b,%2," #kc ";\n"                                      \
    "tcgen05.mma.cta_group::" #cg ".kind::f16 [%0],a,b,%3,p;\n"                           \
    "add.u64 a,%1,1026;\n" "add.u64 b,%2," #kc "+2;\n"                                    \
    "tcgen05.mma.cta_group::" #cg ".kind::f16 [%0],a,b,%3,p;\n"                           \
    "add.u64 a,%1,1028;\n" "add.u64 b,%2," #kc "+4;\n"                                    \
    "tcgen05.mma.cta_group::" #cg ".kind::f16 [%0],a,b,%3,p;\n"                           \
    "add.u64 a,%1,1030;\n" "add.u64 b,%2," #kc "+6;\n"                                    \
    "tcgen05.mma.cta_group::" #cg ".kind::f16 [%0],a,b,%3,p;\n"                           \
    "DONE: }\n"                                                                           \
    :: "r"(dst), "l"(q), "l"(k), "r"(instruction) : "memory");                            \
}
QK_DEFINE(qk_sequence128, 1, 1024)
QK_DEFINE(qk_sequence128_2, 2, 512)

/** Instruction descriptor with the N field (bits 17-22, N / 8) replaced. */
__host__ __device__ constexpr uint32_t with_n(uint32_t instruction, uint32_t n) {
  return (instruction & ~(0x3Fu << 17)) | ((n / 8) << 17);
}
/** QK of a 128-key tile into S columns [dst, dst + 128): one N = 128 MMA chain, or (kOptQkHalves)
 *  keys 0-63 then 64-127 as N = 64 chains (K rows 64.. start 8 KB = 512 x 16 B into each chunk). */
template <uint64_t OPT>
__device__ __forceinline__ void qk_tile(uint32_t dst, uint64_t q, uint64_t k, uint32_t instruction) {
  if constexpr (OPT & kOptQkHalves) {
    qk_sequence128(dst, q, k, with_n(instruction, 64));
    qk_sequence128(dst + 64, q, k + 512, with_n(instruction, 64));
  } else {
    qk_sequence128(dst, q, k, instruction);
  }
}

__device__ __forceinline__ void store16_bits(uint32_t address, const uint32_t* v) {
  address += (((threadIdx.x / 32) % 4) * 32) << 16;
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 "
               "[%0],{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
               :: "r"(address),"r"(v[0]),"r"(v[1]),"r"(v[2]),"r"(v[3]),
                  "r"(v[4]),"r"(v[5]),"r"(v[6]),"r"(v[7]),
                  "r"(v[8]),"r"(v[9]),"r"(v[10]),"r"(v[11]),
                  "r"(v[12]),"r"(v[13]),"r"(v[14]),"r"(v[15]) : "memory");
}
__device__ __forceinline__ void store8_bits(uint32_t address, const uint32_t* v) {
  address += (((threadIdx.x / 32) % 4) * 32) << 16;
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};"
               :: "r"(address),"r"(v[0]),"r"(v[1]),"r"(v[2]),"r"(v[3]),
                  "r"(v[4]),"r"(v[5]),"r"(v[6]),"r"(v[7]) : "memory");
}
__device__ __forceinline__ void store16(uint32_t address, const float (&v)[16]) {
  address += (((threadIdx.x / 32) % 4) * 32) << 16;
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 "
               "[%0],{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
               :: "r"(address),"f"(v[0]),"f"(v[1]),"f"(v[2]),"f"(v[3]),
                  "f"(v[4]),"f"(v[5]),"f"(v[6]),"f"(v[7]),
                  "f"(v[8]),"f"(v[9]),"f"(v[10]),"f"(v[11]),
                  "f"(v[12]),"f"(v[13]),"f"(v[14]),"f"(v[15]) : "memory");
}
__device__ __forceinline__ void load32(uint32_t address, float (&v)[32]) {
  address += (((threadIdx.x / 32) % 4) * 32) << 16;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},[%32];"
               : "=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),"=f"(v[4]),"=f"(v[5]),"=f"(v[6]),"=f"(v[7]),"=f"(v[8]),"=f"(v[9]),"=f"(v[10]),"=f"(v[11]),"=f"(v[12]),"=f"(v[13]),"=f"(v[14]),"=f"(v[15]),"=f"(v[16]),"=f"(v[17]),"=f"(v[18]),"=f"(v[19]),"=f"(v[20]),"=f"(v[21]),"=f"(v[22]),"=f"(v[23]),"=f"(v[24]),"=f"(v[25]),"=f"(v[26]),"=f"(v[27]),"=f"(v[28]),"=f"(v[29]),"=f"(v[30]),"=f"(v[31])
               : "r"(address) : "memory");
}
__device__ __forceinline__ void load16(uint32_t address, float (&v)[16]) {
  address += (((threadIdx.x / 32) % 4) * 32) << 16;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},[%16];"
               : "=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),
                 "=f"(v[4]),"=f"(v[5]),"=f"(v[6]),"=f"(v[7]),
                 "=f"(v[8]),"=f"(v[9]),"=f"(v[10]),"=f"(v[11]),
                 "=f"(v[12]),"=f"(v[13]),"=f"(v[14]),"=f"(v[15])
               : "r"(address) : "memory");
}

/** Five-dimensional TMA tile: (feature 64, feature chunk, head, token, batch). */
__device__ __forceinline__ void load_tile(const CUtensorMap& map, uint16_t* target,
                                          uint64_t* barrier, int feature_chunk,
                                          int head, int token, int batch) {
  asm volatile("cp.async.bulk.tensor.5d.shared::cta.global.mbarrier::complete_tx::bytes "
               "[%0],[%1,{%2,%3,%4,%5,%6}],[%7];"
               :: "r"(shared_address(target)), "l"(reinterpret_cast<uint64_t>(&map)),
                  "r"(0), "r"(feature_chunk), "r"(head), "r"(token), "r"(batch),
                  "r"(shared_address(barrier)) : "memory");
}

/** Same tile, multicast to the CTAs in `mask` (same shared offsets in every destination CTA). */
__device__ __forceinline__ void load_tile_multicast(const CUtensorMap& map, uint16_t* target,
                                                    uint64_t* barrier, int feature_chunk,
                                                    int head, int token, int batch, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes"
               ".multicast::cluster [%0],[%1,{%2,%3,%4,%5,%6}],[%7],%8;"
               :: "r"(shared_address(target)), "l"(reinterpret_cast<uint64_t>(&map)),
                  "r"(0), "r"(feature_chunk), "r"(head), "r"(token), "r"(batch),
                  "r"(shared_address(barrier)), "h"(mask) : "memory");
}
__device__ __forceinline__ void wait_cluster(uint64_t* barrier, int phase) {
  asm volatile("{ .reg .pred p; WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
               "p,[%0],%1,10000000; @!p bra WAIT; }"
               :: "r"(shared_address(barrier)), "r"(phase) : "memory");
}
__device__ __forceinline__ void synchronize_cluster() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;"
               ::: "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0,%%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ void synchronize_cta() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

/** RECIPE §2.3 step 8: O *= alpha over the 128 FP32 columns in TMEM (non-FTZ unless OPT). */
template <bool FTZ>
__device__ __forceinline__ void correction128(uint32_t base, float alpha) {
  #pragma unroll
  for (int chunk = 0; chunk < 4; ++chunk) {
    float values[32];
    load32(base + chunk * 32, values);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    #pragma unroll
    for (int j = 0; j < 32; j += 2) multiply_pair<FTZ>(values[j], values[j + 1], alpha);
    store16(base + chunk * 32, *reinterpret_cast<float(*)[16]>(values));
    store16(base + chunk * 32 + 16, *reinterpret_cast<float(*)[16]>(values + 16));
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}


// ------------------------------------------------------------- hetero_attn_segtree_v1 (kOptSeg)
/**
 * In-CTA fold of recipe `hetero_attn_segtree_v1` (RECIPE §2.6), one per softmax thread = one row.
 * The tree is hetero_segtree.cuh's SegTreeCounter over SegNode handles {M, L, slot}: a pending
 * node's O lives in a BACKING slot of the row (slot index = its stack position); the newest leaf's
 * O is the wave's TMEM accumulator. Every merge the counter performs has the newest node (the
 * "chain": the leaf, or what has been merged into it) as its RIGHT operand, so the counter's merge
 * functor evaluates the scalar part at once (merge_scales, merge_l) and records (left slot, sa, sb);
 * the O part is replayed per column chunk afterwards: chain = TMEM chunk (or the slot holding it),
 * then chain = merge_o(left slot chunk, chain, s) per record in order -- per element exactly the
 * operations, operands and order of the counter's own merge(a, b). A push at a segment boundary
 * materializes the chain into its stack position's slot; the final fold feeds the epilogue.
 * Backing slots: [%smid][wave][slot] 64 KiB each, laid out [feature quad][row][4] so a warp's 32
 * lanes touch 512 contiguous bytes; row-private, so no fence and no barrier (only the row's own
 * thread reads a slot, and a slot is always written before it is read within a CTA's lifetime).
 * One CTA per SM (192 KiB of shared memory), so %smid makes a slot exclusive among all resident
 * CTAs of every launch. Where a node lives is execution, not numerics (§2.6.5).
 */
struct SegNode { float M, L; int slot; };  // slot -1: the chain (not materialized)
constexpr int kSegMaxDepth = 16;            // n_r < 2^16 segments per row
constexpr int kSegSlotQuads = 32 * 128;     // float4 per backing slot (128 features x 128 rows)

__device__ __forceinline__ uint32_t sm_id() {
  uint32_t r;
  asm volatile("mov.u32 %0,%%smid;" : "=r"(r));
  return r;
}

struct SegFold {
  SegTreeCounter<SegNode, kSegMaxDepth> ctr;
  int nrec;  // merges recorded for the pending O replay
  int src;   // chain source: -1 = the TMEM accumulator, else a backing slot
  int rslot[kSegMaxDepth];
  float rsa[kSegMaxDepth], rsb[kSegMaxDepth];
  float4* row_base;  // backing slot 0, feature quad 0, this row

  __device__ __forceinline__ void init(float4* base) {
    ctr.init();
    nrec = 0;
    src = -1;
    row_base = base;
  }
  __device__ __forceinline__ float4* slot_at(int s, int col) const {
    return row_base + s * kSegSlotQuads + (col >> 2) * 128;
  }
  __device__ __forceinline__ auto recorder(float scale_log2) {
    return [this, scale_log2](SegNode& a, const SegNode& b) {
      const MergeScales s = merge_scales(a.M, b.M, scale_log2);  // §2.6.3
      rslot[nrec] = a.slot;
      rsa[nrec] = s.sa;
      rsb[nrec] = s.sb;
      ++nrec;
      a.L = merge_l(a.L, b.L, s);
      a.M = s.M;
      a.slot = -1;  // the result is the (unmaterialized) chain
    };
  }
  /** Push the leaf (M, L, O = TMEM accumulator), ascending segment order: scalar part + records. */
  __device__ __forceinline__ void push_leaf(float M, float L, float scale_log2) {
    nrec = 0;
    src = -1;
    ctr.push(SegNode{M, L, -1}, recorder(scale_log2));
  }
  /** After push_leaf at a boundary: the chain's slot (its stack position). */
  __device__ __forceinline__ int materialize() {
    const int d = ctr.top - 1;
    ctr.stk[d].slot = d;
    return d;
  }
  /** Root (count() >= 1). `pushed`: push_leaf ran for the TMEM leaf; otherwise the top node is
   *  materialized in its slot and becomes the chain source. */
  __device__ __forceinline__ SegNode finish(bool pushed, float scale_log2) {
    if (!pushed) {
      nrec = 0;
      SegNode& t = ctr.stk[ctr.top - 1];
      src = t.slot;
      t.slot = -1;
    }
    return ctr.finish(recorder(scale_log2));
  }
  __device__ __forceinline__ bool trivial() const { return nrec == 0 && src < 0; }
  /** O replay on features [col, col + N): `v` holds the TMEM accumulator's values there. */
  template <int N>
  __device__ __forceinline__ void replay(int col, float (&v)[N]) const {
    static_assert(N % 4 == 0, "chunk of feature quads");
    if (src >= 0) {
      const float4* p = slot_at(src, col);
      #pragma unroll
      for (int i = 0; i < N / 4; ++i) {
        const float4 x = __ldcg(p + i * 128);
        v[4 * i] = x.x; v[4 * i + 1] = x.y; v[4 * i + 2] = x.z; v[4 * i + 3] = x.w;
      }
    }
    #pragma unroll 1
    for (int r = 0; r < nrec; ++r) {
      const MergeScales s{0.0f, rsa[r], rsb[r]};
      const float4* p = slot_at(rslot[r], col);
      #pragma unroll
      for (int i = 0; i < N / 4; ++i) {
        const float4 x = __ldcg(p + i * 128);
        v[4 * i] = merge_o(x.x, v[4 * i], s);  // left = the lower segment range (§2.6.3)
        v[4 * i + 1] = merge_o(x.y, v[4 * i + 1], s);
        v[4 * i + 2] = merge_o(x.z, v[4 * i + 2], s);
        v[4 * i + 3] = merge_o(x.w, v[4 * i + 3], s);
      }
    }
  }
  template <int N>
  __device__ __forceinline__ void store(int s, int col, const float (&v)[N]) const {
    float4* p = slot_at(s, col);
    #pragma unroll
    for (int i = 0; i < N / 4; ++i)
      __stcg(p + i * 128, make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]));
  }
};

/**
 * Segment boundary of one row (warp-collective: every lane of the warp calls it): if `push`, the
 * finished leaf (M, L, O = TMEM accumulator at `o_tmem`) is pushed and the chain materialized.
 * The caller has made the leaf's last PV complete (pv_done + fence::after_thread_sync) and fences
 * (fence::before_thread_sync) before the arrival that lets the next segment's first PV overwrite O.
 */
__device__ __forceinline__ void seg_boundary_push(SegFold& f, bool push, float M, float L,
                                                  float scale_log2, uint32_t o_tmem) {
  int dst = 0;
  if (push) {
    f.push_leaf(M, L, scale_log2);
    dst = f.materialize();
  }
  if (__any_sync(0xffffffffu, push)) {
    #pragma unroll 1
    for (int half = 0; half < 2; ++half) {  // 64 features: 16 slot loads in flight per record
      float v[64];
      load32(o_tmem + 64 * half, *reinterpret_cast<float(*)[32]>(v));
      load32(o_tmem + 64 * half + 32, *reinterpret_cast<float(*)[32]>(v + 32));
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      if (push) {
        f.replay(64 * half, v);
        f.store(dst, 64 * half, v);
      }
    }
  }
}

/**
 * Root of the tree into the TMEM accumulator (warp-collective), so the unchanged §2.4 epilogue
 * finalizes it: lanes with `replay` overwrite O with the replayed chain (the root's O), the others
 * store their O back unchanged. Caller: O final (output_ready + fence::after_thread_sync).
 */
__device__ __forceinline__ void seg_root_to_tmem(const SegFold& f, bool replay, uint32_t o_tmem) {
  if (!__any_sync(0xffffffffu, replay)) return;
  #pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    float v[64];
    load32(o_tmem + 64 * half, *reinterpret_cast<float(*)[32]>(v));
    load32(o_tmem + 64 * half + 32, *reinterpret_cast<float(*)[32]>(v + 32));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    if (replay) f.replay(64 * half, v);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      store16(o_tmem + 64 * half + 16 * i, *reinterpret_cast<float(*)[16]>(v + 16 * i));
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

/** kOptCorr: the softmax publishes alpha; keep <=> alpha == 1.0 exactly (else alpha <= 2^-8), so
 *  any(alpha != 1) over a warp is exactly the softmax's any(!keep) vote. */
template <uint64_t OPT> __device__ __forceinline__ bool corr_needs_rescale(float e) {
  return e != 1.0f;
}
template <uint64_t OPT> __device__ __forceinline__ float corr_alpha(float e) { return e; }

struct alignas(1024) Shared {
  uint16_t q[2][128 * 128];
  uint16_t k[kKV][128 * 128];
  uint16_t v[kKV][128 * 128];
};

__host__ __device__ constexpr int score_column(int wave) { return wave * 128; }
__host__ __device__ constexpr int output_column(int wave) { return 256 + wave * 128; }

/** Last valid key of query token `token` (RECIPE §2.1), -1 if none. */
template <bool CAUSAL>
__device__ __forceinline__ int last_key(int token, int Sq, int Sk) {
  int lk = Sk - 1;
  if (CAUSAL) lk = min(lk, token + Sk - Sq);
  return lk;
}

/**
 * Softmax of one KV tile for one row (one thread), RECIPE §2.3 steps 2-7 plus the TMEM handoff.
 * Element-wise identical to hetero_attn::row_softmax_tile<V> (see the static checks in ext.cu's
 * self-test): max is order-free, x/p/P per element, eight c%8 streams + fixed tree.
 */
template <uint64_t EMU, uint64_t OPT, bool MASKED>
__device__ __forceinline__ void softmax_tile(
    int update, int key_begin, int limit, int wave, uint32_t tmem, float scale_log2,
    float& maximum, float& denominator, uint64_t (*qk_done)[kKVMax], uint64_t (*pv_done)[kKVMax],
    uint64_t (*probabilities)[4], long long* pw, uint64_t (*seq)[4], int waves, bool ahead,
    int first_update = 0, float* alpha_row = nullptr, uint64_t* stats_w = nullptr,
    uint64_t* free_w = nullptr, int stat_n = 0, unsigned long long* trace = nullptr,
    int trace_lane = 0, uint64_t* s_loaded = nullptr) {
  constexpr bool qk_split = (OPT & kOptQkSplit) != 0;
  constexpr int poff = qk_split ? 64 : 0;  // P column offset within the S/P slot
  static_assert(!qk_split || ((OPT & kOptSplitLoad) && !(OPT & (kOptReload | kOptPipe |
                                kOpt2Cta | kOptCorr | kOptLateArrive | kOptComputeAll))),
                "kOptQkSplit: plain split-load softmax, grid kernel");
  // kOptTrace: trace[8 update + k] (k: 0 wait start, 1 S ready, 2 max done, 3 exps done,
  // 4 + q: P part q published).
  const bool tracer = (OPT & (kOptTrace | kOptTraceSm)) && trace != nullptr && (threadIdx.x & 127) == trace_lane;
  auto stamp = [&](int k) {
    if constexpr (OPT & (kOptTrace | kOptTraceSm)) {
      if (tracer) trace[8 * update + k] = clock64();
    }
  };
  stamp(0);
  // kOptCorr: this tile's alpha goes to alpha_row[128 s] and stats_w[s] (s = stat_n & 1, phase
  // (stat_n >> 1) & 1); the correction warpgroup owns the O rescale (and, without kOptCorrHybrid,
  // every "O ready" arrival on probabilities[.][0]); this function never waits pv_done.
  // kOptCorrHybrid: published at the END of every non-first tile only; free_w[s] is the
  // correction's "slot read" back-pressure for the double buffer.
  constexpr bool corr = (OPT & kOptCorr) != 0;
  float* const alpha_out = alpha_row + 128 * (stat_n & 1);
  uint64_t* const stats_barrier = stats_w + (stat_n & 1);
  static_assert(!corr || !(OPT & (kOptLateVote | kOptSeq)),
                "kOptCorr: production-style schedules only");
  // S/P slot: the wave's own, or alternating between both slots for a single-wave CTA.
  const int sslot = ahead ? (update & 1) : wave;
  constexpr int KVS = kv_stages<OPT>();
  constexpr bool two = (OPT & kOpt2Cta) != 0;
  long long t0 = 0;
  if constexpr (OPT & kOptProfile) t0 = clock64();
  wait_opt<OPT>(&qk_done[wave][update % KVS], (update / KVS) & 1);
  stamp(1);
  if constexpr (OPT & kOptProfile) { const long long t1 = clock64(); pw[0] += t1 - t0; t0 = t1; }
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  float scores[4][32];
  auto mask_group = [&](int group) {
    if constexpr (MASKED) {
      // §2.1: invalid scores -> -inf before the max. One subtraction per tile.
      const int local_limit = limit - key_begin;
      #pragma unroll
      for (int j = 0; j < 32; ++j)
        if (group * 32 + j > local_limit) scores[group][j] = -CUDART_INF_F;
    }
  };
  // §2.3 step 2 (order free): mx = max(M, max_c S).
  float next_maximum;
  if constexpr (OPT & kOptSplitLoad) {
    load32(tmem + score_column(sslot), scores[0]);
    load32(tmem + score_column(sslot) + 32, scores[1]);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    load32(tmem + score_column(sslot) + 64, scores[2]);
    load32(tmem + score_column(sslot) + 96, scores[3]);
    mask_group(0);
    mask_group(1);
    float m[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) m[i] = maximum;
    #pragma unroll
    for (int c = 0; c < 64; ++c) m[c % 8] = max_f32(m[c % 8], scores[c / 32][c % 32]);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    if constexpr (qk_split) {
      // S(u) is in registers: QK(u + 1)'s keys 0-63 may overwrite columns 0-63. scale_log2 is
      // routed through the arrive so ptxas keeps it ahead of this tile's exp work.
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      scale_log2 = arrive_warp_tied(s_loaded, scale_log2);
    }
    mask_group(2);
    mask_group(3);
    #pragma unroll
    for (int c = 64; c < 128; ++c) m[c % 8] = max_f32(m[c % 8], scores[c / 32][c % 32]);
    next_maximum = max_f32(max_f32(max_f32(m[0], m[1]), max_f32(m[2], m[3])),
                           max_f32(max_f32(m[4], m[5]), max_f32(m[6], m[7])));
    if constexpr (OPT & kOptProfile) { const long long t1 = clock64(); pw[1] += t1 - t0; t0 = t1; }
  } else {
  #pragma unroll
  for (int group = 0; group < 4; ++group)
    load32(tmem + score_column(sslot) + group * 32, scores[group]);
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  if constexpr (OPT & kOptProfile) { const long long t1 = clock64(); pw[1] += t1 - t0; t0 = t1; }
  #pragma unroll
  for (int group = 0; group < 4; ++group) mask_group(group);
  if constexpr (OPT & kOptMax8) {
    float m[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) m[i] = maximum;
    #pragma unroll
    for (int c = 0; c < 128; ++c) m[c % 8] = max_f32(m[c % 8], scores[c / 32][c % 32]);
    next_maximum = max_f32(max_f32(max_f32(m[0], m[1]), max_f32(m[2], m[3])),
                           max_f32(max_f32(m[4], m[5]), max_f32(m[6], m[7])));
  } else {
    float max0 = maximum, max1 = maximum, max2 = maximum, max3 = maximum;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
      max0 = max_f32(max0, scores[0][j]);
      max1 = max_f32(max1, scores[1][j]);
      max2 = max_f32(max2, scores[2][j]);
      max3 = max_f32(max3, scores[3][j]);
    }
    next_maximum = max_f32(max_f32(max0, max1), max_f32(max2, max3));
  }
  }
  // §2.3 step 3.
  float safe_maximum = next_maximum == -CUDART_INF_F ? 0.0f : next_maximum;
  const float shift = mul_rn(sub_rn(maximum, safe_maximum), scale_log2);
  const bool keep = shift >= -8.0f;
  if (keep) {
    next_maximum = maximum;
    safe_maximum = maximum;
  }
  // Warp-wide rescale is legal: non-FTZ mul by alpha = 1.0 is exact (§2.3 step 8).
  constexpr bool late_vote = (OPT & kOptLateVote) != 0;
  bool rescale = false;
  // kOptCorrHybrid: the vote and its "no rescale" arrival stay here; a rescaling warp's arrival is
  // the correction's.
  // §2.3 step 4 (computed before the vote so kOptTieVote can route it through the arrive).
  float bias = mul_rn(-safe_maximum, scale_log2);
  constexpr bool tie_vote = (OPT & kOptTieVote) != 0;
  static_assert(!tie_vote || ((OPT & kOptFlatVote) && !(OPT & (kOpt2Cta | kOptLateVote))),
                "kOptTieVote: flat local vote only");
  auto vote = [&]() {
    if constexpr (two) {
      static_assert(!two || (OPT & kOptFlatVote), "kOpt2Cta: flat vote only");
      rescale = vote_and_arrive_leader(&probabilities[sslot][0], !keep, update != first_update);
    } else if constexpr (tie_vote) {
      rescale = vote_and_arrive_tied(&probabilities[sslot][0], !keep, update != first_update, bias);
    } else if constexpr (OPT & kOptFlatVote) {
      rescale = vote_and_arrive(&probabilities[sslot][0], !keep, update != first_update);
    } else {
      rescale = update != first_update && __any_sync(0xffffffffu, !keep);
      if (!rescale) arrive_warp_local(&probabilities[sslot][0]);
    }
  };
  constexpr bool hybrid = corr && (OPT & kOptCorrHybrid) != 0;
  if constexpr (!late_vote && (!corr || hybrid)) {
    vote();
  }
  if constexpr (OPT & kOptProfile) { const long long t1 = clock64(); pw[2] += t1 - t0; t0 = t1; }
  stamp(2);
  const float alpha = keep ? 1.0f : ex2(shift);
  if constexpr (corr && !hybrid) {
    // Publish alpha before the exponentials (FA4's softmax_step): the correction's read, vote and
    // "O ready" arrival overlap this tile's exp work. The bias is routed through the arrive so no
    // exp can be scheduled above it.
    *alpha_out = alpha;
    __syncwarp();
    bias = arrive_warp_release_tied(stats_barrier, bias);
  }
  constexpr bool fa4_sum = (OPT & kOptFa4Sum) != 0;
  constexpr bool sum_after = (OPT & kOptSumAfter) != 0;
  constexpr bool compute_all = (OPT & kOptComputeAll) != 0;
  constexpr bool late_arrive = (OPT & kOptLateArrive) != 0;
  // §2.3 step 7: acc_q = (s_2q, s_2q+1) over column pairs 8j + 2q, seeded with j = 0, columns
  // ascending (accumulated as P is produced unless sum_after).
  FloatPair acc[4];
  // NOT the recipe (kOptFa4Sum): the foundation's two c%4 pair streams, L*alpha seeded.
  FloatPair sum01 = {mul_ftz(denominator, alpha), 0.0f}, sum23 = {0.0f, 0.0f};
  auto accumulate = [&](int c, FloatPair p) {
    if constexpr (fa4_sum) {
      if ((c & 3) == 0) sum01 = add_pair_ftz(sum01, p);
      else sum23 = add_pair_ftz(sum23, p);
    } else {
      if (c < 8) acc[(c & 7) >> 1] = p;
      else acc[(c & 7) >> 1] = add_pair_ftz(acc[(c & 7) >> 1], p);
    }
  };
  auto publish = [&](int which) {
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    if constexpr (two) arrive_warp_leader(&probabilities[sslot][which]);
    else arrive_warp_local(&probabilities[sslot][which]);
    if constexpr (OPT & kOptProfile) { const long long t1 = clock64(); pw[3 + which] += t1 - t0; t0 = t1; }
    stamp(4 + which);
  };
  // kOptTiePub: the same publish, with the exp bias routed through the arrive.
  auto publish_tied = [&](int which) {
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    if constexpr (two) {
      // A remote arrive returns no state: tie through a local arrive on an otherwise unused
      // barrier of this CTA (seq[.][3], kOptSeq only), ordered after the remote one (both are
      // memory-clobbering asm).
      static_assert(!two || !(OPT & kOptSeq), "kOptTiePub + kOpt2Cta: seq[.][3] is the tie sink");
      arrive_warp_leader(&probabilities[sslot][which]);
      bias = arrive_warp_tied(&seq[wave][3], bias);
    } else {
      bias = arrive_warp_tied(&probabilities[sslot][which], bias);
    }
    stamp(4 + which);
  };
  // Exp-phase sequencing (schedule only): warp i of wave 0 and warp i of wave 1 share an SMSP's
  // MUFU; let their exp phases alternate instead of overlapping.
  constexpr bool sequenced = (OPT & kOptSeq) != 0;
  const int warp_in_wave = (threadIdx.x >> 5) & 3;
  if constexpr (sequenced) {
    if (waves == 2) {
      if (wave == 0) {
        if (update > 0) wait(&seq[0][warp_in_wave], (update - 1) & 1);
      } else {
        wait(&seq[1][warp_in_wave], update & 1);
      }
    }
  }
  uint32_t packed[4][16];
  if constexpr (OPT & kOptReload) {
    static_assert(!sum_after && !compute_all && !late_arrive && !fa4_sum && !sequenced,
                  "kOptReload: split-P schedules only");
    const uint32_t sbase = tmem + score_column(sslot);
    constexpr bool rtie = (OPT & kOptTiePub) != 0;
    int rpending = -1;  // kOptTiePub: P part published (tied) inside the next quarter
    auto rpublish = [&](int quarter, int which) {
      if (rtie && quarter < 3) rpending = which;
      else publish(which);
    };
    float cur[32], nxt[32];
    load32(sbase, cur);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    #pragma unroll
    for (int quarter = 0; quarter < 4; ++quarter) {
      if (quarter < 3) load32(sbase + 32 * (quarter + 1), nxt);  // prefetch quarter + 1
      if constexpr (MASKED) {
        // The max pass's predicate, recomputed against an opaque per-quarter limit: otherwise
        // the compiler keeps all 128 predicates live from the max pass (packed into GPR bits).
        int quarter_limit;
        asm volatile("sub.s32 %0,%1,%2;" : "=r"(quarter_limit) : "r"(limit - key_begin),
                     "r"(quarter * 32));
        #pragma unroll
        for (int j = 0; j < 32; ++j)
          if (j > quarter_limit) cur[j] = -CUDART_INF_F;
      }
      #pragma unroll
      for (int pair = 0; pair < 16; ++pair) {
        if constexpr (rtie) {
          if (rpending >= 0 && pair == int((OPT >> kOptTieShift) & 15)) {
            publish_tied(rpending);
            rpending = -1;
          }
        }
        const int j = pair * 2;
        const FloatPair x = affine_pair(cur[j], cur[j + 1], scale_log2, bias);
        const FloatPair p = emu_pair(EMU, quarter * 16 + pair) ? poly_exp2_pair(x.lo, x.hi)
                                                              : exp_pair<OPT>(x);
        packed[quarter][pair] = pack_bf16x2(p.lo, p.hi);
        accumulate(quarter * 32 + j, p);
      }
      store16_bits(sbase + quarter * 16, packed[quarter]);
      if constexpr (OPT & kOptSplit4) {
        rpublish(quarter, quarter);
      } else if constexpr (OPT & kOptSplit3) {
        if (quarter >= 1) rpublish(quarter, quarter == 1 ? 0 : quarter);
      } else if constexpr (OPT & kOptSplit96) {
        if (quarter >= 2) rpublish(quarter, quarter == 3 ? 1 : 0);
      } else {
        if (quarter & 1) rpublish(quarter, quarter == 3 ? 1 : 0);
      }
      if constexpr (late_vote) {
        if (quarter == 0) vote();
      }
      if (quarter < 3) {
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        #pragma unroll
        for (int j = 0; j < 32; ++j) cur[j] = nxt[j];
      }
    }
  } else if constexpr (OPT & kOptPipe) {
    static_assert(!sum_after && !compute_all && !late_arrive && !fa4_sum && !(OPT & kOptSplit3),
                  "kOptPipe: split-P schedules only");
    constexpr int lag = int((OPT >> kOptLagShift) & 31);
    static_assert(lag >= 1 && lag < 64, "kOptPipe lag");
    FloatPair p[64];
    float zero;
    asm volatile("mov.b32 %0, 0;" : "=f"(zero));
    #pragma unroll
    for (int i = 0; i < 64 + lag; ++i) {
      if (i < 64) {
        const int quarter = i / 16, j = 2 * (i % 16);
        const FloatPair x = affine_pair(scores[quarter][j], scores[quarter][j + 1], scale_log2, bias);
        p[i] = emu_pair(EMU, i) ? poly_exp2_pair(x.lo, x.hi) : exp_pair<OPT>(x);
        if constexpr (OPT & kOptPipeSync) {
          if (i % lag == lag - 1) __syncwarp();
        }
      }
      const int d = i - lag;
      if (d >= 0) {
        if constexpr (OPT & kOptFakeDep) {
          if (i < 64) p[d] = add_product_pair(p[d], p[i], zero);
        }
        const int quarter = d / 16;
        packed[quarter][d % 16] = pack_bf16x2(p[d].lo, p[d].hi);
        accumulate(2 * d, p[d]);
        if (d % 16 == 15) {
          store16_bits(tmem + score_column(sslot) + quarter * 16, packed[quarter]);
          if constexpr (OPT & kOptSplit96) {
            if (quarter >= 2) publish(quarter == 3 ? 1 : 0);
          } else if constexpr (OPT & kOptSplit4) {
            publish(quarter);
          } else {
            if (quarter & 1) publish(quarter == 3 ? 1 : 0);
          }
          if constexpr (late_vote) {
            if (quarter == 0) vote();
          }
        }
      }
    }
  } else {
  static_assert(!(OPT & kOptSplit3) || !(OPT & (kOptSplit4 | kOptSplit96 | kOptLateArrive |
                                                kOptComputeAll)), "kOptSplit3: one split only");
  constexpr bool tie_pub = (OPT & kOptTiePub) != 0;
  static_assert(!tie_pub || !(late_arrive || compute_all || sum_after || (OPT & kOptDeferPub)),
                "kOptTiePub: split-P plain path only");
  int pending = -1;  // kOptTiePub: P part whose publish is placed in the next quarter
  constexpr bool s112 = (OPT & kOptSplit112) != 0;
  static_assert(!s112 || (!two && !(OPT & (kOptSplit4 | kOptSplit3 | kOptLateArrive |
                                           kOptComputeAll | kOptSumAfter | kOptDeferPub))),
                "kOptSplit112: plain local path, alone or with kOptSplit96");
  // publish(which) of quarter q: deferred (tied) into quarter q + 1 unless q is the last.
  auto publish_at = [&](int quarter, int which) {
    if (tie_pub && quarter < 3) pending = which;
    else publish(which);
  };
  #pragma unroll
  for (int quarter = 0; quarter < 4; ++quarter) {
    #pragma unroll
    for (int pair = 0; pair < 16; ++pair) {
      if constexpr ((OPT & kOptDeferPub) && (OPT & kOptSplit4)) {
        if (quarter > 0 && pair == int((OPT >> kOptDeferShift) & 15)) publish(quarter - 1);
      }
      if constexpr (s112) {
        if (quarter == 3 && pair == 8) {
          if (tie_pub && pending >= 0) {
            publish_tied(pending);
            pending = -1;
          }
          store8_bits(tmem + score_column(sslot) + poff + 48, packed[3]);
          // keys 0..111 complete: barrier [0] (P at 112) or [2] (with kOptSplit96: 96 / 112 / 128)
          const int which = (OPT & kOptSplit96) ? 2 : 0;
          if (tie_pub) pending = which;
          else publish(which);
        }
      }
      if constexpr (tie_pub) {
        const int at = int((OPT >> kOptTieShift) & 15);
        if (pending >= 0 && pair == (s112 && quarter == 3 ? min(8 + at / 2, 15) : at)) {
          publish_tied(pending);
          pending = -1;
        }
      }
      const int j = pair * 2;
      const int c = quarter * 32 + j;
      const FloatPair x = affine_pair(scores[quarter][j], scores[quarter][j + 1], scale_log2, bias);
      // §2.3 step 5.
      const FloatPair p = emu_pair(EMU, quarter * 16 + pair) ? poly_exp2_pair(x.lo, x.hi)
                                                            : exp_pair<OPT>(x);
      // §2.3 step 6.
      packed[quarter][pair] = pack_bf16x2(p.lo, p.hi);
      if constexpr (OPT & kOptHalfStore) {
        if (pair == 7) store8_bits(tmem + score_column(sslot) + poff + quarter * 16, packed[quarter]);
      }
      if constexpr (sum_after) {
        scores[quarter][j] = p.lo;
        scores[quarter][j + 1] = p.hi;
      } else {
        accumulate(c, p);
      }
    }
    if constexpr (compute_all) continue;
    if constexpr (late_arrive) {
      if (quarter == 2) publish(0);
      if (quarter != 2) store16_bits(tmem + score_column(sslot) + poff + quarter * 16, packed[quarter]);
      if (quarter == 2) store16_bits(tmem + score_column(sslot) + poff + 32, packed[2]);
      if (quarter == 3) publish(1);
    } else if constexpr (s112) {
      if (quarter < 3) store16_bits(tmem + score_column(sslot) + poff + quarter * 16, packed[quarter]);
      else store8_bits(tmem + score_column(sslot) + poff + 56, packed[3] + 8);
      if ((OPT & kOptSplit96) && quarter == 2) publish_at(quarter, 0);
      if (quarter == 3 && pending >= 0) {
        publish(pending);
        pending = -1;
      }
      if (quarter == 3) publish((OPT & kOptSplit96) ? 3 : 1);
    } else if constexpr (OPT & kOptSplit96) {
      if constexpr (OPT & kOptHalfStore)
        store8_bits(tmem + score_column(sslot) + poff + quarter * 16 + 8, packed[quarter] + 8);
      else store16_bits(tmem + score_column(sslot) + poff + quarter * 16, packed[quarter]);
      if (quarter >= 2) publish_at(quarter, quarter == 3 ? 1 : 0);
    } else if constexpr (OPT & kOptSplit3) {
      store16_bits(tmem + score_column(sslot) + poff + quarter * 16, packed[quarter]);
      if (quarter >= 1) publish_at(quarter, quarter == 1 ? 0 : quarter);
    } else if constexpr (OPT & kOptSplit4) {
      store16_bits(tmem + score_column(sslot) + poff + quarter * 16, packed[quarter]);
      if (!(OPT & kOptDeferPub) || quarter == 3) publish_at(quarter, quarter);
    } else {
      store16_bits(tmem + score_column(sslot) + poff + quarter * 16, packed[quarter]);
      if (quarter & 1) publish_at(quarter, quarter == 3 ? 1 : 0);
    }
    if constexpr (late_vote) {
      if (quarter == 0) vote();
    }
  }
  }
  if constexpr (sequenced) {
    if (waves == 2) arrive_warp_local(&seq[1 - wave][warp_in_wave]);
  }
  if constexpr (compute_all) {
    store16_bits(tmem + score_column(sslot), packed[0]);
    store16_bits(tmem + score_column(sslot) + 16, packed[1]);
    publish(0);
    store16_bits(tmem + score_column(sslot) + 32, packed[2]);
    store16_bits(tmem + score_column(sslot) + 48, packed[3]);
    publish(1);
  }
  if constexpr (sum_after) {
    #pragma unroll
    for (int c = 0; c < 128; c += 2)
      accumulate(c, FloatPair{scores[c / 32][c % 32], scores[c / 32][c % 32 + 1]});
  }
  if constexpr (fa4_sum) {
    denominator = add_ftz(add_ftz(sum01.lo, sum01.hi), add_ftz(sum23.lo, sum23.hi));
  } else {
    const float T = add_ftz(add_ftz(add_ftz(acc[0].lo, acc[0].hi), add_ftz(acc[1].lo, acc[1].hi)),
                            add_ftz(add_ftz(acc[2].lo, acc[2].hi), add_ftz(acc[3].lo, acc[3].hi)));
    denominator = add_ftz(mul_ftz(denominator, alpha), T);
  }
  maximum = next_maximum;
  stamp(3);
  if constexpr (OPT & kOptProfile) { const long long t1 = clock64(); pw[7] += t1 - t0; t0 = t1; }
  if constexpr (hybrid) {
    // Where the rescale used to run: hand alpha to the correction (every non-first tile; it acts
    // only on a warp that voted rescale, whose "O ready" arrival is then its own).
    if (update != first_update) {
      if (stat_n >= 2) wait(free_w + (stat_n & 1), ((stat_n >> 1) + 1) & 1);
      *alpha_out = alpha;
      __syncwarp();
      arrive_warp_release(stats_barrier);
    }
  }
  if (!corr && rescale) {
    wait_opt<OPT>(&pv_done[wave][(update - 1) % KVS], ((update - 1) / KVS) & 1);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    correction128<(OPT & kOptFtzRescale) != 0>(tmem + output_column(wave), alpha);
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    if constexpr (two) arrive_warp_leader(&probabilities[sslot][0]);
    else arrive_warp_local(&probabilities[sslot][0]);
  }
}

template <int G, uint64_t EMU, bool CAUSAL, uint64_t OPT>
__global__ __launch_bounds__(threads_of<OPT>(), 1) void hetero_attn_sm100_kernel(
    const __grid_constant__ CUtensorMap mapq,
    const __grid_constant__ CUtensorMap mapk,
    const __grid_constant__ CUtensorMap mapv,
    const Params params) {
  static_assert(G == 1 || G == 2 || G == 4 || G == 8 || G == 16, "GQA ratio");
  constexpr int wave_tokens = 128 / G;
  constexpr int cta_tokens = 2 * wave_tokens;
  constexpr bool descending = (OPT & kOptDescending) != 0;
  extern __shared__ __align__(1024) unsigned char storage[];
  auto& s = *reinterpret_cast<Shared*>(storage);
  __shared__ __align__(8) uint64_t loaded_q[2], loaded_k[kKVMax], loaded_v[kKVMax];
  __shared__ __align__(8) uint64_t keys_ready[kKVMax], values_ready[kKVMax];
  __shared__ __align__(8) uint64_t qk_done[2][kKVMax], pv_done[2][kKVMax];
  __shared__ __align__(8) uint64_t probabilities[2][4];
  __shared__ __align__(8) uint64_t seq[2][4];
  __shared__ __align__(8) uint64_t s_loaded[2];  // kOptQkSplit: S(u) of wave w is in registers
  __shared__ __align__(8) uint64_t query_ready[2], output_ready[2];
  // Pair mode: [K/V][slot] "this slot is free in both CTAs" (one arrival from each CTA's producer).
  __shared__ __align__(8) uint64_t kv_free[2][kKV];
  // kOptCorr: softmax -> correction stats. stats_ready[w][u & 1] / alpha_of[w][u & 1][row] per tile
  // (double-buffered: softmax(u + 2) needs PV(u), which needs the correction's arrival for u, which
  // follows its read of alpha(u)); final_ready[w] / final_lm[w][0 = L, 1 = M][row] once.
  __shared__ __align__(8) uint64_t stats_ready[2][2], final_ready[2], stats_free[2][2];
  __shared__ float alpha_of[2][2][128];
  __shared__ float final_lm[2][2][128];
  __shared__ uint32_t tmem_slot;
  static_assert(!((OPT & kOptPair) && (OPT & (kOptDescending | kOptNoKVLoad))),
                "pair mode multicasts ascending tiles");
  constexpr bool two = (OPT & kOpt2Cta) != 0;
  constexpr bool corr = (OPT & kOptCorr) != 0;
  constexpr int PROD = producer_base<OPT>();
  constexpr int kIssuerOff = (OPT & kOptIssuer9) ? 32 : 0;  // MMA issuer thread = PROD + this
  static_assert(!(OPT & kOptIssuer9) || !(OPT & (kOptTwoIssuers | kOpt2Cta)), "issuer placement");
  // TMEM is allocated (and freed) by warp 0, or under kOptCorr without kOpt2Cta by the correction's
  // first warp, which is the last TMEM reader.
  // kOptCorrIdle (diagnostic): the four-role layout, but the softmax keeps the rescale (SOPT).
  constexpr bool handoff = corr && !(OPT & kOptCorrIdle);
  constexpr bool hybrid = handoff && (OPT & kOptCorrHybrid) != 0;
  constexpr uint64_t SOPT = handoff ? OPT : (OPT & ~kOptCorr);
  constexpr bool corr_epi = handoff && !(OPT & kOptCorrSoftEpi);  // the correction writes O
  constexpr int ALLOC = (corr_epi && !two) ? 256 : 0;
  constexpr int KVS = kv_stages<OPT>();
  static_assert(!two || (!CAUSAL && !(OPT & (kOptPair | kOptDescending | kOptNoKVLoad |
                                              kOptSeq | kOptProfile)) && (OPT & kOptFlatVote)),
                "kOpt2Cta: non-causal production-style schedules only");
  // K/V slot base: full 128 x 128 tiles, or (kOpt2Cta) this CTA's 16 KB halves, 4 stages.
  auto kslot = [&](int slot) { return two ? s.k[0] + slot * 64 * 128 : s.k[slot]; };
  constexpr bool seg = (OPT & kOptSeg) != 0;
  static_assert(!seg || !(OPT & (kOpt2Cta | kOptPair | kOptCorr | kOptDescending | kOptQkSplit)),
                "kOptSeg: production schedules only");
  // §2.6: tile u opens a segment iff u % seg_tiles == 0; its PV is then issued accumulate-off.
  // (Tracked with a running "next segment start" instead of a modulo: an integer division costs a
  // MUFU.RCP on the softmax's critical unit.) pv_accumulate: call once per tile, ascending.
  const int seg_tiles = seg ? params.seg_tiles : 1;
  int pv_next_open = 0;
  auto pv_accumulate = [&](int update) {
    if constexpr (seg) {
      if (update != pv_next_open) return true;
      pv_next_open += seg_tiles;
      return false;
    } else {
      return update != 0;
    }
  };
  std::conditional_t<seg, SegFold, char> fold;  // kOptSeg: the row's tree (softmax threads)
  bool seg_replay = false;                       // kOptSeg: the epilogue replays fold's O merges
  auto vslot = [&](int slot) { return two ? s.k[0] + (KVS + slot) * 64 * 128 : s.v[slot]; };

  const int thread = threadIdx.x;
  const unsigned long long trace_t0 = params.cta_trace ? global_ns() : 0;
  const int row = thread & 127;
  const int Sq = params.Sq, Sk = params.Sk;
  // Work item: longest causal extent first (LPT), then (batch, kv head).
  constexpr bool pair = (OPT & kOptPair) != 0;
  const int bh_count = params.B * params.Hkv;
  // Pair mode: cluster c = (pair index mp, bh) owns query blocks m_blocks-1-2mp (rank 0) and
  // m_blocks-2-2mp (rank 1); with an odd block count the last pair's rank 1 is empty.
  const uint32_t rank = (pair || two) ? cluster_rank() : 0;
  const int item = (pair || two) ? int(blockIdx.x) >> 1 : int(blockIdx.x);
  const int m_block = (pair || two) ? params.m_blocks - 1 - 2 * (item / bh_count) - int(rank)
                           : params.m_blocks - 1 - item / bh_count;
  const int bh = item % bh_count;
  const int batch = bh / params.Hkv, kv_head = bh % params.Hkv;
  // Tiles a CTA runs: up to the last tile with a valid key for its last live token (§2.2).
  auto updates_of = [&](int mb) {
    if (mb < 0) return 0;
    const int last_token = min(mb * cta_tokens + cta_tokens - 1, Sq - 1);
    const int lk = last_key<CAUSAL>(last_token, Sq, Sk);
    return lk < 0 ? 1 : lk / 128 + 1;
  };
  // kOpt2Cta (non-causal): every CTA, including an empty rank 1 (m_block -1), runs all tiles.
  const int updates = updates_of(two ? max(m_block, 0) : m_block);
  // Pair mode: tiles 0 .. shared-1 are multicast (both CTAs run them; never true for an empty peer).
  const int n_shared = pair ? min(updates, updates_of(m_block + (rank == 0 ? -1 : 1))) : 0;
  if (pair && m_block < 0) return;  // empty CTA: its peer runs alone (n_shared == 0), no cluster ops
  const int token_begin = m_block * cta_tokens;
  const int waves = (two || token_begin + wave_tokens < Sq) ? 2 : 1;
  const int peer_block = m_block + (rank == 0 ? -1 : 1);
  const int peer_waves = peer_block * cta_tokens + wave_tokens < Sq ? 2 : 1;
  auto tile_of = [&](int update) { return descending ? updates - 1 - update : update; };
  // Single-wave CTAs double-buffer S/P in the idle wave's TMEM slot (see the MMA issuer).
  const bool ahead = !two && (OPT & kOptAhead1) != 0 && waves == 1;
  // R8 (§2.2): wave 0's last valid key can lie one tile before the CTA's last tile (G = 1, or a
  // causal offset Sk - Sq not a multiple of 128); that tile is fully masked for wave 0, so wave 0
  // does not run it (its QK / PV are replaced by empty commits, its P arrivals by
  // skip_tile_arrivals). Tiles after T_r are optional, so the bits are unchanged.
  // (Grid kernel: disabled -- the A/B showed +0.5-1.5 % on the long G = 1 grid path; see R8 LOG.)
  constexpr bool skip0 = false && CAUSAL && skip_wave0_ok<G, OPT>();
  const int u0 = [&] {
    if (!skip0 || waves != 2) return updates;
    const int lk = last_key<CAUSAL>(min(token_begin + wave_tokens - 1, Sq - 1), Sq, Sk);
    return min(updates, lk < 0 ? 1 : lk / 128 + 1);
  }();

  if (thread == 0) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      init_barrier(&loaded_q[i], 1);
      init_barrier(&query_ready[i], 1);
      init_barrier(&output_ready[i], 1);
    }
    #pragma unroll
    for (int i = 0; i < KVS; ++i) {
      init_barrier(&loaded_k[i], 1);
      init_barrier(&loaded_v[i], 1);
      init_barrier(&keys_ready[i], 1);
      init_barrier(&values_ready[i], 1);
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      #pragma unroll
      for (int j = 0; j < KVS; ++j) {
        init_barrier(&qk_done[i][j], 1);
        init_barrier(&pv_done[i][j], 1);
      }
      // [0]: "P first half stored" + "O rescaled (or no rescale)" from each of 4 warps (of both
      // CTAs under kOpt2Cta: the leader's MMA consumes both CTAs' P).
      init_barrier(&probabilities[i][0], two ? 16 : 8);
      init_barrier(&probabilities[i][1], two ? 8 : 4);
      init_barrier(&probabilities[i][2], two ? 8 : 4);
      init_barrier(&probabilities[i][3], two ? 8 : 4);
      #pragma unroll
      for (int j = 0; j < 4; ++j) init_barrier(&seq[i][j], 1);
      init_barrier(&s_loaded[i], 4);
      #pragma unroll
      for (int j = 0; j < kKV; ++j) init_barrier(&kv_free[i][j], waves + peer_waves);
      if constexpr (corr) {
        init_barrier(&stats_ready[i][0], 4);
        init_barrier(&stats_ready[i][1], 4);
        init_barrier(&stats_free[i][0], 4);
        init_barrier(&stats_free[i][1], 4);
        init_barrier(&final_ready[i], 4);
      }
    }
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  // Pair mode: the peer's barriers must be initialized before any multicast lands in them.
  if (two || (pair && n_shared > 0)) synchronize_cluster();
  else synchronize_cta();
  // One K or V tile into its slot: multicast halves (this CTA's chunk = its rank) while both CTAs
  // run the tile, else both chunks locally. Either way 32 KB land in this CTA's slot.
  auto load_kv = [&](bool is_key, int update) {
    const int slot = update % KVS;
    uint64_t* barrier = is_key ? &loaded_k[slot] : &loaded_v[slot];
    uint16_t* target = is_key ? kslot(slot) : vslot(slot);
    const int key_begin = tile_of(update) * 128;
    if constexpr (two) {
      // K: keys 64 rank .. +63 of the tile, both feature chunks (map token box 64). V: feature
      // chunk `rank` of all 128 keys. 16 KB per CTA, 32 KB counted on the leader's barrier.
      if (rank == 0) expect_tx(barrier, 32768);
      if (is_key) {
        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk)
          load_tile_pair(mapk, target + chunk * 64 * 64, barrier, chunk, kv_head,
                         key_begin + 64 * int(rank), batch);
      } else {
        load_tile_pair(mapv, target, barrier, int(rank), kv_head, key_begin, batch);
      }
      return;
    }
    // (Select the tensor map by branching, never `is_key ? mapk : mapv`: a runtime select of two
    // __grid_constant__ maps can make the compiler hand TMA a local-memory copy of the descriptor.)
    auto issue = [&](const CUtensorMap& map) {
      if (pair && update < n_shared && !params.no_multicast) {
        load_tile_multicast(map, target + rank * 128 * 64, barrier, int(rank), kv_head, key_begin,
                            batch, uint16_t(3));
      } else {
        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk)
          load_tile(map, target + chunk * 128 * 64, barrier, chunk, kv_head, key_begin, batch);
      }
    };
    expect_tx(barrier, 32768);
    if (is_key) issue(mapk);
    else issue(mapv);
  };
  if (thread == PROD + 64) {
    // Prologue order Q0, K(first), Q1, K(second), each on its own barrier.
    const int q_head = kv_head * G;
    if constexpr (two) {
      // Both CTAs' Q waves on the leader's barriers (an empty CTA's tokens are out of range:
      // TMA zero-fills them and still counts the bytes).
      #pragma unroll
      for (int w = 0; w < 2; ++w) {
        if (rank == 0) expect_tx(&loaded_q[w], 4 * 16384);
        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk)
          load_tile_pair(mapq, s.q[w] + chunk * 128 * 64, &loaded_q[w], chunk, q_head,
                         token_begin + w * wave_tokens, batch);
        if (w == 0) load_kv(true, 0);
      }
      if (updates > 1) load_kv(true, 1);
    } else {
    expect_tx(&loaded_q[0], 2 * 16384);
    #pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk)
      load_tile(mapq, s.q[0] + chunk * 128 * 64, &loaded_q[0], chunk, q_head, token_begin, batch);
    load_kv(true, 0);
    if (waves == 2) {
      expect_tx(&loaded_q[1], 2 * 16384);
      #pragma unroll
      for (int chunk = 0; chunk < 2; ++chunk)
        load_tile(mapq, s.q[1] + chunk * 128 * 64, &loaded_q[1], chunk, q_head,
                  token_begin + wave_tokens, batch);
    }
    if (updates > 1) load_kv(true, 1);
    }
  }
  if (thread >= ALLOC && thread < ALLOC + 32) {
    if constexpr (two)
      asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0],%1;"
                   :: "r"(shared_address(&tmem_slot)), "r"(512) : "memory");
    else
      asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1;"
                   :: "r"(shared_address(&tmem_slot)), "r"(512) : "memory");
  }
  synchronize_cta();
  const uint32_t tmem = tmem_slot;

  // Instruction descriptor: BF16 x BF16 -> FP32, K-major A; M = 128 (or 256 = the CTA pair).
  constexpr uint32_t mma_m = two ? 256u : 128u;
  constexpr uint32_t base_instruction = (1u << 4) | (1u << 7) | (1u << 10) | ((mma_m / 16) << 24);
  constexpr uint32_t qk_instruction = base_instruction | ((128u / 8) << 17);
  constexpr uint32_t pv_instruction = base_instruction | ((128u / 8) << 17) | (1u << 16);
  static_assert(two || (qk_instruction == 0x08200490u && pv_instruction == 0x08210490u));

  float maximum = -CUDART_INF_F;
  float denominator = 0.0f;

  // Epilogue of one row (§2.4): `prow` = 128 * wave + row is the CTA tile row. The staging tile
  // overlays s.q and the start of s.k[0]: every QK has retired when a wave's last PV has (the MMA
  // unit completes in order, and the last QK precedes wave 0's last PV in issue order).
  uint16_t* const stage = reinterpret_cast<uint16_t*>(storage);
  auto write_output = [&](int wave, int prow, float denominator, float maximum) {
    const int r = prow & 127;
    const int wave_token = token_begin + wave * wave_tokens;
    constexpr bool fast_final = (OPT & kOptFastFinal) != 0;
    float inverse;
    if constexpr (fast_final) {
      asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(inverse) : "f"(denominator));
    } else {
      inverse = finalize_inv(denominator);
    }
    const int token = wave_token + r / G;
    const int head = kv_head * G + r % G;
    const bool live = token >= 0 && token < Sq;  // token < 0: empty kOpt2Cta CTA
    #pragma unroll
    for (int col = 0; col < 128; col += 16) {
      float values[16];
      load16(tmem + output_column(wave) + col, values);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int block = 0; block < 2; ++block) {
        uint4 line;
        uint32_t* words = reinterpret_cast<uint32_t*>(&line);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float lo = values[block * 8 + 2 * j], hi = values[block * 8 + 2 * j + 1];
          multiply_pair<(OPT & kOptFtzRescale) != 0>(lo, hi, inverse);
          words[j] = (!fast_final && inverse == 0.0f) ? 0u : pack_bf16x2(lo, hi);
        }
        *reinterpret_cast<uint4*>(stage + prow * 136 + col + block * 8) = line;
      }
    }
    if constexpr (!(OPT & kOptNoLse)) {
      if (live)
        params.lse[(int64_t(batch) * params.Hq + head) * Sq + token] =
            finalize_lse(maximum, denominator, params.scale_log2);
    }
    __syncwarp();
    // Coalesced store: a warp's 32 rows, 16 B per lane per step, two rows per step.
    const int lane = prow & 31;
    const int warp_row0 = r & ~31;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int rl = 2 * i + (lane >> 4);
      const int col = (lane & 15) * 8;
      const int rr = warp_row0 + rl;
      const int t = wave_token + rr / G;
      const int h = kv_head * G + rr % G;
      if (t >= 0 && t < Sq)
        *reinterpret_cast<uint4*>(params.out + ((int64_t(batch) * Sq + t) * params.Hq + h) * 128 + col) =
            *reinterpret_cast<const uint4*>(stage + ((prow & ~31) + rl) * 136 + col);
    }
  };

  if (thread >= PROD) {
    // Register redistribution (FA4 does the same): producer warpgroup gives registers to the
    // two softmax warpgroups.
    if constexpr (corr)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(corr_regs_other<OPT>()));
    else if constexpr (!(OPT & kOptNoMaxnreg))
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(regs_other<OPT>()));
    if (pair && thread == PROD + 64) {
      // Same load order (K0, K1, V0, K2, V1, ...), extended by "virtual" events up to
      // n_shared + kKV - 1: event u >= kKV reuses the slot of u - kKV. While u - kKV was a shared
      // tile, both CTAs must have retired it before either multicasts into the slot, and before
      // either CTA may exit (so no multicast or MMA-commit arrival ever targets an exited CTA):
      // kv_free[K/V][slot] collects one tcgen05.commit arrival per wave of each CTA (the MMA
      // issuer multicasts them, see release() below). Otherwise only the local consumer matters.
      const int events = max(updates, n_shared > 0 ? n_shared + kKV : 0);
      for (int ordinal = 2; ordinal <= 2 * events; ++ordinal) {
        const bool is_key = (ordinal & 1) != 0;
        const int update = is_key ? (ordinal + 1) / 2 : ordinal / 2 - 1;
        if (update >= events) continue;
        const int slot = update % kKV, cycle = update / kKV;
        if (update >= kKV) {
          if (update - kKV < n_shared) {
            wait_cluster(&kv_free[is_key ? 0 : 1][slot], (cycle - 1) & 1);
          } else {
            // update - kKV < updates always holds here: this CTA's own consumer of the slot.
            uint64_t (*done)[kKVMax] = is_key ? qk_done : pv_done;
            wait(&done[0][slot], (cycle - 1) & 1);
            if (waves == 2) wait(&done[1][slot], (cycle - 1) & 1);
          }
        }
        if (update < updates) load_kv(is_key, update);
      }
    } else if (thread == PROD + 64) {
      // Load order K0, K1, V0, K2, V1, ..., Vlast.
      for (int ordinal = (updates > 1 ? 2 : 1); ordinal < 2 * updates; ++ordinal) {
        const bool is_key = (ordinal & 1) != 0 && ordinal < 2 * updates - 1;
        const int update = is_key ? (ordinal + 1) / 2 : (ordinal - 1) / 2;
        const int slot = update % KVS, cycle = update / KVS;
        const int key_begin = tile_of(update) * 128;
        if constexpr (two) {
          // Slot reuse: the leader's commits for both waves land in both CTAs (commit_pair).
          if (update >= KVS) {
            uint64_t (*done)[kKVMax] = is_key ? qk_done : pv_done;
            wait(&done[0][slot], (cycle - 1) & 1);
            wait(&done[1][slot], (cycle - 1) & 1);
          }
          load_kv(is_key, update);
          continue;
        }
        if (is_key) {
          if (update >= kKV) {
            wait(&qk_done[0][slot], (cycle - 1) & 1);
            if (waves == 2) wait(&qk_done[1][slot], (cycle - 1) & 1);
          }
          if ((OPT & kOptNoKVLoad) && update >= kKV) { arrive_local(&loaded_k[slot]); continue; }
          expect_tx(&loaded_k[slot], 32768);
          #pragma unroll
          for (int chunk = 0; chunk < 2; ++chunk)
            load_tile(mapk, s.k[slot] + chunk * 128 * 64, &loaded_k[slot], chunk, kv_head,
                      key_begin, batch);
        } else {
          if (update >= kKV) {
            wait(&pv_done[0][slot], (cycle - 1) & 1);
            if (waves == 2) wait(&pv_done[1][slot], (cycle - 1) & 1);
          }
          if ((OPT & kOptNoKVLoad) && update >= kKV) { arrive_local(&loaded_v[slot]); continue; }
          expect_tx(&loaded_v[slot], 32768);
          #pragma unroll
          for (int chunk = 0; chunk < 2; ++chunk)
            load_tile(mapv, s.v[slot] + chunk * 128 * 64, &loaded_v[slot], chunk, kv_head,
                      key_begin, batch);
        }
      }
    } else if (thread == PROD + 96 && (!two || rank == 0)) {
      // (kOpt2Cta: the leader publishes for the pair; kOptPair: every CTA publishes its own.)
      // Completion publisher: fixed order so values_ready(u) implies K(u+1) landed.
      wait(&loaded_q[0], 0);
      arrive_local(&query_ready[0]);
      wait(&loaded_k[0], 0);
      arrive_local(&keys_ready[0]);
      if (waves == 2) {
        wait(&loaded_q[1], 0);
        arrive_local(&query_ready[1]);
      }
      for (int ordinal = 1; ordinal < 2 * updates; ++ordinal) {
        const bool is_key = (ordinal & 1) != 0 && ordinal < 2 * updates - 1;
        const int update = is_key ? (ordinal + 1) / 2 : (ordinal - 1) / 2;
        const int slot = update % KVS, phase = (update / KVS) & 1;
        if (is_key) {
          wait(&loaded_k[slot], phase);
          arrive_local(&keys_ready[slot]);
        } else {
          wait(&loaded_v[slot], phase);
          arrive_local(&values_ready[slot]);
        }
      }
    } else if (two && thread == PROD) {
      // kOpt2Cta: the leader issues every M = 256 MMA for both CTAs; its commits arrive in both.
      if (rank == 0) {
        auto qk = [&](int wave, int slot) {
          qk_sequence128_2(tmem + score_column(wave), descriptor(s.q[wave], false),
                           descriptor(kslot(slot), false), qk_instruction);
          commit_pair(&qk_done[wave][slot]);
        };
        wait(&query_ready[0], 0);
        wait(&keys_ready[0], 0);
        qk(0, 0);
        wait(&query_ready[1], 0);
        qk(1, 0);
        for (int update = 0; update < updates; ++update) {
          const int slot = update % KVS, parity = update & 1, next = (update + 1) % KVS;
          #pragma unroll 1
          for (int wave = 0; wave < 2; ++wave) {
            wait_cluster(&probabilities[wave][0], parity);
            // values_ready(u) also implies K(u + 1) landed (publisher order).
            wait(&values_ready[slot], (update / KVS) & 1);
            const uint32_t out = tmem + output_column(wave);
            const uint32_t probability = tmem + score_column(wave);
            const uint64_t values = descriptor(vslot(slot), true);
            const bool accumulate = update != 0;
            if constexpr (OPT & kOptSplit3) {
              pv_keys_0_63_2(out, probability, values, pv_instruction, accumulate);
              wait_cluster(&probabilities[wave][2], parity);
              pv_keys_64_95_2(out, probability, values, pv_instruction, true);
              wait_cluster(&probabilities[wave][3], parity);
              pv_keys_96_127_2(out, probability, values, pv_instruction, true);
            } else if constexpr (OPT & kOptSplit96) {
              pv_keys_0_95_2(out, probability, values, pv_instruction, accumulate);
              wait_cluster(&probabilities[wave][1], parity);
              pv_keys_96_127_2(out, probability, values, pv_instruction, true);
            } else if constexpr (OPT & kOptSplit4) {
              pv_keys_0_31_2(out, probability, values, pv_instruction, accumulate);
              wait_cluster(&probabilities[wave][1], parity);
              pv_keys_32_63_2(out, probability, values, pv_instruction, true);
              wait_cluster(&probabilities[wave][2], parity);
              pv_keys_64_95_2(out, probability, values, pv_instruction, true);
              wait_cluster(&probabilities[wave][3], parity);
              pv_keys_96_127_2(out, probability, values, pv_instruction, true);
            } else {
              pv_keys_0_63_2(out, probability, values, pv_instruction, accumulate);
              wait_cluster(&probabilities[wave][1], parity);
              pv_keys_64_127_2(out, probability, values, pv_instruction, true);
            }
            commit_pair(&pv_done[wave][slot]);
            if (update + 1 < updates) qk(wave, next);
            // Output complete: signalled straight into both CTAs (the peer's own thread could
            // not wait on pv_done: it would run phases ahead, and a parity wait aliases them).
            else commit_pair(&output_ready[wave]);
          }
        }
      }
    } else if (thread == PROD + kIssuerOff ||
               ((OPT & kOptTwoIssuers) && thread == PROD + 32)) {
      static_assert(!(OPT & kOptTwoIssuers) || !(OPT & (kOptPair | kOptCorr)),
                    "kOptTwoIssuers: production grid kernel only");
      // Waves this thread issues for: [w_lo, w_hi). Single-wave CTAs: issuer 0 only.
      const int issuer = (OPT & kOptTwoIssuers) ? (thread - PROD) >> 5 : 0;
      const int w_lo = (OPT & kOptTwoIssuers) ? issuer : 0;
      const int w_hi = (OPT & kOptTwoIssuers) ? min(issuer + 1, waves) : waves;
      int cur_v_cycle = 0;
      auto parity_of_v = [&](int) { return cur_v_cycle; };
      // Pair mode: the MMAs reading a shared K (kv = 0) or V (kv = 1) tile also signal both CTAs'
      // kv_free for its slot, so the producers need no thread hop to release it.
      auto release = [&](int kv, int tile, int slot) {
        if (pair && tile < n_shared) commit_multicast(&kv_free[kv][slot], uint16_t(3));
      };
      if (w_lo == 0) {
      wait(&query_ready[0], 0);
      wait(&keys_ready[0], 0);
      if (params.cta_trace) params.cta_trace[16 * blockIdx.x + 4] = global_ns();
      qk_tile<OPT>(tmem + score_column(0), descriptor(s.q[0], false),
                     descriptor(s.k[0], false), qk_instruction);
      commit_one(&qk_done[0][0]);
      release(0, 0, 0);
      }
      if (w_lo <= 1 && 1 < w_hi) {
        if (w_lo == 1) wait(&keys_ready[0], 0);
        wait(&query_ready[1], 0);
        qk_tile<OPT>(tmem + score_column(1), descriptor(s.q[1], false),
                       descriptor(s.k[0], false), qk_instruction);
        commit_one(&qk_done[1][0]);
        release(0, 0, 0);
      }
      long long prof_p0 = 0, prof_v = 0, prof_p1 = 0;
      const long long prof_start = (OPT & (kOptProfile | kOptCycles)) ? clock64() : 0;
      // PV of one S/P slot into one output tile, P announced in parts (see kOptSplit*).
      unsigned long long* mtrace = nullptr;
      auto mstamp = [&](int k) {
        if constexpr (OPT & (kOptTrace | kOptTraceMma)) { if (mtrace) mtrace[k] = clock64(); }
      };
      auto issue_pv = [&](int out_wave, int pslot, int parity, int vslot, bool accumulate) {
        long long t0 = 0;
        if constexpr (OPT & kOptProfile) t0 = clock64();
        wait_issuer<OPT>(&probabilities[pslot][0], parity);
        if constexpr (OPT & kOptProfile) { const long long t1 = clock64(); prof_p0 += t1 - t0; t0 = t1; }
        mstamp(1);
        wait_opt<OPT>(&values_ready[vslot], (parity_of_v(vslot)) & 1);
        if constexpr (OPT & kOptProfile) { const long long t1 = clock64(); prof_v += t1 - t0; t0 = t1; }
        const uint32_t out = tmem + output_column(out_wave);
        const uint32_t probability = tmem + score_column(pslot) + ((OPT & kOptQkSplit) ? 64 : 0);
        const uint64_t values = descriptor(s.v[vslot], true);
        if constexpr ((OPT & kOptSplit112) && (OPT & kOptSplit96)) {
          pv_keys_0_95(out, probability, values, pv_instruction, accumulate);
          wait_issuer<OPT>(&probabilities[pslot][2], parity);
          pv_keys_96_111(out, probability, values, pv_instruction, true);
          wait_issuer<OPT>(&probabilities[pslot][3], parity);
          pv_keys_112_127(out, probability, values, pv_instruction, true);
        } else if constexpr (OPT & kOptSplit112) {
          pv_keys_0_111(out, probability, values, pv_instruction, accumulate);
          wait_issuer<OPT>(&probabilities[pslot][1], parity);
          pv_keys_112_127(out, probability, values, pv_instruction, true);
        } else if constexpr (OPT & kOptSplit3) {
          pv_keys_0_63(out, probability, values, pv_instruction, accumulate);
          wait_issuer<OPT>(&probabilities[pslot][2], parity);
          pv_keys_64_95(out, probability, values, pv_instruction, true);
          wait_issuer<OPT>(&probabilities[pslot][3], parity);
          pv_keys_96_127(out, probability, values, pv_instruction, true);
        } else if constexpr (OPT & kOptSplit96) {
          pv_keys_0_95(out, probability, values, pv_instruction, accumulate);
          wait_issuer<OPT>(&probabilities[pslot][1], parity);
          pv_keys_96_127(out, probability, values, pv_instruction, true);
        } else if constexpr (OPT & kOptSplit4) {
          pv_keys_0_31(out, probability, values, pv_instruction, accumulate);
          wait_issuer<OPT>(&probabilities[pslot][1], parity);
          mstamp(2);
          pv_keys_32_63(out, probability, values, pv_instruction, true);
          wait_issuer<OPT>(&probabilities[pslot][2], parity);
          mstamp(3);
          pv_keys_64_95(out, probability, values, pv_instruction, true);
          wait_issuer<OPT>(&probabilities[pslot][3], parity);
          mstamp(4);
          pv_keys_96_127(out, probability, values, pv_instruction, true);
        } else {
          pv_keys_0_63(out, probability, values, pv_instruction, accumulate);
          wait_issuer<OPT>(&probabilities[pslot][1], parity);
          if constexpr (OPT & kOptProfile) prof_p1 += clock64() - t0;
          pv_keys_64_127(out, probability, values, pv_instruction, true);
        }
      };
      if (ahead && issuer != 0) {
        // kOptTwoIssuers, single-wave CTA: issuer 0 runs it alone.
      } else if (ahead) {
        // One wave, two S/P slots (FA4's s_stage = 2 at q_stage = 1): QK(u + 2) is issued right
        // after PV(u) into the slot PV(u) just read, so it runs while softmax(u + 1) works.
        if (updates > 1) {
          wait(&keys_ready[1], 0);
          qk_tile<OPT>(tmem + score_column(1), descriptor(s.q[0], false),
                         descriptor(s.k[1], false), qk_instruction);
          commit_one(&qk_done[0][1]);
          release(0, 1, 1);
        }
        for (int update = 0; update < updates; ++update) {
          const int slot = update & 1;
          cur_v_cycle = update >> 1;
          const bool accumulate = pv_accumulate(update);
          issue_pv(0, slot, (update >> 1) & 1, slot, accumulate);
          commit_one(&pv_done[0][slot]);
          release(1, update, slot);
          if (update + 2 < updates) {
            wait(&keys_ready[slot], ((update + 2) >> 1) & 1);
            qk_tile<OPT>(tmem + score_column(slot), descriptor(s.q[0], false),
                           descriptor(s.k[slot], false), qk_instruction);
            commit_one(&qk_done[0][slot]);
            release(0, update + 2, slot);
          }
        }
      } else {
      for (int base = 0; base < updates; base += kKV) {
        const int cycle = base / kKV;
        cur_v_cycle = cycle;
        #pragma unroll
        for (int slot = 0; slot < kKV; ++slot) {
          const int update = base + slot;
          if (update >= updates) break;
          const int parity = update & 1;
          const int next = (slot + 1) % kKV;
          const bool accumulate = pv_accumulate(update);
          #pragma unroll 1
          for (int wave = w_lo; wave < w_hi; ++wave) {
            // kOptTrace: [8192 + 16 update + 8 wave + k], k: 0 PV wait start, 1-4 P part 0-3 seen,
            // 5 PV issued, 6 QK issued
            unsigned long long* const tr = params.prof + 8192 + 16 * update + 8 * wave;
            const bool trace = (OPT & (kOptTrace | kOptTraceMma)) && blockIdx.x == 0;
            mtrace = trace ? tr : nullptr;
            if (trace) tr[0] = clock64();
            if constexpr (OPT & kOptQkSplit) {
              // QK(u + 1), keys 0-63 -> S columns 0-63, once softmax(u) has loaded S(u)
              if (update + 1 < updates) {
                wait_issuer<OPT>(&s_loaded[wave], update & 1);
                wait(&keys_ready[next], ((update + 1) / kKV) & 1);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                qk_sequence128(tmem + score_column(wave), descriptor(s.q[wave], false),
                               descriptor(s.k[next], false), with_n(qk_instruction, 64));
              }
            }
            if (!skip0 || wave != 0 || update < u0) issue_pv(wave, wave, parity, slot, accumulate);
            if (trace) tr[5] = clock64();
            commit_one(&pv_done[wave][slot]);
            release(1, update, slot);
            if (update + 1 < updates) {
              if (trace) tr[6] = clock64();
              if (skip0 && wave == 0 && update + 1 >= u0) {
                // wave 0's skipped tail tile: empty commit below
              } else if constexpr (OPT & kOptQkSplit) {
                // keys 64-127 -> S columns 64-127, after PV(u) (it reads P there)
                qk_sequence128(tmem + score_column(wave) + 64, descriptor(s.q[wave], false),
                               descriptor(s.k[next], false) + 512, with_n(qk_instruction, 64));
              } else {
                qk_tile<OPT>(tmem + score_column(wave), descriptor(s.q[wave], false),
                               descriptor(s.k[next], false), qk_instruction);
              }
              commit_one(&qk_done[wave][next]);
              release(0, update + 1, next);
            }
          }
        }
      }
      }
      if constexpr (OPT & (kOptProfile | kOptCycles)) {
        if (issuer == 0) {
          unsigned long long* pr = params.prof + blockIdx.x * 16;
          pr[0] = clock64() - prof_start; pr[1] = prof_p0; pr[2] = prof_v; pr[3] = prof_p1;
          pr[4] = updates;
        }
      }
      if (params.cta_trace) params.cta_trace[16 * blockIdx.x + 8] = global_ns();
      for (int wave = w_lo; wave < w_hi; ++wave) {
        wait(&pv_done[wave][(updates - 1) % kKV], ((updates - 1) / kKV) & 1);
        arrive_local(&output_ready[wave]);
      }
    }
  } else if (corr && thread >= 256) {
    // ---- kOptCorr correction warpgroup: thread `row` owns TMEM lane `row` of every wave's O. Per
    // (tile, wave), in the MMA issuer's order: wait the softmax's alpha, rescale O if any row of the
    // warp needs it (RECIPE §2.3 step 8: mul.rn by 1.0 is exact, so a warp-wide rescale is legal),
    // then the "O ready" arrival PV(u) waits on. Then each wave's epilogue (§2.4).
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(corr_regs_correction<OPT>()));
    // Tight loop: 32-bit shared addresses hoisted (stats_ready[w][s] at +8 (2w + s), alpha_of at
    // +512 (2w + s), probabilities[slot][0] at +32 slot), the rescale a cold branch.
    const int n_updates = handoff ? updates : 0;
    const uint32_t stats_at = shared_address(&stats_ready[0][0]);
    const uint32_t alpha_at = shared_address(&alpha_of[0][0][row]);
    const uint32_t prob_at = two ? leader_address(&probabilities[0][0])
                                 : shared_address(&probabilities[0][0]);
    // Hybrid: stats only for tiles 1.. (n = update - 1); "slot read" goes back on stats_free.
    const uint32_t free_at = shared_address(&stats_free[0][0]);
    for (int update = hybrid ? 1 : 0; update < n_updates; ++update) {
      const uint32_t n = hybrid ? update - 1 : update;
      const uint32_t s = n & 1, phase = (n >> 1) & 1;
      #pragma unroll 1
      for (int wave = 0; wave < waves; ++wave) {
        const uint32_t k = 2 * wave + s;
        wait_at(stats_at + 8 * k, phase);
        const float e = load_shared_f32(alpha_at + 512 * k);
        const bool rescale = update != 0 && __any_sync(0xffffffffu, corr_needs_rescale<OPT>(e));
        if (hybrid) arrive_warp_at<false>(free_at + 8 * k);  // after the vote consumed e
        if (rescale) {
          // PV(u - 1) must have retired (single-wave CTAs issue QK(u) before PV(u - 1)).
          wait_opt<OPT>(&pv_done[wave][(update - 1) % KVS], ((update - 1) / KVS) & 1);
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
          correction128<(OPT & kOptFtzRescale) != 0>(tmem + output_column(wave),
                                                           corr_alpha<OPT>(e));
          // Only after a rescale: no tcgen05 op of this warp is unordered otherwise.
          asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        }
        // Hybrid: the softmax arrived itself unless its warp voted rescale.
        if (!hybrid || rescale)
          arrive_warp_at<two>(prob_at + 32 * (ahead ? uint32_t(update & 1) : uint32_t(wave)));
      }
    }
    if constexpr (corr_epi) {
    for (int wave = 0; wave < waves; ++wave) {
      wait(&final_ready[wave], 0);
      const float L = final_lm[wave][0][row], M = final_lm[wave][1][row];
      wait(&output_ready[wave], 0);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      write_output(wave, wave * 128 + row, L, M);
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    if constexpr (!two) {
      asm volatile("bar.sync 2,128;" ::: "memory");
      if (thread < ALLOC + 32) {
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;"
                     :: "r"(tmem), "r"(512) : "memory");
      }
    }
    }
  } else {
    if constexpr (corr)
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(corr_regs_softmax<OPT>()));
    else if constexpr (!(OPT & kOptNoMaxnreg))
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(regs_softmax<OPT>()));
    const int wave = thread >> 7;
    const int wave_token = token_begin + wave * wave_tokens;
    long long pw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const long long prof_start = (OPT & kOptProfile) ? clock64() : 0;
    if (wave < waves) {
      const int token = wave_token + row / G;
      const int limit = last_key<CAUSAL>(token, Sq, Sk);
      // Tiles every live row of the wave sees unmasked: the first token has the smallest limit.
      const int wave_limit = last_key<CAUSAL>(wave_token, Sq, Sk);
      // Tiles this wave runs (wave 0: u0, see above).
      const int wave_updates = (skip0 && wave == 0) ? u0 : updates;
      int interior = wave_limit < 0 ? 0 : (wave_limit + 1) / 128;
      if (interior > wave_updates) interior = wave_updates;
      // kOptSeg: n_r = ceil(B_r / SEG) segments (§2.6.1), B_r = limit + 1.
      const int n_r = seg ? seg_count(limit + 1, seg_tiles * 128) : 1;
      // The fold's state (local memory) is touched only once the row's first boundary is crossed:
      // a CTA with one segment runs exactly the v1 code path (no local-memory traffic).
      bool seg_started = false;
      int seg_k = 0;  // kOptSeg: index of the current (finally: the last) segment
      auto tile = [&](auto masked, int update, int first_update) {
        softmax_tile<EMU, SOPT, decltype(masked)::value>(
            update, tile_of(update) * 128, limit, wave, tmem, params.scale_log2, maximum,
            denominator, qk_done, pv_done, probabilities, pw, seq, waves, ahead, first_update,
            &alpha_of[wave][0][row], &stats_ready[wave][0], &stats_free[wave][0],
            hybrid ? update - 1 : update,
            ((OPT & (kOptTrace | kOptTraceSm)) && blockIdx.x == 0) ? params.prof + 4096 * wave
                                                                   : nullptr,
            32 * params.no_multicast,  // kOptTrace diagnostic: traced warp of the wave
            &s_loaded[wave]);
      };
      using Unmasked = std::integral_constant<bool, false>;
      using Masked = std::integral_constant<bool, true>;
      if constexpr (seg) {
        // §2.6: one pass per segment [lo, hi), the boundary work outside the tile loops.
        for (int lo = 0; lo < wave_updates; lo += seg_tiles, ++seg_k) {
          if (lo > 0) {
            // §2.6.2: segment seg_k opens. Leaf seg_k - 1 (its last PV retired) is pushed by every
            // row that has it, then the row state restarts fresh; tile lo is the segment's first
            // (the vote arrives "O ready" without a rescale) and its PV is issued accumulate-off.
            wait_opt<SOPT>(&pv_done[wave][(lo - 1) % KVS], ((lo - 1) / KVS) & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if (!seg_started) {
              fold.init(params.seg_ws +
                        (int64_t(sm_id() * 2 + wave) * params.seg_depth) * kSegSlotQuads + row);
              seg_started = true;
            }
            const bool stamp_push = params.cta_trace && (thread & 127) == 0 && lo == seg_tiles;
            if (stamp_push) params.cta_trace[16 * blockIdx.x + 13 + wave] = global_ns();
            seg_boundary_push(fold, seg_k - 1 < n_r, maximum, denominator,
                              params.scale_log2, tmem + output_column(wave));
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            if (stamp_push && wave == 0) params.cta_trace[16 * blockIdx.x + 15] = global_ns();
            maximum = -CUDART_INF_F;
            denominator = 0.0f;
          }
          const int hi = min(lo + seg_tiles, wave_updates), mid = max(lo, min(interior, hi));
          for (int update = lo; update < mid; ++update) tile(Unmasked{}, update, lo);
          for (int update = mid; update < hi; ++update) tile(Masked{}, update, lo);
        }
        --seg_k;
        if (params.cta_trace && (thread & 127) == 0) params.cta_trace[16 * blockIdx.x + 5 + 5 * wave] = global_ns();
      } else if constexpr (!descending) {
        for (int update = 0; update < interior; ++update) tile(Unmasked{}, update, 0);
        for (int update = interior; update < wave_updates; ++update) tile(Masked{}, update, 0);
        if (params.cta_trace && (thread & 127) == 0) params.cta_trace[16 * blockIdx.x + 5 + 5 * wave] = global_ns();
      } else {
        for (int update = 0; update < updates - interior; ++update) tile(Masked{}, update, 0);
        for (int update = updates - interior; update < updates; ++update) tile(Unmasked{}, update, 0);
      }
      // (A skipped tail tile needs no P arrivals here: no later phase of probabilities[0] exists.)
      if constexpr (seg) {
        // §2.6.3/4: the last segment's leaf (if the row has it) and the root. The scalar part runs
        // here, overlapping the last PV; the epilogue replays the O merges (none for n_r = 1:
        // exactly the v1 epilogue).
        const bool pushed = seg_k < n_r;  // seg_k: the last segment's index
        if (seg_started && pushed) fold.push_leaf(maximum, denominator, params.scale_log2);
        if (seg_started && fold.ctr.count() > 0) {
          const SegNode root = fold.finish(pushed, params.scale_log2);
          maximum = root.M;
          denominator = root.L;
          seg_replay = !fold.trivial();
        }
      }
      if constexpr (corr_epi) {
        final_lm[wave][0][row] = denominator;
        final_lm[wave][1][row] = maximum;
        __syncwarp();
        arrive_warp_release(&final_ready[wave]);
      }
    }
    if constexpr (OPT & kOptProfile) {
      if (thread == 0) {
        unsigned long long* pr = params.prof + blockIdx.x * 16;
        pr[8] = clock64() - prof_start;
        for (int i = 0; i < 7; ++i) pr[9 + i] = pw[i];
      }
    }
  }

  // Epilogue (§2.4) in the softmax threads (without kOptCorr).
  if (!corr_epi && thread < 256) {
    const int wave = thread >> 7;
    if (wave < waves) {
      wait(&output_ready[wave], 0);
      if (params.cta_trace && (thread & 127) == 0) params.cta_trace[16 * blockIdx.x + 6 + 5 * wave] = global_ns();
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      if constexpr (seg) seg_root_to_tmem(fold, seg_replay, tmem + output_column(wave));
      write_output(wave, thread, denominator, maximum);
      if (params.cta_trace && (thread & 127) == 0) params.cta_trace[16 * blockIdx.x + 7 + 5 * wave] = global_ns();
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    if constexpr (!two) {
      asm volatile("bar.sync 2,256;" ::: "memory");
      if (thread < 32) {
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;"
                     :: "r"(tmem), "r"(512) : "memory");
      }
      if (thread == 0 && params.cta_trace) {
        unsigned long long* tr = params.cta_trace + 16 * blockIdx.x;
        tr[0] = trace_t0; tr[1] = global_ns(); tr[2] = sm_id(); tr[3] = updates;
      }
    }
  }
  if constexpr (two) {
    // Neither CTA frees its (paired) TMEM or exits while the other may still signal it.
    synchronize_cluster();
    if (thread < 32) {
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0,%1;"
                   :: "r"(tmem), "r"(512) : "memory");
    }
  }
}

/**
 * Persistent schedule (ext.cu set_persistent; non-causal; ownership/scheduling only, numerically
 * identical
 * to hetero_attn_sm100_kernel): grid = min(#SMs, #work items); CTA b runs items b, b + grid, ...
 * (item = (query block, batch, kv head) in the production order). One TMEM allocation and one
 * barrier set per CTA; K/V stages, S/P slots and every barrier phase continue across items (global
 * update index), so the next item's Q / K loads and first QKs overlap this item's last PVs and
 * epilogue. Both waves always run (an out-of-range wave reads zero-filled Q and stores nothing).
 * The epilogue writes O straight from registers (no smem staging: s.q is being refilled).
 * Measured (B200, 16k Hq32/Hkv8 non-causal, full load): 2-3% SLOWER than the production grid:
 * the per-CTA prologue it hides is < 1%, and the unstaged epilogue stores cost more. Round 5
 * (variant A): with short keys the hidden per-item cost dominates (b16 s1k -15%, b8 s2k -7%,
 * b4 s4k -2%), so ext.cu's production rule uses it for A, non-causal, Sk <= 4096, Sq >= 256 / G.
 * R8, causal (CAUSAL = true): items have different tile counts (Item::U, the grid kernel's
 * `updates`; wave 0: Item::U0), the global update index is the running sum, and the schedule is
 * dynamic: grid = #items, CTA b starts with item b and then steals not-yet-launched CTAs of the grid
 * by cluster launch control (clc_try_cancel), so items keep the LPT launch order and the load
 * balances like the grid kernel's while each item's prologue overlaps the previous item's tail
 * (a static deal of the LPT items left a 3 % per-SM finish spread).
 */
constexpr int kPersistSmem = int(sizeof(Shared));

// Cluster launch control (sm_100): steal a not-yet-launched CTA of this grid; its blockIdx is the
// next work item. The response (16 B) lands in `resp` and completes `bar` (expect_tx 16).
__device__ __forceinline__ void clc_try_cancel(uint4* resp, uint64_t* bar) {
  asm volatile("{ fence.proxy.async.shared::cta;\n\t"
               "mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _,[%1],16;\n\t"
               "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 "
               "[%0],[%1]; }"
               :: "r"(shared_address(resp)), "r"(shared_address(bar)) : "memory");
}
/** blockIdx.x of the canceled CTA, or -1 if the request failed (no CTA left to steal). */
__device__ __forceinline__ int clc_query(const uint4* resp) {
  uint64_t lo, hi;
  asm volatile("ld.shared.v2.b64 {%0,%1},[%2];" : "=l"(lo), "=l"(hi) : "r"(shared_address(resp))
               : "memory");
  int ok, x;
  asm volatile("{ .reg .b128 r; .reg .pred p; mov.b128 r,{%2,%3};\n\t"
               "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p,r;\n\t"
               "selp.b32 %0,1,0,p;\n\t"
               "clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %1,r; }"
               : "=r"(ok), "=r"(x) : "l"(lo), "l"(hi));
  return ok ? x : -1;
}

template <int G, uint64_t EMU, uint64_t OPT, bool CAUSAL = false>
__global__ __launch_bounds__(threads_of<OPT>(), 1) void hetero_attn_sm100_persistent_kernel(
    const __grid_constant__ CUtensorMap mapq,
    const __grid_constant__ CUtensorMap mapk,
    const __grid_constant__ CUtensorMap mapv,
    const Params params) {
  static_assert(!(OPT & (kOpt2Cta | kOptPair | kOptDescending | kOptNoKVLoad | kOptSeq |
                         kOptProfile | kOptSumAfter | kOptComputeAll | kOptLateArrive |
                         kOptQkSplit)),
                "persistent: production-style schedules only");
  constexpr int wave_tokens = 128 / G;
  constexpr int cta_tokens = 2 * wave_tokens;
  extern __shared__ __align__(1024) unsigned char storage[];
  auto& s = *reinterpret_cast<Shared*>(storage);
  __shared__ __align__(8) uint64_t loaded_q[2], loaded_k[kKVMax], loaded_v[kKVMax];
  __shared__ __align__(8) uint64_t keys_ready[kKVMax], values_ready[kKVMax];
  __shared__ __align__(8) uint64_t qk_done[2][kKVMax], pv_done[2][kKVMax];
  __shared__ __align__(8) uint64_t probabilities[2][4];
  __shared__ __align__(8) uint64_t query_ready[2], output_ready[2], q_free[2];
  // kOptCorr (see the production kernel): alpha per global update g (slot g & 1), final (L, M) per
  // item (slot it & 1: with one tile per item the softmax can finish item it + 1 before the
  // correction has written item it's epilogue).
  __shared__ __align__(8) uint64_t stats_ready[2][2], final_ready[2][2], stats_free[2][2], o_free[2];
  __shared__ float alpha_of[2][2][128];
  __shared__ float final_lm[2][2][2][128];
  __shared__ uint32_t tmem_slot;
  // Causal (R8): dynamic schedule by cluster launch control. The grid has one CTA per item; a
  // running CTA steals the next unlaunched CTA's item (hardware launch order = LPT order). The
  // scheduler (thread PROD + 32, an otherwise idle warp) keeps one request ahead: response n
  // (slot n & 1) is the CTA's item n + 1; clc_empty[slot] collects every consumer's read (loader,
  // publisher, MMA issuer: one arrival each; the 8 softmax warps: one each).
  __shared__ __align__(16) uint4 clc_resp[2];
  __shared__ __align__(8) uint64_t clc_full[2], clc_empty[2];
  constexpr int kClcConsumers = 3 + 8;
  constexpr bool corr = (OPT & kOptCorr) != 0;
  constexpr int PROD = producer_base<OPT>();
  constexpr int ALLOC = corr ? 256 : 0;
  constexpr bool hybrid = corr && (OPT & kOptCorrHybrid) != 0;
  constexpr bool seg = (OPT & kOptSeg) != 0;
  static_assert(!seg || !corr, "kOptSeg: production schedules only");
  // §2.6 (see the grid kernel): tile u of an item opens a segment iff u % seg_tiles == 0.
  const int seg_tiles = seg ? params.seg_tiles : 1;

  const int thread = threadIdx.x;
  const int row = thread & 127;
  const int Sq = params.Sq, Sk = params.Sk;
  const int bh_count = params.B * params.Hkv;
  const int n_items = params.m_blocks * bh_count;
  // Items in the production (LPT) order: item i = (query block m_blocks - 1 - i / bh_count, bh =
  // i % bh_count). Non-causal: grid = min(#SMs, #items), CTA b runs items b, b + grid, ...
  // Causal: grid = #items, CTA b starts with item b and continues with stolen items (clc_*).
  const int grid = int(gridDim.x), cta = int(blockIdx.x);
  const int items = CAUSAL ? 0 : (n_items - cta + grid - 1) / grid;  // non-causal only
  // The CTA's it-th item index (-1: none left). Every role calls it once per it, in order; causal
  // consumers then call clc_consumed(it, warp) after reading.
  auto fetch = [&](int it) -> int {
    if constexpr (!CAUSAL) {
      return it < items ? cta + it * grid : -1;
    } else {
      if (it == 0) return cta;
      const int n = it - 1;
      wait(&clc_full[n & 1], (n >> 1) & 1);
      return clc_query(&clc_resp[n & 1]);
    }
  };
  auto clc_consumed = [&](int it, bool warp) {
    if constexpr (CAUSAL) {
      if (it == 0) return;
      if (warp) {
        __syncwarp();
        arrive_warp_local(&clc_empty[(it - 1) & 1]);
      } else {
        arrive_local(&clc_empty[(it - 1) & 1]);
      }
    }
  };
  // Tiles of an item (= the grid kernel's `updates`): up to the last tile with a valid key for
  // its last live token (§2.2); non-causal: every row sees every key.
  auto tiles_of = [&](int token_begin) {
    if constexpr (!CAUSAL) return (Sk - 1) / 128 + 1;
    const int lk = last_key<CAUSAL>(min(token_begin + cta_tokens - 1, Sq - 1), Sq, Sk);
    return lk < 0 ? 1 : lk / 128 + 1;
  };
  // U0: tiles wave 0 runs (the grid kernel's u0: its tail tile can be fully masked for it).
  constexpr bool skip0 = CAUSAL && skip_wave0_ok<G, OPT>();
  struct Item { int token_begin, batch, kv_head, U, idx, U0; };
  auto item_from = [&](int item) {
    const int m_block = params.m_blocks - 1 - item / bh_count;
    const int bh = item % bh_count;
    const int tb = m_block * cta_tokens, U = tiles_of(tb);
    int U0 = U;
    if constexpr (skip0) {
      const int lk = last_key<CAUSAL>(min(tb + wave_tokens - 1, Sq - 1), Sq, Sk);
      U0 = min(U, lk < 0 ? 1 : lk / 128 + 1);
    }
    return Item{tb, bh / params.Hkv, bh % params.Hkv, U, item, U0};
  };
  // Static schedule only (non-causal kOptCorr paths).
  auto item_at = [&](int it) { return item_from(cta + it * grid); };

  if (thread == 0) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      init_barrier(&loaded_q[i], 1);
      init_barrier(&query_ready[i], 1);
      init_barrier(&output_ready[i], 1);
      init_barrier(&q_free[i], 1);
      init_barrier(&o_free[i], 4);
      init_barrier(&clc_full[i], 1);
      init_barrier(&clc_empty[i], kClcConsumers);
    }
    #pragma unroll
    for (int i = 0; i < kKV; ++i) {
      init_barrier(&loaded_k[i], 1);
      init_barrier(&loaded_v[i], 1);
      init_barrier(&keys_ready[i], 1);
      init_barrier(&values_ready[i], 1);
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      #pragma unroll
      for (int j = 0; j < kKV; ++j) {
        init_barrier(&qk_done[i][j], 1);
        init_barrier(&pv_done[i][j], 1);
      }
      init_barrier(&probabilities[i][0], 8);
      init_barrier(&probabilities[i][1], 4);
      init_barrier(&probabilities[i][2], 4);
      init_barrier(&probabilities[i][3], 4);
      if constexpr (corr) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          init_barrier(&stats_ready[i][j], 4);
          init_barrier(&final_ready[i][j], 4);
          init_barrier(&stats_free[i][j], 4);
        }
      }
    }
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  synchronize_cta();
  if (thread >= ALLOC && thread < ALLOC + 32)
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1;"
                 :: "r"(shared_address(&tmem_slot)), "r"(512) : "memory");
  synchronize_cta();
  const uint32_t tmem = tmem_slot;
  constexpr uint32_t base_instruction = (1u << 4) | (1u << 7) | (1u << 10) | ((128u / 16) << 24);
  constexpr uint32_t qk_instruction = base_instruction | ((128u / 8) << 17);
  constexpr uint32_t pv_instruction = base_instruction | ((128u / 8) << 17) | (1u << 16);

  // Global update g = g0(it) + u (g0 = the CTA's tiles before item it): slot g % kKV, phase
  // (g / kKV) & 1; per-item barriers (Q, output) use phase it & 1. Per-item order (as the
  // production kernel): Q0, K0, Q1, K1, V0, K2, V1, ...
  auto kv_of = [&](int ordinal, int U, bool& is_key, int& u) {  // ordinal >= 1 within an item
    is_key = (ordinal & 1) != 0 && ordinal < 2 * U - 1;
    u = is_key ? (ordinal + 1) / 2 : (ordinal - 1) / 2;
  };
  if (thread >= PROD) {
    if constexpr (corr)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(corr_regs_other<OPT>()));
    else if constexpr (!(OPT & kOptNoMaxnreg))
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(regs_other<OPT>()));
    if (thread == PROD + 64) {
      auto load_kv = [&](bool is_key, int g, const Item& w, int u) {
        const int slot = g % kKV, cycle = g / kKV;
        if (g >= kKV) {
          uint64_t (*done)[kKVMax] = is_key ? qk_done : pv_done;
          wait(&done[0][slot], (cycle - 1) & 1);
          wait(&done[1][slot], (cycle - 1) & 1);
        }
        uint64_t* barrier = is_key ? &loaded_k[slot] : &loaded_v[slot];
        expect_tx(barrier, 32768);
        if (is_key) {
          #pragma unroll
          for (int chunk = 0; chunk < 2; ++chunk)
            load_tile(mapk, s.k[slot] + chunk * 128 * 64, barrier, chunk, w.kv_head, u * 128, w.batch);
        } else {
          #pragma unroll
          for (int chunk = 0; chunk < 2; ++chunk)
            load_tile(mapv, s.v[slot] + chunk * 128 * 64, barrier, chunk, w.kv_head, u * 128, w.batch);
        }
      };
      auto load_q = [&](int wave, int it, const Item& w) {
        if (it > 0) wait(&q_free[wave], (it - 1) & 1);  // every QK of the previous item retired
        expect_tx(&loaded_q[wave], 2 * 16384);
        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk)
          load_tile(mapq, s.q[wave] + chunk * 128 * 64, &loaded_q[wave], chunk, w.kv_head * G,
                    w.token_begin + wave * wave_tokens, w.batch);
      };
      for (int it = 0, g0 = 0;; ++it) {
        const int idx = fetch(it);
        clc_consumed(it, false);
        if (idx < 0) break;
        const Item w = item_from(idx);
        const int U = w.U;
        load_q(0, it, w);
        load_kv(true, g0, w, 0);
        load_q(1, it, w);
        for (int ordinal = 1; ordinal < 2 * U; ++ordinal) {
          bool is_key; int u;
          kv_of(ordinal, U, is_key, u);
          load_kv(is_key, g0 + u, w, u);
        }
        g0 += U;
      }
    } else if (thread == PROD + 96) {
      int fetched = 0;
      for (int it = 0, g0 = 0;; g0 += item_from(fetched).U, ++it) {
        const int idx = fetch(it);
        clc_consumed(it, false);
        if (idx < 0) break;
        fetched = idx;
        const int U = item_from(idx).U;
        wait(&loaded_q[0], it & 1);
        arrive_local(&query_ready[0]);
        wait(&loaded_k[g0 % kKV], (g0 / kKV) & 1);
        arrive_local(&keys_ready[g0 % kKV]);
        wait(&loaded_q[1], it & 1);
        arrive_local(&query_ready[1]);
        for (int ordinal = 1; ordinal < 2 * U; ++ordinal) {
          bool is_key; int u;
          kv_of(ordinal, U, is_key, u);
          const int g = g0 + u, slot = g % kKV, phase = (g / kKV) & 1;
          if (is_key) {
            wait(&loaded_k[slot], phase);
            arrive_local(&keys_ready[slot]);
          } else {
            wait(&loaded_v[slot], phase);
            arrive_local(&values_ready[slot]);
          }
        }
      }
    } else if (CAUSAL && thread == PROD + 32) {
      // CLC scheduler: request n (the CTA's item n + 1) once every consumer has read response
      // n - 1, i.e. has started item n; stop after the first failed request.
      for (int n = 0;; ++n) {
        if (n > 0) wait(&clc_empty[(n - 1) & 1], ((n - 1) >> 1) & 1);
        clc_try_cancel(&clc_resp[n & 1], &clc_full[n & 1]);
        wait(&clc_full[n & 1], (n >> 1) & 1);
        if (clc_query(&clc_resp[n & 1]) < 0) break;
      }
    } else if (thread == PROD) {
      auto qk = [&](int wave, int slot) {
        qk_sequence128(tmem + score_column(wave), descriptor(s.q[wave], false),
                       descriptor(s.k[slot], false), qk_instruction);
        commit_one(&qk_done[wave][slot]);
      };
      int fetched = 0;
      for (int it = 0, g0 = 0;; g0 += item_from(fetched).U, ++it) {
        const int idx = fetch(it);
        clc_consumed(it, false);
        if (idx < 0) break;
        fetched = idx;
        const int U = item_from(idx).U, U0 = item_from(idx).U0;
        wait(&query_ready[0], it & 1);
        wait(&keys_ready[g0 % kKV], (g0 / kKV) & 1);
        qk(0, g0 % kKV);
        wait(&query_ready[1], it & 1);
        qk(1, g0 % kKV);
        int next_open = 0;  // §2.6: next segment start (no modulo, see the grid kernel)
        for (int u = 0; u < U; ++u) {
          const int g = g0 + u, slot = g % kKV, parity = g & 1;
          bool accumulate = u != 0;
          if constexpr (seg) {
            accumulate = u != next_open;
            if (!accumulate) next_open += seg_tiles;
          }
          #pragma unroll 1
          for (int wave = 0; wave < 2; ++wave) {
            if (hybrid && u == 0 && it > 0) {  // the correction's epilogue has read O[wave]
              wait(&o_free[wave], (it - 1) & 1);
              asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            }
            if (skip0 && wave == 0 && u >= U0) {
              // wave 0's skipped tail tile (see the grid kernel): empty commits only
            } else {
            wait_opt<OPT>(&probabilities[wave][0], parity);
            // values_ready(g) also implies K(g + 1) of this item landed (publisher order).
            wait_opt<OPT>(&values_ready[slot], (g / kKV) & 1);
            const uint32_t out = tmem + output_column(wave);
            const uint32_t probability = tmem + score_column(wave);
            const uint64_t values = descriptor(s.v[slot], true);
            if constexpr (OPT & kOptSplit3) {
              pv_keys_0_63(out, probability, values, pv_instruction, accumulate);
              wait_opt<OPT>(&probabilities[wave][2], parity);
              pv_keys_64_95(out, probability, values, pv_instruction, true);
              wait_opt<OPT>(&probabilities[wave][3], parity);
              pv_keys_96_127(out, probability, values, pv_instruction, true);
            } else if constexpr (OPT & kOptSplit96) {
              pv_keys_0_95(out, probability, values, pv_instruction, accumulate);
              wait_opt<OPT>(&probabilities[wave][1], parity);
              pv_keys_96_127(out, probability, values, pv_instruction, true);
            } else if constexpr (OPT & kOptSplit4) {
              pv_keys_0_31(out, probability, values, pv_instruction, accumulate);
              wait_opt<OPT>(&probabilities[wave][1], parity);
              pv_keys_32_63(out, probability, values, pv_instruction, true);
              wait_opt<OPT>(&probabilities[wave][2], parity);
              pv_keys_64_95(out, probability, values, pv_instruction, true);
              wait_opt<OPT>(&probabilities[wave][3], parity);
              pv_keys_96_127(out, probability, values, pv_instruction, true);
            } else {
              pv_keys_0_63(out, probability, values, pv_instruction, accumulate);
              wait_opt<OPT>(&probabilities[wave][1], parity);
              pv_keys_64_127(out, probability, values, pv_instruction, true);
            }
            }
            commit_one(&pv_done[wave][slot]);
            if (u + 1 < U) {
              if (skip0 && wave == 0 && u + 1 >= U0) commit_one(&qk_done[0][(g + 1) % kKV]);
              else qk(wave, (g + 1) % kKV);
            } else {
              commit_one(&q_free[wave]);        // all of this item's QKs of the wave retired
              commit_one(&output_ready[wave]);  // O of the wave final
            }
          }
        }
      }
    }
  } else {
    // Epilogue (§2.4) of one row of one item, straight from TMEM to global (row = one thread,
    // 256 B; s.q, the production staging area, is already being refilled for the next item; a
    // per-warp smem staging pass measured slower). Returns once O's TMEM loads have completed.
    std::conditional_t<seg, SegFold, char> fold;  // kOptSeg: the row's tree, per item
    bool seg_replay = false;
    auto item_epilogue = [&](Item w, int wave, float denominator, float maximum) {
      const int wave_token = w.token_begin + wave * wave_tokens;
      constexpr bool fast_final = (OPT & kOptFastFinal) != 0;
      float inverse;
      if constexpr (fast_final) {
        asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(inverse) : "f"(denominator));
      } else {
        inverse = finalize_inv(denominator);
      }
      const int token = wave_token + row / G;
      const int head = w.kv_head * G + row % G;
      const bool live = token >= 0 && token < Sq;
      __nv_bfloat16* const dst =
          params.out + ((int64_t(w.batch) * Sq + (live ? token : 0)) * params.Hq + head) * 128;
      #pragma unroll
      for (int col = 0; col < 128; col += 16) {
        float values[16];
        load16(tmem + output_column(wave) + col, values);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        uint32_t words[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          float lo = values[2 * j], hi = values[2 * j + 1];
          multiply_pair<(OPT & kOptFtzRescale) != 0>(lo, hi, inverse);
          words[j] = (!fast_final && inverse == 0.0f) ? 0u : pack_bf16x2(lo, hi);
        }
        if (live)
          asm volatile("st.global.v8.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};"
                       :: "l"(dst + col), "r"(words[0]), "r"(words[1]), "r"(words[2]),
                          "r"(words[3]), "r"(words[4]), "r"(words[5]), "r"(words[6]),
                          "r"(words[7]) : "memory");
      }
      if constexpr (!(OPT & kOptNoLse)) {
        if (live)
          params.lse[(int64_t(w.batch) * params.Hq + head) * Sq + token] =
              finalize_lse(maximum, denominator, params.scale_log2);
      }
    };
    if (corr && thread >= 256) {
      // ---- kOptCorr correction warpgroup (see the production kernel). Item it's epilogue of
      // wave w runs at item it + 1's first tile, just before the arrival that lets PV(it + 1, 0, w)
      // overwrite O[w], so it overlaps item it + 1's QK and first softmax tile.
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(corr_regs_correction<OPT>()));
      auto epilogue_of = [&](int it, int wave) {
        wait(&final_ready[wave][it & 1], (it >> 1) & 1);
        const float L = final_lm[wave][it & 1][0][row], M = final_lm[wave][it & 1][1][row];
        wait(&output_ready[wave], it & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        item_epilogue(item_at(it), wave, L, M);
      };
      // Tight loop (see the production kernel's correction): hoisted 32-bit shared addresses.
      const uint32_t stats_at = shared_address(&stats_ready[0][0]);    // + 8 (2w + s)
      const uint32_t alpha_at = shared_address(&alpha_of[0][0][row]);  // + 512 (2w + s)
      const uint32_t prob_at = shared_address(&probabilities[0][0]);   // + 32 w
      const uint32_t free_at = shared_address(&stats_free[0][0]);      // + 8 (2w + s)
      static_assert(!CAUSAL || !corr, "persistent kOptCorr: non-causal only");
      const int U = tiles_of(0);  // non-causal: every item runs the same tiles
      for (int it = 0; it < items; ++it) {
        const int g0 = it * U;
        #pragma unroll 1
        for (int wave = 0; wave < 2; ++wave) {
          if (it > 0) epilogue_of(it - 1, wave);
          asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
          if constexpr (hybrid) {
            // O[wave] read: the MMA may issue item it's first PV into it (o_free).
            if (it > 0) arrive_warp_at<false>(shared_address(&o_free[wave]));
          } else {
            // No rescale at a row's first tile: arrive first (after the previous item's
            // epilogue has read O[wave]; the softmax delegates this arrival), then consume the
            // stats phase.
            arrive_warp_at<false>(prob_at + 32 * wave);
            wait_at(stats_at + 8 * (2 * wave + (g0 & 1)), (g0 >> 1) & 1);
          }
        }
        for (int g = g0 + 1; g < g0 + U; ++g) {
          // Hybrid: stats only for an item's tiles 1.. (n = it (U - 1) + u - 1).
          const uint32_t n = hybrid ? it * (U - 1) + (g - g0) - 1 : g;
          const uint32_t s = n & 1, phase = (n >> 1) & 1;
          #pragma unroll 1
          for (int wave = 0; wave < 2; ++wave) {
            const uint32_t k = 2 * wave + s;
            wait_at(stats_at + 8 * k, phase);
            const float e = load_shared_f32(alpha_at + 512 * k);
            const bool rescale = __any_sync(0xffffffffu, corr_needs_rescale<OPT>(e));
            if (hybrid) arrive_warp_at<false>(free_at + 8 * k);  // after the vote consumed e
            if (rescale) {
              wait_opt<OPT>(&pv_done[wave][(g - 1) % kKV], ((g - 1) / kKV) & 1);
              asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
              correction128<(OPT & kOptFtzRescale) != 0>(tmem + output_column(wave),
                                                               corr_alpha<OPT>(e));
              // Only after a rescale: no tcgen05 op of this warp is unordered otherwise.
              asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            }
            if (!hybrid || rescale) arrive_warp_at<false>(prob_at + 32 * wave);
          }
        }
      }
      if (items > 0) {
        epilogue_of(items - 1, 0);
        epilogue_of(items - 1, 1);
      }
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      asm volatile("bar.sync 2,128;" ::: "memory");
      if (thread < ALLOC + 32) {
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;"
                     :: "r"(tmem), "r"(512) : "memory");
      }
      return;
    }
    if constexpr (corr)
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(corr_regs_softmax<OPT>()));
    else if constexpr (!(OPT & kOptNoMaxnreg))
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(regs_softmax<OPT>()));
    const int wave = thread >> 7;
    float4* const seg_base =
        seg ? params.seg_ws + (int64_t(sm_id() * 2 + wave) * params.seg_depth) * kSegSlotQuads + row
            : nullptr;
    int fetched = 0;
    for (int it = 0, g0 = 0;; g0 += item_from(fetched).U, ++it) {
      const int idx = fetch(it);
      clc_consumed(it, true);
      if (idx < 0) break;
      fetched = idx;
      const Item w = item_from(idx);
      const int U = w.U, UW = wave == 0 ? w.U0 : w.U;  // UW: tiles this wave runs
      // The row's last valid key (non-causal: Sk - 1); tiles before `interior` are unmasked for
      // every row of the wave (its first token has the smallest limit), as in the grid kernel.
      const int wave_token = w.token_begin + wave * wave_tokens;
      const int limit = last_key<CAUSAL>(wave_token + row / G, Sq, Sk);
      const int wave_limit = last_key<CAUSAL>(wave_token, Sq, Sk);
      const int interior = wave_limit < 0 ? 0 : min((wave_limit + 1) / 128, UW);
      // kOptSeg: n_r = ceil(B_r / SEG) segments (§2.6.1), B_r = limit + 1.
      const int n_r = seg ? seg_count(limit + 1, seg_tiles * 128) : 1;
      float maximum = -CUDART_INF_F, denominator = 0.0f;
      bool seg_started = false;  // see the grid kernel
      if constexpr (seg) seg_replay = false;
      // §2.6.2 (see the grid kernel): push leaf seg_k - 1, restart the row state.
      int seg_k = 0;  // kOptSeg: index of the current (finally: the last) segment
      auto run = [&](int lo, int hi, int first) {  // tiles [lo, hi) of the item
        const int mid = max(lo, min(interior, hi));
        for (int u = lo; u < mid; ++u)
          softmax_tile<EMU, OPT, false>(g0 + u, u * 128, limit, wave, tmem, params.scale_log2,
                                        maximum, denominator, qk_done, pv_done, probabilities,
                                        nullptr, nullptr, 2, false, first,
                                        &alpha_of[wave][0][row], &stats_ready[wave][0], &stats_free[wave][0],
                                        hybrid ? it * (U - 1) + u - 1 : g0 + u);
        for (int u = mid; u < hi; ++u)
          softmax_tile<EMU, OPT, true>(g0 + u, u * 128, limit, wave, tmem, params.scale_log2,
                                       maximum, denominator, qk_done, pv_done, probabilities,
                                       nullptr, nullptr, 2, false, first,
                                       &alpha_of[wave][0][row], &stats_ready[wave][0], &stats_free[wave][0],
                                       hybrid ? it * (U - 1) + u - 1 : g0 + u);
      };
      if constexpr (seg) {
        // §2.6 (see the grid kernel): one pass per segment, boundary work outside the tile loops.
        for (int lo = 0; lo < UW; lo += seg_tiles, ++seg_k) {
          if (lo > 0) {
            const int g = g0 + lo;
            wait_opt<OPT>(&pv_done[wave][(g - 1) % kKV], ((g - 1) / kKV) & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if (!seg_started) {
              fold.init(seg_base);
              seg_started = true;
            }
            seg_boundary_push(fold, seg_k - 1 < n_r, maximum, denominator, params.scale_log2,
                              tmem + output_column(wave));
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            maximum = -CUDART_INF_F;
            denominator = 0.0f;
          }
          run(lo, min(lo + seg_tiles, UW), g0 + lo);
        }
        --seg_k;
      } else {
        run(0, UW, g0);
      }
      // Skipped tail tile: its P arrivals keep probabilities[0]'s phases in step with g. They must
      // not count toward the previous tile's phase, so they wait until PV(previous) retired (which
      // the issuer issues only after that phase completed by every warp).
      for (int u = UW; u < U; ++u) {
        wait(&pv_done[wave][(g0 + u - 1) % kKV], ((g0 + u - 1) / kKV) & 1);
        skip_tile_arrivals(probabilities[wave]);
      }
      if constexpr (seg) {
        const bool pushed = seg_k < n_r;  // seg_k: the last segment's index
        if (seg_started && pushed) fold.push_leaf(maximum, denominator, params.scale_log2);
        if (seg_started && fold.ctr.count() > 0) {
          const SegNode root = fold.finish(pushed, params.scale_log2);
          maximum = root.M;
          denominator = root.L;
          seg_replay = !fold.trivial();
        }
      }
      if constexpr (corr) {
        final_lm[wave][it & 1][0][row] = denominator;
        final_lm[wave][it & 1][1][row] = maximum;
        __syncwarp();
        arrive_warp_release(&final_ready[wave][it & 1]);
        continue;
      }
      wait(&output_ready[wave], it & 1);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      if constexpr (seg) seg_root_to_tmem(fold, seg_replay, tmem + output_column(wave));
      item_epilogue(w, wave, denominator, maximum);
      // The next item's first PV overwrites O; it waits for this wave's next P arrivals, which
      // follow these TMEM loads in program order (fenced here).
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    if constexpr (corr) return;
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile("bar.sync 2,256;" ::: "memory");
    if (thread < 32) {
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;"
                   :: "r"(tmem), "r"(512) : "memory");
    }
  }
}

/**
 * Non-causal persistent kernel: the R7 code verbatim (R8 left it unchanged; the generalized kernel
 * above measured 4-6 % slower on non-causal s1k/s2k, so ext.cu launches this one for non-causal).
 */
template <int G, uint64_t EMU, uint64_t OPT>
__global__ __launch_bounds__(threads_of<OPT>(), 1) void hetero_attn_sm100_persistent_kernel_nc(
    const __grid_constant__ CUtensorMap mapq,
    const __grid_constant__ CUtensorMap mapk,
    const __grid_constant__ CUtensorMap mapv,
    const Params params) {
  static_assert(!(OPT & (kOpt2Cta | kOptPair | kOptDescending | kOptNoKVLoad | kOptSeq |
                         kOptProfile | kOptSumAfter | kOptComputeAll | kOptLateArrive |
                         kOptQkSplit)),
                "persistent: production-style schedules only");
  constexpr int wave_tokens = 128 / G;
  constexpr int cta_tokens = 2 * wave_tokens;
  extern __shared__ __align__(1024) unsigned char storage[];
  auto& s = *reinterpret_cast<Shared*>(storage);
  __shared__ __align__(8) uint64_t loaded_q[2], loaded_k[kKVMax], loaded_v[kKVMax];
  __shared__ __align__(8) uint64_t keys_ready[kKVMax], values_ready[kKVMax];
  __shared__ __align__(8) uint64_t qk_done[2][kKVMax], pv_done[2][kKVMax];
  __shared__ __align__(8) uint64_t probabilities[2][4];
  __shared__ __align__(8) uint64_t query_ready[2], output_ready[2], q_free[2];
  // kOptCorr (see the production kernel): alpha per global update g (slot g & 1), final (L, M) per
  // item (slot it & 1: with one tile per item the softmax can finish item it + 1 before the
  // correction has written item it's epilogue).
  __shared__ __align__(8) uint64_t stats_ready[2][2], final_ready[2][2], stats_free[2][2], o_free[2];
  __shared__ float alpha_of[2][2][128];
  __shared__ float final_lm[2][2][2][128];
  __shared__ uint32_t tmem_slot;
  constexpr bool corr = (OPT & kOptCorr) != 0;
  constexpr int PROD = producer_base<OPT>();
  constexpr int ALLOC = corr ? 256 : 0;
  constexpr bool hybrid = corr && (OPT & kOptCorrHybrid) != 0;
  constexpr bool seg = (OPT & kOptSeg) != 0;
  static_assert(!seg || !corr, "kOptSeg: production schedules only");
  // §2.6 (see the grid kernel): tile u of an item opens a segment iff u % seg_tiles == 0.
  const int seg_tiles = seg ? params.seg_tiles : 1;

  const int thread = threadIdx.x;
  const int row = thread & 127;
  const int Sq = params.Sq, Sk = params.Sk;
  const int bh_count = params.B * params.Hkv;
  const int n_items = params.m_blocks * bh_count;
  const int items = (n_items - int(blockIdx.x) + int(gridDim.x) - 1) / int(gridDim.x);
  const int U = (Sk - 1) / 128 + 1;  // tiles per item (non-causal: every row sees every key)
  struct Item { int token_begin, batch, kv_head; };
  auto item_at = [&](int it) {
    const int item = int(blockIdx.x) + it * int(gridDim.x);
    const int m_block = params.m_blocks - 1 - item / bh_count;
    const int bh = item % bh_count;
    return Item{m_block * cta_tokens, bh / params.Hkv, bh % params.Hkv};
  };

  if (thread == 0) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      init_barrier(&loaded_q[i], 1);
      init_barrier(&query_ready[i], 1);
      init_barrier(&output_ready[i], 1);
      init_barrier(&q_free[i], 1);
      init_barrier(&o_free[i], 4);
    }
    #pragma unroll
    for (int i = 0; i < kKV; ++i) {
      init_barrier(&loaded_k[i], 1);
      init_barrier(&loaded_v[i], 1);
      init_barrier(&keys_ready[i], 1);
      init_barrier(&values_ready[i], 1);
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      #pragma unroll
      for (int j = 0; j < kKV; ++j) {
        init_barrier(&qk_done[i][j], 1);
        init_barrier(&pv_done[i][j], 1);
      }
      init_barrier(&probabilities[i][0], 8);
      init_barrier(&probabilities[i][1], 4);
      init_barrier(&probabilities[i][2], 4);
      init_barrier(&probabilities[i][3], 4);
      if constexpr (corr) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          init_barrier(&stats_ready[i][j], 4);
          init_barrier(&final_ready[i][j], 4);
          init_barrier(&stats_free[i][j], 4);
        }
      }
    }
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  synchronize_cta();
  if (thread >= ALLOC && thread < ALLOC + 32)
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1;"
                 :: "r"(shared_address(&tmem_slot)), "r"(512) : "memory");
  synchronize_cta();
  const uint32_t tmem = tmem_slot;
  constexpr uint32_t base_instruction = (1u << 4) | (1u << 7) | (1u << 10) | ((128u / 16) << 24);
  constexpr uint32_t qk_instruction = base_instruction | ((128u / 8) << 17);
  constexpr uint32_t pv_instruction = base_instruction | ((128u / 8) << 17) | (1u << 16);

  // Global update g = it * U + u: slot g % kKV, phase (g / kKV) & 1; per-item barriers (Q, output)
  // use phase it & 1. Per-item order (as the production kernel): Q0, K0, Q1, K1, V0, K2, V1, ...
  auto kv_of = [&](int ordinal, bool& is_key, int& u) {  // ordinal >= 1 within an item
    is_key = (ordinal & 1) != 0 && ordinal < 2 * U - 1;
    u = is_key ? (ordinal + 1) / 2 : (ordinal - 1) / 2;
  };
  if (thread >= PROD) {
    if constexpr (corr)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(corr_regs_other<OPT>()));
    else if constexpr (!(OPT & kOptNoMaxnreg))
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(regs_other<OPT>()));
    if (thread == PROD + 64) {
      auto load_kv = [&](bool is_key, int g, const Item& w, int u) {
        const int slot = g % kKV, cycle = g / kKV;
        if (g >= kKV) {
          uint64_t (*done)[kKVMax] = is_key ? qk_done : pv_done;
          wait(&done[0][slot], (cycle - 1) & 1);
          wait(&done[1][slot], (cycle - 1) & 1);
        }
        uint64_t* barrier = is_key ? &loaded_k[slot] : &loaded_v[slot];
        expect_tx(barrier, 32768);
        if (is_key) {
          #pragma unroll
          for (int chunk = 0; chunk < 2; ++chunk)
            load_tile(mapk, s.k[slot] + chunk * 128 * 64, barrier, chunk, w.kv_head, u * 128, w.batch);
        } else {
          #pragma unroll
          for (int chunk = 0; chunk < 2; ++chunk)
            load_tile(mapv, s.v[slot] + chunk * 128 * 64, barrier, chunk, w.kv_head, u * 128, w.batch);
        }
      };
      auto load_q = [&](int wave, int it, const Item& w) {
        if (it > 0) wait(&q_free[wave], (it - 1) & 1);  // every QK of the previous item retired
        expect_tx(&loaded_q[wave], 2 * 16384);
        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk)
          load_tile(mapq, s.q[wave] + chunk * 128 * 64, &loaded_q[wave], chunk, w.kv_head * G,
                    w.token_begin + wave * wave_tokens, w.batch);
      };
      for (int it = 0; it < items; ++it) {
        const Item w = item_at(it);
        const int g0 = it * U;
        load_q(0, it, w);
        load_kv(true, g0, w, 0);
        load_q(1, it, w);
        for (int ordinal = 1; ordinal < 2 * U; ++ordinal) {
          bool is_key; int u;
          kv_of(ordinal, is_key, u);
          load_kv(is_key, g0 + u, w, u);
        }
      }
    } else if (thread == PROD + 96) {
      for (int it = 0; it < items; ++it) {
        const int g0 = it * U;
        wait(&loaded_q[0], it & 1);
        arrive_local(&query_ready[0]);
        wait(&loaded_k[g0 % kKV], (g0 / kKV) & 1);
        arrive_local(&keys_ready[g0 % kKV]);
        wait(&loaded_q[1], it & 1);
        arrive_local(&query_ready[1]);
        for (int ordinal = 1; ordinal < 2 * U; ++ordinal) {
          bool is_key; int u;
          kv_of(ordinal, is_key, u);
          const int g = g0 + u, slot = g % kKV, phase = (g / kKV) & 1;
          if (is_key) {
            wait(&loaded_k[slot], phase);
            arrive_local(&keys_ready[slot]);
          } else {
            wait(&loaded_v[slot], phase);
            arrive_local(&values_ready[slot]);
          }
        }
      }
    } else if (thread == PROD) {
      auto qk = [&](int wave, int slot) {
        qk_sequence128(tmem + score_column(wave), descriptor(s.q[wave], false),
                       descriptor(s.k[slot], false), qk_instruction);
        commit_one(&qk_done[wave][slot]);
      };
      for (int it = 0; it < items; ++it) {
        const int g0 = it * U;
        wait(&query_ready[0], it & 1);
        wait(&keys_ready[g0 % kKV], (g0 / kKV) & 1);
        qk(0, g0 % kKV);
        wait(&query_ready[1], it & 1);
        qk(1, g0 % kKV);
        int next_open = 0;  // §2.6: next segment start (no modulo, see the grid kernel)
        for (int u = 0; u < U; ++u) {
          const int g = g0 + u, slot = g % kKV, parity = g & 1;
          bool accumulate = u != 0;
          if constexpr (seg) {
            accumulate = u != next_open;
            if (!accumulate) next_open += seg_tiles;
          }
          #pragma unroll 1
          for (int wave = 0; wave < 2; ++wave) {
            if (hybrid && u == 0 && it > 0) {  // the correction's epilogue has read O[wave]
              wait(&o_free[wave], (it - 1) & 1);
              asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            }
            wait_opt<OPT>(&probabilities[wave][0], parity);
            // values_ready(g) also implies K(g + 1) of this item landed (publisher order).
            wait_opt<OPT>(&values_ready[slot], (g / kKV) & 1);
            const uint32_t out = tmem + output_column(wave);
            const uint32_t probability = tmem + score_column(wave);
            const uint64_t values = descriptor(s.v[slot], true);
            if constexpr (OPT & kOptSplit3) {
              pv_keys_0_63(out, probability, values, pv_instruction, accumulate);
              wait_opt<OPT>(&probabilities[wave][2], parity);
              pv_keys_64_95(out, probability, values, pv_instruction, true);
              wait_opt<OPT>(&probabilities[wave][3], parity);
              pv_keys_96_127(out, probability, values, pv_instruction, true);
            } else if constexpr (OPT & kOptSplit96) {
              pv_keys_0_95(out, probability, values, pv_instruction, accumulate);
              wait_opt<OPT>(&probabilities[wave][1], parity);
              pv_keys_96_127(out, probability, values, pv_instruction, true);
            } else if constexpr (OPT & kOptSplit4) {
              pv_keys_0_31(out, probability, values, pv_instruction, accumulate);
              wait_opt<OPT>(&probabilities[wave][1], parity);
              pv_keys_32_63(out, probability, values, pv_instruction, true);
              wait_opt<OPT>(&probabilities[wave][2], parity);
              pv_keys_64_95(out, probability, values, pv_instruction, true);
              wait_opt<OPT>(&probabilities[wave][3], parity);
              pv_keys_96_127(out, probability, values, pv_instruction, true);
            } else {
              pv_keys_0_63(out, probability, values, pv_instruction, accumulate);
              wait_opt<OPT>(&probabilities[wave][1], parity);
              pv_keys_64_127(out, probability, values, pv_instruction, true);
            }
            commit_one(&pv_done[wave][slot]);
            if (u + 1 < U) {
              qk(wave, (g + 1) % kKV);
            } else {
              commit_one(&q_free[wave]);        // all of this item's QKs of the wave retired
              commit_one(&output_ready[wave]);  // O of the wave final
            }
          }
        }
      }
    }
  } else {
    // Epilogue (§2.4) of one row of one item, straight from TMEM to global (row = one thread,
    // 256 B; s.q, the production staging area, is already being refilled for the next item; a
    // per-warp smem staging pass measured slower). Returns once O's TMEM loads have completed.
    std::conditional_t<seg, SegFold, char> fold;  // kOptSeg: the row's tree, per item
    bool seg_replay = false;
    auto item_epilogue = [&](const Item& w, int wave, float denominator, float maximum) {
      const int wave_token = w.token_begin + wave * wave_tokens;
      constexpr bool fast_final = (OPT & kOptFastFinal) != 0;
      float inverse;
      if constexpr (fast_final) {
        asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(inverse) : "f"(denominator));
      } else {
        inverse = finalize_inv(denominator);
      }
      const int token = wave_token + row / G;
      const int head = w.kv_head * G + row % G;
      const bool live = token >= 0 && token < Sq;
      __nv_bfloat16* const dst =
          params.out + ((int64_t(w.batch) * Sq + (live ? token : 0)) * params.Hq + head) * 128;
      #pragma unroll
      for (int col = 0; col < 128; col += 16) {
        float values[16];
        load16(tmem + output_column(wave) + col, values);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        uint32_t words[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          float lo = values[2 * j], hi = values[2 * j + 1];
          multiply_pair<(OPT & kOptFtzRescale) != 0>(lo, hi, inverse);
          words[j] = (!fast_final && inverse == 0.0f) ? 0u : pack_bf16x2(lo, hi);
        }
        if (live)
          asm volatile("st.global.v8.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};"
                       :: "l"(dst + col), "r"(words[0]), "r"(words[1]), "r"(words[2]),
                          "r"(words[3]), "r"(words[4]), "r"(words[5]), "r"(words[6]),
                          "r"(words[7]) : "memory");
      }
      if constexpr (!(OPT & kOptNoLse)) {
        if (live)
          params.lse[(int64_t(w.batch) * params.Hq + head) * Sq + token] =
              finalize_lse(maximum, denominator, params.scale_log2);
      }
    };
    if (corr && thread >= 256) {
      // ---- kOptCorr correction warpgroup (see the production kernel). Item it's epilogue of
      // wave w runs at item it + 1's first tile, just before the arrival that lets PV(it + 1, 0, w)
      // overwrite O[w], so it overlaps item it + 1's QK and first softmax tile.
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(corr_regs_correction<OPT>()));
      auto epilogue_of = [&](int it, int wave) {
        wait(&final_ready[wave][it & 1], (it >> 1) & 1);
        const float L = final_lm[wave][it & 1][0][row], M = final_lm[wave][it & 1][1][row];
        wait(&output_ready[wave], it & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        item_epilogue(item_at(it), wave, L, M);
      };
      // Tight loop (see the production kernel's correction): hoisted 32-bit shared addresses.
      const uint32_t stats_at = shared_address(&stats_ready[0][0]);    // + 8 (2w + s)
      const uint32_t alpha_at = shared_address(&alpha_of[0][0][row]);  // + 512 (2w + s)
      const uint32_t prob_at = shared_address(&probabilities[0][0]);   // + 32 w
      const uint32_t free_at = shared_address(&stats_free[0][0]);      // + 8 (2w + s)
      for (int it = 0; it < items; ++it) {
        const int g0 = it * U;
        #pragma unroll 1
        for (int wave = 0; wave < 2; ++wave) {
          if (it > 0) epilogue_of(it - 1, wave);
          asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
          if constexpr (hybrid) {
            // O[wave] read: the MMA may issue item it's first PV into it (o_free).
            if (it > 0) arrive_warp_at<false>(shared_address(&o_free[wave]));
          } else {
            // No rescale at a row's first tile: arrive first (after the previous item's
            // epilogue has read O[wave]; the softmax delegates this arrival), then consume the
            // stats phase.
            arrive_warp_at<false>(prob_at + 32 * wave);
            wait_at(stats_at + 8 * (2 * wave + (g0 & 1)), (g0 >> 1) & 1);
          }
        }
        for (int g = g0 + 1; g < g0 + U; ++g) {
          // Hybrid: stats only for an item's tiles 1.. (n = it (U - 1) + u - 1).
          const uint32_t n = hybrid ? it * (U - 1) + (g - g0) - 1 : g;
          const uint32_t s = n & 1, phase = (n >> 1) & 1;
          #pragma unroll 1
          for (int wave = 0; wave < 2; ++wave) {
            const uint32_t k = 2 * wave + s;
            wait_at(stats_at + 8 * k, phase);
            const float e = load_shared_f32(alpha_at + 512 * k);
            const bool rescale = __any_sync(0xffffffffu, corr_needs_rescale<OPT>(e));
            if (hybrid) arrive_warp_at<false>(free_at + 8 * k);  // after the vote consumed e
            if (rescale) {
              wait_opt<OPT>(&pv_done[wave][(g - 1) % kKV], ((g - 1) / kKV) & 1);
              asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
              correction128<(OPT & kOptFtzRescale) != 0>(tmem + output_column(wave),
                                                               corr_alpha<OPT>(e));
              // Only after a rescale: no tcgen05 op of this warp is unordered otherwise.
              asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            }
            if (!hybrid || rescale) arrive_warp_at<false>(prob_at + 32 * wave);
          }
        }
      }
      if (items > 0) {
        epilogue_of(items - 1, 0);
        epilogue_of(items - 1, 1);
      }
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      asm volatile("bar.sync 2,128;" ::: "memory");
      if (thread < ALLOC + 32) {
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;"
                     :: "r"(tmem), "r"(512) : "memory");
      }
      return;
    }
    if constexpr (corr)
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(corr_regs_softmax<OPT>()));
    else if constexpr (!(OPT & kOptNoMaxnreg))
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(regs_softmax<OPT>()));
    const int wave = thread >> 7;
    // Non-causal: every row's last valid key is Sk - 1; tiles before `interior` are unmasked.
    const int limit = Sk - 1;
    const int interior = min(Sk / 128, U);
    // kOptSeg: every row has B_r = Sk, n_r = ceil(Sk / SEG) segments (§2.6.1).
    const int n_r = seg ? seg_count(Sk, seg_tiles * 128) : 1;
    float4* const seg_base =
        seg ? params.seg_ws + (int64_t(sm_id() * 2 + wave) * params.seg_depth) * kSegSlotQuads + row
            : nullptr;
    for (int it = 0; it < items; ++it) {
      const int g0 = it * U;
      float maximum = -CUDART_INF_F, denominator = 0.0f;
      bool seg_started = false;  // see the grid kernel
      if constexpr (seg) seg_replay = false;
      // §2.6.2 (see the grid kernel): push leaf seg_k - 1, restart the row state.
      int seg_k = 0;  // kOptSeg: index of the current (finally: the last) segment
      auto run = [&](int lo, int hi, int first) {  // tiles [lo, hi) of the item
        const int mid = max(lo, min(interior, hi));
        for (int u = lo; u < mid; ++u)
          softmax_tile<EMU, OPT, false>(g0 + u, u * 128, limit, wave, tmem, params.scale_log2,
                                        maximum, denominator, qk_done, pv_done, probabilities,
                                        nullptr, nullptr, 2, false, first,
                                        &alpha_of[wave][0][row], &stats_ready[wave][0], &stats_free[wave][0],
                                        hybrid ? it * (U - 1) + u - 1 : g0 + u);
        for (int u = mid; u < hi; ++u)
          softmax_tile<EMU, OPT, true>(g0 + u, u * 128, limit, wave, tmem, params.scale_log2,
                                       maximum, denominator, qk_done, pv_done, probabilities,
                                       nullptr, nullptr, 2, false, first,
                                       &alpha_of[wave][0][row], &stats_ready[wave][0], &stats_free[wave][0],
                                       hybrid ? it * (U - 1) + u - 1 : g0 + u);
      };
      if constexpr (seg) {
        // §2.6 (see the grid kernel): one pass per segment, boundary work outside the tile loops.
        for (int lo = 0; lo < U; lo += seg_tiles, ++seg_k) {
          if (lo > 0) {
            const int g = g0 + lo;
            wait_opt<OPT>(&pv_done[wave][(g - 1) % kKV], ((g - 1) / kKV) & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if (!seg_started) {
              fold.init(seg_base);
              seg_started = true;
            }
            seg_boundary_push(fold, seg_k - 1 < n_r, maximum, denominator, params.scale_log2,
                              tmem + output_column(wave));
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            maximum = -CUDART_INF_F;
            denominator = 0.0f;
          }
          run(lo, min(lo + seg_tiles, U), g0 + lo);
        }
        --seg_k;
      } else {
        run(0, U, g0);
      }
      if constexpr (seg) {
        const bool pushed = seg_k < n_r;  // seg_k: the last segment's index
        if (seg_started && pushed) fold.push_leaf(maximum, denominator, params.scale_log2);
        if (seg_started && fold.ctr.count() > 0) {
          const SegNode root = fold.finish(pushed, params.scale_log2);
          maximum = root.M;
          denominator = root.L;
          seg_replay = !fold.trivial();
        }
      }
      if constexpr (corr) {
        final_lm[wave][it & 1][0][row] = denominator;
        final_lm[wave][it & 1][1][row] = maximum;
        __syncwarp();
        arrive_warp_release(&final_ready[wave][it & 1]);
        continue;
      }
      wait(&output_ready[wave], it & 1);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      if constexpr (seg) seg_root_to_tmem(fold, seg_replay, tmem + output_column(wave));
      item_epilogue(item_at(it), wave, denominator, maximum);
      // The next item's first PV overwrites O; it waits for this wave's next P arrivals, which
      // follow these TMEM loads in program order (fenced here).
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    if constexpr (corr) return;
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile("bar.sync 2,256;" ::: "memory");
    if (thread < 32) {
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;"
                   :: "r"(tmem), "r"(512) : "memory");
    }
  }
}

}  // namespace hetero_sm100
