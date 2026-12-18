// IsoExec segment split (recipe sm90_fa3_segsplit, gqa_sm90/spec.py): THE merge of two segment results.
// Not part of upstream FlashAttention-3. Included by both places that fold segments -- the attention
// kernel's in-CTA fold (mainloop_fwd_sm90_tma_gmma_ws.hpp, the saturated path) and the combine kernel
// (seg_combine.cu, the split path) -- so the two run one definition, op for op.
//
// A segment result is FA3's finalized pair for one row: O (fp32, already multiplied by FA3's 1/L) and
// lse = M * scale * ln2 + log(L) (natural log, -inf when the segment holds no key of the row).
// The merge over a row's segments 0..n-1 is the schedule policy's ADJACENT TREE (schedule_policy.py rule 3;
// alloy Tree): pair (0,1), (2,3), ..., an unpaired last element carried up, repeated until one remains.
// Equivalently: left-aligned blocks of 2^j segments (the set bits of n, high to low), each a perfect pairwise
// tree, and the blocks merged right-nested, merge(B0, merge(B1, ...)). Both call sites meet the segments
// newest first (FA3 walks KV tiles in descending order), so they run tree_step below: the finished segment
// s merges with the already-reduced upper sibling of every level whose pair it completes, then either
// waits in the slot of its level or, when its block is complete, merges with the reduced upper blocks (the
// suffix slot). Slots: tree_slots(n) per row (1 if n <= 2, else bit_length(n)); the suffix is the last.
// An empty segment (lse == -inf) is the identity of merge, so trailing empty segments (rows of a tile whose
// border lies below the tile's last segment) leave the tree of the row's own segments unchanged.
//
// merge(a = lower segment, b = upper segment), per row, then per element:
//     b empty (lse_b == -inf): a, verbatim          a empty: b, verbatim
//     m   = max(lse_a, lse_b)
//     w_a = ex2.approx.ftz((lse_a - m) * log2(e)),  w_b likewise       (__fsub_rn, __fmul_rn)
//     S   = w_a + w_b;  inv = 1 / S (IEEE);  c_a = w_a * inv;  c_b = w_b * inv
//     o   = fma(c_b, o_b, c_a * o_a)                                      (__fmul_rn, then __fmaf_rn)
//     lse = m + lg2.approx.ftz(S) * ln2
// Every operation is an explicit intrinsic or PTX instruction, so neither FA3's --use_fast_math profile
// nor FMA contraction can make the two call sites differ.

#pragma once

#include <cmath>

namespace isoexec_seg {

__device__ __forceinline__ float ex2_approx_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float lg2_approx_ftz(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// The per-row part of merge(a, b) for two non-empty results: the two weights and the merged lse.
struct MergeCoef {
    float c_a, c_b, lse;
};

__device__ __forceinline__ MergeCoef merge_coef(float lse_a, float lse_b) {
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    float const m = fmaxf(lse_a, lse_b);
    float const w_a = ex2_approx_ftz(__fmul_rn(__fsub_rn(lse_a, m), kLog2e));
    float const w_b = ex2_approx_ftz(__fmul_rn(__fsub_rn(lse_b, m), kLog2e));
    float const S = __fadd_rn(w_a, w_b);
    float const inv = __fdiv_rn(1.f, S);
    return {__fmul_rn(w_a, inv), __fmul_rn(w_b, inv), __fadd_rn(m, __fmul_rn(lg2_approx_ftz(S), kLn2))};
}

// The per-element part: a is the lower segment's element, b the upper's.
__device__ __forceinline__ float merge_elem(MergeCoef const& c, float o_a, float o_b) {
    return __fmaf_rn(c.c_b, o_b, __fmul_rn(c.c_a, o_a));
}

// The adjacent tree, as the plan the two call sites execute for segment s of n (s = n-1 .. 0).
__host__ __device__ __forceinline__ int ilog2(unsigned x) {  // floor(log2(x)), x > 0
#ifdef __CUDA_ARCH__
    return 31 - __clz(int(x));
#else
    return 31 - __builtin_clz(x);
#endif
}

__host__ __device__ __forceinline__ int tree_slots(int n) {
    return n <= 2 ? 1 : ilog2(unsigned(n)) + 1;  // bit_length(n): levels 0 .. b-2 plus the suffix slot b-1
}

struct TreeStep {
    int merges;   // merge the state with the slots of levels 0 .. merges-1 (upper siblings), in that order
    bool block_done;  // then: the state is a whole block -> merge with the suffix slot if has_suffix
    bool has_suffix;
    int store_slot;   // then store the state here (-1: s == 0, the state is the result)
};

// Segment s of n (0 <= s < n): the blocks of the tree are n's set bits, largest first, so s lies in the block
// of the highest bit d where s and n differ (n has it, s does not): [n with bits <= d cleared, + 2^d). Within
// the block, at offset i, s completes the pairs of levels 0 .. ctz(i)-1 (all d of them when i == 0, the
// block's first segment, which completes the block).
__host__ __device__ __forceinline__ TreeStep tree_step(int s, int n) {
    unsigned const un = unsigned(n), us = unsigned(s);
    int const d = ilog2(us ^ un);
    unsigned const low = (1u << d) - 1u;
    unsigned const i = us & low;
    TreeStep t;
#ifdef __CUDA_ARCH__
    t.merges = i == 0 ? d : __ffs(int(i)) - 1;
#else
    t.merges = i == 0 ? d : __builtin_ctz(i);
#endif
    t.block_done = i == 0;
    t.has_suffix = (un & low) != 0;
    t.store_slot = t.block_done ? (s == 0 ? -1 : tree_slots(n) - 1) : t.merges;
    return t;
}

}  // namespace isoexec_seg
