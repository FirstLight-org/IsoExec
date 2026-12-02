/**
 * hetero_segtree.cuh — the merge tree of recipe `hetero_attn_segtree_v1` (kernels/RECIPE.md §2.6),
 * shared by every kernel that evaluates any level of it (reference, decode leaf/combine, later the
 * prefill folds). One definition of the merge operator and of the tree shape.
 *
 * ---------------------------------------------------------------------------- STABLE API
 * namespace hetero_attn
 *   seg_count(border, seg)              n_r = ceil(B_r / SEG); 0 if B_r <= 0; 1 if SEG == 0 (= infinity)
 *   struct MergeScales { M, sa, sb }
 *   merge_scales(aM, bM, scale_log2)    M = fmaxf; s = ex2.approx.ftz(mul.rn(sub.rn(x.M, M), scale_log2))
 *   merge_o(ao, bo, s)                  add.rn.f32(mul.rn.f32(ao, sa), mul.rn.f32(bo, sb))     (non-FTZ)
 *   merge_l(aL, bL, s)                  add.rn.ftz.f32(mul.rn.ftz.f32(aL, sa), mul.rn.ftz.f32(bL, sb))
 *   SegTreeCounter<Node, kMaxDepth>     streaming binary counter over leaves 0, 1, 2, ... (push in
 *                                       ascending segment order), finish() -> root. Performs exactly the
 *                                       n-1 merges of the canonical adjacent-pair tree:
 *                                       level 0 pairs (0,1),(2,3),...; an unpaired node is carried
 *                                       verbatim; the lower index is always the left operand.
 *     `merge(Node& a, const Node& b)` is a caller functor that writes merge(a, b) into a.
 *
 *   Why the counter IS the canonical tree: the level tree over n leaves pairs the complete block
 *   [0, 2^L) (2^L the largest power of two < n) with the level tree over [2^L, n) at its top level
 *   (an aligned suffix's level tree is the same construction shifted). The counter keeps the complete
 *   blocks of n's binary decomposition, each merged as its own balanced tree, and finish() folds them
 *   right to left: blk_0 (+) (blk_1 (+) (... (+) blk_last)) -- the same recursion.
 * ---------------------------------------------------------------------------------------
 */
#pragma once
#include "hetero_softmax.cuh"

namespace hetero_attn {

/** §2.6.1: number of segments of a row with border `border` (keys [0, border) valid). seg <= 0 = infinity. */
__host__ __device__ __forceinline__ int seg_count(int border, int seg) {
  if (border <= 0) return 0;
  if (seg <= 0) return 1;
  return (border + seg - 1) / seg;
}

struct MergeScales { float M, sa, sb; };

/** §2.6.3: M = fmaxf(a.M, b.M); sa/sb = ex2.approx.ftz(__fmul_rn(__fsub_rn(x.M, M), scale_log2)). */
__device__ __forceinline__ MergeScales merge_scales(float aM, float bM, float scale_log2) {
  MergeScales s;
  s.M = max_f32(aM, bM);
  s.sa = ex2(mul_rn(sub_rn(aM, s.M), scale_log2));
  s.sb = ex2(mul_rn(sub_rn(bM, s.M), scale_log2));
  return s;
}

/** §2.6.3: O = add.rn.f32(mul.rn.f32(a.O, sa), mul.rn.f32(b.O, sb)) — non-FTZ, left term first. */
__device__ __forceinline__ float merge_o(float ao, float bo, const MergeScales& s) {
  return add_rn(mul_rn(ao, s.sa), mul_rn(bo, s.sb));
}

/** §2.6.3: L = add.rn.ftz.f32(mul.rn.ftz.f32(a.L, sa), mul.rn.ftz.f32(b.L, sb)). */
__device__ __forceinline__ float merge_l(float aL, float bL, const MergeScales& s) {
  return add_ftz(mul_ftz(aL, s.sa), mul_ftz(bL, s.sb));
}

/**
 * Streaming binary counter evaluating the canonical adjacent-pair tree (see header comment).
 * kMaxDepth >= floor(log2(n)) + 1 for n leaves (24 covers n < 2^23). The stack is dynamically
 * indexed, so it lives in local memory; that is execution, not numerics.
 */
template <class Node, int kMaxDepth = 24>
struct SegTreeCounter {
  Node stk[kMaxDepth];
  int size[kMaxDepth];
  int top;

  __device__ __forceinline__ void init() { top = 0; }
  __device__ __forceinline__ int count() const { return top; }

  template <class Merge>
  __device__ __forceinline__ void push(const Node& leaf, Merge merge) {
    stk[top] = leaf;
    size[top] = 1;
    ++top;
    while (top >= 2 && size[top - 1] == size[top - 2]) {
      merge(stk[top - 2], stk[top - 1]);  // lower index (deeper entry) is the left operand
      size[top - 2] *= 2;
      --top;
    }
  }

  /** Folds the remaining complete blocks right to left; returns the root (top must be >= 1). */
  template <class Merge>
  __device__ __forceinline__ Node& finish(Merge merge) {
    while (top >= 2) {
      merge(stk[top - 2], stk[top - 1]);
      size[top - 2] += size[top - 1];
      --top;
    }
    return stk[0];
  }
};

}  // namespace hetero_attn
