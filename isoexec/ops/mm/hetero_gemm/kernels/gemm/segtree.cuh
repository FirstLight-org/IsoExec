// hetero_gemm_segtree_v1 (kernels/RECIPE.md §1.1): THE merge tree. Every kernel that evaluates any part of
// the segment tree -- the reference combine kernel, the mma.sync decode path's last-CTA fold, the tcgen05
// epilogue (on-chip subtree + last-CTA fold) and the wgmma mainloop's register or parked (global) stack -- includes this header
// and calls these functions; there is no second implementation.
//
// Definition. S = 2^L segment results x[0..S) (FP32, each an independent §1 K16 chain from zero). Level 0
// adds adjacent pairs (x0 + x1), (x2 + x3), ...; each later level applies the same rule to the previous
// level's outputs; the single remaining value is the root. Every add is `add.rn.f32` (no FTZ) with the lower
// index as the left operand. S is a power of two, so no node is ever unpaired. (IEEE addition is
// commutative, so "lower index left" does not change bits; it is kept so the program text is unique.)
//
// Decomposition used by the kernels (exact, not an approximation): for S = 2^L and an aligned run of
// spc = 2^l leaves [g*spc, (g+1)*spc), the subtree root over the run is the level-l node g of the full tree.
// So a CTA may evaluate the subtree of the segments it owns and publish that root; whoever finishes the
// tree evaluates the remaining L - l levels over the S/spc roots in index order.
//
// `Stack` (and `ParkedStack`, same schedule via `climb`) evaluates the tree incrementally while leaves arrive in ascending order (binary-counter form):
// pushing leaf s combines it with the stored left siblings for every trailing 1 bit of s, and stores it at
// the first 0 bit. After the last leaf (s = n - 1) the root is in the caller's array. Each internal node
// is formed exactly once, as add(left subtree root, right subtree root) -- the same adds as the level-order
// definition, so the result is bit-identical to it (unit-tested by gemm/suite.py against the reference,
// which evaluates level order).
#pragma once

#include <cstdint>

namespace hetero_segtree {

//: The tree's only arithmetic: FP32 add, round to nearest even, no flush to zero.
__device__ __forceinline__ float add(float left, float right) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(left), "f"(right));
  return r;
}

//: log2 of a power of two (S, spc, splits); host and device.
__host__ __device__ constexpr int ilog2(int n) { return n <= 1 ? 0 : 1 + ilog2(n >> 1); }

//: Level-order evaluation of the whole tree over n = 2^L leaves held in `v` (destroyed). Compile-time n.
template <int N>
__device__ __forceinline__ float reduce(float (&v)[N]) {
  static_assert((N & (N - 1)) == 0 && N >= 1, "segment count is a power of two");
#pragma unroll
  for (int w = 1; w < N; w *= 2)
#pragma unroll
    for (int i = 0; i + w < N; i += 2 * w) v[i] = add(v[i], v[i + w]);
  return v[0];
}

//: The incremental (binary-counter) schedule shared by Stack and ParkedStack: for leaf `s` of a tree with
//: 2^levels leaves (levels <= MAXL), calls fold(l) (x = add(stored[l], x): the left sibling subtree root is the
//: left operand) for every trailing 1 bit of s and then store(l) (stored[l] = x) at the first 0 bit. Returns
//: true when s == 2^levels - 1 (x is the root). Branch-free in the level index: every l is a compile-time
//: constant, so register storage stays in registers.
template <int MAXL, class Store, class Fold>
__device__ __forceinline__ bool climb(int s, int levels, Store &&store, Fold &&fold) {
  bool open = true;   // still climbing: every lower bit of s was 1
#pragma unroll
  for (int l = 0; l < MAXL; ++l) {
    const bool here = open && l < levels;
    const bool right = ((s >> l) & 1) != 0;
    if (here && !right) store(l);
    if (here && right) fold(l);
    open = open && (l >= levels || right);
  }
  return open;
}

//: Incremental evaluator for up to 2^MAXL leaves of W lanes each (W independent trees evaluated in lock
//: step, e.g. the 16 or 32 columns a thread owns). Storage: MAXL x W floats in registers.
template <int MAXL, int W>
struct Stack {
  float v[MAXL > 0 ? MAXL : 1][W];

  //: Push leaf `s` of a tree with 2^levels leaves (levels <= MAXL); `x` holds the leaf and, when this
  //: returns true (s == 2^levels - 1), the root. `X` is any W-element view with x[i] -> float&
  //: (a float[W] array or a CuTe register fragment).
  template <class X>
  __device__ __forceinline__ bool push(X &x, int s, int levels) {
    return climb<MAXL>(
        s, levels,
        [&](int l) {
#pragma unroll
          for (int i = 0; i < W; ++i) v[l][i] = x[i];
        },
        [&](int l) {
#pragma unroll
          for (int i = 0; i < W; ++i) x[i] = add(v[l][i], x[i]);
        });
  }
};

//: The same evaluator with the stored left-sibling roots parked in global memory instead of registers (for
//: tiles whose accumulator fragment leaves no room for a second one, e.g. the sm90 128x256 cooperative tile).
//: Each of NT threads owns a private region: element (l, i) of thread t lives at float4 index
//: (l * W/4 + i/4) * NT + t, lane i % 4 (coalesced 16-byte accesses at compile-time offsets from one base
//: pointer; only the owning thread ever reads it back, so program order alone makes the store visible).
//: Values pass through unchanged (a 32-bit store / load is exact); the arithmetic is the same add() as Stack.
template <int MAXL, int W, int NT>
struct ParkedStack {
  static_assert(W % 4 == 0, "parked lanes are moved as float4");
  static constexpr int kFoldBatch = 12;
  float4 *base;   // this thread's region: element (l, i) at base[(l * W/4 + i/4) * NT], lane i % 4

  template <class X>
  __device__ __forceinline__ bool push(X &x, int s, int levels) {
    return climb<MAXL>(
        s, levels,
        [&](int l) {
#pragma unroll
          for (int j = 0; j < W / 4; ++j)
            __stcg(base + (l * (W / 4) + j) * NT, make_float4(x[4 * j], x[4 * j + 1], x[4 * j + 2], x[4 * j + 3]));
        },
        [&](int l) {
#pragma unroll
          for (int j = 0; j < W / 4; ++j) {
            const float4 p = __ldcg(base + (l * (W / 4) + j) * NT);
            x[4 * j] = add(p.x, x[4 * j]);
            x[4 * j + 1] = add(p.y, x[4 * j + 1]);
            x[4 * j + 2] = add(p.z, x[4 * j + 2]);
            x[4 * j + 3] = add(p.w, x[4 * j + 3]);
            // at most kFoldBatch 16-byte loads in flight: unbounded, ptxas hoists all W/4 of them and the
            // 128-accumulator sm90 tiles spill (a CTA-scope fence is the only barrier ptxas does not move loads across)
            if (j % kFoldBatch == kFoldBatch - 1 && j + 1 < W / 4) __threadfence_block();
          }
        });
  }
};

}  // namespace hetero_segtree
