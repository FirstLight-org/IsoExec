// hetero_sm90_segfold.cuh -- recipe `hetero_attn_segtree_v1` (kernels/RECIPE.md §2.6) on the H100 kernel's
// per-thread accumulator fragment: the in-CTA fold of a row's segment leaves by the canonical adjacent-pair
// tree. Architecture neutral (sm_80+): the sm_90a mainloop and the B200 stand-in harness (tests/frag_harness.cu)
// call these exact functions.
//
// Fragment: thread `tid` (0..255 of the two consumer warpgroups) owns rows h = 0, 1 (row0, row0 + 8) and the
// O registers o[4*j + 2*h + e] (hetero_sm90_softmax.cuh convention); M[h], L[h] are quad-replicated, so every
// lane of the quad folds its own row fragment with no cross-lane traffic at all.
//
// The tree = hetero_attn::SegTreeCounter (attention/common/hetero_segtree.cuh), evaluated with the CURRENT node
// in registers and the pending complete blocks in a per-CTA workspace (L2-resident; it is written once and read
// once per leaf):
//   * leaf k (0-based, pushed in ascending order) of a row that is not its last: the stack holds the
//     popcount(k) complete blocks of k's binary decomposition; the leaf is merged (as the RIGHT operand) with
//     the t = trailing_ones(k) top entries, top down, then stored at stack position popcount(k) - t. This is
//     exactly SegTreeCounter::push (merge(stk[top-2], stk[top-1]) while the two top sizes are equal).
//   * the row's last leaf k_r: merged with ALL popcount(k_r) entries top down = push + finish (finish folds
//     right to left). The result is the root (§2.6.4), finalized by §2.4 in the epilogue as in v1.
//   The merge operator is hetero_attn::merge_scales / merge_o / merge_l (§2.6.3), lower index always left.
// The stack positions are a function of k only, so every row that is still pushing sees the same stack;
// rows stop pushing after their own last segment (causal: k_r < the block's last segment), and a root
// produced before the block's last segment is parked in a per-row root slot and reloaded at the end
// (the block's later segments reuse the O registers). A row with n_r = 1 never touches the workspace:
// its leaf IS the root, bit-identical to v1. Rows without keys (k_r = -1) never push and keep L = 0.
//
// Workspace of one CTA: nodes n = 0 (root), 1 + p (stack position p), each 17 float4 per thread
// [16 x O chunk c = o[4c .. 4c+3] = (h0,e0)(h0,e1)(h1,e0)(h1,e1)] + [M0, L0, M1, L1], chunk-major over the
// 256 threads (coalesced). Each thread reads only what it wrote itself (same-thread program order; .cg
// accesses so L1 never serves a stale line), and writes only the halves of rows that own the data.
#pragma once
#include <cstdint>
#include "hetero_segtree.cuh"

namespace hetero_sm90 {

// ND = 8-column blocks of the O fragment (head dim / 8), KeyTile = keys per numerical tile: (16, 128) for head dim
// 128, (32, 64) for head dim 256 (the text above is written for the former; the latter has ND + 1 = 33 chunks).
template <int ND, int KeyTile>
struct SegFoldT {
  static constexpr int kThreads = 256;  // two consumer warpgroups
  static constexpr int kChunks = ND + 1;  // ND O chunks + {M0, L0, M1, L1}
  static constexpr int kNodeF4 = kChunks * kThreads;

  /** Workspace nodes per CTA for rows of at most n_seg segments: max stack size + 1 root; 0 if n_seg <= 1. */
  __host__ __device__ static int nslots(int n_seg) {
    if (n_seg <= 1) return 0;
    int bits = 0;
    for (int m = n_seg - 1; m; m >>= 1) ++bits;  // stack after pushing leaf k <= n-2 holds popcount(k+1) <= bits(n-1)
    return bits + 1;
  }
  /** Workspace bytes for `ctas` CTAs. */
  __host__ __device__ static size_t bytes(int ctas, int n_seg) {
    return size_t(ctas) * size_t(nslots(n_seg)) * kNodeF4 * sizeof(float4);
  }

  float4* ws;     // this CTA's nodes, offset by tid
  int kb;         // the block's last segment (it holds the block's last processed tile)
  int klast[2];   // per row: last segment holding one of its keys (-1: none); padding rows = kb
  float scale_log2;

  /**
   * ws_all: workspace base; cta: this CTA's slot; nslots: nodes per CTA; seg_tiles = SEG / KeyTile; n_max: tiles
   * processed by the block (> 0); row0: the thread's first row (second = row0 + 8).
   */
  __device__ __forceinline__ void init(float4* ws_all, int cta, int nslots_, int tid, int seg_tiles, int n_max,
                                       int row0, int Sq, int Sk, bool causal, float scale_log2_) {
    init_rows(ws_all, cta, nslots_, tid, seg_tiles, n_max, row0, row0 + 8, Sq, Sk, causal, scale_log2_);
  }
  /** init with the query (token) index of each of the thread's two rows (PackGQA: packed (token, head) rows). */
  __device__ __forceinline__ void init_rows(float4* ws_all, int cta, int nslots_, int tid, int seg_tiles, int n_max,
                                            int i0, int i1, int Sq, int Sk, bool causal, float scale_log2_) {
    ws = ws_all + size_t(cta) * size_t(nslots_) * kNodeF4 + tid;
    kb = (n_max - 1) / seg_tiles;
    scale_log2 = scale_log2_;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int i = h == 0 ? i0 : i1;
      if (i >= Sq) { klast[h] = kb; continue; }  // padding row: never stored; behave like a full row
      const int border = causal ? min(Sk, i + Sk - Sq + 1) : Sk;  // §2.6.1: valid keys [0, border)
      klast[h] = border <= 0 ? -1 : min(((border - 1) / KeyTile) / seg_tiles, kb);
    }
  }

  __device__ __forceinline__ float4* node(int n) const { return ws + n * kNodeF4; }

  /** cur(rows p0/p1) = merge(node n, cur): the stored node is the LEFT (lower-index) operand. */
  __device__ __forceinline__ void merge_from(int n, float (&o)[4 * ND], float (&M)[2], float (&L)[2], bool p0,
                                             bool p1) const {
    const float4* nd = node(n);
    const float4 ml = __ldcg(nd + ND * kThreads);
    const hetero_attn::MergeScales s0 = hetero_attn::merge_scales(ml.x, M[0], scale_log2);
    const hetero_attn::MergeScales s1 = hetero_attn::merge_scales(ml.z, M[1], scale_log2);
#pragma unroll
    for (int c = 0; c < ND; ++c) {
      const float4 a = __ldcg(nd + c * kThreads);
      if (p0) {
        o[4 * c + 0] = hetero_attn::merge_o(a.x, o[4 * c + 0], s0);
        o[4 * c + 1] = hetero_attn::merge_o(a.y, o[4 * c + 1], s0);
      }
      if (p1) {
        o[4 * c + 2] = hetero_attn::merge_o(a.z, o[4 * c + 2], s1);
        o[4 * c + 3] = hetero_attn::merge_o(a.w, o[4 * c + 3], s1);
      }
    }
    if (p0) { L[0] = hetero_attn::merge_l(ml.y, L[0], s0); M[0] = s0.M; }
    if (p1) { L[1] = hetero_attn::merge_l(ml.w, L[1], s1); M[1] = s1.M; }
  }

  /** node n := cur for rows w0 / w1 (the other row's half is left untouched). */
  __device__ __forceinline__ void store(int n, const float (&o)[4 * ND], const float (&M)[2], const float (&L)[2],
                                        bool w0, bool w1) const {
    float4* nd = node(n);
    if (w0 && w1) {
#pragma unroll
      for (int c = 0; c < ND; ++c) __stcg(nd + c * kThreads, make_float4(o[4 * c], o[4 * c + 1], o[4 * c + 2], o[4 * c + 3]));
      __stcg(nd + ND * kThreads, make_float4(M[0], L[0], M[1], L[1]));
    } else {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (!(h == 0 ? w0 : w1)) continue;
#pragma unroll
        for (int c = 0; c < ND; ++c)
          __stcg(reinterpret_cast<float2*>(nd + c * kThreads) + h, make_float2(o[4 * c + 2 * h], o[4 * c + 2 * h + 1]));
        __stcg(reinterpret_cast<float2*>(nd + ND * kThreads) + h, make_float2(M[h], L[h]));
      }
    }
  }

  /**
   * Leaf k < kb of the block is complete: (o, M, L) = the leaf (§2.6.2: fresh state, first PV accumulate-off).
   * Folds it into the tree for every row that owns segment k. o / M / L are clobbered (the caller starts the
   * next segment from a fresh state and an accumulate-off PV).
   */
  __device__ __forceinline__ void leaf(int k, float (&o)[4 * ND], float (&M)[2], float (&L)[2]) const {
    const int top = __popc(k), t = __ffs(~k) - 1;  // stack size; trailing ones of k
    bool push[2], fin[2];
    int nm[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      push[h] = k <= klast[h];
      fin[h] = k == klast[h];
      nm[h] = !push[h] ? 0 : (fin[h] ? top : t);
    }
    const int nmax = max(nm[0], nm[1]);
    for (int i = 0; i < nmax; ++i) merge_from(1 + (top - 1 - i), o, M, L, i < nm[0], i < nm[1]);
    const bool st0 = push[0] && !fin[0], st1 = push[1] && !fin[1];
    if (st0 || st1) store(1 + (top - t), o, M, L, st0, st1);
    if (fin[0] || fin[1]) store(0, o, M, L, fin[0], fin[1]);  // root of a row that ends before the block
  }

  /**
   * After the block's last segment kb: (o, M, L) = leaf kb. Leaves the tree root of each row in (o, M, L)
   * for §2.4 finalization. Rows without keys keep their (L = 0) state.
   */
  __device__ __forceinline__ void finish(float (&o)[4 * ND], float (&M)[2], float (&L)[2]) const {
    if (kb == 0) return;  // one segment: the leaf is the root (v1 bits)
    const int top = __popc(kb);
    const int nm0 = klast[0] == kb ? top : 0, nm1 = klast[1] == kb ? top : 0;
    const int nmax = max(nm0, nm1);
    for (int i = 0; i < nmax; ++i) merge_from(1 + (top - 1 - i), o, M, L, i < nm0, i < nm1);
    const bool r0 = klast[0] >= 0 && klast[0] < kb, r1 = klast[1] >= 0 && klast[1] < kb;
    if (r0 || r1) {
      const float4* nd = node(0);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (!(h == 0 ? r0 : r1)) continue;
#pragma unroll
        for (int c = 0; c < ND; ++c) {
          const float2 a = __ldcg(reinterpret_cast<const float2*>(nd + c * kThreads) + h);
          o[4 * c + 2 * h] = a.x;
          o[4 * c + 2 * h + 1] = a.y;
        }
        const float2 ml = __ldcg(reinterpret_cast<const float2*>(nd + ND * kThreads) + h);
        M[h] = ml.x;
        L[h] = ml.y;
      }
    }
  }
};

using SegFold = SegFoldT<16, 128>;  // head dim 128

}  // namespace hetero_sm90
