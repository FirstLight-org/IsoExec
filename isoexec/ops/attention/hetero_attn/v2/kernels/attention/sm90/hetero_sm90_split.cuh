// hetero_sm90_split.cuh -- IsoExec: the SPLIT execution path of recipe `hetero_attn_segtree_v1` (RECIPE §2.6) for the
// variable-length sm_90a kernel. OWNERSHIP ONLY: the leaves, the tree and the finalization are the fold path's.
//
// Fold path (hetero_sm90_segfold.cuh; the default): one work tile walks all its segments in one CTA and folds the
// leaves in place. When a call has fewer work tiles than the device has SMs and each tile walks a long key range
// (chunked prefill of one long sequence), most SMs idle. Split path: one work item per (work tile, segment k);
// the item computes leaf k of every row of the tile exactly as the fold path does (fresh state, first PV with
// accumulate off, §2.6.2) and parks (O, M, L) in a workspace node; this file's combine pass then pushes the
// tile's leaves 0..kb in ascending order through the SAME hetero_sm90::SegFold (the canonical adjacent-pair
// tree, lower index left), finalizes the root by §2.4 (RowPair::finalize / pack_out) and stores the rows of
// the tile's sequence.
//
// A leaf node has the SegFold node layout (17 float4 per consumer thread, chunk-major), written and read by the
// same thread index, so no element is ever re-mapped. Tile `ord` (the scheduler's compact tile index) owns nodes
// [ord * nsplit, ord * nsplit + nsplit) and the 2-int4 table entry `ord`:
//     e[0] = (m_block, head, sequence, state)   state 1 = leaves parked, combine me; 0 = nothing to combine
//     e[1] = (q0, q_len, k_len, k0)             the sequence as the work item saw it
// (state 0: the tile does not exist, has no key -- its +0 / -inf rows were stored by item 0 --, or is poisoned).
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "hetero_sm90_softmax.cuh"
#include "hetero_sm90_segfold.cuh"
#include "hetero_sm90_pack.cuh"

namespace hetero_sm90 {

struct SplitCombineParams {
  const int4* tiles;      // [cap_tiles * 2]
  const float4* part_ws;  // [cap_tiles * nsplit] leaf nodes
  float4* fold_ws;        // SegFold stack: cap_tiles CTAs x seg_nslots nodes
  int nsplit;             // leaf nodes per tile = ceil(max_seqlen_k / SEG)
  int seg_tiles;          // SEG / key tile
  int seg_nslots;
  int block_m;            // packed rows per work tile (128)
  int pack_g;             // G of the tile row map (hetero_sm90_pack.cuh): Hq / Hkv packed, 1 unpacked
  int causal;
  float scale_log2;
  uint16_t* o;            // [T, Hq, D] bf16
  int64_t o_row, o_head;  // element strides
  float* lse;             // [T, Hq]
  int hq;
};

/** One CTA of 256 threads per tile slot; thread t plays consumer thread t of the main kernel (same fragment).
 *  ND = head dim / 8, KeyTile = the head dim's numerical key tile (SegFoldT<ND, KeyTile> is the main kernel's). */
template <int ND, int KeyTile>
__global__ void split_combine_kernel(const SplitCombineParams p) {
  using Fold = SegFoldT<ND, KeyTile>;
  const int tid = threadIdx.x;
  const int4 e0 = p.tiles[2 * blockIdx.x], e1 = p.tiles[2 * blockIdx.x + 1];
  if (e0.w != 1) return;
  const int m_block = e0.x, bidh = e0.y;
  const int q0 = e1.x, q_len = e1.y, k_len = e1.z;
  const PackMap map(p.pack_g, p.block_m);
  const int tpb = map.tpb;
  const TileRange range = tile_range(m_block * tpb, tpb, q_len, k_len, p.causal != 0, KeyTile);
  if (range.n_max <= 0) return;
  // the consumer thread's fragment (mainloop_fwd_sm90.hpp, mma)
  const int row0 = (tid / 128) * 64 + ((tid % 128) / 32) * 16 + (tid % 32) / 4;  // inside the tile
  const int quad = tid % 4;
  const int tok0 = map.token(m_block, row0), tok1 = map.token(m_block, row0 + 8);
  Fold fold;
  fold.init_rows(p.fold_ws, blockIdx.x, p.seg_nslots, tid, p.seg_tiles, range.n_max, tok0, tok1, q_len, k_len,
                 p.causal != 0, p.scale_log2);
  float o[4 * ND], M[2], L[2];
  const float4* leaf = p.part_ws + size_t(blockIdx.x) * size_t(p.nsplit) * Fold::kNodeF4 + tid;
  for (int k = 0; k <= fold.kb; ++k) {
    const float4* nd = leaf + size_t(k) * Fold::kNodeF4;
#pragma unroll
    for (int c = 0; c < ND; ++c) {
      const float4 a = __ldcg(nd + c * Fold::kThreads);
      o[4 * c] = a.x; o[4 * c + 1] = a.y; o[4 * c + 2] = a.z; o[4 * c + 3] = a.w;
    }
    const float4 ml = __ldcg(nd + ND * Fold::kThreads);
    M[0] = ml.x; L[0] = ml.y; M[1] = ml.z; L[1] = ml.w;
    if (k < fold.kb) fold.leaf(k, o, M, L);   // push (clobbers o / M / L)
  }
  fold.finish(o, M, L);                       // (o, M, L) = leaf kb -> the root of every row
  // §2.4
  RowPair<kMufu> sm(p.scale_log2);            // finalize / pack_out do not depend on the exp variant
  sm.M[0] = M[0]; sm.M[1] = M[1]; sm.L[0] = L[0]; sm.L[1] = L[1];
  float inv[2], lse[2];
  sm.finalize(inv, lse);
  uint32_t out[2 * ND];
  RowPair<kMufu>::pack_out<ND>(o, inv, out);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int tok = map.token(m_block, row0 + 8 * h);
    const int head = map.head(bidh, row0 + 8 * h);
    if (tok < q_len) {
      // word 2j + h = columns (8j + 2 quad, 8j + 2 quad + 1) of this row: uint32 index 4j + quad
      uint32_t* dst = reinterpret_cast<uint32_t*>(p.o + (int64_t(q0 + tok) * p.o_row + int64_t(head) * p.o_head));
#pragma unroll
      for (int j = 0; j < ND; ++j) dst[4 * j + quad] = out[2 * j + h];
      if (quad == 0) p.lse[int64_t(q0 + tok) * p.hq + head] = lse[h];
    }
  }
}

}  // namespace hetero_sm90
