// hetero_sm90_pack.cuh -- IsoExec: the row map of a work tile of the variable-length sm_90a kernel (PackGQA).
// OWNERSHIP ONLY: which (query token, query head) a tile row is. A row's program does not depend on it.
//
// A work tile has block_m (128) rows and belongs to one kv head (packed) or one q head (unpacked, G = 1).
// Packed, it holds tpb = block_m / G WHOLE tokens x the G = Hq / Hkv query heads of the kv head:
//     row r < tpb * G  ->  token r / G of the block, head r % G of the group
// so a tile is one TMA box (64 d, G heads, tpb tokens) of q / out [T, Hq, D] for ANY ratio G; when G does not
// divide block_m (3, 6, ...: 126 of 128 rows) the last rows are padding: never loaded (their shared-memory rows
// keep whatever they held), never stored, and -- rows being independent in every step of the kernel -- without
// effect on the others.
#pragma once
#include <cuda_runtime.h>

namespace hetero_sm90 {

struct PackMap {
  static constexpr int kPad = 1 << 29;  // token index of a padding row: beyond every sequence
  int G, tpb;
  __host__ __device__ PackMap(int G_, int block_m) : G(G_ > 0 ? G_ : 1), tpb(block_m / (G_ > 0 ? G_ : 1)) {}
  /** rows of the tile that are (token, head) rows */
  __host__ __device__ int rows() const { return tpb * G; }
  /** token index inside its sequence of row r of block m_block (kPad: padding row) */
  __host__ __device__ int token(int m_block, int r) const {
    const int t = r / G;
    return t < tpb ? m_block * tpb + t : kPad;
  }
  /** query head of row r of a tile of head group `group` (kv head when packed, q head when G = 1) */
  __host__ __device__ int head(int group, int r) const { return group * G + r % G; }
};

}  // namespace hetero_sm90
