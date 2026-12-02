/**
 * hetero_varlen.cuh -- per-sequence lengths and K/V addressing of a variable-length call (IsoExec addition).
 *
 * OWNERSHIP ONLY (RECIPE §2.5 / §2.7): nothing here is numerical. A row's program is RECIPE §2 on (its query,
 * its sequence's keys [0, border), scale, SEG); this header only says which query rows a call holds, what each
 * row's border is and where a sequence's key tile lives in memory. Shared by every kernel that serves the
 * variable-length entry point `hetero_attn_fwd_varlen` (reference, decode, sm90, sm100).
 *
 * A call holds `nseq` sequences. Sequence b has q_len_b query rows, packed token-major in q / out / lse at rows
 * [cu_q[b], cu_q[b + 1]), and k_len_b keys. Its K/V are addressed in one of two modes:
 *
 *   paged   k, v = [num_blocks, page, Hkv, D]; key j of sequence b is token j % page of block
 *           table[b * table_stride + j / page]; k_len_b = seq_k[b]. `page` is a multiple of the key tile, so a
 *           tile never crosses a page: one tile is one TMA box / one contiguous run.
 *   packed  k, v = [Tk, Hkv, D]; key j of sequence b is row seq_k[b] + j; k_len_b = seq_k[b + 1] - seq_k[b].
 *           (`table == nullptr`.)
 *
 * Border of query i (0-based inside its sequence), §2.1 with the queries right-aligned to the keys:
 *   causal      B = clamp(k_len - q_len + i + 1, 0, k_len)
 *   non-causal  B = k_len
 * A key row at or past the sequence's k_len (the tail of the last tile) is whatever the memory holds: the next
 * sequence's rows (packed), stale cache rows (paged), or +0 past the end of the tensor (TMA out-of-bounds
 * fill). Its score is replaced by -inf before the max (§2.1) and its P is +0, so K there is never observed and V
 * there is multiplied by +0: with finite V this is the no-op §2.2 proves for a fully masked tile. Finite K/V
 * memory is therefore part of the caller's contract (NaN/Inf inputs are out of scope, §2.1).
 *
 * Everything is read on the device: the host never reads a length, so a call can be recorded in a CUDA graph and
 * replayed over different lengths (the host passes only upper bounds, which size grids and workspaces).
 */
#pragma once
#include <cstdint>

namespace hetero_attn {

struct VarlenDesc {
  const int* cu_q;    // [nseq + 1] query row offsets
  const int* seq_k;   // paged: [nseq] keys per sequence; packed: [nseq + 1] cumulative key offsets
  const int* table;   // paged: block table, row b at table + b * table_stride; packed: nullptr
  int table_stride;   // ints per block-table row (paged)
  int page;           // keys per page (paged; a multiple of the key tile)
  int nseq;
  int causal;         // 0 / 1
};

struct SeqInfo {
  int q0;     // first packed query row
  int q_len;  // query rows
  int k_len;  // keys
  int k0;     // packed: first key row; paged: 0
};

__host__ __device__ __forceinline__ SeqInfo seq_info(const VarlenDesc& d, int b) {
  SeqInfo s;
  s.q0 = d.cu_q[b];
  s.q_len = d.cu_q[b + 1] - s.q0;
  if (d.table != nullptr) {
    s.k_len = d.seq_k[b];
    s.k0 = 0;
  } else {
    s.k0 = d.seq_k[b];
    s.k_len = d.seq_k[b + 1] - s.k0;
  }
  if (s.q_len < 0) s.q_len = 0;
  if (s.k_len < 0) s.k_len = 0;
  return s;
}

/** §2.1 border of query i (0 <= i < q_len) of a sequence: its valid keys are [0, border). */
__host__ __device__ __forceinline__ int seq_border(const SeqInfo& s, int i, int causal) {
  if (!causal) return s.k_len;
  int b = s.k_len - s.q_len + i + 1;
  if (b < 0) b = 0;
  if (b > s.k_len) b = s.k_len;
  return b;
}

/** Largest border among queries [i0, i1] of the sequence (the border is non-decreasing in i). */
__host__ __device__ __forceinline__ int seq_border_max(const SeqInfo& s, int i1, int causal) {
  if (i1 >= s.q_len) i1 = s.q_len - 1;
  return i1 < 0 ? 0 : seq_border(s, i1, causal);
}

struct KvCoord {
  int key;  // coordinate along the token axis of the K/V tensor (within the page / within the packed tensor)
  int blk;  // block (paged) or 0 (packed)
};

/** Where keys [key0, key0 + n) of sequence b live (n <= key tile, key0 a multiple of n's alignment inside a tile). */
__device__ __forceinline__ KvCoord kv_coord(const VarlenDesc& d, const SeqInfo& s, int b, int key0) {
  KvCoord c;
  if (d.table != nullptr) {
    const int pg = key0 / d.page;
    c.blk = d.table[int64_t(b) * d.table_stride + pg];
    c.key = key0 - pg * d.page;
  } else {
    c.blk = 0;
    c.key = s.k0 + key0;
  }
  return c;
}

}  // namespace hetero_attn
