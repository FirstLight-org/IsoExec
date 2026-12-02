/**
 * hetero_varlen_items.cuh -- which (sequence, query block, kv head) a CTA of a variable-length
 * launch runs (IsoExec addition, sm100 kernels).
 *
 * OWNERSHIP ONLY (RECIPE §2.5): which CTA computes a row never changes the row's program.
 *
 * A launch's grid is sized on the host from bounds alone (no length is read there: the call must
 * be capturable in a CUDA graph), so some grid indices carry no work; such a CTA leaves before any
 * barrier / TMEM / TMA setup. Two index spaces, chosen on the host from the bounds:
 *
 *   rectangle (compact = 0)   m_blocks * nseq * Hkv items, m_blocks = ceil(max_seqlen_q / ct):
 *       item = ((m_blocks - 1 - block) * nseq + seq) * Hkv + kv_head, the dense kernels' order
 *       (longest causal extent first). Sequence b leaves (m_blocks - ceil(q_len_b / ct)) * Hkv
 *       items without work: nothing for a uniform batch, almost the whole grid for one long
 *       sequence among many short ones.
 *   compact   (compact = 1)   (floor(T / ct) + nseq) * Hkv items, T = packed query rows of the
 *       call (a tensor shape): item = jq * Hkv + kv_head, and sequence b owns the jq range
 *       [start(b), start(b + 1)), start(b) = floor(cu_q[b] / ct) + b, found by a binary search
 *       over cu_q (log2(nseq) loads). The range holds at least ceil(q_len_b / ct) indices
 *       (floor(x + y) >= floor(x) + floor(y)), so every block has an item, and at most
 *       nseq * Hkv items of the whole launch carry no work. Inside a sequence the blocks
 *       descend (its longest causal extent first).
 *
 * ct = query tokens per CTA. cu_q must be non-decreasing with cu_q[nseq] <= T (the entry's
 * contract); a violation can leave rows unwritten, it cannot read outside cu_q[0 .. nseq].
 */
#pragma once
#include "hetero_varlen.cuh"

namespace hetero_sm100 {

struct VlWork {
  int seq;      // sequence
  int block;    // query block of the sequence (tokens [block * ct, block * ct + ct)); < 0: no work
  int kv_head;
};

__host__ __device__ __forceinline__ VlWork vl_work(const hetero_attn::VarlenDesc& d, int compact,
                                                   int m_blocks, int hkv, int ct, int item) {
  VlWork w;
  if (!compact) {
    const int bh_count = d.nseq * hkv;
    const int bh = item % bh_count;
    w.seq = bh / hkv;
    w.kv_head = bh % hkv;
    w.block = m_blocks - 1 - item / bh_count;
    const int q_len = d.cu_q[w.seq + 1] - d.cu_q[w.seq];
    if (w.block < 0 || w.block * ct >= q_len) w.block = -1;
    return w;
  }
  const int jq = item / hkv;
  w.kv_head = item % hkv;
  w.seq = 0;
  w.block = -1;
  int lo = 0, hi = d.nseq;
  if (hi <= 0 || jq < d.cu_q[0] / ct || jq >= d.cu_q[hi] / ct + hi) return w;
  // Invariant: start(lo) <= jq < start(hi).
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (d.cu_q[mid] / ct + mid <= jq) lo = mid;
    else hi = mid;
  }
  const int q0 = d.cu_q[lo], q_len = d.cu_q[lo + 1] - q0;
  const int blocks = q_len <= 0 ? 0 : (q_len + ct - 1) / ct;
  const int i = jq - (q0 / ct + lo);
  w.seq = lo;
  if (i < blocks) w.block = blocks - 1 - i;
  return w;
}

/** Host: items of the launch's grid (the kv heads included). */
__host__ inline long long vl_grid_items(int compact, long long T, int nseq, int m_blocks, int hkv,
                                        int ct) {
  return (compact ? T / ct + nseq : (long long)m_blocks * nseq) * hkv;
}

}  // namespace hetero_sm100
