// Stable expert-major route compaction and the grouped tile plan from the router's [T,K] output.
//
// Same permutation as moe_fused_permute._route_compact_topk_kernel + counts_plan_kernel: experts in
// ascending ID, routes within an expert in ascending token, each carrying its own FP32 probability (a
// select, no arithmetic). Windows of WT tokens: a route's position is offsets[e] + the routes to e in
// earlier windows + the tokens below it in its own window that also chose e (a popcount over the
// window's per-expert token bitmask). Every value is an integer count, so the result is independent of
// thread and atomic order. One launch when T <= WT (window counts are the counts); else one counting
// launch over all windows, then this placing launch.
#pragma once
#include <cub/block/block_scan.cuh>
#include <stdint.h>

namespace window_routes {
constexpr int WT = 512, WORDS = WT / 32, MAXE = 512;

constexpr int KMAX = 32;

// This thread's token's K expert ids, loaded together (independent loads, one latency).
template <class I>
__device__ __forceinline__ void load_ids(const I *ids, int T, int K, int window,
                                         int (&ev)[KMAX]) {
  int t = window * WT + threadIdx.x;
#pragma unroll
  for (int j = 0; j < KMAX; ++j)
    ev[j] = j < K && t < T ? int(ids[int64_t(t) * K + j]) : -1;
}

template <class I>
__device__ __forceinline__ void build_mask(const I *ids, int T, int K, int E,
                                           int window, uint32_t *mask,
                                           int (&ev)[KMAX]) {
  load_ids(ids, T, K, window, ev);
  for (int i = threadIdx.x; i < E * WORDS; i += blockDim.x)
    mask[i] = 0;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < KMAX; ++j)
    if (ev[j] >= 0)
      atomicOr(mask + ev[j] * WORDS + threadIdx.x / 32, 1u << (threadIdx.x % 32));
  __syncthreads();
}

template <class I>
__global__ __launch_bounds__(WT) void count_windows(const I *ids, int *wcount,
                                                    int T, int K, int E) {
  __shared__ uint32_t mask[MAXE * WORDS];
  int ev[KMAX];
  build_mask(ids, T, K, E, blockIdx.x, mask, ev);
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    int c = 0;
#pragma unroll
    for (int w = 0; w < WORDS; ++w)
      c += __popc(mask[e * WORDS + w]);
    wcount[int64_t(blockIdx.x) * E + e] = c;
  }
}

// One CTA per window. wcount == nullptr: a single window (T <= WT), its own mask gives the counts.
template <class I>
__global__ __launch_bounds__(WT) void place_windows(
    const I *ids, const float *probs, const int *wcount, int64_t *sorted,
    float *permuted, int *offsets, int *tiles, int *total, int T, int K,
    int E, int windows, int64_t *route_expert, int64_t *counts) {
  using Scan = cub::BlockScan<int, WT>;
  __shared__ typename Scan::TempStorage tmp;
  __shared__ uint32_t mask[MAXE * WORDS];
  __shared__ int base[MAXE];
  __shared__ int carry, tile_carry;
  const int window = blockIdx.x, rows = T * K;
  int ev[KMAX];
  build_mask(ids, T, K, E, window, mask, ev);
  if (!threadIdx.x) {
    carry = 0;
    tile_carry = 0;
  }
  __syncthreads();
  const int bm = rows <= int64_t(E) * 16 ? 16 : rows <= int64_t(E) * 64 ? 64 : 128;
  for (int e0 = 0; e0 < E; e0 += WT) {
    int e = e0 + threadIdx.x, count = 0, before = 0;
    if (e < E) {
      if (wcount) {
#pragma unroll 8
        for (int w = 0; w < windows; ++w) {
          int c = wcount[int64_t(w) * E + e];
          count += c;
          before += w < window ? c : 0;
        }
      } else {
#pragma unroll
        for (int w = 0; w < WORDS; ++w)
          count += __popc(mask[e * WORDS + w]);
      }
    }
    int prefix, aggregate;
    Scan(tmp).ExclusiveSum(count, prefix, aggregate);
    int start = carry + prefix;
    if (e < E)
      base[e] = start + before;
    if (window == 0) {
      if (e < E) {
        offsets[e] = start;
        if (counts)
          counts[e] = count;
      }
      int nt = (count + bm - 1) / bm, tp, ta;
      __syncthreads();
      Scan(tmp).ExclusiveSum(nt, tp, ta);
      for (int j = 0; j < nt; ++j) {
        int tile = tile_carry + tp + j;
        tiles[3 * tile] = e;
        tiles[3 * tile + 1] = start + j * bm;
        tiles[3 * tile + 2] = start + count;
      }
      __syncthreads();
      if (!threadIdx.x)
        tile_carry += ta;
    }
    __syncthreads();
    if (!threadIdx.x)
      carry += aggregate;
    __syncthreads();
  }
  if (window == 0 && !threadIdx.x) {
    offsets[E] = rows;
    *total = tile_carry;
  }
  int local = threadIdx.x, t = window * WT + local;
  if (t < T) {
    float pv[KMAX];
#pragma unroll
    for (int j = 0; j < KMAX; ++j)
      pv[j] = j < K ? probs[int64_t(t) * K + j] : 0.f;
    uint32_t below = (1u << (local % 32)) - 1;
#pragma unroll
    for (int j = 0; j < KMAX; ++j) {
      if (j >= K)
        break;
      int e = ev[j];
      const uint32_t *m = mask + e * WORDS;
      int rank = __popc(m[local / 32] & below);
      for (int w = 0; w < local / 32; ++w)
        rank += __popc(m[w]);
      int pos = base[e] + rank;
      sorted[pos] = t;
      permuted[pos] = pv[j];
      if (route_expert)
        route_expert[pos] = e;
    }
  }
}
} // namespace window_routes
