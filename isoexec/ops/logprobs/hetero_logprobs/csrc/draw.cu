// SPDX-License-Identifier: Apache-2.0
// The heterogeneous class's token draw with temperature, top-k and top-p (recipe: ops/logprobs/hetero_recipe_draw.py,
// version 2). One portable source for sm_90a and sm_100a, built per side by hetero_logprobs/draw_binding.py.
//
// It includes the vocab-parallel head (shard_sample.cu, which includes logprobs.cu) for the Gumbel noise of a column:
// murmur3 of (seed, position, column), the two-halves uniform, vLLM's series and its logf, every instruction written
// out there (gumbel_prefix / gumbel_bits / gumbel_value). Nothing of that file is changed or copied.
//
// Statement (per row; x the head logits, bf16 values widened to fp32; t, k, p, s the request's temperature, top_k,
// top_p and seed; NaN columns take no part):
//   y[v]     = x[v] if t is 0 or 1, else div_rn(x[v], t)                                   (the one rounding of y)
//   order    a column comes first when its y is larger, then its x is larger, then its column is lower (y is
//            nondecreasing in x, so this is "largest x, lowest column"; ties in y between different x happen only
//            where the divide overflows or underflows)
//   top-k    0 < k < V: keep the first k columns of the order
//   mass     q[v] = rint(EXP(d) * 2^40) as an integer, d = 0 if y[v] == M else y[v] - M (M the largest y), EXP the
//            explicit sequence below (0 for d < -80); integer sums are exact, so any partition sums the same
//   top-p    p < 1: Z = sum of q over the kept columns, P = ceil(p * Z) exactly; keep a kept column iff the mass of the
//            kept columns before it is < P (the shortest prefix whose mass reaches P)
//   draw     t = 0: the first column of the order. t > 0: the kept column with the largest fl(y - L(r)) (the head's
//            Gumbel value of y), lowest column on ties. Every column NaN: nan_col.
//
// Kernel: one cluster of 8 CTAs per row (the recipe's 8 vocabulary leaves, one per CTA). The selection is a radix
// search on the 16-bit key of x (bf16): a 256-bin histogram of the high byte, then of the low byte inside the bin
// that holds the boundary, each histogram exact (integer counts and masses; per-warp private histograms combined
// with warp match/reduce, no atomics), summed over the cluster through distributed shared memory in rank order.
// A row whose values are not all bf16 (the input contract) is not drawn: its token is -1.

#include <cooperative_groups.h>

#include "../../logprobs_sm90/csrc/shard_sample.cu"

namespace hetero_draw {
namespace {

namespace cg = cooperative_groups;
using logprobs_sm90::gumbel_better;
using logprobs_sm90::gumbel_bits;
using logprobs_sm90::gumbel_prefix;
using logprobs_sm90::gumbel_value;

constexpr int LEAVES = 8;  // the recipe's vocabulary leaves: one CTA each, one cluster per row
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int BINS = 256;
constexpr unsigned FULL = 0xffffffffu;

// ---------------------------------------------------------------------------------------------- the stated arithmetic
__device__ __forceinline__ float processed(float x, float t) { return (t == 0.f || t == 1.f) ? x : __fdiv_rn(x, t); }

// 16-bit order key of a bf16 value (x != NaN): larger value, larger key; -0 is +0.
__device__ __forceinline__ uint32_t key16(float x) {
  uint32_t u = __float_as_uint(x) >> 16;
  if (u == 0x8000u) u = 0u;
  return (u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u);
}

__device__ __forceinline__ float value16(uint32_t k) {
  uint32_t const u = (k & 0x8000u) ? (k & 0x7FFFu) : (~k & 0xFFFFu);
  return __uint_as_float(u << 16);
}

// 2^f on [-1/2, 1/2]: degree-6 Horner in fp32, separate IEEE multiplies and adds (no fma), coefficients
// fl32(ln2^i / i!) (recipe EXP2_COEFFS, highest first).
__device__ __forceinline__ float exp2_poly(float f) {
  float p = __int_as_float(0x39218489);
  p = __fadd_rn(__fmul_rn(p, f), __int_as_float(0x3AAEC3FF));
  p = __fadd_rn(__fmul_rn(p, f), __int_as_float(0x3C1D955B));
  p = __fadd_rn(__fmul_rn(p, f), __int_as_float(0x3D635847));
  p = __fadd_rn(__fmul_rn(p, f), __int_as_float(0x3E75FDF0));
  p = __fadd_rn(__fmul_rn(p, f), __int_as_float(0x3F317218));
  return __fadd_rn(__fmul_rn(p, f), __int_as_float(0x3F800000));
}

// The integer mass of a column (recipe MASS): d = 0 if y == M else fl(y - M); 0 unless d >= -80; else
// t = fl(d * fl32(log2 e)), n = rint(t), f = fl(t - n) (exact), e = exp2_poly(f) * 2^n (exact), q = rint(e * 2^40).
__device__ __forceinline__ uint64_t mass(float y, float M) {
  float const d = (y == M) ? 0.f : __fsub_rn(y, M);
  if (!(d >= -80.f)) return 0ull;
  float const t = __fmul_rn(d, __int_as_float(0x3FB8AA3B));
  float const n = rintf(t);
  float const f = __fsub_rn(t, n);
  float const e = __fmul_rn(exp2_poly(f), __int_as_float((127 + int(n)) << 23));
  return __float2ull_rn(__fmul_rn(e, __int_as_float(0x53800000)));  // 2^40
}

// ceil(p * Z) for 0 < p < 1 (fp32) and Z < 2^63, exactly.
__device__ __forceinline__ uint64_t mass_target(float p, uint64_t Z) {
  uint32_t const b = __float_as_uint(p);
  uint32_t const ex = (b >> 23) & 0xFFu;
  uint64_t const m = ex ? ((b & 0x7FFFFFu) | 0x800000u) : (b & 0x7FFFFFu);
  int const sh = 150 - int(ex ? ex : 1u);  // p = m * 2^-sh, sh >= 24
  unsigned __int128 const prod = (unsigned __int128)m * Z;
  if (sh >= 128) return prod ? 1ull : 0ull;
  unsigned __int128 const q = prod >> sh;
  return uint64_t(q) + ((q << sh) != prod ? 1ull : 0ull);
}

// ------------------------------------------------------------------------------------------- histograms, no atomics
struct Hist {
  uint32_t c[BINS];
  unsigned long long m[BINS];
};

// All 32 lanes call (converged). bin < 0: no contribution. Lanes with one bin form a match group; the group's
// count is its size and its mass the exact sum of 20-bit and 21-bit halves (redux.sync), added by its first lane
// to this warp's private histogram (one writer per bin per call).
__device__ __forceinline__ void hist_add(Hist &h, int bin, uint64_t q, bool with_mass) {
  if (!__any_sync(FULL, bin >= 0)) return;
  int const lane = threadIdx.x & 31;
  unsigned const peers = __match_any_sync(FULL, bin >= 0 ? bin : BINS + lane);
  if (bin >= 0) {
    unsigned long long add = 0ull;
    if (with_mass) {
      unsigned const lo = __reduce_add_sync(peers, unsigned(q & 0xFFFFFull));
      unsigned const hi = __reduce_add_sync(peers, unsigned(q >> 20));
      add = (unsigned long long)lo + ((unsigned long long)hi << 20);
    }
    if (lane == __ffs(peers) - 1) {
      h.c[bin] += __popc(peers);
      if (with_mass) h.m[bin] += add;
    }
  }
}

__device__ __forceinline__ void hist_zero(Hist *w, int nw) {
  for (int i = threadIdx.x; i < nw * BINS; i += THREADS) {
    w[i / BINS].c[i % BINS] = 0u;
    w[i / BINS].m[i % BINS] = 0ull;
  }
}

// The CTA's histogram: thread b sums bin b over the warps in warp order.
__device__ __forceinline__ void hist_merge(const Hist *w, Hist &cta) {
  for (int b = threadIdx.x; b < BINS; b += THREADS) {
    uint32_t c = 0u;
    unsigned long long m = 0ull;
    for (int i = 0; i < WARPS; ++i) {
      c += w[i].c[b];
      m += w[i].m[b];
    }
    cta.c[b] = c;
    cta.m[b] = m;
  }
}

// The row's histogram: every CTA sums the 8 CTAs' histograms (distributed shared memory) in rank order.
__device__ __forceinline__ void hist_cluster(cg::cluster_group &cluster, Hist &cta, Hist &row) {
  for (int b = threadIdx.x; b < BINS; b += THREADS) {
    uint32_t c = 0u;
    unsigned long long m = 0ull;
    for (int r = 0; r < LEAVES; ++r) {
      Hist *o = cluster.map_shared_rank(&cta, r);
      c += o->c[b];
      m += o->m[b];
    }
    row.c[b] = c;
    row.m[b] = m;
  }
}

// Warp-parallel helpers, run by every warp on the same shared data (identical results in every warp and CTA).
// Lane l holds bins 255 - 8l - 7 .. 255 - 8l, taken from the top.
__device__ __forceinline__ unsigned long long hist_value(const Hist &h, int b, bool by_mass) {
  return by_mass ? h.m[b] : (unsigned long long)h.c[b];
}

__device__ __forceinline__ unsigned long long hist_sum(const Hist &h, bool by_mass, int lo, int hi) {
  // sum of bins lo..hi (inclusive; empty if lo > hi)
  int const lane = threadIdx.x & 31;
  unsigned long long a = 0ull;
  for (int j = 0; j < BINS / 32; ++j) {
    int const b = lane * (BINS / 32) + j;
    if (b >= lo && b <= hi) a += hist_value(h, b, by_mass);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(FULL, a, o);
  return a;
}

// The highest bin b whose cumulative value from the top (starting at `above`) reaches `target`, and in *before the
// cumulative value of the bins above b; -1 if none does.
__device__ __forceinline__ int boundary(const Hist &h, bool by_mass, unsigned long long above,
                                        unsigned long long target, unsigned long long *before) {
  int const lane = threadIdx.x & 31;
  int const top = BINS - 1 - lane * (BINS / 32);
  unsigned long long a = 0ull;
  for (int j = 0; j < BINS / 32; ++j) a += hist_value(h, top - j, by_mass);
  unsigned long long inc = a;  // inclusive scan over lanes (lane 0 = the top bins)
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    unsigned long long const u = __shfl_up_sync(FULL, inc, o);
    if (lane >= o) inc += u;
  }
  unsigned const hit = __ballot_sync(FULL, above + inc >= target);
  if (!hit) {
    *before = above + __shfl_sync(FULL, inc, 31);
    return -1;
  }
  int const L = __ffs(hit) - 1;
  unsigned long long cum = above + __shfl_sync(FULL, inc - a, L);
  int found = -1;
  unsigned long long bef = 0ull;
  int const t0 = BINS - 1 - L * (BINS / 32);
  for (int j = 0; j < BINS / 32; ++j) {
    unsigned long long const v = hist_value(h, t0 - j, by_mass);
    if (found < 0 && cum + v >= target) {
      found = t0 - j;
      bef = cum;
    }
    cum += v;
  }
  *before = bef;
  return found;
}

struct Shared {
  Hist warp[2][WARPS];  // per-warp private histograms, two sets (pass B builds two histograms at once)
  Hist cta[4];          // this CTA's histograms, read by the cluster: 0 high-byte counts (top-k), 1 high-byte masses
                        // (top-p), 2 low byte inside the bin of pass B, 3 low byte inside the bin of pass C
  Hist row[4];          // the row's (cluster sums), same slots
  Hist capped;          // a row histogram with the top-k cut applied (top-k and top-p together)
  uint32_t maxkey, nvalid, bad;
  uint32_t wmax[WARPS], wvalid[WARPS], wbad[WARPS], wties[WARPS];
  float wv[WARPS];
  int wi[WARPS];
  float cand_v;
  int cand_i;
};

// Thread 0 of the CTA writes the CTA's largest key, non-NaN count and contract flag (after a CTA barrier).
__device__ __forceinline__ void block_reduce3(Shared &s, uint32_t mx, uint32_t nv, uint32_t bd) {
  mx = __reduce_max_sync(FULL, mx);
  nv = __reduce_add_sync(FULL, nv);
  bd = __reduce_or_sync(FULL, bd);
  int const w = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) {
    s.wmax[w] = mx;
    s.wvalid[w] = nv;
    s.wbad[w] = bd;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t a = 0u, b = 0u, c = 0u;
    for (int i = 0; i < WARPS; ++i) {
      a = max(a, s.wmax[i]);
      b += s.wvalid[i];
      c |= s.wbad[i];
    }
    s.maxkey = a;
    s.nvalid = b;
    s.bad = c;
  }
}

__device__ __forceinline__ void best_of_warp(float &v, int &i) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float const ov = __shfl_xor_sync(FULL, v, o);
    int const oi = __shfl_xor_sync(FULL, i, o);
    if (gumbel_better(ov, oi, v, i)) {
      v = ov;
      i = oi;
    }
  }
}

template <class T> __device__ __forceinline__ float load(const T *p, int c) { return logprobs_sm90::widen(p[c]); }

template <class T>
__global__ void __cluster_dims__(LEAVES, 1, 1) __launch_bounds__(THREADS)
    topkp_draw(const T *__restrict__ x, int64_t stride, int V, const int *__restrict__ req_of_row,
               const float *__restrict__ req_temp, const int *__restrict__ req_topk, const float *__restrict__ req_topp,
               const int64_t *__restrict__ req_seed, const int64_t *__restrict__ row_pos, int64_t nan_col,
               int64_t *__restrict__ out) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  Shared &s = *reinterpret_cast<Shared *>(smem_raw);
  cg::cluster_group cluster = cg::this_cluster();
  int const g = int(cluster.block_rank());
  int const row = blockIdx.y;
  int const lane = threadIdx.x & 31, w = threadIdx.x >> 5;

  // Everything that decides control flow below is uniform over the cluster (one row).
  int const req = req_of_row[row];
  bool const valid_req = req >= 0;
  float const t = valid_req ? req_temp[req] : 0.f;
  int const kk = valid_req ? req_topk[req] : 0;
  float const pp = valid_req ? req_topp[req] : 1.f;
  bool const noisy = t != 0.f;
  bool k_on = noisy && kk > 0 && kk < V;
  bool const p_on = noisy && pp < 1.f;
  uint32_t const prefix = gumbel_prefix(valid_req ? req_seed[req] : 0, row_pos[row]);

  int const W = V / LEAVES, WW = W / WARPS;  // V % 64 == 0 (host check)
  const T *xr = x + int64_t(row) * stride;
  int const c0 = g * W + w * WW;  // this warp's columns [c0, c0 + WW), 32 at a time in column order
  int const iters = (WW + 31) / 32;

  int bound = -1;       // the kept columns: every key > bound, and the first `quota` columns of key bound
  uint32_t quota = 0u;  // (bound -1: every non-NaN column)
  int bound_slot = -1;  // the cta[] slot whose low-byte counts hold the per-leaf ties of key bound

  if (k_on || p_on) {
    // ---- pass A: largest key, non-NaN count, the bf16 contract; high-byte counts (top-k)
    if (k_on) hist_zero(s.warp[0], WARPS);
    __syncthreads();
    uint32_t mx = 0u, nv = 0u, bd = 0u;
    for (int i = 0; i < iters; ++i) {
      int const o = i * 32 + lane;
      int bin = -1;
      if (o < WW) {
        float const v = load(xr, c0 + o);
        if (v == v) {
          if constexpr (!std::is_same_v<T, logprobs_sm90::bf16>) bd |= (__float_as_uint(v) & 0xFFFFu) != 0u;
          uint32_t const k = key16(v);
          mx = max(mx, k);
          ++nv;
          bin = int(k >> 8);
        }
      }
      if (k_on) hist_add(s.warp[0][w], bin, 0ull, false);
    }
    block_reduce3(s, mx, nv, bd);  // ends with thread 0 writing s.maxkey/nvalid/bad after a CTA barrier
    if (k_on) hist_merge(s.warp[0], s.cta[0]);
    cluster.sync();
    uint32_t maxkey = 0u, nvalid = 0u, bad = 0u;
    for (int r = 0; r < LEAVES; ++r) {
      Shared *o = cluster.map_shared_rank(&s, r);
      maxkey = max(maxkey, o->maxkey);
      nvalid += o->nvalid;
      bad |= o->bad;
    }
    if (nvalid == 0u || bad) {
      if (g == 0 && threadIdx.x == 0) out[row] = bad ? -1 : nan_col;
      cluster.sync();  // no CTA leaves while another reads its shared memory
      return;
    }
    if (k_on && uint32_t(kk) >= nvalid) k_on = false;
    if (k_on) hist_cluster(cluster, s.cta[0], s.row[0]);
    __syncthreads();
    float const M = processed(value16(maxkey), t);

    // top-k: the high-byte bin hk of the k-th column, and the count of the bins above it
    unsigned long long above_hk = 0ull;
    int const hk = k_on ? boundary(s.row[0], false, 0ull, (unsigned long long)kk, &above_hk) : -1;

    // ---- pass B: high-byte masses (top-p); the low byte inside bin lb_bin (counts; masses too with top-p).
    // lb_bin: the top-k bin, or (top-p alone) the top bin, where the top-p boundary often is.
    int const lb_bin = k_on ? hk : int(maxkey >> 8);
    hist_zero(&s.warp[0][0], 2 * WARPS);
    __syncthreads();
    for (int i = 0; i < iters; ++i) {
      int const o = i * 32 + lane;
      int b1 = -1, b2 = -1;
      uint64_t q = 0ull;
      if (o < WW) {
        float const v = load(xr, c0 + o);
        if (v == v) {
          uint32_t const k = key16(v);
          if (p_on) {
            q = mass(processed(v, t), M);
            b1 = int(k >> 8);
          }
          if (int(k >> 8) == lb_bin) b2 = int(k & 0xFFu);
        }
      }
      if (p_on) hist_add(s.warp[0][w], b1, q, true);
      hist_add(s.warp[1][w], b2, q, p_on);
    }
    __syncthreads();
    if (p_on) hist_merge(s.warp[0], s.cta[1]);
    hist_merge(s.warp[1], s.cta[2]);
    cluster.sync();
    if (p_on) hist_cluster(cluster, s.cta[1], s.row[1]);
    hist_cluster(cluster, s.cta[2], s.row[2]);
    __syncthreads();

    // top-k: the k-th column's key bk; the first tk columns of key bk are kept
    uint32_t bk = 0u, tk = 0u;
    unsigned long long qbk = 0ull;
    int lbk = -1;
    if (k_on) {
      unsigned long long before = 0ull;
      lbk = boundary(s.row[2], false, above_hk, (unsigned long long)kk, &before);
      bk = (uint32_t(hk) << 8) | uint32_t(lbk);
      tk = uint32_t((unsigned long long)kk - before);
      bound = int(bk);
      quota = tk;
      bound_slot = 2;
      if (p_on) qbk = mass(processed(value16(bk), t), M);
    }

    if (p_on) {
      // The high-byte masses of the columns top-k keeps (all of them without top-k).
      const Hist *high = &s.row[1];
      if (k_on) {
        unsigned long long const in_bin = hist_sum(s.row[2], true, lbk + 1, BINS - 1) + (unsigned long long)tk * qbk;
        for (int b = threadIdx.x; b < BINS; b += THREADS) {
          s.capped.m[b] = b > hk ? s.row[1].m[b] : (b == hk ? in_bin : 0ull);
        }
        __syncthreads();
        high = &s.capped;
      }
      unsigned long long const Z = hist_sum(*high, true, 0, BINS - 1);
      unsigned long long P = mass_target(pp, Z);
      if (P == 0ull) P = 1ull;  // p > 0 keeps at least the first column
      unsigned long long before = 0ull;
      int const hp = boundary(*high, true, 0ull, P, &before);
      const Hist *low = nullptr;
      int slot = -1;
      if (k_on && hp == hk) {
        // inside the top-k bin: its low-byte histogram with the cut (keys below bk dropped, tk columns of bk)
        __syncthreads();  // every warp is done reading the capped high histogram
        for (int b = threadIdx.x; b < BINS; b += THREADS) {
          s.capped.m[b] = b > lbk ? s.row[2].m[b] : (b == lbk ? (unsigned long long)tk * qbk : 0ull);
          s.capped.c[b] = b > lbk ? s.row[2].c[b] : (b == lbk ? tk : 0u);
        }
        __syncthreads();
        low = &s.capped;
        slot = 2;
      } else if (hp == lb_bin) {
        low = &s.row[2];
        slot = 2;
      } else {
        // ---- pass C: the low byte inside bin hp, counts and masses
        hist_zero(s.warp[1], WARPS);
        __syncthreads();
        for (int i = 0; i < iters; ++i) {
          int const o = i * 32 + lane;
          int b2 = -1;
          uint64_t q = 0ull;
          if (o < WW) {
            float const v = load(xr, c0 + o);
            if (v == v) {
              uint32_t const k = key16(v);
              if (int(k >> 8) == hp) {
                b2 = int(k & 0xFFu);
                q = mass(processed(v, t), M);
              }
            }
          }
          hist_add(s.warp[1][w], b2, q, true);
        }
        __syncthreads();
        hist_merge(s.warp[1], s.cta[3]);
        cluster.sync();
        hist_cluster(cluster, s.cta[3], s.row[3]);
        __syncthreads();
        low = &s.row[3];
        slot = 3;
      }
      unsigned long long cum = 0ull;
      int const lbp = boundary(*low, true, before, P, &cum);
      uint32_t const bp = (uint32_t(hp) << 8) | uint32_t(lbp);
      uint32_t const nb = low->c[lbp];
      unsigned long long const qb = mass(processed(value16(bp), t), M);  // > 0: the boundary bin reaches P
      // the ties of key bp kept, lowest column first: the j-th (from 0) while cum + j * qb < P
      unsigned long long const need = (P - cum + qb - 1ull) / qb;
      bound = int(bp);
      quota = need < (unsigned long long)nb ? uint32_t(need) : nb;
      bound_slot = slot;
    }
  }

  // ---- the draw over the kept columns: the largest Gumbel value of y (t > 0) or y (t = 0), lowest column on ties
  bool all_ties = true, partial = false;
  uint32_t leaf_quota = 0u;
  if (bound >= 0) {
    // the ties of key bound in the leaves before this one (per-leaf low-byte counts, rank order)
    uint32_t before = 0u, mine = 0u;
    for (int r = 0; r < LEAVES; ++r) {
      uint32_t const n = cluster.map_shared_rank(&s, r)->cta[bound_slot].c[bound & 0xFF];
      if (r < g) before += n;
      if (r == g) mine = n;
    }
    all_ties = before + mine <= quota;
    partial = before < quota && !all_ties;
    leaf_quota = partial ? quota - before : 0u;
  }
  uint32_t seen = 0u;  // ties of key bound before this lane's column inside the leaf (partial leaf only)
  if (partial) {
    uint32_t n = 0u;
    for (int i = 0; i < iters; ++i) {
      int const o = i * 32 + lane;
      bool tie = false;
      if (o < WW) {
        float const v = load(xr, c0 + o);
        tie = v == v && int(key16(v)) == bound;
      }
      n += __popc(__ballot_sync(FULL, tie));
    }
    if (lane == 0) s.wties[w] = n;
    __syncthreads();
    for (int i = 0; i < w; ++i) seen += s.wties[i];
  }
  float bv = -__builtin_huge_valf();
  int bi = 0x7fffffff;
  for (int i = 0; i < iters; ++i) {
    int const o = i * 32 + lane;
    bool keep = false, tie = false;
    float v = 0.f;
    if (o < WW) {
      v = load(xr, c0 + o);
      if (v == v) {
        int const k = bound >= 0 ? int(key16(v)) : 0;
        keep = bound < 0 || k > bound || (k == bound && all_ties);
        tie = partial && k == bound;
      }
    }
    if (partial) {
      unsigned const tm = __ballot_sync(FULL, tie);
      if (tie) keep = seen + __popc(tm & ((1u << lane) - 1u)) < leaf_quota;
      seen += __popc(tm);
    }
    if (keep) {
      int const col = c0 + o;
      float const y = processed(v, t);
      float const val = noisy ? gumbel_value(y, gumbel_bits(prefix, uint32_t(col))) : y;
      if (gumbel_better(val, col, bv, bi)) {
        bv = val;
        bi = col;
      }
    }
  }
  best_of_warp(bv, bi);
  if (lane == 0) {
    s.wv[w] = bv;
    s.wi[w] = bi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float v = s.wv[0];
    int i = s.wi[0];
    for (int q = 1; q < WARPS; ++q)
      if (gumbel_better(s.wv[q], s.wi[q], v, i)) {
        v = s.wv[q];
        i = s.wi[q];
      }
    s.cand_v = v;
    s.cand_i = i;
  }
  cluster.sync();
  if (g == 0 && threadIdx.x == 0) {
    float v = -__builtin_huge_valf();
    int i = 0x7fffffff;
    for (int r = 0; r < LEAVES; ++r) {
      Shared *o = cluster.map_shared_rank(&s, r);
      if (gumbel_better(o->cand_v, o->cand_i, v, i)) {
        v = o->cand_v;
        i = o->cand_i;
      }
    }
    out[row] = i == 0x7fffffff ? nan_col : int64_t(i);
  }
  cluster.sync();  // no CTA leaves while another reads its shared memory
}

// Conformance probes (tests only): the stated mass of (y, M) pairs and the exact ceil(p * Z).
__global__ void mass_probe(const float *__restrict__ y, const float *__restrict__ M, int64_t *__restrict__ q, int64_t n) {
  int64_t const i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) q[i] = int64_t(mass(y[i], M[i]));
}

__global__ void target_probe(const float *__restrict__ p, const int64_t *__restrict__ Z, int64_t *__restrict__ P,
                             int64_t n) {
  int64_t const i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) P[i] = int64_t(mass_target(p[i], uint64_t(Z[i])));
}

}  // namespace
}  // namespace hetero_draw

void topkp_draw_cuda(const at::Tensor &x, const at::Tensor &req_of_row, const at::Tensor &req_temp,
                     const at::Tensor &req_topk, const at::Tensor &req_topp, const at::Tensor &req_seed,
                     const at::Tensor &row_pos, int64_t nan_col, at::Tensor out) {
  using namespace hetero_draw;
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && (x.dtype() == at::kFloat || x.dtype() == at::kBFloat16) &&
                  x.stride(1) == 1,
              "topkp_draw: x must be a CUDA fp32 or bf16 [rows, V] tensor, contiguous along V");
  const at::cuda::CUDAGuard guard(x.device());
  int64_t const rows = x.size(0), V = x.size(1);
  if (rows == 0) return;
  TORCH_CHECK(V % (LEAVES * WARPS) == 0 && V < (int64_t(1) << 24), "topkp_draw: V must be a multiple of 64, < 2^24");
  TORCH_CHECK(rows <= 65535, "topkp_draw: at most 65535 rows");
  TORCH_CHECK(req_of_row.dtype() == at::kInt && req_of_row.is_contiguous() && req_of_row.numel() >= rows,
              "topkp_draw: req_of_row int32 [rows]");
  TORCH_CHECK(req_temp.dtype() == at::kFloat && req_topk.dtype() == at::kInt && req_topp.dtype() == at::kFloat &&
                  req_seed.dtype() == at::kLong && req_temp.is_contiguous() && req_topk.is_contiguous() &&
                  req_topp.is_contiguous() && req_seed.is_contiguous(),
              "topkp_draw: per-request temperature fp32, top_k int32, top_p fp32, seed int64, contiguous");
  TORCH_CHECK(row_pos.dtype() == at::kLong && row_pos.is_contiguous() && row_pos.numel() >= rows,
              "topkp_draw: row_pos int64 [rows]");
  TORCH_CHECK(out.dtype() == at::kLong && out.is_contiguous() && out.numel() >= rows, "topkp_draw: out int64 [rows]");
  TORCH_CHECK(nan_col >= 0 && nan_col < V, "topkp_draw: nan_col outside the vocabulary");
  int const smem = int(sizeof(Shared));
  auto const stream = at::cuda::getCurrentCUDAStream();
  dim3 const grid(LEAVES, unsigned(rows));
#define DRAW(T, PTR)                                                                                           \
  do {                                                                                                         \
    C10_CUDA_CHECK(cudaFuncSetAttribute(topkp_draw<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));    \
    topkp_draw<T><<<grid, THREADS, smem, stream>>>(                                                            \
        PTR, x.stride(0), int(V), req_of_row.data_ptr<int>(), req_temp.data_ptr<float>(),                      \
        req_topk.data_ptr<int>(), req_topp.data_ptr<float>(), req_seed.data_ptr<int64_t>(),                    \
        row_pos.data_ptr<int64_t>(), nan_col, out.data_ptr<int64_t>());                                        \
  } while (0)
  if (x.dtype() == at::kFloat)
    DRAW(float, x.data_ptr<float>());
  else
    DRAW(logprobs_sm90::bf16, reinterpret_cast<const logprobs_sm90::bf16 *>(x.data_ptr<at::BFloat16>()));
#undef DRAW
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor mass_probe_cuda(const at::Tensor &y, const at::Tensor &M) {
  const at::cuda::CUDAGuard guard(y.device());
  TORCH_CHECK(y.dtype() == at::kFloat && M.dtype() == at::kFloat && y.numel() == M.numel(), "mass_probe: fp32 y, M");
  auto yc = y.contiguous(), mc = M.contiguous();
  auto q = at::empty(yc.sizes(), yc.options().dtype(at::kLong));
  int64_t const n = yc.numel();
  if (n)
    hetero_draw::mass_probe<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        yc.data_ptr<float>(), mc.data_ptr<float>(), q.data_ptr<int64_t>(), n);
  return q;
}

at::Tensor target_probe_cuda(const at::Tensor &p, const at::Tensor &Z) {
  const at::cuda::CUDAGuard guard(p.device());
  TORCH_CHECK(p.dtype() == at::kFloat && Z.dtype() == at::kLong && p.numel() == Z.numel(), "target_probe: fp32 p, int64 Z");
  auto pc = p.contiguous(), zc = Z.contiguous();
  auto P = at::empty(pc.sizes(), zc.options());
  int64_t const n = pc.numel();
  if (n)
    hetero_draw::target_probe<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        pc.data_ptr<float>(), zc.data_ptr<int64_t>(), P.data_ptr<int64_t>(), n);
  return P;
}
