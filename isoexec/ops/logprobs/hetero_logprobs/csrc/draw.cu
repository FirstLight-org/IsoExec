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
// Kernel: one cluster of CTAs per row, each a contiguous slice of the vocabulary (8 CTAs, or 16 for small batches; the
// slicing changes no result). A row without top-k or top-p is drawn straight from the logits: the row's largest x,
// then the Gumbel values of only the columns that can still win (NOISE_LO / NOISE_HI). Otherwise the slice's 16-bit
// keys of x (bf16) are staged in shared memory once, and each selection is a radix search over the key's distance
// from the row's largest key, 4 bits per level: exact integer counts or masses in thread-private bins, summed in a
// fixed order (CTA: lane and shuffle order; cluster: rank order through distributed shared memory). No atomics. A row
// whose values are not all bf16 (the input contract) is not drawn: its token is -1.

#include <cooperative_groups.h>

#include "../../logprobs_sm90/csrc/shard_sample.cu"

namespace hetero_draw {
namespace {

namespace cg = cooperative_groups;
using logprobs_sm90::gumbel_better;
using logprobs_sm90::gumbel_bits;
using logprobs_sm90::gumbel_prefix;
using logprobs_sm90::gumbel_value;

// One row per cluster of gridDim.x CTAs (8, or 16 when the batch is too small to fill the device), each a contiguous
// slice of the vocabulary. Every sum is an integer sum and every pick a total order, so the slicing changes no result.
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int NB = 16;             // radix bins per level (4 bits of the 16-bit key distance)
constexpr int MAX_LEAF = 1 << 16;  // a CTA's columns staged in shared memory
// Resident CTAs per SM the register budget allows (a launch without selection is not limited by shared memory):
// sm_100a fits 4 in 64 registers without spilling the hot loops; sm_90a's compile needs more registers for that.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
#define MIN_CTAS 2
#else
#define MIN_CTAS 4
#endif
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

// 32-bit order key of an fp32 value (x != NaN): larger value, larger key; -0 is +0.
__device__ __forceinline__ uint32_t key32(float x) {
  uint32_t u = __float_as_uint(x);
  if (u == 0x80000000u) u = 0u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float value32(uint32_t k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

// Every Gumbel term the head computes, -L = -logf(-l) over all 2^32 hash outputs, lies in [NOISE_LO, NOISE_HI]
// (draw_battery sweeps them all). A column's value fl(y - L) is nondecreasing in y and in -L, so a column with
// fl(y + NOISE_HI) < fl(M + NOISE_LO), M the largest y of the columns drawn from, is below the value of that largest
// column whatever the noise: it cannot be drawn, and its noise need not be computed.
constexpr float NOISE_LO = -3.f;
constexpr float NOISE_HI = 23.f;

__device__ __forceinline__ bool can_win(float x, float t, float M) {
  return !(__fadd_rn(processed(x, t), NOISE_HI) < __fadd_rn(M, NOISE_LO));
}

// The smallest order key (32-bit with WIDE, else 16-bit) whose value can win against M at temperature t; keys from
// there up to `top` (the largest key, which can) all can: can_win is nondecreasing in the value.
template <bool WIDE> __device__ __forceinline__ uint32_t win_floor(uint32_t top, float t, float M) {
  uint32_t lo = WIDE ? 0x007FFFFEu : 0x7Eu;  // one below -inf's key: a NaN pattern, taken as "cannot"
  uint32_t hi = top;
  while (hi - lo > 1u) {
    uint32_t const mid = lo + (hi - lo) / 2u;
    if (can_win(WIDE ? value32(mid) : value16(mid), t, M)) hi = mid; else lo = mid;
  }
  return hi;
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

// --------------------------------------------------------------------------------------------- block and cluster parts
// Thread 0 of the CTA writes the CTA's largest key, non-NaN count and contract flag (after a CTA barrier).
__device__ __forceinline__ void block_reduce3(uint32_t *wmax, uint32_t *wvalid, uint32_t *wbad, uint32_t &smax,
                                              uint32_t &svalid, uint32_t &sbad, uint32_t mx, uint32_t nv, uint32_t bd) {
  mx = __reduce_max_sync(FULL, mx);
  nv = __reduce_add_sync(FULL, nv);
  bd = __reduce_or_sync(FULL, bd);
  int const w = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) {
    wmax[w] = mx;
    wvalid[w] = nv;
    wbad[w] = bd;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t a = 0u, b = 0u, c = 0u;
    for (int i = 0; i < WARPS; ++i) {
      a = max(a, wmax[i]);
      b += wvalid[i];
      c |= wbad[i];
    }
    smax = a;
    svalid = b;
    sbad = c;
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

// Shared memory of one CTA (one slice). A launch that selects (top-k / top-p) appends the thread-private radix bins
// (NB x THREADS) and the slice's 16-bit keys (W; 0 marks a NaN column, every non-NaN bf16 value has a key >= 0x7F).
constexpr int QCAP = 64;  // a warp's work queue: at most 31 waiting + 32 arriving
struct alignas(16) Shared {
  unsigned long long cta[2][NB];  // this CTA's bins, alternate levels (read by the cluster)
  unsigned long long row[NB];     // the row's bins: the cluster's CTAs' in rank order
  unsigned long long before[NB];  // per bin: the CTAs before this one in rank order
  unsigned long long mine[NB];    // per bin: this CTA
  uint16_t q[WARPS][QCAP];        // per-warp work queues
  uint32_t wmax[WARPS], wvalid[WARPS], wbad[WARPS], wties[WARPS];
  uint32_t maxkey, nvalid, bad;  // this CTA's (read by the cluster)
  int cut;
  float wv[WARPS];
  int wi[WARPS];
  float cand_v;
  int cand_i;
};
using Bins = unsigned long long[THREADS];

// A warp's work queue. Lanes whose `in` holds append `item` (lane order); every 32 items the whole warp works one each.
// The work is an integer sum into the lane's own bins or a running best under a total order, so which lane works
// which item, and when, changes no result. All 32 lanes call (converged); `work` holds no warp-collective operation.
template <class F>
__device__ __forceinline__ void enqueue(uint16_t *q, int &qlen, bool in, uint32_t item, F &&work) {
  int const lane = threadIdx.x & 31;
  unsigned const m = __ballot_sync(FULL, in);
  if (m == 0u) return;
  if (in) q[qlen + __popc(m & ((1u << lane) - 1u))] = uint16_t(item);
  qlen += __popc(m);
  if (qlen >= 32) {
    __syncwarp();
    uint32_t const mine = q[lane];
    int const rest = qlen - 32;
    uint16_t const tail = lane < rest ? q[32 + lane] : uint16_t(0);
    __syncwarp();
    if (lane < rest) q[lane] = tail;
    __syncwarp();
    qlen = rest;
    work(mine);
  }
}

template <class F> __device__ __forceinline__ void drain(uint16_t *q, int &qlen, F &&work) {
  int const lane = threadIdx.x & 31;
  __syncwarp();
  uint32_t const mine = q[lane];
  __syncwarp();
  if (lane < qlen) work(mine);
  qlen = 0;
}

// The row's best (value, column) from every thread's (bv, bi): warp, CTA, then the cluster's CTAs in rank order.
__device__ __forceinline__ void finish(Shared &s, cg::cluster_group &cluster, float bv, int bi, int g, int row,
                                       int64_t nan_col, int64_t *out) {
  int const lane = threadIdx.x & 31, w = threadIdx.x >> 5;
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
    for (int r = 0; r < int(gridDim.x); ++r) {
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

template <class T> __device__ __forceinline__ float load(const T *p, int c) { return logprobs_sm90::widen(__ldg(p + c)); }

// Vector loads of the slice: VEC values (16 bytes) at a time, widened exactly to fp32.
template <class T> struct Vec;
template <> struct Vec<float> {
  static constexpr int N = 4;
  __device__ __forceinline__ static void load(const float *p, int u, float (&v)[8]) {
    float4 const a = __ldg(reinterpret_cast<const float4 *>(p) + u);
    v[0] = a.x;
    v[1] = a.y;
    v[2] = a.z;
    v[3] = a.w;
  }
};
template <> struct Vec<logprobs_sm90::bf16> {
  static constexpr int N = 8;
  __device__ __forceinline__ static void load(const logprobs_sm90::bf16 *p, int u, float (&v)[8]) {
    uint4 const a = __ldg(reinterpret_cast<const uint4 *>(p) + u);
    uint32_t const wd[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[2 * j] = __uint_as_float(wd[j] << 16);
      v[2 * j + 1] = __uint_as_float(wd[j] & 0xFFFF0000u);
    }
  }
};

// One radix search over D = maxkey - key (0 is the row's largest key): the smallest D* whose cumulative value (the
// count of the columns, or the sum of their masses) from the top reaches the target. Columns: non-NaN keys with
// D < dlim, except D == dextra, whose value is `extra` (added once, at the row level). With p_target the target is
// max(1, ceil(p * Z)), Z the total (the first level's sum). Levels: when dlim > 4096 the first one bins D by 256
// (bins 0..14) with the rest in bin 15; every other level splits the range still in play 4 bits at a time. Every sum
// is an integer sum: thread-private bins, then a fixed-order reduction (CTA: lane and shuffle order; cluster: rank
// order). Returns D*; *above = the value of D < D*, *at = the value of D == D*, *total = Z; of D == D* (the last level
// bins single distances) *before = the value in the CTAs before this one in rank order, *mine = this CTA's.
__device__ __forceinline__ int bit_length(uint32_t x) { return 32 - __clz(x > 1u ? x : 1u); }

template <bool MASS>
__device__ uint32_t search(Shared &s, Bins *h, const uint16_t *keys, int W, cg::cluster_group &cluster, uint32_t maxkey,
                           float t, float M, uint32_t dlim, uint32_t dextra, unsigned long long extra, bool p_target,
                           float p, unsigned long long target, int &buf, unsigned long long *above_out,
                           unsigned long long *at_out, unsigned long long *total_out, unsigned long long *before_out,
                           unsigned long long *mine_out) {
  int const tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  int const g = int(cluster.block_rank());
  uint32_t jlast = 0u;
  // in play: base <= D < dlim and (D - base) >> cur == known; the clamped first level takes every D < dlim
  bool clamped = dlim > 4096u;
  uint32_t base = 0u, known = 0u;
  int cur = clamped ? 12 : bit_length(dlim - 1u);
  unsigned long long above = 0ull, at = 0ull, total = 0ull;
  const uint4 *k4 = reinterpret_cast<const uint4 *>(keys);
  bool first = true;
  while (cur > 0) {
    int const sh = clamped ? 8 : (cur > 4 ? cur - 4 : 0);
    uint32_t const nmask = clamped ? 15u : (1u << (cur - sh)) - 1u;
    // in play: D in [dlo, dhi), i.e. the keys [klo, khi] (klo >= 1: never the NaN key 0), except D == dextra
    uint32_t const dlo = clamped ? 0u : base + (known << cur);
    uint32_t const dhi = clamped ? dlim : min(dlim, base + ((known + 1u) << cur));
    int const klo_s = int(maxkey) - int(dhi) + 1;
    uint32_t const klo = klo_s < 1 ? 1u : uint32_t(klo_s), span = maxkey - dlo - klo;  // khi - klo (dlo < dhi)
    uint32_t const kextra = maxkey - dextra;                                        // wraps past maxkey: no key
    auto in_play = [&](uint32_t D) { return D >= dlo && D < dhi; };
    auto bin_of = [&](uint32_t D) { return clamped ? min(D >> 8, 15u) : ((D - base) >> sh) & nmask; };
#pragma unroll
    for (int j = 0; j < NB; ++j) h[j][tid] = 0ull;
    // a column's mass goes into this lane's bin of its D (the queue packs the columns that have one)
    auto add_mass = [&](uint32_t key) { h[bin_of(maxkey - key)][tid] += mass(processed(value16(key), t), M); };
    int qlen = 0;
    int const iters = (W / 8 + THREADS - 1) / THREADS;  // uniform: every lane of a warp takes the same trips
    for (int it = 0; it < iters; ++it) {
      int const u = it * THREADS + tid;
      uint4 const q4 = u < W / 8 ? k4[u] : make_uint4(0u, 0u, 0u, 0u);
      uint32_t const wd[4] = {q4.x, q4.y, q4.z, q4.w};
      uint32_t ins = 0u;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        uint32_t const key = (wd[e >> 1] >> (16 * (e & 1))) & 0xFFFFu;
        ins |= uint32_t(key - klo <= span && key != kextra) << e;
      }
      if (!__any_sync(FULL, ins != 0u)) continue;  // most groups of 8 have no column in play
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        uint32_t const key = (wd[e >> 1] >> (16 * (e & 1))) & 0xFFFFu;
        bool const in = (ins >> e) & 1u;
        if constexpr (MASS) {
          enqueue(s.q[w], qlen, in, key, add_mass);
        } else if (in) {
          h[bin_of(maxkey - key)][tid] += 1ull;
        }
      }
    }
    if constexpr (MASS) drain(s.q[w], qlen, add_mass);
    __syncthreads();
#pragma unroll
    for (int jj = 0; jj < NB / WARPS; ++jj) {
      int const j = w * (NB / WARPS) + jj;
      unsigned long long a = 0ull;
      for (int i = lane; i < THREADS; i += 32) a += h[j][i];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(FULL, a, o);
      if (lane == 0) s.cta[buf][j] = a;
    }
    cluster.sync();
    if (tid < NB) {
      unsigned long long a = 0ull, b = 0ull;
      for (int r = 0; r < int(gridDim.x); ++r) {
        unsigned long long const v = cluster.map_shared_rank(&s, r)->cta[buf][tid];
        if (r < g) b += v;
        a += v;
      }
      s.before[tid] = b;
      s.mine[tid] = s.cta[buf][tid];
      if (extra != 0ull && in_play(dextra) && bin_of(dextra) == uint32_t(tid)) a += extra;
      s.row[tid] = a;
    }
    buf ^= 1;
    __syncthreads();
    unsigned long long bins[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) bins[j] = s.row[j];
    if (first) {
#pragma unroll
      for (int j = 0; j < NB; ++j) total += bins[j];
      if (p_target) {
        target = mass_target(p, total);
        if (target == 0ull) target = 1ull;  // p > 0 keeps at least the first column
      }
      first = false;
    }
    unsigned long long cum = above, atj = bins[NB - 1];
    uint32_t jb = NB - 1;
#pragma unroll
    for (int j = 0; j < NB - 1; ++j) {
      if (jb == NB - 1 && cum + bins[j] >= target) {
        jb = uint32_t(j);
        atj = bins[j];
      }
      if (jb == NB - 1) cum += bins[j];
    }
    above = cum;
    at = atj;
    jlast = jb;
    if (clamped) {
      // bins 0..14: D in [256 jb, 256 jb + 256); bin 15: D in [3840, dlim)
      base = jb << 8;
      cur = jb < 15u ? 8 : bit_length(dlim - 1u - 3840u);
      known = 0u;
      clamped = false;
    } else {
      known = (known << (cur - sh)) | jb;
      cur = sh;
    }
  }
  *above_out = above;
  *at_out = at;
  *total_out = total;
  *before_out = s.before[jlast];
  *mine_out = s.mine[jlast];
  return base + known;
}

// The distance from the row's largest key past which every column's mass is 0: the D of the smallest key whose
// d = fl(y - M) is >= -32 (d < -32 gives tt <= -46, n <= -46, EXP(d) < 2^-45, q = rint(EXP(d) * 2^40) = 0). d is
// nondecreasing in the key (one RN divide, one RN subtract), so a binary search over the keys finds it.
__device__ __forceinline__ uint32_t mass_reach(uint32_t maxkey, float t, float M) {
  uint32_t lo = 0u, hi = maxkey;  // the predicate is false at key 0 (a NaN pattern) and true at maxkey (d = 0)
  while (hi - lo > 1u) {
    uint32_t const mid = lo + (hi - lo) / 2u;
    float const y = processed(value16(mid), t);
    float const d = (y == M) ? 0.f : __fsub_rn(y, M);
    if (d >= -32.f) hi = mid; else lo = mid;
  }
  return maxkey - hi;
}

template <class T>
__global__ void __launch_bounds__(THREADS, MIN_CTAS)
    topkp_draw(const T *__restrict__ x, int64_t stride, int V, const int *__restrict__ req_of_row,
               const float *__restrict__ req_temp, const int *__restrict__ req_topk, const float *__restrict__ req_topp,
               const int64_t *__restrict__ req_seed, const int64_t *__restrict__ row_pos, int64_t nan_col,
               bool select, int64_t *__restrict__ out) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  Shared &s = *reinterpret_cast<Shared *>(smem_raw);
  Bins *h = reinterpret_cast<Bins *>(smem_raw + sizeof(Shared));                          // select only
  uint16_t *keys = reinterpret_cast<uint16_t *>(smem_raw + sizeof(Shared) + sizeof(Bins) * NB);  // select only
  cg::cluster_group cluster = cg::this_cluster();
  int const g = int(cluster.block_rank());
  int const row = blockIdx.y;
  int const tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  constexpr int VEC = Vec<T>::N;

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

  int const W = V / int(gridDim.x);  // a multiple of 8 (host check)
  const T *xl = x + int64_t(row) * stride + int64_t(g) * W;
  int const col0 = g * W;
  float bv = -__builtin_huge_valf();
  int bi = 0x7fffffff;

  if ((k_on || p_on) && !select) {
    // the launch carries no selection storage (the caller said no row selects): this row is not drawn
    if (g == 0 && tid == 0) out[row] = -1;
    cluster.sync();
    return;
  }
  if (!(k_on || p_on)) {
    // ---- no selection, straight from the logits: the row's largest x, then the largest Gumbel value of y (t > 0) or
    // y (t = 0) over the columns that can win against it (the queue packs them; at t = 0 the ties of the largest x)
    uint32_t mk = 0u, nv = 0u;
#pragma unroll 4
    for (int u = tid; u < W / VEC; u += THREADS) {
      float v[8];
      Vec<T>::load(xl, u, v);
#pragma unroll
      for (int e = 0; e < VEC; ++e)
        if (v[e] == v[e]) {
          mk = max(mk, key32(v[e]));
          ++nv;
        }
    }
    uint32_t bd_unused = 0u;
    block_reduce3(s.wmax, s.wvalid, s.wbad, s.maxkey, s.nvalid, s.bad, mk, nv, bd_unused);
    cluster.sync();
    uint32_t maxk = 0u, nvalid = 0u;
    for (int r = 0; r < int(gridDim.x); ++r) {
      Shared *o = cluster.map_shared_rank(&s, r);
      maxk = max(maxk, o->maxkey);
      nvalid += o->nvalid;
    }
    if (nvalid != 0u) {
      float const M = processed(value32(maxk), t);
      uint32_t const floor = noisy ? win_floor<true>(maxk, t, M) : maxk;
      auto draw_one = [&](uint32_t c) {
        int const col = col0 + int(c);
        float const y = processed(load(xl, int(c)), t);
        float const val = noisy ? gumbel_value(y, gumbel_bits(prefix, uint32_t(col))) : y;
        if (gumbel_better(val, col, bv, bi)) {
          bv = val;
          bi = col;
        }
      };
      int qlen = 0;
      int const iters = (W / VEC + THREADS - 1) / THREADS;
      for (int it = 0; it < iters; ++it) {
        int const u = it * THREADS + tid;
        float v[8];
        if (u < W / VEC) {
          Vec<T>::load(xl, u, v);
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) v[e] = __int_as_float(0x7FC00000);  // NaN: no column
        }
        uint32_t ins = 0u;
#pragma unroll
        for (int e = 0; e < VEC; ++e) ins |= uint32_t(v[e] == v[e] && key32(v[e]) >= floor) << e;
        if (!__any_sync(FULL, ins != 0u)) continue;  // most groups have no column that can win
#pragma unroll
        for (int e = 0; e < VEC; ++e) enqueue(s.q[w], qlen, (ins >> e) & 1u, uint32_t(u * VEC + e), draw_one);
      }
      drain(s.q[w], qlen, draw_one);
    }
    finish(s, cluster, bv, bi, g, row, nan_col, out);
    return;
  }

  // ---- the slice's keys into shared memory; largest key, non-NaN count, the bf16 contract
  uint32_t mx = 0u, nv = 0u, bd = 0u;
#pragma unroll 4
  for (int u = tid; u < W / VEC; u += THREADS) {
    float v[8];
    Vec<T>::load(xl, u, v);
    uint32_t k[8];
#pragma unroll
    for (int e = 0; e < VEC; ++e) {
      k[e] = 0u;
      if (v[e] == v[e]) {
        if constexpr (!std::is_same_v<T, logprobs_sm90::bf16>) bd |= (__float_as_uint(v[e]) & 0xFFFFu) != 0u;
        k[e] = key16(v[e]);
        mx = max(mx, k[e]);
        ++nv;
      }
    }
    if constexpr (VEC == 8) {
      reinterpret_cast<uint4 *>(keys)[u] = make_uint4(k[0] | (k[1] << 16), k[2] | (k[3] << 16), k[4] | (k[5] << 16),
                                                      k[6] | (k[7] << 16));
    } else {
      reinterpret_cast<uint2 *>(keys)[u] = make_uint2(k[0] | (k[1] << 16), k[2] | (k[3] << 16));
    }
  }
  block_reduce3(s.wmax, s.wvalid, s.wbad, s.maxkey, s.nvalid, s.bad, mx, nv, bd);
  cluster.sync();
  uint32_t maxkey = 0u, nvalid = 0u, bad = 0u;
  for (int r = 0; r < int(gridDim.x); ++r) {
    Shared *o = cluster.map_shared_rank(&s, r);
    maxkey = max(maxkey, o->maxkey);
    nvalid += o->nvalid;
    bad |= o->bad;
  }
  if (nvalid == 0u || bad) {
    if (g == 0 && tid == 0) out[row] = bad ? -1 : nan_col;
    cluster.sync();  // no CTA leaves while another reads its shared memory
    return;
  }
  if (k_on && uint32_t(kk) >= nvalid) k_on = false;
  float const M = processed(value16(maxkey), t);
  int buf = 0;
  int bound = -1;       // the kept columns: every key > bound, and the first `quota` columns of key bound
  uint32_t quota = 0u;  // (bound -1: every non-NaN column)

  // the columns of key `bound` in the CTAs before this one (rank order) and in this one
  unsigned long long ties_before = 0ull, ties_mine = 0ull;

  // ---- top-k: the k-th column's key; the first tk columns of that key are kept
  uint32_t Dk = 0xFFFFFFFFu, tk = 0u;
  if (k_on) {
    unsigned long long before = 0ull, at = 0ull, tot = 0ull;
    Dk = search<false>(s, h, keys, W, cluster, maxkey, t, M, 0x10000u, 0xFFFFFFFFu, 0ull, false, 0.f,
                       (unsigned long long)kk, buf, &before, &at, &tot, &ties_before, &ties_mine);
    tk = uint32_t((unsigned long long)kk - before);
    bound = int(maxkey - Dk);
    quota = tk;
  }

  // ---- top-p over the columns top-k keeps: the shortest prefix whose mass reaches ceil(p * Z)
  if (p_on) {
    // the columns with a mass: D <= Dz (every column past it has mass 0 and changes no sum)
    uint32_t const Dz = mass_reach(maxkey, t, M);
    uint32_t const dlim = k_on && Dk < Dz ? Dk + 1u : Dz + 1u;
    unsigned long long const qbk = k_on ? mass(processed(value16(maxkey - Dk), t), M) : 0ull;
    unsigned long long cum = 0ull, at = 0ull, Z = 0ull, mb = 0ull, mm = 0ull;
    uint32_t const Dp = search<true>(s, h, keys, W, cluster, maxkey, t, M, dlim, Dk, (unsigned long long)tk * qbk, true,
                                     pp, 0ull, buf, &cum, &at, &Z, &mb, &mm);
    unsigned long long P = mass_target(pp, Z);
    if (P == 0ull) P = 1ull;
    uint32_t const bp = maxkey - Dp;
    unsigned long long const qb = mass(processed(value16(bp), t), M);  // > 0: the boundary key reaches P
    unsigned long long const nb = at / qb;                             // its kept columns (tk when it is top-k's)
    // the ties of key bp kept, lowest column first: the j-th (from 0) while cum + j * qb < P
    unsigned long long const need = (P - cum + qb - 1ull) / qb;
    bound = int(bp);
    quota = uint32_t(need < nb ? need : nb);
    if (!(k_on && Dp == Dk)) {  // top-k's boundary key keeps the counts of its own search (its columns carry `extra`)
      ties_before = mb / qb;  // every column of key bp has mass qb
      ties_mine = mm / qb;
    }
  }

  // ---- which ties of key `bound` this CTA keeps: the CTAs before it in rank order take theirs first
  bool all_ties = true, partial = false;
  int cut = -1;  // partial CTA: its ties at slice columns <= cut are kept
  if (bound >= 0) {
    uint32_t const before = uint32_t(ties_before), mine = uint32_t(ties_mine);
    all_ties = before + mine <= quota;
    partial = before < quota && !all_ties;
    if (partial) {
      // the (quota - before)-th tie of this slice in column order: per-warp counts of contiguous column ranges, then
      // the warp that holds it scans its columns in order
      int const WW = W / WARPS;  // warp w counts the slice columns [w * WW, (w + 1) * WW)
      uint32_t n = 0u;
      for (int i = lane; i < WW; i += 32) n += uint32_t(keys[w * WW + i]) == uint32_t(bound);
      n = __reduce_add_sync(FULL, n);
      if (lane == 0) s.wties[w] = n;
      __syncthreads();
      uint32_t nth = quota - before, acc = 0u;
      int ww = 0;
      while (acc + s.wties[ww] < nth) acc += s.wties[ww++];
      if (w == ww) {
        uint32_t need = nth - acc;
        for (int i = 0; i < WW; i += 32) {
          bool const tie = i + lane < WW && uint32_t(keys[w * WW + i + lane]) == uint32_t(bound);
          unsigned const m = __ballot_sync(FULL, tie);
          uint32_t const c = __popc(m);
          if (c >= need) {
            unsigned mm = m;
            for (uint32_t j = 1; j < need; ++j) mm &= mm - 1u;
            if (lane == 0) s.cut = w * WW + i + __ffs(mm) - 1;
            break;
          }
          need -= c;
        }
      }
      __syncthreads();
      cut = s.cut;
    }
  }

  // ---- the draw over the kept columns: the largest Gumbel value of y, lowest column on ties (the queue packs them)
  auto draw_one = [&](uint32_t c) {
    int const col = col0 + int(c);
    float const val = gumbel_value(processed(value16(keys[c]), t), gumbel_bits(prefix, uint32_t(col)));
    if (gumbel_better(val, col, bv, bi)) {
      bv = val;
      bi = col;
    }
  };
  uint32_t const floor16 = win_floor<false>(maxkey, t, M);  // >= 0x7F: excludes the NaN key 0
  uint32_t const kmin = bound < 0 ? floor16 : max(floor16, uint32_t(bound));  // no kept column has a smaller key
  const uint4 *k4 = reinterpret_cast<const uint4 *>(keys);
  int qlen = 0;
  int const iters = (W / 8 + THREADS - 1) / THREADS;
  for (int it = 0; it < iters; ++it) {
    int const u = it * THREADS + tid;
    uint4 const q4 = u < W / 8 ? k4[u] : make_uint4(0u, 0u, 0u, 0u);
    uint32_t const wd[4] = {q4.x, q4.y, q4.z, q4.w};
    bool any = false;
#pragma unroll
    for (int e = 0; e < 8; ++e) any |= ((wd[e >> 1] >> (16 * (e & 1))) & 0xFFFFu) >= kmin;
    if (!__any_sync(FULL, any)) continue;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      uint32_t const key = (wd[e >> 1] >> (16 * (e & 1))) & 0xFFFFu;
      int const c = u * 8 + e;
      bool const keep = key >= floor16 && (bound < 0 || key > uint32_t(bound) ||
                                           (key == uint32_t(bound) && (all_ties || (partial && c <= cut))));
      enqueue(s.q[w], qlen, keep, uint32_t(c), draw_one);
    }
  }
  drain(s.q[w], qlen, draw_one);
  finish(s, cluster, bv, bi, g, row, nan_col, out);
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
                     const at::Tensor &row_pos, int64_t nan_col, bool select, at::Tensor out) {
  using namespace hetero_draw;
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && (x.dtype() == at::kFloat || x.dtype() == at::kBFloat16) &&
                  x.stride(1) == 1,
              "topkp_draw: x must be a CUDA fp32 or bf16 [rows, V] tensor, contiguous along V");
  const at::cuda::CUDAGuard guard(x.device());
  int64_t const rows = x.size(0), V = x.size(1);
  if (rows == 0) return;
  // a CTA's slice: whole 16-byte vectors and 8-key groups (W % 8 == 0), whole warp ranges (W % WARPS == 0)
  static_assert(8 % WARPS == 0, "8-key groups cover the warp ranges");
  TORCH_CHECK(V % (8 * 8) == 0 && V <= 8 * MAX_LEAF,
              "topkp_draw: V must be a multiple of 64 and at most ", 8 * MAX_LEAF);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && (x.stride(0) * x.element_size()) % 16 == 0,
              "topkp_draw: rows must start on 16-byte boundaries");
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
  auto const stream = at::cuda::getCurrentCUDAStream();
  int const sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  auto launch = [&](auto kernel, auto ptr) {
    // CTAs per row: 16 while the rows fill at most two CTAs per SM, else 8. A launch where some row selects carries
    // the radix bins and the CTA's keys; one where none does, only Shared.
    int ctas = rows * 16 <= 2 * sms && V % (16 * 8) == 0 ? 16 : 8;
    auto smem_of = [&](int c) {
      return int(sizeof(Shared) + (select ? sizeof(Bins) * NB + size_t(V / c) * sizeof(uint16_t) : 0));
    };
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    cfg.blockDim = dim3(THREADS);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    for (;; ctas = 8) {
      cfg.gridDim = dim3(unsigned(ctas), unsigned(rows));
      cfg.dynamicSmemBytes = size_t(smem_of(ctas));
      attr[0].val.clusterDim.x = unsigned(ctas);
      attr[0].val.clusterDim.y = 1;
      attr[0].val.clusterDim.z = 1;
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_of(ctas)));
      if (ctas == 8) break;
      int clusters = 0;  // a 16-CTA cluster is not portable: fall back to 8 where the device cannot place one
      if (cudaOccupancyMaxActiveClusters(&clusters, kernel, &cfg) == cudaSuccess && clusters > 0) break;
      (void)cudaGetLastError();
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, ptr, x.stride(0), int(V), req_of_row.data_ptr<int>(),
                                      req_temp.data_ptr<float>(), req_topk.data_ptr<int>(),
                                      req_topp.data_ptr<float>(), req_seed.data_ptr<int64_t>(),
                                      row_pos.data_ptr<int64_t>(), nan_col, select, out.data_ptr<int64_t>()));
  };
  if (x.dtype() == at::kFloat)
    launch(topkp_draw<float>, static_cast<const float *>(x.data_ptr<float>()));
  else
    launch(topkp_draw<logprobs_sm90::bf16>,
           reinterpret_cast<const logprobs_sm90::bf16 *>(x.data_ptr<at::BFloat16>()));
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
