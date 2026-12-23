// SPDX-License-Identifier: Apache-2.0
// Forward kernels. RMSNorm / fused add + RMSNorm: numerical recipe version 2; gated out-norm: recipe 1
// (see README.md, "Numerical contract"; the schedule is isoexec/ops/schedule_policy.py::NORMS_SM90).
//
// A row of width N is folded as Lv = L * A interleaved lanes plus a butterfly (A chains per thread):
//   lane l chain: acc = +0; for k in [0,K'), j in [0,8): acc = add.rn(acc, mul.rn(v, v)),
//                 v = fp32(x[k*8Lv + 8l + j]),  K' = N / (8 Lv)
//   butterfly:    for s = Lv/2 .. 1: acc_l = add.rn(acc_l, acc_{l^s})
//   rstd        = frsqrt_rn(add.rn(div.rn(root, N), eps))
//   y           = rnd_T(mul.rn(mul.rn(v, rstd), g)),  g = w | add.rn(1, w) | (none: y = rnd_T(mul.rn(v, rstd)))
// Lane l = 32q + t (Lv >= 32) is chain q of thread t: in the 32-thread chunk addressing used below (chunk k
// at columns k*256 + 8t + j, K = N / 256 chunks), chunk k feeds chain k % A at chain position k / A, and the
// butterfly's strides >= 32 are chains_fold. Lv, L, K and A depend on N only (plan.h::fwd_lanes). Rows,
// blocks, threads per CTA and graph shape are execution choices and never enter the arithmetic above.
#pragma once
#include "common.cuh"

namespace norms_sm90 {

// Weight chunk in fp32 (g), from a bf16 or fp32 weight row.
template <int MODE, bool WF>
__device__ __forceinline__ void weight8(float *g, const void *w, int k, int L, int lane) {
  if constexpr (WF)
    load8f(g, static_cast<const float *>(w), k, L, lane);
  else
    load8(g, static_cast<const __nv_bfloat16 *>(w), k, L, lane);
  if constexpr (MODE == 2) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
      g[j] = __fadd_rn(1.f, g[j]);
  }
}

// Packed bf16 helpers (bf16 -> fp32 widening is exact; rn_pair is pack2's cvt.rn.bf16x2.f32).
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint32_t rn_pair(float a, float b) {
  __nv_bfloat162 t = __floats2bfloat162_rn(a, b);  // cvt.rn.bf16x2.f32, low = a: pack2's instruction
  return *reinterpret_cast<uint32_t *>(&t);
}
__device__ __forceinline__ void widen8(float *v, uint4 q) {
  v[0] = bf_lo(q.x); v[1] = bf_hi(q.x); v[2] = bf_lo(q.y); v[3] = bf_hi(q.y);
  v[4] = bf_lo(q.z); v[5] = bf_hi(q.z); v[6] = bf_lo(q.w); v[7] = bf_hi(q.w);
}
__device__ __forceinline__ uint4 ld16(const __nv_bfloat16 *p) { return reinterpret_cast<const uint4 *>(p)[0]; }
__device__ __forceinline__ void st16(__nv_bfloat16 *p, uint4 q) { reinterpret_cast<uint4 *>(p)[0] = q; }
// Read-only, L1-allocating load for the weight row (every CTA of a launch reads the same row).
__device__ __forceinline__ uint4 ldw16(const __nv_bfloat16 *p) {
  return __ldg(reinterpret_cast<const uint4 *>(p));
}
// The weights a register prefetch can hold without spilling: K <= KW_REG chunks are loaded with the
// operands, wider rows prefetch the weight lines into L1 and load them where they are used.
constexpr int KW_REG = 8;

// h = rn_bf16(add.rn.f32(x, r)) for eight packed bf16 pairs, as add.rn.bf16x2: one rounding of the
// exact sum, which equals the fp32 add followed by the bf16 round for every one of the 2^32 operand
// pairs (checked exhaustively; tests/test_gated_all_gates_gpu.py re-checks every special class).
__device__ __forceinline__ uint32_t join2(uint32_t a, uint32_t b) {
  uint32_t h;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(h) : "r"(a), "r"(b));
  return h;
}
__device__ __forceinline__ uint4 join8(uint4 a, uint4 b) {
  return make_uint4(join2(a.x, b.x), join2(a.y, b.y), join2(a.z, b.z), join2(a.w, b.w));
}

// The chains of one thread (A independent accumulators: chunk k feeds chain k % A) merged as the
// butterfly's strides >= 32 at lane 0: for s = A/2 .. 1, acc[q] = add.rn(acc[q], acc[q + s]).
template <int A>
__device__ __forceinline__ float chains_fold(float (&acc)[A]) {
#pragma unroll
  for (int s = A >> 1; s > 0; s >>= 1)
#pragma unroll
    for (int q = 0; q < s; ++q)
      acc[q] = __fadd_rn(acc[q], acc[q + s]);
  return acc[0];
}

template <int MODE>
__device__ __forceinline__ void gamma8(float *g, uint4 q) {
  widen8(g, q);
  if constexpr (MODE == 2) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
      g[j] = __fadd_rn(1.f, g[j]);
  }
}

// RMSNorm and fused residual join + RMSNorm, recipe v2 (header comment; A chains per thread). MODE: 0 no weight, 1 plain
// weight, 2 zero-centred (1 + w). RES: h = rnd_bf16(add.rn(x, r)) is stored to hout and normalized.
// SAVE: store rstd (autograd forward only). Schedule (never the arithmetic): every operand load of the
// row is issued before the first add, the weight is prefetched before the chain (registers for
// K <= KW_REG, L1 otherwise), and h is held packed; the lane chain, fold and output read the same fp32
// values in the same order as the unfused statement.
template <int K, int L, int MODE, bool WF, bool RES, bool SAVE, int A = 1>
__global__ void __launch_bounds__(128)
rms_fwd(const __nv_bfloat16 *__restrict__ x, int64_t sx, const __nv_bfloat16 *__restrict__ r,
        int64_t sr, const void *__restrict__ w, __nv_bfloat16 *__restrict__ hout,
        __nv_bfloat16 *__restrict__ out, float *__restrict__ rstd, int64_t M, int rpb, float eps) {
  pdl_wait();
  constexpr int N = 8 * L * K;
  constexpr bool WREG = MODE != 0 && !WF && K <= KW_REG;
  int64_t row = int64_t(blockIdx.x) * rpb + threadIdx.x / L;
  // A surplus row slot of the last block (M not a multiple of rpb) reads row M-1 so that its lanes take
  // part in the warp's shuffles, and writes nothing: every output word has exactly one writer.
  const bool owner = row < M;
  row = owner ? row : M - 1;
  int lane = threadIdx.x % L;
  const int col = 8 * lane;
  const __nv_bfloat16 *xr = x + row * sx + col;
  const __nv_bfloat16 *wb = static_cast<const __nv_bfloat16 *>(w) + col;
  uint4 wp[WREG ? K : 1];
  if constexpr (WREG) {
#pragma unroll
    for (int k = 0; k < K; ++k)
      wp[k] = ldw16(wb + k * 8 * L);
  } else if constexpr (MODE != 0 && !WF) {
#pragma unroll
    for (int k = 0; k < K; ++k)
      asm volatile("prefetch.global.L1 [%0];" ::"l"(wb + k * 8 * L));
  }
  uint4 hp[K];
  if constexpr (RES) {
    const __nv_bfloat16 *rr = r + row * sr + col;
    uint4 ra[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
      hp[k] = ld16(xr + k * 8 * L);
      ra[k] = ld16(rr + k * 8 * L);
    }
#pragma unroll
    for (int k = 0; k < K; ++k)
      hp[k] = join8(hp[k], ra[k]);
  } else {
#pragma unroll
    for (int k = 0; k < K; ++k)
      hp[k] = ld16(xr + k * 8 * L);
  }
  float ch[A];
#pragma unroll
  for (int q = 0; q < A; ++q)
    ch[q] = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    float v[8];
    widen8(v, hp[k]);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      ch[k % A] = __fadd_rn(ch[k % A], __fmul_rn(v[j], v[j]));
  }
  float acc = chains_fold<A>(ch);
  if constexpr (RES) {
    __nv_bfloat16 *hrow = hout + row * N + col;
    if (owner) {
#pragma unroll
      for (int k = 0; k < K; ++k)
        st16(hrow + k * 8 * L, hp[k]);
    }
  }
  acc = warp_fold(acc, L);
  float rs = inv_rms<N>(acc, eps);
  if constexpr (SAVE)
    store_if(rstd + row, rs, owner && lane == 0);
  if (!owner)
    return; // after the fold: no shuffle follows
  __nv_bfloat16 *orow = out + row * N;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    float v[8], y[8];
    widen8(v, hp[k]);
    if constexpr (MODE == 0) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        y[j] = __fmul_rn(v[j], rs);
    } else {
      float g[8];
      if constexpr (WREG)
        gamma8<MODE>(g, wp[k]);
      else if constexpr (WF)
        weight8<MODE, WF>(g, w, k, L, lane);
      else
        gamma8<MODE>(g, ldw16(wb + k * 8 * L));
#pragma unroll
      for (int j = 0; j < 8; ++j)
        y[j] = __fmul_rn(__fmul_rn(v[j], rs), g[j]);
    }
    store8(orow, k, L, lane, y);
  }
}

// rms_fwd, bandwidth plan for wide rows: W warps per row and no operand read twice. Warp w loads,
// joins and stores h for the chunks k = w, w + W, ... and writes their squares s = mul.rn(v, v) to
// shared memory in chain order; warp 0 then runs the 32 lane chains acc = add.rn(acc, s) (k ascending,
// j ascending) and the butterfly. Same squares, same order as rms_fwd: only who computes them changes.
template <int K, int W, int MODE, bool WF, bool RES, int A, bool SAVE>
__global__ void __launch_bounds__(32 * W)
rms_fwd_staged(const __nv_bfloat16 *__restrict__ x, int64_t sx, const __nv_bfloat16 *__restrict__ r,
               int64_t sr, const void *__restrict__ w, __nv_bfloat16 *__restrict__ hout,
               __nv_bfloat16 *__restrict__ out, float *__restrict__ rstd, int64_t M, float eps) {
  pdl_wait();
  constexpr int L = 32, N = 8 * L * K, KW = (K + W - 1) / W;
  __shared__ __align__(16) float sq[K * L * 8];
  __shared__ float rs_s;
  const int64_t row = blockIdx.x;
  const int lane = threadIdx.x % L, wid = threadIdx.x / L, col = 8 * lane;
  const __nv_bfloat16 *xr = x + row * sx + col;
  const __nv_bfloat16 *wb = static_cast<const __nv_bfloat16 *>(w) + col;
  uint4 wp[KW], hp[KW];
#pragma unroll
  for (int i = 0; i < KW; ++i) {
    int k = wid + i * W;
    if (MODE != 0 && !WF && k < K)
      wp[i] = ldw16(wb + k * 8 * L);
  }
  if constexpr (RES) {
    const __nv_bfloat16 *rr = r + row * sr + col;
    uint4 ra[KW];
#pragma unroll
    for (int i = 0; i < KW; ++i) {
      int k = wid + i * W;
      if (k < K) {
        hp[i] = ld16(xr + k * 8 * L);
        ra[i] = ld16(rr + k * 8 * L);
      }
    }
#pragma unroll
    for (int i = 0; i < KW; ++i) {
      int k = wid + i * W;
      if (k < K) {
        hp[i] = join8(hp[i], ra[i]);
        st16(hout + row * N + col + k * 8 * L, hp[i]);
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < KW; ++i) {
      int k = wid + i * W;
      if (k < K)
        hp[i] = ld16(xr + k * 8 * L);
    }
  }
#pragma unroll
  for (int i = 0; i < KW; ++i) {
    int k = wid + i * W;
    if (k < K) {
      float v[8];
      widen8(v, hp[i]);
      float4 *d = reinterpret_cast<float4 *>(sq + (k * L + lane) * 8);
      d[0] = make_float4(__fmul_rn(v[0], v[0]), __fmul_rn(v[1], v[1]), __fmul_rn(v[2], v[2]), __fmul_rn(v[3], v[3]));
      d[1] = make_float4(__fmul_rn(v[4], v[4]), __fmul_rn(v[5], v[5]), __fmul_rn(v[6], v[6]), __fmul_rn(v[7], v[7]));
    }
  }
  __syncthreads();
  if (wid == 0) {
    float ch[A];
#pragma unroll
    for (int q = 0; q < A; ++q)
      ch[q] = 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const float4 *d = reinterpret_cast<const float4 *>(sq + (k * L + lane) * 8);
      float4 a = d[0], b = d[1];
      float &c = ch[k % A];
      c = __fadd_rn(c, a.x); c = __fadd_rn(c, a.y); c = __fadd_rn(c, a.z); c = __fadd_rn(c, a.w);
      c = __fadd_rn(c, b.x); c = __fadd_rn(c, b.y); c = __fadd_rn(c, b.z); c = __fadd_rn(c, b.w);
    }
    float acc = warp_fold(chains_fold<A>(ch), L);
    float rs = inv_rms<N>(acc, eps);
    if (lane == 0) {
      rs_s = rs;
      if constexpr (SAVE)
        rstd[row] = rs;
    }
  }
  __syncthreads();
  const float rs = rs_s;
  __nv_bfloat16 *orow = out + row * N;
#pragma unroll
  for (int i = 0; i < KW; ++i) {
    int k = wid + i * W;
    if (k < K) {
      float v[8], y[8];
      widen8(v, hp[i]);
      if constexpr (MODE == 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
          y[j] = __fmul_rn(v[j], rs);
      } else {
        float g[8];
        if constexpr (WF)
          weight8<MODE, WF>(g, w, k, L, lane);
        else
          gamma8<MODE>(g, wp[i]);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          y[j] = __fmul_rn(__fmul_rn(v[j], rs), g[j]);
      }
      store8(orow, k, L, lane, y);
    }
  }
}

// rms_fwd: the latency plan for few rows, W warps per row, with the chain started as the row arrives: warp 0 loads (and joins) every chunk of the
// row itself, in chain order, and folds each square as soon as its chunk lands; warps 1..W-1 load,
// join and store h for their own chunks and wait for rstd. Same lane chains, same values, same order.
template <int K, int W, int MODE, bool WF, bool RES, int A, bool SAVE>
__global__ void __launch_bounds__(32 * W)
rms_fwd_wide(const __nv_bfloat16 *__restrict__ x, int64_t sx, const __nv_bfloat16 *__restrict__ r,
             int64_t sr, const void *__restrict__ w, __nv_bfloat16 *__restrict__ hout,
             __nv_bfloat16 *__restrict__ out, float *__restrict__ rstd, int64_t M, float eps) {
  pdl_wait();
  constexpr int L = 32, N = 8 * L * K, KW = (K + W - 1) / W;
  __shared__ float rs_s;
  const int64_t row = blockIdx.x;
  // Role 0 leads; it rotates over the CTA's warps so co-resident CTAs put their leaders on
  // different SM sub-partitions. wid is the warp's role from here on (an execution choice only).
  const int lane = threadIdx.x % L, col = 8 * lane;
  const int wid = (int(threadIdx.x / L) + W - int(blockIdx.x % W)) % W;
  const __nv_bfloat16 *xr = x + row * sx + col;
  const __nv_bfloat16 *rr = RES ? r + row * sr + col : nullptr;
  const __nv_bfloat16 *wb = static_cast<const __nv_bfloat16 *>(w) + col;
  uint4 wp[KW], hp[KW];
  if (wid == 0) {
    uint4 xa[K], ra[RES ? K : 1];
#pragma unroll
    for (int k = 0; k < K; ++k) {
      xa[k] = ld16(xr + k * 8 * L);
      if constexpr (RES)
        ra[k] = ld16(rr + k * 8 * L);
    }
#pragma unroll
    for (int i = 0; i < KW; ++i)
      if (MODE != 0 && !WF && i * W < K)
        wp[i] = ldw16(wb + i * W * 8 * L);
    float ch[A];
#pragma unroll
    for (int q = 0; q < A; ++q)
      ch[q] = 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      float a[8];
      if constexpr (RES)
        xa[k] = join8(xa[k], ra[k]);
      widen8(a, xa[k]);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        ch[k % A] = __fadd_rn(ch[k % A], __fmul_rn(a[j], a[j]));
    }
    float acc = chains_fold<A>(ch);
#pragma unroll
    for (int i = 0; i < KW; ++i)
      if (i * W < K)
        hp[i] = xa[i * W];
    acc = warp_fold(acc, L);
    float rs = inv_rms<N>(acc, eps);
    if (lane == 0) {
      rs_s = rs;
      if constexpr (SAVE)
        rstd[row] = rs;
    }
  } else {
#pragma unroll
    for (int i = 0; i < KW; ++i) {
      int k = wid + i * W;
      if (k < K) {
        if (MODE != 0 && !WF)
          wp[i] = ldw16(wb + k * 8 * L);
        hp[i] = ld16(xr + k * 8 * L);
      }
    }
    if constexpr (RES) {
      uint4 ra[KW];
#pragma unroll
      for (int i = 0; i < KW; ++i) {
        int k = wid + i * W;
        if (k < K)
          ra[i] = ld16(rr + k * 8 * L);
      }
#pragma unroll
      for (int i = 0; i < KW; ++i) {
        int k = wid + i * W;
        if (k < K)
          hp[i] = join8(hp[i], ra[i]);
      }
    }
  }
  if constexpr (RES) {
#pragma unroll
    for (int i = 0; i < KW; ++i) {
      int k = wid + i * W;
      if (k < K)
        st16(hout + row * N + col + k * 8 * L, hp[i]);
    }
  }
  __syncthreads();
  const float rs = rs_s;
  __nv_bfloat16 *orow = out + row * N;
#pragma unroll
  for (int i = 0; i < KW; ++i) {
    int k = wid + i * W;
    if (k < K) {
      float v[8], y[8];
      widen8(v, hp[i]);
      if constexpr (MODE == 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
          y[j] = __fmul_rn(v[j], rs);
      } else {
        float g[8];
        if constexpr (WF)
          weight8<MODE, WF>(g, w, k, L, lane);
        else
          gamma8<MODE>(g, wp[i]);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          y[j] = __fmul_rn(__fmul_rn(v[j], rs), g[j]);
      }
      store8(orow, k, L, lane, y);
    }
  }
}

// rms_fwd for the 128-lane fold (A = 4 chains, K % 4 == 0): one row per 4-warp CTA, warp q IS chain q --
// lane l = 32q + t of the 128 lanes, owning chunks k = 4i + q (columns i*1024 + 256q + 8t + j). Each warp
// loads, joins, stores and squares only its own chunks, runs its chain (i ascending, j ascending), and
// publishes it; every warp then folds the four chains as (c0 + c2) + (c1 + c3) (the butterfly's strides 64
// and 32) and runs strides 16..1 itself, so rstd needs no second barrier. Same DAG as rms_fwd<A = 4>.
template <int K, int MODE, bool WF, bool RES, bool SAVE>
__global__ void __launch_bounds__(128)
rms_fwd_quad(const __nv_bfloat16 *__restrict__ x, int64_t sx, const __nv_bfloat16 *__restrict__ r,
             int64_t sr, const void *__restrict__ w, __nv_bfloat16 *__restrict__ hout,
             __nv_bfloat16 *__restrict__ out, float *__restrict__ rstd, int64_t M, float eps) {
  static_assert(K % 4 == 0, "rms_fwd_quad: four chains of K / 4 chunks");
  pdl_wait();
  constexpr int L = 32, N = 8 * L * K, KQ = K / 4;
  __shared__ float part[128];
  const int64_t row = blockIdx.x;
  const int lane = threadIdx.x % L, q = threadIdx.x / L;
  const int col = 8 * lane + 8 * L * q; // chunk k = 4i + q starts at column 1024 i + 256 q
  const __nv_bfloat16 *xr = x + row * sx + col;
  const __nv_bfloat16 *wb = static_cast<const __nv_bfloat16 *>(w) + col;
  uint4 wp[MODE != 0 && !WF ? KQ : 1], hp[KQ];
  if constexpr (MODE != 0 && !WF) {
#pragma unroll
    for (int i = 0; i < KQ; ++i)
      wp[i] = ldw16(wb + i * 32 * L);
  }
#pragma unroll
  for (int i = 0; i < KQ; ++i)
    hp[i] = ld16(xr + i * 32 * L);
  if constexpr (RES) {
    const __nv_bfloat16 *rr = r + row * sr + col;
    uint4 ra[KQ];
#pragma unroll
    for (int i = 0; i < KQ; ++i)
      ra[i] = ld16(rr + i * 32 * L);
#pragma unroll
    for (int i = 0; i < KQ; ++i)
      hp[i] = join8(hp[i], ra[i]);
  }
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < KQ; ++i) {
    float v[8];
    widen8(v, hp[i]);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      acc = __fadd_rn(acc, __fmul_rn(v[j], v[j]));
  }
  part[threadIdx.x] = acc;
  if constexpr (RES) {
    __nv_bfloat16 *hrow = hout + row * N + col;
#pragma unroll
    for (int i = 0; i < KQ; ++i)
      st16(hrow + i * 32 * L, hp[i]);
  }
  __syncthreads();
  float c4[4] = {part[lane], part[32 + lane], part[64 + lane], part[96 + lane]};
  const float rs = inv_rms<N>(warp_fold(chains_fold<4>(c4), L), eps);
  if constexpr (SAVE)
    store_if(rstd + row, rs, threadIdx.x == 0);
#pragma unroll
  for (int i = 0; i < KQ; ++i) {
    float v[8], y[8];
    widen8(v, hp[i]);
    if constexpr (MODE == 0) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        y[j] = __fmul_rn(v[j], rs);
    } else {
      float g[8];
      if constexpr (WF)
        weight8<MODE, WF>(g, w, 4 * i + q, L, lane);
      else
        gamma8<MODE>(g, wp[i]);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        y[j] = __fmul_rn(__fmul_rn(v[j], rs), g[j]);
    }
    store8(out + row * N, 4 * i + q, L, lane, y);
  }
}

// GatedDeltaNet output norm: y = rnd_T(mul.rn(mul.rn(mul.rn(v, rstd), g), silu(z))),
// silu(z) = div.rn(z, add.rn(1, expf(-z))) with CUDA libdevice expf. Output row m reads the gate at
// token m / hv, head m % hv; the gate's token and head strides are free, the feature stride is 1.
// Schedule: x, z and w are all loaded before the chain, and silu(z) (independent of the row's sum)
// is evaluated while the chain and fold run; the arithmetic is unchanged.
template <int K, int L, int MODE, bool WF, bool SAVE, bool ZAL, int R>
__global__ void __launch_bounds__(128)
gated_fwd(const __nv_bfloat16 *__restrict__ x, int64_t sx, const __nv_bfloat16 *__restrict__ z,
          int64_t szt, int64_t szh, const void *__restrict__ w, __nv_bfloat16 *__restrict__ out,
          float *__restrict__ rstd, int64_t M, int hv, uint64_t hv_mul, int hv_shift, int rpb, float eps, int once) {
  pdl_wait();
  // R rows per lane group (rows blockIdx.x * rpb * R + i * rpb + threadIdx.x / L, i < R): every
  // operand of the R rows is loaded before the first chain. An execution choice only.
  constexpr int C = 8 * K, N = 8 * L * K;
  const int lane = threadIdx.x % L;
  // A surplus row slot (M not a multiple of rpb * R) reads row M-1 so that its lanes take part in the
  // warp's shuffles, and writes nothing: every output word has exactly one writer.
  const uint64_t pol = l2_evict_first(); // x and the gate are read once (used when once: plan.h)
  int64_t rows[R];
  bool owner[R];
  uint4 xp[R][K];
  float s[R][C];
#pragma unroll
  for (int i = 0; i < R; ++i) {
    int64_t row = (int64_t(blockIdx.x) * R + i) * rpb + threadIdx.x / L;
    owner[i] = row < M;
    row = owner[i] ? row : M - 1;
    rows[i] = row;
    const __nv_bfloat16 *xr = x + row * sx + 8 * lane;
#pragma unroll
    for (int k = 0; k < K; ++k)
      xp[i][k] = once ? ld16_once(xr + k * 8 * L, pol) : ld16(xr + k * 8 * L);
    // token = row / hv by multiply-shift (host: hv_mul = ceil(2^(31+s) / hv), exact for row < 2^31)
    const uint32_t tok = uint32_t((uint64_t(row) * hv_mul) >> hv_shift);
    const uint32_t head = uint32_t(row) - tok * uint32_t(hv);
    const __nv_bfloat16 *zr = z + int64_t(tok) * szt + int64_t(head) * szh;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      if constexpr (ZAL)
        widen8(s[i] + 8 * k, once ? ld16_once(zr + k * 8 * L + 8 * lane, pol) : ld16(zr + k * 8 * L + 8 * lane));
      else
        load8u(s[i] + 8 * k, zr, k, lane, L);
    }
  }
  float g[MODE != 0 ? C : 1];
  if constexpr (MODE != 0) {
#pragma unroll
    for (int k = 0; k < K; ++k) {
      if constexpr (WF)
        weight8<MODE, WF>(g + 8 * k, w, k, L, lane);
      else
        gamma8<MODE>(g + 8 * k, ldw16(static_cast<const __nv_bfloat16 *>(w) + k * 8 * L + 8 * lane));
    }
  }
#pragma unroll
  for (int i = 0; i < R; ++i) {
    float v[C];
#pragma unroll
    for (int k = 0; k < K; ++k)
      widen8(v + 8 * k, xp[i][k]);
    float acc = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c)
      acc = __fadd_rn(acc, __fmul_rn(v[c], v[c]));
    float zk[C];
    const bool rare = silu_fast<C>(s[i], zk); // independent of the row's sum: overlaps the fold
    acc = warp_fold(acc, L);
    float rs = inv_rms<N>(acc, eps);
    silu_fixup<C>(s[i], zk, rare);
    if constexpr (SAVE)
      store_if(rstd + rows[i], rs, owner[i] && lane == 0);
    if (!owner[i])
      continue; // later rows still run every shuffle with the whole warp
    __nv_bfloat16 *orow = out + rows[i] * N;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      float y[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float u = __fmul_rn(v[8 * k + j], rs);
        if constexpr (MODE != 0)
          u = __fmul_rn(u, g[8 * k + j]);
        y[j] = __fmul_rn(u, s[i][8 * k + j]);
      }
      store8(orow, k, L, lane, y);
    }
  }
}

} // namespace norms_sm90
