// SPDX-License-Identifier: Apache-2.0
// Fused per-head RMSNorm (optionally zero-centred, g = 1 + w) + partial neox
// RoPE on q and k, forward and backward.
//
// Forward numerical contract (rope_sm90 v1, see README.md), per (token, head)
// row x[0..d), d = 2^k >= 64, all arithmetic fp32 RN, FMA off:
//   ss   = balanced binary tree over the d leaves x_i*x_i, lower index on the
//          left: level 0 adds (x_2u^2, x_2u+1^2), and so on.
//   inv  = 1 /rn sqrt_rn(ss /rn d +rn eps32)
//   g_i  = 1 +rn w_i (zero-centred) or w_i, w widened exactly
//   n_i  = (x_i *rn inv) *rn g_i
//   rotated lanes i < rot: rotate(n_j, n_j+h, cos_j, sin_j) as in rope.cu
//   out  = RN narrowing of the fp32 value; no intermediate narrowing.
// Execution plan (free): grid (token, head group of 128/U rows), U = d/2
// threads per row own the element pairs (2u, 2u+1). The tree is evaluated as
// a pair add per thread, an ascending-offset warp butterfly per 32 threads and
// a segment tree in the row leader.
//
// Backward v2 keeps the dInput calculus and uses a fixed FP32 dWeight fold.
#include "common.cuh"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda/warp>
#include <cstdlib>
#include <optional>
#include <vector>

using namespace rope_sm90;

namespace {

constexpr int DW_GROUP_SHIFT = 4;

struct Rows {
  int64_t s0, s1; // input strides
  int64_t o0, o1; // output strides
  int64_t d0, d1; // upstream-gradient strides (backward)
  int heads;
};

// Balanced tree over the 32 lanes of every arch warp, result in lane 0.
__device__ __forceinline__ float warp_tree(float acc, int tid) {
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    auto sh = cuda::device::warp_shuffle_down(
        acc, 1 << s, 0xFFFFFFFFu, cuda::std::integral_constant<int, 32>{});
    if (sh.pred && (tid & ((2 << s) - 1)) == 0)
      acc = __fadd_rn(acc, sh.data);
  }
  return acc;
}

template <int SEGS>
__device__ __forceinline__ float segment_tree(const float *seg) {
  float a[SEGS];
#pragma unroll
  for (int g = 0; g < SEGS; ++g)
    a[g] = seg[g];
#pragma unroll
  for (int span = 1; span < SEGS; span *= 2)
#pragma unroll
    for (int g = 0; g + span < SEGS; g += 2 * span)
      a[g] = __fadd_rn(a[g], a[g + span]);
  return a[0];
}

template <class W, bool ZC>
__device__ __forceinline__ void gain2(const W *w, float &g0, float &g1) {
  rd2(w, g0, g1);
  if constexpr (ZC) {
    g0 = __fadd_rn(1.f, g0);
    g1 = __fadd_rn(1.f, g1);
  }
}

template <class T, class W, bool ZC, int LOGU, bool MROPE>
__global__ void qknorm_fwd(const T *q, const T *k, T *qo, T *ko, const W *wq,
                           const W *wk, float *inv_out,
                           const __grid_constant__ Rows rq,
                           const __grid_constant__ Rows rk,
                           const __grid_constant__ Positions P, int rot,
                           float eps) {
  constexpr int U = 1 << LOGU, D = 2 * U, SEGS = U / 32;
  constexpr int RPB = LOGU >= 7 ? 1 : (128 >> LOGU);
  const int heads = rq.heads + rk.heads;
  const int t = blockIdx.x, tid = threadIdx.x;
  const int w = tid >> LOGU, u = tid & (U - 1);
  const int h = blockIdx.y * RPB + w;
  const bool live = h < heads;
  const bool isq = h < rq.heads;
  const int hh = isq ? h : h - rq.heads;
  const T *src = isq ? q + t * rq.s0 + hh * rq.s1 : k + t * rk.s0 + hh * rk.s1;
  __shared__ float seg[RPB * SEGS];
  __shared__ float sinv[RPB];

  float x0 = 0.f, x1 = 0.f;
  if (live)
    rd2(src + 2 * u, x0, x1);
  float acc = warp_tree(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1)), tid);
  if ((tid & 31) == 0)
    seg[tid >> 5] = acc;
  __syncthreads();
  if (u == 0 && live) {
    float ss = segment_tree<SEGS>(seg + w * SEGS);
    float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(D)), eps)));
    sinv[w] = inv;
    if (inv_out)
      inv_out[int64_t(t) * heads + h] = inv;
  }
  __syncthreads();

  const int half = rot / 2;
  const bool rotating = 2 * u < half, passing = 2 * u >= rot;
  if (live && (rotating || passing)) {
    const W *wt = isq ? wq : wk;
    T *dst = isq ? qo + t * rq.o0 + hh * rq.o1 : ko + t * rk.o0 + hh * rk.o1;
    const float inv = sinv[w];
    float g0, g1;
    gain2<W, ZC>(wt + 2 * u, g0, g1);
    float n0 = __fmul_rn(__fmul_rn(x0, inv), g0);
    float n1 = __fmul_rn(__fmul_rn(x1, inv), g1);
    if (rotating) {
      const int j = 2 * u;
      float p0, p1, e0, e1;
      rd2(src + j + half, p0, p1);
      gain2<W, ZC>(wt + j + half, e0, e1);
      float m0 = __fmul_rn(__fmul_rn(p0, inv), e0);
      float m1 = __fmul_rn(__fmul_rn(p1, inv), e1);
      const float *r0 = table_row<MROPE>(P, t, j, rot);
      const float *r1 = MROPE ? table_row<MROPE>(P, t, j + 1, rot) : r0;
      float a0, b0, a1, b1;
      rotate(n0, m0, r0[j], r0[half + j], a0, b0);
      rotate(n1, m1, r1[j + 1], r1[half + j + 1], a1, b1);
      wr2(dst + j, a0, a1);
      wr2(dst + j + half, b0, b1);
    } else {
      wr2(dst + 2 * u, n0, n1);
    }
  }
}

// The same forward, one warp per (token, head) row (bf16 operands): lane l owns the E = d/32
// contiguous elements [E*l, E*l + E), a complete subtree of the balanced tree, so the tree is the
// in-lane adjacent levels and then warp_tree's ascending offsets -- every add of qknorm_fwd, in its
// place. All operands of the row (x, the rotation partner's x, both gains, cos/sin) are loaded
// before the reduction, with 16-byte loads; outputs are written with one store per lane. Rows,
// warps per CTA and load widths are execution choices only.
template <int E>
__device__ __forceinline__ void ld_bf16(const __nv_bfloat16 *p, float *v) {
  if constexpr (E == 8) {
    uint4 q = *reinterpret_cast<const uint4 *>(p);
    const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[2 * i] = __uint_as_float(u[i] << 16);
      v[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
    }
  } else if constexpr (E == 4) {
    uint2 q = *reinterpret_cast<const uint2 *>(p);
    v[0] = __uint_as_float(q.x << 16); v[1] = __uint_as_float(q.x & 0xffff0000u);
    v[2] = __uint_as_float(q.y << 16); v[3] = __uint_as_float(q.y & 0xffff0000u);
  } else {
    uint32_t q = *reinterpret_cast<const uint32_t *>(p);
    v[0] = __uint_as_float(q << 16); v[1] = __uint_as_float(q & 0xffff0000u);
  }
}

template <int E>
__device__ __forceinline__ void st_bf16(__nv_bfloat16 *p, const float *v) {
  uint32_t u[E / 2];
#pragma unroll
  for (int i = 0; i < E / 2; ++i) {
    __nv_bfloat162 t = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
    u[i] = *reinterpret_cast<uint32_t *>(&t);
  }
  if constexpr (E == 8)
    *reinterpret_cast<uint4 *>(p) = make_uint4(u[0], u[1], u[2], u[3]);
  else if constexpr (E == 4)
    *reinterpret_cast<uint2 *>(p) = make_uint2(u[0], u[1]);
  else
    *reinterpret_cast<uint32_t *>(p) = u[0];
}

template <class W, int E, bool ZC>
__device__ __forceinline__ void gains(const W *w, float *g) {
  if constexpr (std::is_same_v<W, float>) {
#pragma unroll
    for (int i = 0; i < E; i += 2) {
      float2 v = *reinterpret_cast<const float2 *>(w + i);
      g[i] = v.x;
      g[i + 1] = v.y;
    }
  } else {
    ld_bf16<E>(w, g);
  }
  if constexpr (ZC) {
#pragma unroll
    for (int i = 0; i < E; ++i)
      g[i] = __fadd_rn(1.f, g[i]);
  }
}

// ISOEXEC_ROPE_SM90_PDL (default on): the warp-plan forward is launched with programmatic stream
// serialization. Schedule only: the kernel waits for its predecessor before any global access.
bool qk_pdl() {
  static const bool on = [] {
    const char *e = std::getenv("ISOEXEC_ROPE_SM90_PDL");
    return !(e && (e[0] == '0' || e[0] == 'f' || e[0] == 'n'));
  }();
  return on;
}
template <typename... KArgs, typename... Args>
void launch_pdl(void (*kernel)(KArgs...), dim3 grid, int threads, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads);
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = qk_pdl() ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...));
}

template <class W, bool ZC, int E, bool MROPE>
__global__ void __launch_bounds__(128)
qknorm_fwd_warp(const __nv_bfloat16 *q, const __nv_bfloat16 *k, __nv_bfloat16 *qo, __nv_bfloat16 *ko,
                const W *wq, const W *wk, float *inv_out, const __grid_constant__ Rows rq,
                const __grid_constant__ Rows rk, const __grid_constant__ Positions P, int rot,
                int64_t nrows, float eps) {
  // launched with programmatic stream serialization (qk_pdl): wait for the predecessor grid before
  // the first global access, so only the launch overlaps it. A no-op without the attribute.
  asm volatile("griddepcontrol.wait;" ::: "memory");
  constexpr int D = 32 * E;
  const int heads = rq.heads + rk.heads;
  const int lane = threadIdx.x & 31;
  int64_t row = int64_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= nrows)
    return; // whole warps only: the row is warp-uniform
  const int64_t t = int64_t(uint32_t(row) / uint32_t(heads)); // rows < 2^31 (host check)
  const int h = int(row - t * heads);
  const bool isq = h < rq.heads;
  const int hh = isq ? h : h - rq.heads;
  const __nv_bfloat16 *src = isq ? q + t * rq.s0 + hh * rq.s1 : k + t * rk.s0 + hh * rk.s1;
  const W *wt = isq ? wq : wk;
  const int p0 = E * lane, half = rot / 2;
  const bool rot_lo = p0 < half, rot_hi = p0 >= half && p0 < rot;
  const int pp = rot_lo ? p0 + half : p0 - half; // the rotation partner's first element
  float x[E], g[E], xp[E], gp[E], c[E], sn[E];
  const bool rotates = rot_lo || rot_hi;
  const int j0 = rot_lo ? p0 : pp; // the pair index: cos_j, sin_j of the lower element
  ld_bf16<E>(src + p0, x);
  gains<W, E, ZC>(wt + p0, g);
  if (rotates) {
    ld_bf16<E>(src + pp, xp);
    gains<W, E, ZC>(wt + pp, gp);
  }
  if (rotates) {
    if constexpr (MROPE) {
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const float *r = table_row<MROPE>(P, t, j0 + e, rot);
        c[e] = r[j0 + e];
        sn[e] = r[half + j0 + e];
      }
    } else { // one row for every column: E contiguous cos and sin values (j0 is a multiple of E)
      const float *r = table_row<MROPE>(P, t, j0, rot);
#pragma unroll
      for (int e = 0; e < E; e += 2) {
        const float2 cc = *reinterpret_cast<const float2 *>(r + j0 + e);
        const float2 ss2 = *reinterpret_cast<const float2 *>(r + half + j0 + e);
        c[e] = cc.x; c[e + 1] = cc.y; sn[e] = ss2.x; sn[e + 1] = ss2.y;
      }
    }
  }
  // the balanced tree: in-lane levels over the E leaves, then ascending offsets across lanes
  float a[E];
#pragma unroll
  for (int e = 0; e < E; ++e)
    a[e] = __fmul_rn(x[e], x[e]);
#pragma unroll
  for (int span = 1; span < E; span *= 2)
#pragma unroll
    for (int e = 0; e + span < E; e += 2 * span)
      a[e] = __fadd_rn(a[e], a[e + span]);
  float ss = __shfl_sync(0xffffffffu, warp_tree(a[0], lane), 0);
  // ss / D by a power of two is exact scaling: mul.rn by 1/D rounds the same real value as div.rn.
  // 1 / s: for a normal s <= 2^126 the refined ftz reciprocal plus one correction is div.rn(1, s)
  // (checked on every such fp32 s); other s (0, inf, NaN, subnormal, > 2^126) take div.rn. s is the
  // same in every lane, so the branch is warp-uniform.
  const float sq = __fsqrt_rn(__fadd_rn(__fmul_rn(ss, 1.f / float(D)), eps));
  float inv;
  if (sq >= 0x1p-126f && sq <= 0x1p126f) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(sq));
    const float rr = __fmaf_rn(__fmaf_rn(-sq, r, 1.f), r, r);
    inv = __fmaf_rn(__fmaf_rn(-sq, rr, 1.f), rr, rr);
  } else {
    inv = __fdiv_rn(1.f, sq);
  }
  if (inv_out && lane == 0)
    inv_out[t * heads + h] = inv;
  float y[E];
#pragma unroll
  for (int e = 0; e < E; ++e)
    y[e] = __fmul_rn(__fmul_rn(x[e], inv), g[e]);
  if (rotates) {
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const float m = __fmul_rn(__fmul_rn(xp[e], inv), gp[e]);
      float lo, hi;
      if (rot_lo)
        rotate(y[e], m, c[e], sn[e], lo, hi), y[e] = lo;
      else
        rotate(m, y[e], c[e], sn[e], lo, hi), y[e] = hi;
    }
  }
  __nv_bfloat16 *dst = isq ? qo + t * rq.o0 + hh * rq.o1 : ko + t * rk.o0 + hh * rk.o1;
  st_bf16<E>(dst + p0, y);
}

// dn = R(-theta) dy on rotated lanes, dy elsewhere; xh = x*inv; dxh = dn*g;
// dot = sum_i dxh_i*xh_i; dx = inv*(dxh - xh*dot/d).
// dInput is independent of the separately scheduled deterministic dWeight fold.
template <class T, class W, bool ZC, int LOGU, bool MROPE>
__global__ void qknorm_bwd(const T *dyq, const T *dyk, const T *q, const T *k,
                           T *dxq, T *dxk, const W *wq, const W *wk,
                           const float *inv_in,
                           const __grid_constant__ Rows rq,
                           const __grid_constant__ Rows rk,
                           const __grid_constant__ Positions P, int rot) {
  constexpr int U = 1 << LOGU, D = 2 * U, SEGS = U / 32;
  constexpr int RPB = LOGU >= 7 ? 1 : (128 >> LOGU);
  const int heads = rq.heads + rk.heads;
  const int t = blockIdx.x, tid = threadIdx.x;
  const int w = tid >> LOGU, u = tid & (U - 1);
  const int h = blockIdx.y * RPB + w;
  const bool live = h < heads;
  const bool isq = h < rq.heads;
  const int hh = isq ? h : h - rq.heads;
  const int half = rot / 2;
  const bool rotating = 2 * u < half, passing = 2 * u >= rot;
  const bool active = live && (rotating || passing);
  __shared__ float seg[RPB * SEGS];
  __shared__ float sfac[RPB];

  float inv = 0.f, xa0 = 0.f, xa1 = 0.f, xb0 = 0.f, xb1 = 0.f;
  float ga0 = 0.f, ga1 = 0.f, gb0 = 0.f, gb1 = 0.f;
  float da0 = 0.f, da1 = 0.f, db0 = 0.f, db1 = 0.f; // dn
  float local = 0.f;
  if (active) {
    const T *src = isq ? q + t * rq.s0 + hh * rq.s1 : k + t * rk.s0 + hh * rk.s1;
    const T *dsrc = isq ? dyq + t * rq.d0 + hh * rq.d1 : dyk + t * rk.d0 + hh * rk.d1;
    const W *wt = isq ? wq : wk;
    inv = inv_in[int64_t(t) * heads + h];
    const int j = 2 * u;
    float x0, x1, y0, y1;
    rd2(src + j, x0, x1);
    rd2(dsrc + j, y0, y1);
    gain2<W, ZC>(wt + j, ga0, ga1);
    xa0 = __fmul_rn(x0, inv);
    xa1 = __fmul_rn(x1, inv);
    if (rotating) {
      float p0, p1, e0, e1;
      rd2(src + j + half, p0, p1);
      rd2(dsrc + j + half, e0, e1);
      gain2<W, ZC>(wt + j + half, gb0, gb1);
      xb0 = __fmul_rn(p0, inv);
      xb1 = __fmul_rn(p1, inv);
      const float *r0 = table_row<MROPE>(P, t, j, rot);
      const float *r1 = MROPE ? table_row<MROPE>(P, t, j + 1, rot) : r0;
      rotate_t(y0, e0, r0[j], r0[half + j], da0, db0);
      rotate_t(y1, e1, r1[j + 1], r1[half + j + 1], da1, db1);
    } else {
      da0 = y0;
      da1 = y1;
    }
    local = __fadd_rn(__fadd_rn(__fmul_rn(__fmul_rn(da0, ga0), xa0),
                                __fmul_rn(__fmul_rn(da1, ga1), xa1)),
                      __fadd_rn(__fmul_rn(__fmul_rn(db0, gb0), xb0),
                                __fmul_rn(__fmul_rn(db1, gb1), xb1)));
  }
  float acc = warp_tree(local, tid);
  if ((tid & 31) == 0)
    seg[tid >> 5] = acc;
  __syncthreads();
  if (u == 0 && live)
    sfac[w] = __fdiv_rn(segment_tree<SEGS>(seg + w * SEGS), float(D));
  __syncthreads();
  if (active) {
    const float f = sfac[w];
    T *dst = isq ? dxq + t * rq.o0 + hh * rq.o1 : dxk + t * rk.o0 + hh * rk.o1;
    const int j = 2 * u;
    auto grad = [&](float dn, float g, float xh) {
      return __fmul_rn(inv, __fsub_rn(__fmul_rn(dn, g), __fmul_rn(xh, f)));
    };
    wr2(dst + j, grad(da0, ga0, xa0), grad(da1, ga1, xa1));
    if (rotating)
      wr2(dst + j + half, grad(db0, gb0, xb0), grad(db1, gb1, xb1));
  }
}

// One writer for each (16-token group, head, column). The contribution has
// exactly the old dn*xh FP32 rounding, with tokens folded in ascending order.
template <class T, int LOGU, bool MROPE>
__global__ void qknorm_dw_partials(const T *dyq, const T *dyk, const T *q,
                                  const T *k, const float *inv_in,
                                  float *pq, float *pk, int64_t tokens,
                                  const __grid_constant__ Rows rq,
                                  const __grid_constant__ Rows rk,
                                  const __grid_constant__ Positions P, int rot) {
  constexpr int U = 1 << LOGU, D = 2 * U;
  constexpr int RPB = LOGU >= 7 ? 1 : (128 >> LOGU);
  const int group = blockIdx.x, u = threadIdx.x & (U - 1);
  const int h = blockIdx.y * RPB + (threadIdx.x >> LOGU);
  const int heads = rq.heads + rk.heads;
  const int j = 2 * u, half = rot / 2;
  const bool rotating = j < half, passing = j >= rot;
  if (h >= heads || !(rotating || passing))
    return;
  const bool isq = h < rq.heads;
  const int hh = isq ? h : h - rq.heads;
  const Rows r = isq ? rq : rk;
  const T *x = isq ? q : k, *dy = isq ? dyq : dyk;
  float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
  const int64_t begin = int64_t(group) << P.gshift;
  const int64_t stop = begin + (int64_t(1) << P.gshift);
  const int64_t end = stop < tokens ? stop : tokens;
  for (int64_t t = begin; t < end; ++t) {
    const T *src = x + t * r.s0 + hh * r.s1;
    const T *dsrc = dy + t * r.d0 + hh * r.d1;
    const float inv = inv_in[t * heads + h];
    float x0, x1, y0, y1;
    rd2(src + j, x0, x1);
    rd2(dsrc + j, y0, y1);
    float dn0 = y0, dn1 = y1;
    if (rotating) {
      float xb0, xb1, yb0, yb1, db0, db1;
      rd2(src + j + half, xb0, xb1);
      rd2(dsrc + j + half, yb0, yb1);
      const float *r0 = table_row<MROPE>(P, t, j, rot);
      const float *r1 = MROPE ? table_row<MROPE>(P, t, j + 1, rot) : r0;
      rotate_t(y0, yb0, r0[j], r0[half + j], dn0, db0);
      rotate_t(y1, yb1, r1[j + 1], r1[half + j + 1], dn1, db1);
      b0 = __fadd_rn(b0, __fmul_rn(db0, __fmul_rn(xb0, inv)));
      b1 = __fadd_rn(b1, __fmul_rn(db1, __fmul_rn(xb1, inv)));
    }
    a0 = __fadd_rn(a0, __fmul_rn(dn0, __fmul_rn(x0, inv)));
    a1 = __fadd_rn(a1, __fmul_rn(dn1, __fmul_rn(x1, inv)));
  }
  float *row = (isq ? pq : pk) + (int64_t(group) * r.heads + hh) * D;
  *reinterpret_cast<float2 *>(row + j) = make_float2(a0, a1);
  if (rotating)
    *reinterpret_cast<float2 *>(row + j + half) = make_float2(b0, b1);
}

// Finish in fixed group-major, then head-major order and narrow exactly once.
template <class W>
__global__ void qknorm_dw_fold(const float *pq, const float *pk, W *dwq, W *dwk,
                              int64_t groups, int hq, int hk, int width) {
  const int j = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
  if (j >= width)
    return;
  const bool isq = blockIdx.y == 0;
  const float *partial = isq ? pq : pk;
  const int heads = isq ? hq : hk;
  float a0 = 0.f, a1 = 0.f;
  for (int64_t group = 0; group < groups; ++group)
    for (int head = 0; head < heads; ++head) {
      const float2 value = *reinterpret_cast<const float2 *>(partial + (group * heads + head) * width + j);
      a0 = __fadd_rn(a0, value.x);
      a1 = __fadd_rn(a1, value.y);
    }
  wr2((isq ? dwq : dwk) + j, a0, a1);
}

template <class T> T *ptr(const at::Tensor &t) {
  return t.defined() && t.numel() ? static_cast<T *>(t.data_ptr()) : nullptr;
}

Positions positions_of(const at::Tensor &positions, const at::Tensor &table,
                       int64_t m1, int64_t m2) {
  const bool one_d = positions.dim() == 1;
  return Positions{positions.data_ptr<int64_t>(), table.data_ptr<float>(),
                   one_d ? 0 : positions.stride(0), positions.stride(-1),
                   table.size(0), uint64_t(m1), uint64_t(m2), 0};
}

int log_units(int64_t d) {
  switch (d) {
  case 64:
    return 5;
  case 128:
    return 6;
  case 256:
    return 7;
  }
  TORCH_CHECK(false, "rope_sm90 qk norm: head_dim must be 64, 128 or 256");
}

} // namespace

bool pair_aligned(const at::Tensor &t);
at::Tensor pair_operand(const at::Tensor &t);
bool positions_ok(const at::Tensor &p, const at::Tensor &x);
bool table_ok(const at::Tensor &t, const at::Tensor &x);

namespace {
bool qk_ok(const at::Tensor &q, const at::Tensor &k, const at::Tensor &wq,
           const at::Tensor &wk,
           const std::optional<at::Tensor> &positions,
           const std::optional<at::Tensor> &table, int64_t m1, int64_t m2) {
  auto st = q.scalar_type();
  const bool rt = table.has_value();
  const int64_t rot = rt && table->dim() == 2 ? table->size(1) : 0;
  const int64_t d = q.dim() == 3 ? q.size(2) : 0;
  return q.is_cuda() && q.dim() == 3 && k.dim() == 3 &&
         k.device() == q.device() && wq.device() == q.device() &&
         wk.device() == q.device() && k.scalar_type() == st &&
         (st == at::kBFloat16 || st == at::kHalf || st == at::kFloat) &&
         k.size(0) == q.size(0) && k.size(2) == d &&
         (d == 64 || d == 128 || d == 256) && wq.dim() == 1 &&
         wk.dim() == 1 && wq.size(0) == d && wk.size(0) == d &&
         wq.scalar_type() == wk.scalar_type() &&
         (wq.scalar_type() == st || wq.scalar_type() == at::kFloat) &&
         q.size(0) < (int64_t(1) << 31) &&
         (!rt || (positions.has_value() && table_ok(*table, q) &&
                  positions_ok(*positions, q) && rot > 0 && rot % 4 == 0 &&
                  rot <= d && mrope_mask_extent_ok(rot, m1, m2, positions->dim())));
}
// The one-warp-per-row forward: bf16 operands whose rotation partner sits a whole number of lanes away.
// An execution choice (both plans are the same arithmetic, tests/test_qk_warp_plan_gpu.py), decided by the
// switch, the dtype and the shapes ONLY -- never by an operand's address or strides, so every rank and every
// view of the same values runs the same plan. ``ISOEXEC_ROPE_SM90_QK_WARP=0`` keeps the per-row CTA plan.
bool warp_plan(const at::Tensor &q, int64_t rot) {
  static const bool off = [] {
    const char *e = std::getenv("ISOEXEC_ROPE_SM90_QK_WARP");
    return e && e[0] == '0';
  }();
  if (off || q.scalar_type() != at::kBFloat16)
    return false;
  const int64_t E = q.size(2) / 32;
  return rot == 0 || (rot / 2) % E == 0;
}

// What the warp plan's loads need, repaired by a real copy (a fresh allocation; contiguous() would hand a
// contiguous view on an odd offset back unchanged):
//  - q / k rows and the weights are read 16 bytes at a time: 16-byte base and row strides, unit lane stride;
//  - the 1-D-position RoPE path reads cos/sin as float2 at even columns of a table row (p * rot floats,
//    rot % 4 == 0): an 8-byte table base. ``buf[1:].view(P, rot)`` is a legal contiguous fp32 table on a
//    4-byte offset. The interleaved M-RoPE path reads one float at a time and takes any table.
bool warp_rows_aligned(const at::Tensor &t) {
  const int64_t bytes = t.element_size();
  return uintptr_t(t.data_ptr()) % 16 == 0 && t.stride(-1) == 1 &&
         (t.dim() < 2 || (t.stride(-2) * bytes) % 16 == 0) && (t.dim() < 3 || (t.stride(-3) * bytes) % 16 == 0);
}
at::Tensor warp_operand(const at::Tensor &t) {
  return warp_rows_aligned(t) ? t : t.clone(at::MemoryFormat::Contiguous);
}
bool warp_table_aligned(const at::Tensor &t) {
  return uintptr_t(t.data_ptr()) % 8 == 0 && t.is_contiguous();
}
at::Tensor warp_table(const at::Tensor &t) {
  return warp_table_aligned(t) ? t : t.clone(at::MemoryFormat::Contiguous);
}
} // namespace

// {qo, ko, inv} or {} when not scheduled. inv [T, Hq+Hk] fp32 when requested.
std::vector<at::Tensor>
qknorm_rope_forward(const at::Tensor &q_in, const at::Tensor &k_in,
                    const at::Tensor &wq_in, const at::Tensor &wk_in,
                    const std::optional<at::Tensor> &positions,
                    const std::optional<at::Tensor> &table, int64_t m1,
                    int64_t m2, double eps, bool zero_centered, bool want_inv) {
  if (!qk_ok(q_in, k_in, wq_in, wk_in, positions, table, m1, m2))
    return {};
  const c10::cuda::CUDAGuard guard(q_in.device());
  at::Tensor q = pair_operand(q_in), k = pair_operand(k_in);
  at::Tensor wq = pair_operand(wq_in.reshape({1, 1, -1})).view(-1);
  at::Tensor wk = pair_operand(wk_in.reshape({1, 1, -1})).view(-1);
  const int64_t T = q.size(0);
  const int hq = q.size(1), hk = k.size(1);
  at::Tensor qo = at::empty(q.sizes(), q.options());
  at::Tensor ko = at::empty(k.sizes(), k.options());
  at::Tensor inv = want_inv ? at::empty({T, int64_t(hq + hk)}, q.options().dtype(at::kFloat))
                            : at::Tensor();
  if (!T)
    return {qo, ko, inv};
  const int logu = log_units(q.size(2));
  const int rpb = logu >= 7 ? 1 : (128 >> logu);
  const int64_t rot = table.has_value() ? table->size(1) : 0;
  Rows rq{q.stride(0), q.stride(1), qo.stride(0), qo.stride(1), 0, 0, hq};
  Rows rk{k.stride(0), k.stride(1), ko.stride(0), ko.stride(1), 0, 0, hk};
  Positions P = rot ? positions_of(*positions, *table, m1, m2)
                    : Positions{nullptr, nullptr, 0, 0, 0, 0, 0, 0};
  const bool mrope = rot && (m1 | m2) != 0 && positions->dim() == 2;
  dim3 grid(T, (hq + hk + rpb - 1) / rpb);
  auto stream = at::cuda::getCurrentCUDAStream();
  const bool w32 = wq.scalar_type() == at::kFloat;
  float eps32 = float(eps);
  if (warp_plan(q, rot) && T * int64_t(hq + hk) < (int64_t(1) << 31)) {
    // Operands the 16-byte / float2 loads cannot address are copied, never sent to the other plan.
    q = warp_operand(q);
    k = warp_operand(k);
    wq = warp_operand(wq);
    wk = warp_operand(wk);
    rq.s0 = q.stride(0), rq.s1 = q.stride(1);
    rk.s0 = k.stride(0), rk.s1 = k.stride(1);
    at::Tensor tab; // keeps a copied table alive through the launch
    if (rot && !mrope) {
      tab = warp_table(*table);
      P = positions_of(*positions, tab, m1, m2);
    }
    const int64_t nrows = T * int64_t(hq + hk);
    const int E = int(q.size(2) / 32);
    const int rpc = 4; // rows (warps) per CTA
    const dim3 g2(unsigned((nrows + rpc - 1) / rpc));
#define WARP(WW, ZC, EE, MR)                                                   \
  launch_pdl(qknorm_fwd_warp<WW, ZC, EE, MR>, g2, 32 * rpc, stream,          \
      ptr<const __nv_bfloat16>(q), ptr<const __nv_bfloat16>(k),                \
      ptr<__nv_bfloat16>(qo), ptr<__nv_bfloat16>(ko), ptr<const WW>(wq),       \
      ptr<const WW>(wk), ptr<float>(inv), rq, rk, P, int(rot), nrows, eps32)
#define WARP_MR(WW, ZC, EE)                                                    \
  do { if (mrope) WARP(WW, ZC, EE, true); else WARP(WW, ZC, EE, false); } while (0)
#define WARP_E(WW, ZC)                                                         \
  do { if (E == 8) WARP_MR(WW, ZC, 8); else if (E == 4) WARP_MR(WW, ZC, 4); else WARP_MR(WW, ZC, 2); } while (0)
    if (w32) { if (zero_centered) WARP_E(float, true); else WARP_E(float, false); }
    else { if (zero_centered) WARP_E(__nv_bfloat16, true); else WARP_E(__nv_bfloat16, false); }
#undef WARP_E
#undef WARP_MR
#undef WARP
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {qo, ko, inv};
  }
#define FWD(TT, WW, ZC, L)                                                     \
  qknorm_fwd<TT, WW, ZC, L, MR><<<grid, 128, 0, stream>>>(                     \
      ptr<const TT>(q), ptr<const TT>(k), ptr<TT>(qo), ptr<TT>(ko),            \
      ptr<const WW>(wq), ptr<const WW>(wk), ptr<float>(inv), rq, rk, P,        \
      int(rot), eps32)
#define BY_MR(TT, WW, ZC, L)                                                   \
  do {                                                                         \
    if (mrope) {                                                               \
      constexpr bool MR = true;                                                \
      FWD(TT, WW, ZC, L);                                                      \
    } else {                                                                   \
      constexpr bool MR = false;                                               \
      FWD(TT, WW, ZC, L);                                                      \
    }                                                                          \
  } while (0)
#define BY_LOGU(TT, WW, ZC)                                                    \
  do {                                                                         \
    if (logu == 7)                                                             \
      BY_MR(TT, WW, ZC, 7);                                                    \
    else if (logu == 6)                                                        \
      BY_MR(TT, WW, ZC, 6);                                                    \
    else                                                                       \
      BY_MR(TT, WW, ZC, 5);                                                    \
  } while (0)
#define BY_W(TT)                                                               \
  do {                                                                         \
    if (w32) {                                                                 \
      if (zero_centered)                                                       \
        BY_LOGU(TT, float, true);                                              \
      else                                                                     \
        BY_LOGU(TT, float, false);                                             \
    } else {                                                                   \
      if (zero_centered)                                                       \
        BY_LOGU(TT, TT, true);                                                 \
      else                                                                     \
        BY_LOGU(TT, TT, false);                                                \
    }                                                                          \
  } while (0)
#define BY_T()                                                                 \
  do {                                                                         \
    switch (q.scalar_type()) {                                                 \
    case at::kBFloat16:                                                        \
      BY_W(__nv_bfloat16);                                                     \
      break;                                                                   \
    case at::kHalf:                                                            \
      BY_W(__half);                                                            \
      break;                                                                   \
    default:                                                                   \
      if (zero_centered)                                                       \
        BY_LOGU(float, float, true);                                           \
      else                                                                     \
        BY_LOGU(float, float, false);                                          \
    }                                                                          \
  } while (0)
  BY_T();
#undef FWD
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {qo, ko, inv};
}

// {dxq, dxk, gwq, gwk} (weight grads undefined unless requested) or {}.
std::vector<at::Tensor>
qknorm_rope_backward(const at::Tensor &dyq_in, const at::Tensor &dyk_in,
                     const at::Tensor &q_in, const at::Tensor &k_in,
                     const at::Tensor &wq_in, const at::Tensor &wk_in,
                     const at::Tensor &inv,
                     const std::optional<at::Tensor> &positions,
                     const std::optional<at::Tensor> &table, int64_t m1,
                     int64_t m2, bool zero_centered, bool want_w,
                     int64_t gshift) {
  TORCH_CHECK(gshift == DW_GROUP_SHIFT,
              "rope_sm90 qk backward v2 requires gshift=4 (fixed 16-token reduction recipe)");
  if (!qk_ok(q_in, k_in, wq_in, wk_in, positions, table, m1, m2) ||
      dyq_in.device() != q_in.device() || dyk_in.device() != q_in.device() ||
      dyq_in.sizes() != q_in.sizes() || dyk_in.sizes() != k_in.sizes() ||
      inv.dim() != 2 || inv.device() != q_in.device() ||
      !inv.is_contiguous() || inv.scalar_type() != at::kFloat ||
      inv.size(0) != q_in.size(0) || inv.size(1) != q_in.size(1) + k_in.size(1))
    return {};
  const c10::cuda::CUDAGuard guard(q_in.device());
  at::Tensor q = pair_operand(q_in), k = pair_operand(k_in);
  at::Tensor dyq = pair_operand(dyq_in.to(q.scalar_type()));
  at::Tensor dyk = pair_operand(dyk_in.to(q.scalar_type()));
  at::Tensor wq = pair_operand(wq_in.reshape({1, 1, -1})).view(-1);
  at::Tensor wk = pair_operand(wk_in.reshape({1, 1, -1})).view(-1);
  const int64_t T = q.size(0), d = q.size(2);
  const int hq = q.size(1), hk = k.size(1);
  at::Tensor dxq = at::empty(q.sizes(), q.options());
  at::Tensor dxk = at::empty(k.sizes(), k.options());
  const int64_t groups = (T + (int64_t(1) << gshift) - 1) >> gshift;
  auto fopt = q.options().dtype(at::kFloat);
  at::Tensor pq = want_w ? at::empty({groups, hq, d}, fopt) : at::Tensor();
  at::Tensor pk = want_w ? at::empty({groups, hk, d}, fopt) : at::Tensor();
  if (T) {
    const int logu = log_units(d);
    const int rpb = logu >= 7 ? 1 : (128 >> logu);
    const int64_t rot = table.has_value() ? table->size(1) : 0;
    Rows rq{q.stride(0), q.stride(1), dxq.stride(0), dxq.stride(1),
            dyq.stride(0), dyq.stride(1), hq};
    Rows rk{k.stride(0), k.stride(1), dxk.stride(0), dxk.stride(1),
            dyk.stride(0), dyk.stride(1), hk};
    Positions P = rot ? positions_of(*positions, *table, m1, m2)
                      : Positions{nullptr, nullptr, 0, 0, 0, 0, 0, 0};
    P.gshift = int(gshift);
    const bool mrope = rot && (m1 | m2) != 0 && positions->dim() == 2;
    dim3 grid(T, (hq + hk + rpb - 1) / rpb);
    auto stream = at::cuda::getCurrentCUDAStream();
    const bool w32 = wq.scalar_type() == at::kFloat;
#define FWD(TT, WW, ZC, L)                                                     \
  qknorm_bwd<TT, WW, ZC, L, MR><<<grid, 128, 0, stream>>>(                     \
      ptr<const TT>(dyq), ptr<const TT>(dyk), ptr<const TT>(q),                \
      ptr<const TT>(k), ptr<TT>(dxq), ptr<TT>(dxk), ptr<const WW>(wq),         \
      ptr<const WW>(wk), ptr<const float>(inv), rq, rk, P, int(rot))
    BY_T();
#undef FWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (want_w) {
      dim3 partial_grid(groups, (hq + hk + rpb - 1) / rpb);
#define FWD(TT, WW, ZC, L)                                                     \
      qknorm_dw_partials<TT, L, MR><<<partial_grid, 128, 0, stream>>>(          \
          ptr<const TT>(dyq), ptr<const TT>(dyk), ptr<const TT>(q),            \
          ptr<const TT>(k), ptr<const float>(inv), ptr<float>(pq),            \
          ptr<float>(pk), T, rq, rk, P, int(rot))
      BY_T();
#undef FWD
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }
  at::Tensor gwq, gwk;
  if (want_w) {
    gwq = at::empty({d}, wq_in.options());
    gwk = at::empty({d}, wk_in.options());
    dim3 fold_grid((d + 255) / 256, 2);
    auto stream = at::cuda::getCurrentCUDAStream();
#define FOLD(WW)                                                               \
    qknorm_dw_fold<WW><<<fold_grid, 128, 0, stream>>>(                          \
        ptr<float>(pq), ptr<float>(pk), ptr<WW>(gwq), ptr<WW>(gwk),            \
        groups, hq, hk, int(d))
    if (wq_in.scalar_type() == at::kBFloat16) {
      FOLD(__nv_bfloat16);
    } else if (wq_in.scalar_type() == at::kHalf) {
      FOLD(__half);
    } else {
      FOLD(float);
    }
#undef FOLD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {dxq, dxk, gwq, gwk};
}
#undef BY_T
#undef BY_W
#undef BY_LOGU
#undef BY_MR
