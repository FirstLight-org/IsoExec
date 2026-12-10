// SPDX-License-Identifier: Apache-2.0
// Shared device helpers for the SM90 norm kernels.
//
// Every floating-point operation is spelled with an explicit round-to-nearest intrinsic or an
// inline PTX instruction, so the compiler never picks a contraction or a rounding mode (the build
// also passes --fmad=false --ftz=false). All memory access uses the swizzled layout: lane l of an
// L-lane row owns columns {k*8L + 8l + j : k in [0,K), j in [0,8)}, so at every load/store
// instruction the lanes of a warp touch one contiguous 8L-element region. The layout is what makes
// hand-written C++ match Triton's throughput; the fold below is defined on the same lane map.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

namespace norms_sm90 {

// Programmatic dependent launch: a kernel launched with programmatic stream serialization (plan.h
// fwd_pdl) waits here for its predecessor grid before its first global access, so no operand -- the
// weight included -- is read, and nothing is written, before the predecessor has completed. Without
// the launch attribute this is a no-op. Schedule only.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// L2 eviction priority for operands read exactly once (a cache hint: no effect on any value). The
// gated out-norm streams x and the gate through L2 marked evict_first, as Inductor's codegen of the
// native statement does, so they do not push the output (read next by out_proj) out of L2.
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint4 ld16_once(const void *ptr, uint64_t pol) {
  uint4 r;
  asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(ptr), "l"(pol));
  return r;
}

// Split one 128-bit load (eight bf16 values) into eight exact fp32 values.
__device__ __forceinline__ void split8(float *v, uint4 q) {
  asm volatile("{ .reg .b16 a; .reg .b16 b; .reg .b16 c; .reg .b16 d; "
               ".reg .b16 e; .reg .b16 f; .reg .b16 g; .reg .b16 h; "
               "mov.b32 {a, b}, %8; mov.b32 {c, d}, %9; mov.b32 {e, f}, %10; mov.b32 {g, h}, %11; "
               "cvt.f32.bf16 %0, a; cvt.f32.bf16 %1, b; cvt.f32.bf16 %2, c; cvt.f32.bf16 %3, d; "
               "cvt.f32.bf16 %4, e; cvt.f32.bf16 %5, f; cvt.f32.bf16 %6, g; cvt.f32.bf16 %7, h; }"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]),
                 "=f"(v[6]), "=f"(v[7])
               : "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w));
}

// Round two fp32 values to bf16 (RNE) and pack them in one 32-bit register (low = a).
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r;
  asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}

// Load eight bf16 values of lane `lane`, chunk `k`, from a row (swizzled layout).
__device__ __forceinline__ void load8(float *v, const __nv_bfloat16 *row, int k, int L, int lane) {
  split8(v, reinterpret_cast<const uint4 *>(row + k * 8 * L + 8 * lane)[0]);
}

// Load eight bf16 values from a row whose base is only 4-byte aligned (four 32-bit loads). The GDN
// gate is a slice of the in_proj output, so its token stride is whatever the projection width makes
// it; copying the gate to get a 16-byte-aligned stride costs more than the narrower loads do.
__device__ __forceinline__ void load8u(float *v, const __nv_bfloat16 *row, int k, int lane, int L) {
  const uint32_t *p = reinterpret_cast<const uint32_t *>(row + k * 8 * L + 8 * lane);
  split8(v, make_uint4(p[0], p[1], p[2], p[3]));
}

// Load eight fp32 values of lane `lane`, chunk `k` (two 128-bit loads).
__device__ __forceinline__ void load8f(float *v, const float *row, int k, int L, int lane) {
  const uint4 *p = reinterpret_cast<const uint4 *>(row + k * 8 * L + 8 * lane);
  uint4 a = p[0], b = p[1];
  asm volatile("{ mov.b32 %0, %8; mov.b32 %1, %9; mov.b32 %2, %10; mov.b32 %3, %11; "
               "mov.b32 %4, %12; mov.b32 %5, %13; mov.b32 %6, %14; mov.b32 %7, %15; }"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]),
                 "=f"(v[6]), "=f"(v[7])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w));
}

// Round eight fp32 values to bf16 and store them at lane `lane`, chunk `k` of a row.
__device__ __forceinline__ void store8(__nv_bfloat16 *row, int k, int L, int lane, const float *y) {
  reinterpret_cast<uint4 *>(row + k * 8 * L + 8 * lane)[0] =
      make_uint4(pack2(y[0], y[1]), pack2(y[2], y[3]), pack2(y[4], y[5]), pack2(y[6], y[7]));
}

// Store eight fp32 values at lane `lane`, chunk `k` of an fp32 row.
__device__ __forceinline__ void store8f(float *row, int k, int L, int lane, const float *y) {
  uint32_t u[8];
  asm volatile("{ mov.b32 %0, %8; mov.b32 %1, %9; mov.b32 %2, %10; mov.b32 %3, %11; "
               "mov.b32 %4, %12; mov.b32 %5, %13; mov.b32 %6, %14; mov.b32 %7, %15; }"
               : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3]), "=r"(u[4]), "=r"(u[5]),
                 "=r"(u[6]), "=r"(u[7])
               : "f"(y[0]), "f"(y[1]), "f"(y[2]), "f"(y[3]), "f"(y[4]), "f"(y[5]), "f"(y[6]),
                 "f"(y[7]));
  uint4 *p = reinterpret_cast<uint4 *>(row + k * 8 * L + 8 * lane);
  p[0] = make_uint4(u[0], u[1], u[2], u[3]);
  p[1] = make_uint4(u[4], u[5], u[6], u[7]);
}

// Predicated scalar store (no branch).
__device__ __forceinline__ void store_if(float *p, float v, int cond) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %2, 0; @p st.global.f32 [%0], %1; }"
               :: "l"((uint64_t)__cvta_generic_to_global(p)), "f"(v), "r"(cond) : "memory");
}

// The row fold's butterfly over lanes [0, L) of one row inside one warp (L <= 32). Stage offsets
// descend L/2, ..., 1: lane l adds the value of lane l^s. IEEE addition is commutative, so every
// lane ends holding the same bits (the root).
__device__ __forceinline__ float warp_fold(float acc, int L) {
  for (int s = L >> 1; s > 0; s >>= 1)
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, s));
  return acc;
}

// silu(z) = div.rn(z, add.rn(1, expf(-z))) for C bf16 gates of one lane, without the branches of the
// general div.rn on the common path: for d = add.rn(1, expf(-z)) < 2^126 and z not +-0 or +inf, the
// quotient q = mul.rn(z, r) from the ftz reciprocal estimate r plus one correction
// fma(fma(-d, q, z), r, q) is the correctly rounded quotient; every other gate (z <= -87.5, -inf, +-0,
// +inf, NaN) is divided by div.rn itself on a warp-uniform rare path. Equal to __fdiv_rn bit for bit on
// all 65536 bf16 gate values: tests/test_silu_quotient_gpu.py compares the fp32 quotient on every gate,
// tests/test_gated_all_gates_gpu.py runs the kernel on every one of them.
// Split in two so the branch-free part can be scheduled with the row's fold: silu_fast writes the
// quotient of every gate and returns whether any gate of this lane needs the exact path, which
// silu_fixup (called by the whole warp) then takes.
template <int C>
__device__ __forceinline__ bool silu_fast(float *s, float *z) {
  bool any = false;
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const float zc = s[c];
    z[c] = zc;
    const float d = __fadd_rn(1.f, expf(-zc));
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    const float q = __fmul_rn(zc, r);
    s[c] = __fmaf_rn(__fmaf_rn(-d, q, zc), r, q);
    any |= !(d < 0x1p126f) || zc == 0.f || zc == __int_as_float(0x7f800000);
  }
  return any;
}
template <int C>
__device__ __forceinline__ void silu_fixup(float *s, const float *z, bool any) {
  if (__any_sync(0xffffffffu, any)) {
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float dd = __fadd_rn(1.f, expf(-z[c]));
      if (!(dd < 0x1p126f) || z[c] == 0.f || z[c] == __int_as_float(0x7f800000))
        s[c] = __fdiv_rn(z[c], dd);
    }
  }
}

// rstd = rsqrt(ssq / N + eps): correctly rounded divide, add and reciprocal square root.
__device__ __forceinline__ float inv_rms(float ssq, int n, float eps) {
  return __frsqrt_rn(__fadd_rn(__fdiv_rn(ssq, float(n)), eps));
}
// The same with N known at compile time. For N a power of two, ssq / N is an exact scaling, so
// mul.rn by 1/N rounds the same real value div.rn does (subnormal results included).
template <int N>
__device__ __forceinline__ float inv_rms(float ssq, float eps) {
  if constexpr ((N & (N - 1)) == 0)
    return __frsqrt_rn(__fadd_rn(__fmul_rn(ssq, 1.f / float(N)), eps));
  else
    return inv_rms(ssq, N, eps);
}

} // namespace norms_sm90
