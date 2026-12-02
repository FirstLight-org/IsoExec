/**
 * hetero_softmax.cuh — per-element / per-row primitives of recipe `hetero_attn_v1`
 * (kernels/RECIPE.md §2), as explicit PTX so no compiler flag can change a rounding.
 *
 * Include from any sm_90a / sm_100a translation unit (also compiles for sm_80+; the
 * row-per-thread sum uses add.rn.ftz.f32x2 on sm_100+, the bit-identical scalar form elsewhere).
 *
 * ---------------------------------------------------------------------------- STABLE API
 * namespace hetero_attn
 *   enum Variant { kMufu = 0 (variant A), kEmu25 = 1 (variant B) }
 *   scalars:   ex2(x) poly_exp2(x) emulated(c) exp_col<V>(c,x) affine(s,scale,bias)
 *              add_ftz mul_ftz add_rn sub_rn mul_rn div_rn max_f32 lg2(x) pack_bf16x2(lo,hi)
 *   struct RowState { float M, L; }            // M = -inf, L = 0 initially (RowState::init())
 *   struct TileStep { float alpha, bias; }
 *   lazy_step(RowState&, float row_max_incl_masking, float scale_log2) -> TileStep  [§2.3 2-4]
 *   sum_tree8(const float (&s)[8]) -> T                                             [§2.3 7]
 *   update_L(RowState&, alpha, T)                                                   [§2.3 7]
 *   rescale_o(float o, alpha) -> mul.rn.f32 (non-FTZ)                               [§2.3 8]
 *   finalize_inv(L) / finalize_lse(M, L, scale_log2) / finalize_out2(o0,o1,inv)     [§2.4]
 *
 *   QUAD layout (mma.sync / wgmma accumulator): a row's 128 tile columns live in the 4 lanes
 *   of a quad; lane q = lane%4 holds v[2j+e] = column 8j+2q+e, j = 0..15, e = 0..1.
 *   All 32 lanes must call these together (they shuffle with full mask; xor 1,2 stays in-quad).
 *     quad_row_max(v)                     -> max over the row's 128 columns (all 4 lanes)
 *     quad_row_sum(p)                     -> T of §2.3 step 7 (all 4 lanes equal)
 *     quad_softmax_tile<V>(v, st, scale_log2, P) -> alpha
 *         v: masked scores in, FP32 p out; P[j] = bf16x2{p[2j], p[2j+1]} (lo = even column);
 *         updates st.M, st.L. Caller then does O = rescale_o(O, alpha) and O += P·V.
 *
 *   ROW-PER-THREAD layout (tcgen05 TMEM row): v[c] = column c, c = 0..127.
 *     row_max(v, M), row_sum(p)  (4 packed column-pair streams over j, then the same tree)
 *     row_softmax_tile<V>(v, st, scale_log2, P) -> alpha   P[c/2] = bf16x2{p[c], p[c+1]}
 *
 * Masking (§2.1) is the caller's job: invalid scores must be -inf BEFORE these are called.
 * ---------------------------------------------------------------------------------------
 */
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace hetero_attn {

enum Variant : int { kMufu = 0, kEmu25 = 1 };

// ============================================================================ scalars

/** §2.3 steps 3, 5A; §2.4 — MUFU exp2, ex2.approx.ftz.f32 (bit-identical on H100/B200, SFU-X). */
__device__ __forceinline__ float ex2(float x) {
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
/** §2.4 — lg2.approx.ftz.f32. */
__device__ __forceinline__ float lg2(float x) {
  float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
/** §2.3 step 7 — add.rn.ftz.f32. */
__device__ __forceinline__ float add_ftz(float a, float b) {
  float y; asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y;
}
/** §2.3 step 7 (L*alpha) — mul.rn.ftz.f32. */
__device__ __forceinline__ float mul_ftz(float a, float b) {
  float y; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y;
}
/** IEEE non-FTZ add (= __fadd_rn). */
__device__ __forceinline__ float add_rn(float a, float b) {
  float y; asm("add.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y;
}
/** IEEE non-FTZ sub (= __fsub_rn). */
__device__ __forceinline__ float sub_rn(float a, float b) {
  float y; asm("sub.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y;
}
/** IEEE non-FTZ mul (= __fmul_rn); §2.3 steps 3/4/8, §2.4. */
__device__ __forceinline__ float mul_rn(float a, float b) {
  float y; asm("mul.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y;
}
/** IEEE non-FTZ div (= __fdiv_rn); §2.4. */
__device__ __forceinline__ float div_rn(float a, float b) {
  float y; asm("div.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y;
}
/** fmaxf (max.f32, exact, order-free); §2.3 step 2 and poly clamp. */
__device__ __forceinline__ float max_f32(float a, float b) {
  float y; asm("max.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y;
}
/** §2.3 step 4 — x = fma.rn.ftz.f32(S, scale_log2, bias). */
__device__ __forceinline__ float affine(float s, float scale_log2, float bias) {
  float y; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(s), "f"(scale_log2), "f"(bias));
  return y;
}
/** §2.3 step 6 / §2.4 — cvt.rn.bf16x2.f32: result low half = bf16(lo), high half = bf16(hi). */
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t y; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(y) : "f"(hi), "f"(lo)); return y;
}

/**
 * §2.3 step 5B — FA4 `ex2_emulation_2` (degree 3), scalar form, bit-exact coefficients:
 *   x = fmaxf(x,-127); r = add.rm.ftz(x, 0x1.8p23); f = sub.rn.ftz(x, sub.rn.ftz(r, 0x1.8p23));
 *   y = fma(fma(fma(c3,f,c2),f,c1),f,1) (fma.rn.ftz); p = bits((bits(r) << 23) + bits(y)).
 * (x = -inf and x = -127 both give +0.)
 */
__device__ __forceinline__ float poly_exp2(float x) {
  float y;
  asm("{\n\t"
      ".reg .f32 xc, r, t, f, q;\n\t"
      ".reg .b32 rb, qb;\n\t"
      "max.f32 xc, %1, 0fC2FE0000;\n\t"            // fmaxf(x, -127.0f)
      "add.rm.ftz.f32 r, xc, 0f4B400000;\n\t"      // 12582912.0f
      "sub.rn.ftz.f32 t, r, 0f4B400000;\n\t"
      "sub.rn.ftz.f32 f, xc, t;\n\t"
      "fma.rn.ftz.f32 q, 0f3D9DF09D, f, 0f3E6906A4;\n\t"  // 0.0771190896630..., 0.2275643944740...
      "fma.rn.ftz.f32 q, q, f, 0f3F31F519;\n\t"           // 0.6951461434364...
      "fma.rn.ftz.f32 q, q, f, 0f3F800000;\n\t"           // 1.0
      "mov.b32 rb, r;\n\t"
      "mov.b32 qb, q;\n\t"
      "shl.b32 rb, rb, 23;\n\t"
      "add.s32 qb, rb, qb;\n\t"
      "mov.b32 %0, qb;\n\t"
      "}" : "=f"(y) : "f"(x));
  return y;
}

/** §2.3 step 5B column predicate: emulated iff ((c >> 3) & 3) == 1 (c/8 in {1,5,9,13}), i.e. bit (c >> 3) of the
 *  8-column group mask EG = 0x2222. HETERO_EMU_MASK overrides EG for the exp-variant sweep only (test builds, R7b);
 *  the default build is variant B unchanged. */
#ifndef HETERO_EMU_MASK
#define HETERO_EMU_MASK 0x2222
#endif
__host__ __device__ constexpr bool emulated(int c) { return ((HETERO_EMU_MASK) >> ((c >> 3) & 15)) & 1; }

/** §2.3 step 5: p = E(c, x). Only `c >> 3` is read. */
template <int V>
__device__ __forceinline__ float exp_col(int c, float x) {
  if constexpr (V == kEmu25) return emulated(c) ? poly_exp2(x) : ex2(x);
  else return ex2(x);
}

// ============================================================================ row state

struct RowState {
  float M, L;
  __device__ __forceinline__ void init() { M = -CUDART_INF_F; L = 0.0f; }
};
struct TileStep { float alpha, bias; };

/**
 * §2.3 steps 2-4 (lazy max / keep / alpha). `row_max` = max over the tile's (masked) scores.
 *   mx = max(M, row_max); safe = mx==-inf ? 0 : mx; shift = (M - safe)*scale_log2 (rn, non-ftz);
 *   keep = shift >= -8; if keep { mx = M; safe = M; } alpha = keep ? 1 : ex2(shift); M = mx;
 *   bias = (-safe)*scale_log2.
 */
__device__ __forceinline__ TileStep lazy_step(RowState& st, float row_max, float scale_log2) {
  float mx = max_f32(st.M, row_max);
  float safe = (mx == -CUDART_INF_F) ? 0.0f : mx;
  const float shift = mul_rn(sub_rn(st.M, safe), scale_log2);
  const bool keep = shift >= -8.0f;
  if (keep) { mx = st.M; safe = st.M; }
  TileStep r;
  r.alpha = keep ? 1.0f : ex2(shift);
  st.M = mx;
  r.bias = mul_rn(-safe, scale_log2);
  return r;
}

/** §2.3 step 7 tree: T = ((s0+s1)+(s2+s3)) + ((s4+s5)+(s6+s7)), add.rn.ftz. */
__device__ __forceinline__ float sum_tree8(const float (&s)[8]) {
  return add_ftz(add_ftz(add_ftz(s[0], s[1]), add_ftz(s[2], s[3])),
                 add_ftz(add_ftz(s[4], s[5]), add_ftz(s[6], s[7])));
}

/** §2.3 step 7: L = add.rn.ftz(mul.rn.ftz(L, alpha), T). */
__device__ __forceinline__ void update_L(RowState& st, float alpha, float T) {
  st.L = add_ftz(mul_ftz(st.L, alpha), T);
}

/** §2.3 step 8: O[d] = mul.rn.f32(O[d], alpha) — non-FTZ, so alpha == 1 is an exact no-op. */
__device__ __forceinline__ float rescale_o(float o, float alpha) { return mul_rn(o, alpha); }

/** §2.4: inv = L > 0 ? div.rn(1, L) : 0. */
__device__ __forceinline__ float finalize_inv(float L) { return L > 0.0f ? div_rn(1.0f, L) : 0.0f; }

/** §2.4: lse = L > 0 ? ((M*scale_log2) + lg2(L)) * ln2 : -inf (all rn, non-ftz, lg2 approx.ftz). */
__device__ __forceinline__ float finalize_lse(float M, float L, float scale_log2) {
  return L > 0.0f ? mul_rn(add_rn(mul_rn(M, scale_log2), lg2(L)), 0.693147180559945309f)
                  : -CUDART_INF_F;
}

/**
 * §2.4: bf16x2{ cvt.rn(mul.rn(o0, inv)), cvt.rn(mul.rn(o1, inv)) } (o0 -> low half).
 * inv == 0 (row with no valid key, §2.2) writes +0 explicitly: mul.rn(O, 0) would carry O's sign
 * (O = 0*V sums may be -0), and §2.2 requires +0.
 */
__device__ __forceinline__ uint32_t finalize_out2(float o0, float o1, float inv) {
  return inv == 0.0f ? 0u : pack_bf16x2(mul_rn(o0, inv), mul_rn(o1, inv));
}

// ============================================================================ quad layout
// lane q = lane%4 holds v[2j+e] = column 8j + 2q + e of the row (j = 0..15, e = 0..1).

/** §2.3 step 2 (tile part): max over the row's 128 columns, in all four quad lanes. */
__device__ __forceinline__ float quad_row_max(const float (&v)[32]) {
  float m = v[0];
#pragma unroll
  for (int i = 1; i < 32; ++i) m = max_f32(m, v[i]);
  m = max_f32(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = max_f32(m, __shfl_xor_sync(0xffffffffu, m, 2));
  return m;
}

/**
 * §2.3 step 7 in the quad layout: lane q owns streams 2q (p[2j]) and 2q+1 (p[2j+1]),
 * each left-to-right from j = 0 (15 adds); u = s_2q + s_2q+1; v = u + shfl_xor(u,1);
 * T = v + shfl_xor(v,2). Equal to sum_tree8 in every lane by commutativity.
 */
__device__ __forceinline__ float quad_row_sum(const float (&p)[32]) {
  float s0 = p[0], s1 = p[1];
#pragma unroll
  for (int j = 1; j < 16; ++j) { s0 = add_ftz(s0, p[2 * j]); s1 = add_ftz(s1, p[2 * j + 1]); }
  float u = add_ftz(s0, s1);
  u = add_ftz(u, __shfl_xor_sync(0xffffffffu, u, 1));
  u = add_ftz(u, __shfl_xor_sync(0xffffffffu, u, 2));
  return u;
}

/**
 * §2.3 steps 2-7 for one row in the quad layout. In: v = masked FP32 scores. Out: v = FP32 p,
 * P[j] = bf16x2{p[2j], p[2j+1]} (the A/B fragment word for columns 8j+2q, 8j+2q+1), st updated.
 * Returns alpha for the O rescale (step 8).
 */
template <int V>
__device__ __forceinline__ float quad_softmax_tile(float (&v)[32], RowState& st, float scale_log2,
                                                   uint32_t (&P)[16]) {
  const TileStep ts = lazy_step(st, quad_row_max(v), scale_log2);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const float x = affine(v[2 * j + e], scale_log2, ts.bias);
      v[2 * j + e] = exp_col<V>(8 * j, x);  // column 8j+2q+e has (c>>3) == j
    }
    P[j] = pack_bf16x2(v[2 * j], v[2 * j + 1]);
  }
  update_L(st, ts.alpha, quad_row_sum(v));
  return ts.alpha;
}

// ---------------------------------------------------------------------------- quad layout, any tile width
// IsoExec addition (recipe v2): the same three functions for a key tile of T = 8 NJ columns (NJ = 16 is the
// 128-key tile of head dim 128 and performs exactly the operations of the functions above, in the same order;
// NJ = 8 is the 64-key tile of head dim 256). Lane q holds v[2j+e] = column 8j + 2q + e, j = 0..NJ-1.

/** §2.3 step 2 (tile part) for a tile of 8 NJ columns. */
template <int NJ>
__device__ __forceinline__ float quad_row_max_n(const float (&v)[2 * NJ]) {
  float m = v[0];
#pragma unroll
  for (int i = 1; i < 2 * NJ; ++i) m = max_f32(m, v[i]);
  m = max_f32(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = max_f32(m, __shfl_xor_sync(0xffffffffu, m, 2));
  return m;
}

/** §2.3 step 7 for a tile of 8 NJ columns: stream k = column mod 8, left to right over its NJ terms, sum_tree8. */
template <int NJ>
__device__ __forceinline__ float quad_row_sum_n(const float (&p)[2 * NJ]) {
  float s0 = p[0], s1 = p[1];
#pragma unroll
  for (int j = 1; j < NJ; ++j) { s0 = add_ftz(s0, p[2 * j]); s1 = add_ftz(s1, p[2 * j + 1]); }
  float u = add_ftz(s0, s1);
  u = add_ftz(u, __shfl_xor_sync(0xffffffffu, u, 1));
  u = add_ftz(u, __shfl_xor_sync(0xffffffffu, u, 2));
  return u;
}

/** §2.3 steps 2-7 for one row of a tile of 8 NJ columns in the quad layout (see quad_softmax_tile). */
template <int V, int NJ>
__device__ __forceinline__ float quad_softmax_tile_n(float (&v)[2 * NJ], RowState& st, float scale_log2,
                                                     uint32_t (&P)[NJ]) {
  const TileStep ts = lazy_step(st, quad_row_max_n<NJ>(v), scale_log2);
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const float x = affine(v[2 * j + e], scale_log2, ts.bias);
      v[2 * j + e] = exp_col<V>(8 * j, x);  // column 8j+2q+e has (c>>3) == j
    }
    P[j] = pack_bf16x2(v[2 * j], v[2 * j + 1]);
  }
  update_L(st, ts.alpha, quad_row_sum_n<NJ>(v));
  return ts.alpha;
}

// ============================================================================ row per thread
// v[c] = column c (0..127) of the row, all in one thread.

/** §2.3 step 2: mx = max(M, max_c v[c]) — returns the tile max only (lazy_step folds M in). */
__device__ __forceinline__ float row_max(const float (&v)[128]) {
  float m0 = v[0], m1 = v[1], m2 = v[2], m3 = v[3];
#pragma unroll
  for (int c = 4; c < 128; c += 4) {
    m0 = max_f32(m0, v[c]); m1 = max_f32(m1, v[c + 1]);
    m2 = max_f32(m2, v[c + 2]); m3 = max_f32(m3, v[c + 3]);
  }
  return max_f32(max_f32(m0, m1), max_f32(m2, m3));
}

/** add.rn.ftz on a column pair; packed f32x2 on sm_100+ (elementwise-identical to scalar). */
__device__ __forceinline__ void add_pair_ftz(float& a0, float& a1, float b0, float b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  unsigned long long a, b, r;
  asm("mov.b64 %0, {%1, %2};" : "=l"(a) : "f"(a0), "f"(a1));
  asm("mov.b64 %0, {%1, %2};" : "=l"(b) : "f"(b0), "f"(b1));
  asm("add.rn.ftz.f32x2 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
  asm("mov.b64 {%0, %1}, %2;" : "=f"(a0), "=f"(a1) : "l"(r));
#else
  a0 = add_ftz(a0, b0); a1 = add_ftz(a1, b1);
#endif
}

/**
 * §2.3 step 7, row per thread: four packed accumulators acc_q = (s_2q, s_2q+1) over the column
 * pairs 8j+2q, j = 0..15 (seeded with j = 0, 15 adds), then u_q = s_2q + s_2q+1,
 * T = (u0 + u1) + (u2 + u3). Identical to sum_tree8 on the 8 streams.
 */
__device__ __forceinline__ float row_sum(const float (&p)[128]) {
  float a[4][2];
#pragma unroll
  for (int q = 0; q < 4; ++q) { a[q][0] = p[2 * q]; a[q][1] = p[2 * q + 1]; }
#pragma unroll
  for (int j = 1; j < 16; ++j)
#pragma unroll
    for (int q = 0; q < 4; ++q) add_pair_ftz(a[q][0], a[q][1], p[8 * j + 2 * q], p[8 * j + 2 * q + 1]);
  float u[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) u[q] = add_ftz(a[q][0], a[q][1]);
  return add_ftz(add_ftz(u[0], u[1]), add_ftz(u[2], u[3]));
}

/**
 * §2.3 steps 2-7 for one row held by one thread. In: v = masked scores; out: v = FP32 p,
 * P[c/2] = bf16x2{p[c], p[c+1]}; st updated. Returns alpha (step 8).
 */
template <int V>
__device__ __forceinline__ float row_softmax_tile(float (&v)[128], RowState& st, float scale_log2,
                                                  uint32_t (&P)[64]) {
  const TileStep ts = lazy_step(st, row_max(v), scale_log2);
#pragma unroll
  for (int c = 0; c < 128; c += 2) {
    v[c] = exp_col<V>(c, affine(v[c], scale_log2, ts.bias));
    v[c + 1] = exp_col<V>(c + 1, affine(v[c + 1], scale_log2, ts.bias));
    P[c / 2] = pack_bf16x2(v[c], v[c + 1]);
  }
  update_L(st, ts.alpha, row_sum(v));
  return ts.alpha;
}

}  // namespace hetero_attn
