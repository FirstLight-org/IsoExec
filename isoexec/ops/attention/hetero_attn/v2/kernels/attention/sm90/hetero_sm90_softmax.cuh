// hetero_sm90_softmax.cuh -- recipe `hetero_attn_v1` (kernels/RECIPE.md §2.1, §2.3, §2.4) on the
// per-thread accumulator fragment of the H100 kernel. Independent implementation (it does not include
// attention/common/hetero_softmax.cuh) so that agreement with the reference kernel is real evidence.
//
// FRAGMENT CONVENTION (both the S = QK^T and the O accumulators):
//   One thread holds two rows h = 0, 1 (row = row0 + 8h) of a 16-row warp slice and, for each
//   8-column block j = 0..NJ-1, the columns 8j + 2q + e (q = lane % 4, e = 0, 1):
//       acc[4*j + 2*h + e]   <->   (row0 + 8h, col0 + 8j + e),   col0 = tile_col0 + 2q
//   This is exactly the per-warp slice of a wgmma m64nNk16 FP32 accumulator (CuTe CLayout_64xN,
//   value mode ((2,2,N/8)) with strides (1,2,4) in the register fragment) and the concatenation of
//   N/8 mma.sync m16n8k16 C fragments (c[j][0..3]). The sm_90a kernel asserts the CuTe layout at
//   compile time (mainloop) and tests/host_layout_check.cu checks the (thread,value)->(row,col) map.
//
// Every FP32 operation whose rounding/FTZ mode matters is explicit PTX. The whole file is
// architecture neutral (sm_80+), so the B200 test harness (tests/) drives these exact functions
// with mma.sync and compares against the oracle.
#pragma once
#include <cstdint>

namespace hetero_sm90 {

enum : int { kMufu = 0, kEmu25 = 1 };

// ----------------------------------------------------------------------------------------- PTX ops
namespace op {
__device__ __forceinline__ float ex2(float x) {  // MUFU.EX2
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ float lg2(float x) {  // MUFU.LG2
  float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ float fma_ftz(float a, float b, float c) {
  float y; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(a), "f"(b), "f"(c)); return y;
}
__device__ __forceinline__ float add_ftz(float a, float b) {
  float y; asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y;
}
__device__ __forceinline__ float mul_ftz(float a, float b) {
  float y; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y;
}
__device__ __forceinline__ float add(float a, float b) {  // __fadd_rn (IEEE, denormals kept)
  float y; asm("add.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y;
}
__device__ __forceinline__ float sub(float a, float b) {  // __fsub_rn
  float y; asm("sub.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y;
}
__device__ __forceinline__ float mul(float a, float b) {  // __fmul_rn
  float y; asm("mul.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y;
}
__device__ __forceinline__ float div(float a, float b) {  // __fdiv_rn (correctly rounded)
  float y; asm("div.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y;
}
__device__ __forceinline__ float fmax(float a, float b) {  // fmaxf, exact
  float y; asm("max.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y;
}
/** {hi:lo} = {bf16_rn(hi), bf16_rn(lo)}: low 16 bits hold `lo` (the even column). */
__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) {
  uint32_t y; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(y) : "f"(hi), "f"(lo)); return y;
}
/** RECIPE §2.3 poly_exp2 (FA4 ex2_emulation_2), one PTX op per line of the recipe. */
__device__ __forceinline__ float poly_exp2(float x) {
  float xc, r, t, f, y;
  asm("max.f32 %0, %1, 0fC2FE0000;" : "=f"(xc) : "f"(x));          // fmaxf(x, -127)
  asm("add.rm.ftz.f32 %0, %1, 0f4B400000;" : "=f"(r) : "f"(xc));    // + 2^23 + 2^22, round down
  asm("sub.rn.ftz.f32 %0, %1, 0f4B400000;" : "=f"(t) : "f"(r));
  asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(f) : "f"(xc), "f"(t));
  asm("fma.rn.ftz.f32 %0, 0f3D9DF09D, %1, 0f3E6906A4;" : "=f"(y) : "f"(f));  // c3*f + c2
  asm("fma.rn.ftz.f32 %0, %1, %2, 0f3F31F519;" : "=f"(y) : "f"(y), "f"(f)); // *f + c1
  asm("fma.rn.ftz.f32 %0, %1, %2, 0f3F800000;" : "=f"(y) : "f"(y), "f"(f)); // *f + 1
  uint32_t p;
  asm("{\n\t.reg .b32 rs;\n\tshl.b32 rs, %1, 23;\n\tadd.s32 %0, rs, %2;\n\t}"
      : "=r"(p) : "r"(__float_as_uint(r)), "r"(__float_as_uint(y)));
  return __uint_as_float(p);
}
}  // namespace op

// --------------------------------------------------------------------------------- §2.1 masking
/**
 * Replace invalid scores by -inf. `row0` = query index of the thread's first row (second = row0+8),
 * `col0` = key index of the thread's first column (tile_key0 + 2q). Key c of row i is valid iff
 * c < Sk and (!Causal or c <= i + Sk - Sq). Rows >= Sq are padding (never stored) -- masked like
 * any other row.
 */
template <bool Causal, int NJ>
__device__ __forceinline__ void mask_tile(float (&s)[4 * NJ], int row0, int col0, int Sq, int Sk) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    // limit (exclusive) relative to col0, so the comparison is against the compile-time 8j + e.
    int limit = Sk - col0;
    if constexpr (Causal) { limit = min(limit, row0 + 8 * h + 1 + Sk - Sq - col0); }
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e)
        if (8 * j + e >= limit) s[4 * j + 2 * h + e] = -__int_as_float(0x7f800000);
  }
}

/**
 * mask_tile with explicit query indices (PackGQA: the thread's two rows are packed (token, head) rows whose
 * tokens i0 / i1 need not be row0 / row0 + 8). Same per-row predicate as mask_tile.
 */
template <bool Causal, int NJ>
__device__ __forceinline__ void mask_tile_rows(float (&s)[4 * NJ], int i0, int i1, int col0, int Sq, int Sk) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int limit = Sk - col0;
    if constexpr (Causal) { limit = min(limit, (h == 0 ? i0 : i1) + 1 + Sk - Sq - col0); }
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e)
        if (8 * j + e >= limit) s[4 * j + 2 * h + e] = -__int_as_float(0x7f800000);
  }
}

// ------------------------------------------------------------------------- §2.3 per tile, §2.4 final
/** Online-softmax state of the two rows one thread owns (row0, row0 + 8). */
template <int Variant, int NJ_ = 16>
struct RowPair {
  static_assert(Variant == kMufu || Variant == kEmu25, "variant");
  // Key tile = NJ blocks of 8 columns: 16 (128 keys, head dim 128) or 8 (64 keys, head dim 256; recipe v2). The
  // steps below are the same text for both: the row sum's 8 streams run left to right over NJ terms each, and
  // the emulated column groups are j % 4 == 1 (j = 1, 5 of 8).
  static constexpr int NJ = NJ_;
  static_assert(NJ_ >= 1 && NJ_ <= 16, "key tile of 128 or 64 columns (other widths: timing diagnostics only)");
  float M[2], L[2];
  float scale_log2;

  __device__ __forceinline__ explicit RowPair(float scale_log2_) : scale_log2(scale_log2_) {
    M[0] = M[1] = -__int_as_float(0x7f800000);
    L[0] = L[1] = 0.0f;
  }

  /** §2.3 step 5 column rule: j = c >> 3; emulated iff bit j of the group mask EG (0x2222: j % 4 == 1; same in all
   *  quad lanes). HETERO_EMU_MASK overrides EG for the exp-variant sweep only (R7b); default = variant B unchanged. */
#ifndef HETERO_EMU_MASK
#define HETERO_EMU_MASK 0x2222
#endif
  static constexpr bool emulated(int j) { return Variant == kEmu25 && (((HETERO_EMU_MASK) >> (j & 15)) & 1); }

  /**
   * §2.3 steps 2-7 on one masked 128-column tile. In: s = masked scores; out: s = FP32 p.
   * alpha[h] is the O rescale factor of step 8 (1.0f when the row kept its max).
   * All 32 lanes of the warp must call this together (quad shuffles).
   */
  __device__ __forceinline__ void tile(float (&s)[4 * NJ], float (&alpha)[2]) {
    float bias[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      // step 2: mx = max(M, max_c S[c]) (order free; quad all-reduce)
      float m = s[2 * h];
#pragma unroll
      for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) m = op::fmax(m, s[4 * j + 2 * h + e]);
      m = op::fmax(m, __shfl_xor_sync(0xffffffffu, m, 1));
      m = op::fmax(m, __shfl_xor_sync(0xffffffffu, m, 2));
      float mx = op::fmax(M[h], m);
      // step 3: lazy rescale, threshold 8 log2 units
      float safe = (mx == -__int_as_float(0x7f800000)) ? 0.0f : mx;
      const float shift = op::mul(op::sub(M[h], safe), scale_log2);
      const bool keep = shift >= -8.0f;
      if (keep) { mx = M[h]; safe = M[h]; }
      alpha[h] = keep ? 1.0f : op::ex2(shift);
      M[h] = mx;
      // step 4 (bias)
      bias[h] = op::mul(-safe, scale_log2);
    }
    // steps 4-5: x = fma.rn.ftz(S, scale_log2, bias); p = E(c, x)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float x = op::fma_ftz(s[4 * j + 2 * h + e], scale_log2, bias[h]);
          s[4 * j + 2 * h + e] = emulated(j) ? op::poly_exp2(x) : op::ex2(x);
        }
    // step 7: streams k = 2q + e, each left to right over j from p[k]; u = s_2q + s_2q+1;
    // T = (u + xor1) + xor2 == ((s0+s1)+(s2+s3)) + ((s4+s5)+(s6+s7)) by commutativity.
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float s0 = s[2 * h], s1 = s[2 * h + 1];
#pragma unroll
      for (int j = 1; j < NJ; ++j) {
        s0 = op::add_ftz(s0, s[4 * j + 2 * h]);
        s1 = op::add_ftz(s1, s[4 * j + 2 * h + 1]);
      }
      float u = op::add_ftz(s0, s1);
      u = op::add_ftz(u, __shfl_xor_sync(0xffffffffu, u, 1));
      u = op::add_ftz(u, __shfl_xor_sync(0xffffffffu, u, 2));
      L[h] = op::add_ftz(op::mul_ftz(L[h], alpha[h]), u);
    }
  }

  /** §2.3 step 6: P word k = bf16x2{p[2k], p[2k+1]} (same register order as the FP32 fragment). */
  __device__ __forceinline__ static void pack_p(const float (&p)[4 * NJ], uint32_t (&P)[2 * NJ]) {
#pragma unroll
    for (int k = 0; k < 2 * NJ; ++k) P[k] = op::bf16x2(p[2 * k], p[2 * k + 1]);
  }

  /** §2.3 step 8 on an O fragment with ND 8-column blocks: mul.rn.f32 (non-FTZ; x1 is exact). */
  template <int ND>
  __device__ __forceinline__ static void rescale_o(float (&o)[4 * ND], const float (&alpha)[2]) {
#pragma unroll
    for (int d = 0; d < ND; ++d)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) o[4 * d + 2 * h + e] = op::mul(o[4 * d + 2 * h + e], alpha[h]);
  }

  /** §2.4: inv = L > 0 ? 1/L (div.rn) : 0; lse = L > 0 ? ((M*scale_log2) + lg2(L)) * ln2 : -inf. */
  __device__ __forceinline__ void finalize(float (&inv)[2], float (&lse)[2]) const {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const bool live = L[h] > 0.0f;
      inv[h] = live ? op::div(1.0f, L[h]) : 0.0f;
      lse[h] = live ? op::mul(op::add(op::mul(M[h], scale_log2), op::lg2(L[h])), __uint_as_float(0x3f317218u))
                    : -__int_as_float(0x7f800000);
    }
  }

  /**
   * §2.4 output: word k = bf16x2{rn(mul.rn(o[2k], inv)), rn(mul.rn(o[2k+1], inv))}. A row with no valid
   * key (inv == 0) is written as +0 explicitly (§2.2), since O may hold -0 there.
   */
  template <int ND>
  __device__ __forceinline__ static void pack_out(const float (&o)[4 * ND], const float (&inv)[2],
                                                  uint32_t (&out)[2 * ND]) {
#pragma unroll
    for (int k = 0; k < 2 * ND; ++k) {
      const int h = k & 1;  // word k covers o[2k], o[2k+1] = (j = k/2, h = k%2, e = 0/1)
      out[k] = inv[h] == 0.0f ? 0u : op::bf16x2(op::mul(o[2 * k], inv[h]), op::mul(o[2 * k + 1], inv[h]));
    }
  }
};

// -------------------------------------------------------------------- §2.2 tile ranges (host+device)
/**
 * KV tiles processed by a block of kBlockM query rows starting at m0 = m_block * kBlockM:
 *   tiles [0, n_max) in ascending order; tiles [n_mask, n_max) need masking (keys >= Sk, or causal
 *   keys beyond the block's FIRST row's diagonal); tiles [0, n_mask) are fully valid for every row
 *   r >= m0. n_max <= 0 => no row of the block has a valid key.
 * Rows of the block whose last tile T_r < n_max - 1 process the trailing tiles fully masked
 * (§2.2: alpha = 1, P = 0, permitted).
 */
struct TileRange { int n_max, n_mask; };
__host__ __device__ __forceinline__ TileRange tile_range(int m0, int kBlockM, int Sq, int Sk, bool causal,
                                                         int kN = 128 /* key tile */) {
  TileRange r;
  r.n_max = (Sk + kN - 1) / kN;
  r.n_mask = Sk / kN;  // first tile that may contain keys >= Sk (== n_max when Sk % 128 == 0)
  if (causal) {
    const int last_key_last_row = m0 + kBlockM - 1 + Sk - Sq;  // diagonal of the block's last row
    const int nm = last_key_last_row < 0 ? 0 : last_key_last_row / kN + 1;
    r.n_max = r.n_max < nm ? r.n_max : nm;
    const int diag_first = m0 + Sk - Sq;  // last valid key of the block's first row
    // tile n is fully valid for row m0 iff 128 n + 127 <= diag_first
    const int nc = diag_first + 1 <= 0 ? 0 : (diag_first + 1) / kN;
    r.n_mask = r.n_mask < nc ? r.n_mask : nc;
  }
  if (r.n_mask > r.n_max) r.n_mask = r.n_max;
  return r;
}

}  // namespace hetero_sm90
