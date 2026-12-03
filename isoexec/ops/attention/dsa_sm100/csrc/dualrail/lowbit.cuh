// SPDX-License-Identifier: MIT
// IsoExec dsa_sm100: the low-bit recipe's elementwise steps of the dual-rail leaf (sm100_dsa_sparse_dualrail_lowbit_v1),
// i.e. the precision of vLLM 0.33's FLASHMLA_MEGA_ATTN_DSV41 (vllm-project/FlashMLA e2afa5fd, MIT,
// csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.cuh, "K" below), ported
// into the leaf's three execution plans (leaf.cuh, split.cuh, persist.cuh) by the same code:
//
//   * every scalar step of the softmax / normalization (scale, running max, exp2, l chain, sink, 1/l) in K's forms
//     WITHOUT flush-to-zero: K is built without fast math and its SASS has MUFU.EX2 / MUFU.RCP with the subnormal
//     guards, no FTZ. This extension builds --ftz=true, so each step is explicit PTX (exp2f -> ex2.approx.f32,
//     __fdividef(1, x) -> div.approx.f32, x / 448 -> div.rn.f32, the rest .rn without .ftz);
//   * the FP8 output (K:729-797, "finish_tile"): per 32-dim tile of one head, the conjugate RoPE in FP32 on the
//     UNNORMALIZED O (apply_rope(x, cos, -sin): y.x = fma(x.x, cos, x.y * sin), y.y = fma(x.x, -sin, x.y * cos)), then
//     amax = max(1e-4, max|o| * os), sf = amax / 448 (IEEE), e = ceil(log2 sf) from the bits, code =
//     cvt.rn.satfinite.e4m3(o * (os * 2^-e)), the UE8M0 byte e + 127; O is never rounded to BF16;
//   * the layout wo_a's fp8_einsum reads (K:785-797, vllm flash_mla_mega_attn.alloc_mega_attn_output): codes
//     [T, groups of 8 heads, 4096] with (head h of the group, dim 32c + j) at c * 256 + h * 32 + j; scale bytes in int32
//     words, MN-major [groups, 32, T_aligned]: block b = h + 8c of token t at byte b % 4 of word t + g * group_stride +
//     (b / 4) * k_stride.
// The reduction schedule (one chain per row over the row's list, 64-slot tiles, the per-ROW lazy rescale, the rails)
// is the leaf's, unchanged.
#pragma once

#include <cuda_fp8.h>
#include <math_constants.h>
#include <cstdint>

#include "fused_rope.cuh"

namespace dsa_sm100::dualrail {

// Non-FTZ scalar arithmetic as K compiles it (inline PTX: the --ftz=true build does not touch it).
namespace nf {
__device__ __forceinline__ float mul(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float add(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float sub(float a, float b) { float r; asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float fma(float a, float b, float c) {
    float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r;
}
__device__ __forceinline__ float max(float a, float b) { float r; asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float abs(float a) { float r; asm("abs.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
// exp2f without fast math = ex2.approx.f32 (MUFU.EX2 with the subnormal-result guard)
__device__ __forceinline__ float ex2(float a) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
// __fdividef(1.0f, x) without FTZ = div.approx.f32 (MUFU.RCP with the subnormal guard)
__device__ __forceinline__ float rcp(float a) { float r; asm("div.approx.f32 %0, %1, %2;" : "=f"(r) : "f"(1.0f), "f"(a)); return r; }
__device__ __forceinline__ float div_rn(float a, float b) { float r; asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
}  // namespace nf

// The softmax-thread arithmetic of the leaf's program: LOWBIT = K's non-FTZ forms; otherwise the expressions the
// BF16 recipe has always compiled (unchanged instructions).
template<bool LOWBIT> struct Ar;
template<> struct Ar<false> {
    static __device__ __forceinline__ float mul(float a, float b) { return a * b; }
    static __device__ __forceinline__ float add(float a, float b) { return a + b; }
    static __device__ __forceinline__ float sub(float a, float b) { return a - b; }
    static __device__ __forceinline__ float fma(float a, float b, float c) { return ::fma(a, b, c); }
    static __device__ __forceinline__ float max(float a, float b) { return ::max(a, b); }
    static __device__ __forceinline__ float ex2(float a) { return exp2f(a); }
    static __device__ __forceinline__ float rcp(float a) { return __fdividef(1.0f, a); }
};
template<> struct Ar<true> {
    static __device__ __forceinline__ float mul(float a, float b) { return nf::mul(a, b); }
    static __device__ __forceinline__ float add(float a, float b) { return nf::add(a, b); }
    static __device__ __forceinline__ float sub(float a, float b) { return nf::sub(a, b); }
    static __device__ __forceinline__ float fma(float a, float b, float c) { return nf::fma(a, b, c); }
    static __device__ __forceinline__ float max(float a, float b) { return nf::max(a, b); }
    static __device__ __forceinline__ float ex2(float a) { return nf::ex2(a); }
    static __device__ __forceinline__ float rcp(float a) { return nf::rcp(a); }
};

// get_max<N> (common_subroutine.h: two chains over the halves, then their max) with the non-FTZ max; DO_ABS as K's
// get_max<N, true>. A max is exact, so only FTZ could change it.
template<int N, bool DO_ABS = false>
__device__ __forceinline__ float get_max_nf(const float *p) {
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < N / 2; ++i) m0 = nf::max(m0, DO_ABS ? nf::abs(p[i]) : p[i]);
#pragma unroll
    for (int i = 0; i < N - N / 2; ++i) m1 = nf::max(m1, DO_ABS ? nf::abs(p[i + N / 2]) : p[i + N / 2]);
    return nf::max(m0, m1);
}

// The low-bit output of a launch (one 64-head block: q / sf already offset to the block's first group).
struct LowbitOut {
    uint8_t *q = nullptr;           // e4m3 codes; row r, group g at q + r * q_row_stride + g * 4096
    int64_t q_row_stride = 0;       // bytes
    int32_t *sf = nullptr;          // UE8M0 words; token r, group g, word k at sf + r + g * sf_group_stride + k * sf_k_stride
    int64_t sf_group_stride = 0, sf_k_stride = 0;
};

// One 32-dim tile [d0, d0 + 32) of head h (head index inside the launch, a multiple of 8 heads per group) of query row
// `row`: t = the tile's unnormalized FP32 O (modified in place by the RoPE), os = the row's output scale.
__device__ __forceinline__ void lowbit_tile32(float *t, int d0, float os, const LowbitOut &lo, const RopeParams &rp,
                                              int row, int h) {
    if (d0 >= 448) {    // the conjugate RoPE of the RoPE dims, FP32, before the cast (K finish_tile)
        const int64_t position = __ldg(rp.pos + row);
        const float *c = rp.cosv + position * 32 + (d0 - 448) / 2, *s = rp.sinv + position * 32 + (d0 - 448) / 2;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float x = t[2 * k], y = t[2 * k + 1], cc = __ldg(c + k), ss = __ldg(s + k);
            t[2 * k] = nf::fma(x, cc, nf::mul(y, ss));            // fma(x.x, cos, (-x.y) * (-sin))
            t[2 * k + 1] = nf::fma(x, -ss, nf::mul(y, cc));       // fma(x.x, -sin, x.y * cos)
        }
    }
    const float amax = nf::max(1e-4f, nf::mul(get_max_nf<32, true>(t), os));
    const float sf = nf::div_rn(amax, 448.0f);
    const uint32_t exp_sf = (uint32_t)((int32_t)((__float_as_uint(sf) - 1u) >> 23) + (1 - 127));
    const float mult = nf::mul(os, __uint_as_float((127u - exp_sf) << 23));
    uint32_t w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const __nv_fp8x2_storage_t lo2 = __nv_cvt_float2_to_fp8x2(
            float2{nf::mul(t[4 * j], mult), nf::mul(t[4 * j + 1], mult)}, __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi2 = __nv_cvt_float2_to_fp8x2(
            float2{nf::mul(t[4 * j + 2], mult), nf::mul(t[4 * j + 3], mult)}, __NV_SATFINITE, __NV_E4M3);
        w[j] = (uint32_t)lo2 | ((uint32_t)hi2 << 16);
    }
    const int c = d0 / 32, g = h / 8, hg = h % 8, b = hg + 8 * c;
    uint4 *dst = reinterpret_cast<uint4 *>(lo.q + (int64_t)row * lo.q_row_stride + g * 4096 + c * 256 + hg * 32);
    dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
    dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
    reinterpret_cast<uint8_t *>(lo.sf + row + g * lo.sf_group_stride + (b / 4) * lo.sf_k_stride)[b % 4] = (uint8_t)(exp_sf + 127);
}

}  // namespace dsa_sm100::dualrail
