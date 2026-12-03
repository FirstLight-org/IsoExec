// SPDX-License-Identifier: MIT
// IsoExec deepseek_v41_cache_sm100: the scalar graph of every row operation of the V4.1 attention
// composition (recipe deepseek_v41_attn_rows_v1).  Every rounding point
// is an explicit RN intrinsic; the translation unit is built with --fmad=false --ftz=false.
//
// Row layout (fixed, part of the recipe): one warp owns one row of D elements, lane l owns the E = D/32
// CONTIGUOUS elements [l*E, (l+1)*E).  Reductions over the row are (a) a sequential ascending chain over
// the lane's E elements, then (b) the XOR butterfly 16, 8, 4, 2, 1 -- i.e. a balanced tree over lanes
// whose first level pairs (l, l+16).  reference.py emulates exactly this tree.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace v41 {

// The V4.1 cache program (CACHE-SPEC: vLLM 0.33 FLASHMLA_SPARSE_DSV41 records). Every kind is FP8 E4M3 with a
// power-of-two (UE8M0) scale; they differ in the group width and in how the exponent is formed:
//  * Q_FP8_B32_UE8M0      window KV, 32 per scale, BF16 input: e = exact ceil(log2(max(amax,1e-4) * fl(1/448)))
//  * Q_FP8_B32_UE8M0_F32  compressed KV, 32 per scale, FP32 input (the RoPE output is not rounded to BF16):
//                         e = ceilf(log2f(fl(max(amax,1e-4) * fl(1/448)))) with libdevice log2f, as vLLM's Triton
//                         writer; differs from the exact ceil only when that product is within a few ulps above a
//                         power of two, which a BF16 input can never be
//  * Q_FP8_B128_UE8M0     index keys (and index queries), one scale per 128, BF16 input, exact ceil; the record
//                         carries the exponent as four equal UE8M0 bytes
// and one NVFP4 kind (not FP8):
//  * Q_NVFP4_B16_E4M3     compressed KV, vLLM 0.33's NVFP4 288 B record (_rope_quant_insert_nvfp4_kernel, selected by
//                         a 288 B record width): e2m1 codes, one E4M3 scale per 16 dims, no global scale. From the
//                         BF16 latent in FP32: EVERY pair rotated in the contracted form (nvfp4_rotate_lane; NoPE pairs
//                         by (1, +0)), no BF16 rounding; per tile of 16 sf = min(max(fl(amax * fl(1/6)), 2^-9), 448),
//                         scale = e4m3_rn(sf); code = e2m1_rn_satfinite(div.rn(x, scale)). Record: 256 code bytes
//                         (byte i = dims 2i low nibble, 2i+1 high nibble), then the 32 E4M3 scale bytes (tile t = dims
//                         16t..16t+15). Dequantized element = e2m1 * scale, exact in BF16. With the row layout below
//                         (lane l owns dims 16l..16l+15) a tile is one lane: amax is lane-local, no shuffle.
enum QuantKind : int { Q_NONE = 0, Q_FP8_B32_UE8M0 = 1, Q_FP8_B32_UE8M0_F32 = 2, Q_FP8_B128_UE8M0 = 3,
                       Q_NVFP4_B16_E4M3 = 4 };

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// ---- RMSNorm (DeepSeek convention: y = bf16((x * inv) * w), inv = 1 / sqrt(mean(x^2) + eps)) --------
template <int E>
__device__ __forceinline__ float row_sum_squares(const float (&v)[E]) {
    float s = __fmul_rn(v[0], v[0]);
#pragma unroll
    for (int i = 1; i < E; ++i) s = __fadd_rn(s, __fmul_rn(v[i], v[i]));
#pragma unroll
    for (int d = 16; d; d >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, d));
    return s;
}

template <int D>
__device__ __forceinline__ float rms_inv(float ss, float eps) {
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(D)), eps)));
}

// ---- adjacent-pair RoPE (x[2j], x[2j+1]) as a complex number times (c + i s) ------------------------
__device__ __forceinline__ void rope_pair(float &a, float &b, float c, float s, bool inverse) {
    if (!inverse) {
        const float re = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
        const float im = __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c));
        a = re; b = im;
    } else {  // multiply by the conjugate (c - i s)
        const float re = __fadd_rn(__fmul_rn(a, c), __fmul_rn(b, s));
        const float im = __fsub_rn(__fmul_rn(b, c), __fmul_rn(a, s));
        a = re; b = im;
    }
}

// ---- the V4.1 cache-record quantizer (port/CACHE-SPEC.md sections 1-3 and 6) ---------------------------
template <int Q> struct QuantTraits;
template <> struct QuantTraits<Q_NONE>            { static constexpr int G = 1;   static constexpr bool F32_IN = false; };
template <> struct QuantTraits<Q_FP8_B32_UE8M0>     { static constexpr int G = 32;  static constexpr bool F32_IN = false; };
template <> struct QuantTraits<Q_FP8_B32_UE8M0_F32> { static constexpr int G = 32;  static constexpr bool F32_IN = true; };
template <> struct QuantTraits<Q_FP8_B128_UE8M0>    { static constexpr int G = 128; static constexpr bool F32_IN = false; };

// Returns the power-of-two scale 2^e; scale_byte = e + 127 (the UE8M0 byte). amax ignores NaN (fmaxf); an Inf amax
// gives byte 255 and scale +Inf, as vLLM's writers.
template <int Q>
__device__ __forceinline__ float quant_scale(float amax, uint8_t &scale_byte) {
    amax = fmaxf(amax, 1.0e-4f);
    const float r = __fmul_rn(amax, 1.0f / 448.0f);
    uint32_t exponent;
    if constexpr (QuantTraits<Q>::F32_IN) {
        const float e = fminf(fmaxf(__fadd_rn(ceilf(log2f(r)), 127.0f), 0.0f), 255.0f);
        exponent = uint32_t(e);
    } else {
        const uint32_t b = __float_as_uint(r);
        exponent = ((b >> 23) & 255) + ((b & 0x7fffff) != 0);
    }
    scale_byte = (uint8_t)exponent;
    return __uint_as_float(exponent << 23);
}

// The E4M3 code of x at this scale (round to nearest even, saturating; NaN -> -448 as vLLM's clamp).
__device__ __forceinline__ uint8_t quant_code(float x, float scale) {
    const float value = fminf(448.0f, fmaxf(-448.0f, __fdiv_rn(x, scale)));
    return (uint8_t)__nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
}

// The decoded code value (unscaled); the dequantized element is bf16(decoded * scale), exact for every reachable scale.
__device__ __forceinline__ float quant_decode(float x, float scale) {
    return __half2float(__nv_cvt_fp8_to_halfraw(quant_code(x, scale), __NV_E4M3));
}

// ---- Q_NVFP4_B16_E4M3: vLLM 0.33's NVFP4 compressed-KV record, verbatim from the PTX of its Triton writer -------
// Record bytes of one token (256 e2m1 pair bytes + 32 E4M3 scale bytes).
constexpr int NVFP4_RECORD_BYTES = 288;

// The rotation of one lane's 16 contiguous FP32 latent elements (lane l: dims 16l..16l+15 = pairs 8l..8l+7). EVERY
// pair (even = dim 2i, odd = 2i+1) is rotated: the NoPE pairs i < 224 (lanes 0..27) by (c, s) = (1, +0), the RoPE
// pairs by the table row (cs, sn: [32] each) at i - 224, in the form Triton contracted the native program to:
// even' = fma(even, c, -rn(odd * s)), odd' = fma(odd, c, rn(even * s)). The NoPE identity is a bit copy except for
// zero signs, which follow IEEE fma (even = -0 with odd < 0 gives +0); e2m1 keeps the sign of zero, so it is kept.
__device__ __forceinline__ void nvfp4_rotate_lane(float (&v)[16], int lane, const float *cs, const float *sn) {
    const bool rope = lane >= 28;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float c = rope ? cs[(lane - 28) * 8 + k] : 1.0f;
        const float s = rope ? sn[(lane - 28) * 8 + k] : 0.0f;
        const float e = v[2 * k], o = v[2 * k + 1];
        v[2 * k] = __fmaf_rn(e, c, -__fmul_rn(o, s));
        v[2 * k + 1] = __fmaf_rn(o, c, __fmul_rn(e, s));
    }
}

// The E4M3 scale byte of a tile: sf = min(max(fl(amax * fl(1/6)), 2^-9), 448) (2^-9 = the least E4M3 subnormal),
// then cvt.rn.satfinite to E4M3 (round to nearest even, subnormals below 2^-6 kept). Never zero.
__device__ __forceinline__ uint8_t nvfp4_scale_byte(float amax) {
    const float sf = fminf(fmaxf(__fmul_rn(amax, __uint_as_float(0x3E2AAAABu)), 0.001953125f), 448.0f);
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(0.0f), "f"(sf));   // sf -> the low byte
    return uint8_t(pair & 0xFFu);
}

// An E4M3 byte as FP32 (exact).
__device__ __forceinline__ float e4m3_value(uint8_t byte) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(uint16_t(byte)));
    return __half2float(__ushort_as_half(uint16_t(h2 & 0xFFFFu)));
}

// cvt.rn.satfinite.e2m1x2.f32 (sm_100a): lo -> bits 0..3, hi -> bits 4..7 (round to nearest even, |x| > 6 -> 6,
// the sign of a zero result kept).
__device__ __forceinline__ uint32_t e2m1x2(float lo, float hi) {
    uint32_t r;
    asm("{\n\t.reg .b8 t;\n\tcvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\n\tcvt.u32.u8 %0, t;\n\t}" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

// An e2m1 nibble as FP32: magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6, sign bit 3.
__device__ __forceinline__ float e2m1_value(uint32_t nibble) {
    const uint32_t k = nibble & 7u;
    const uint32_t mag = k < 2u ? (k ? 0x3F000000u : 0u) : ((((k >> 1) + 126u) << 23) | ((k & 1u) << 22));
    return __uint_as_float(mag | ((nibble & 8u) << 28));
}

// One tile = one lane's 16 FP32 elements -> its 8 code bytes (codes[0] = bytes 0..3, codes[1] = bytes 4..7) and its
// E4M3 scale byte (returned). DQ: v <- e2m1 * scale (exact in BF16), the values the record decodes to.
template <bool DQ>
__device__ __forceinline__ uint8_t nvfp4_quant_lane(float (&v)[16], uint32_t (&codes)[2]) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const uint8_t byte = nvfp4_scale_byte(amax);
    const float scale = e4m3_value(byte);
    codes[0] = codes[1] = 0u;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t b = e2m1x2(__fdiv_rn(v[2 * k], scale), __fdiv_rn(v[2 * k + 1], scale));
        codes[k >> 2] |= b << (8 * (k & 3));
        if constexpr (DQ) {
            v[2 * k] = __fmul_rn(e2m1_value(b & 15u), scale);
            v[2 * k + 1] = __fmul_rn(e2m1_value(b >> 4), scale);
        }
    }
    return byte;
}

// ---- deepseek_channel_softmax_pool_fp32_v1 (attention/channel_pool_sm100/csrc/pool.cu), verbatim ----
// One channel over `ratio` tokens visited in ascending order.
__device__ __forceinline__ float pool_channel(const float *v, const float *s, int64_t stride, int ratio) {
    float maximum = -INFINITY;
    for (int j = 0; j < ratio; ++j) maximum = fmaxf(maximum, s[j * stride]);
    float denominator = 0.f;
    for (int j = 0; j < ratio; ++j) denominator += expf(s[j * stride] - maximum);
    float result = 0.f;
    for (int j = 0; j < ratio; ++j) {
        const float p = expf(s[j * stride] - maximum) / denominator;
        result += p * v[j * stride];
    }
    return result;
}

}  // namespace v41
