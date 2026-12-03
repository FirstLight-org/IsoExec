#pragma once

// IsoExec MXFP8 activation quantizers of DeepSeek-V4.1's native (vLLM 0.33, SM100) program: BF16 rows -> E4M3 codes
// and one UE8M0 scale per 32 consecutive channels, the scales packed in the layout of the block-scaled GEMM
// (impls/sm100_fp8_fp4_gemm_1d1d.cuh with kGranK = 32: int32 words of four UE8M0 bytes, ascending 32-channel groups,
// little endian, MN-major and TMA-aligned). Two scale rules, one per native producer
// (isoexec/ops/quant/deepseek_v41_native/reference.py states both in binary64):
//
//   q_fi  FlashInfer `mxfp8_quantize` (CuTe-DSL), before every `mm_mxfp8`:
//         nm = fl(amax * fl(1/448)); e = biased exponent of nm + (mantissa != 0), no bump for nm <= 2^-127,
//         at most 254, e = 0 for nm <= 0; codes cvt.rn.satfinite.e4m3(clamp(fl(x * 2^(127 - e)), +-448)) (zero
//         codes when e = 0). No amax floor.
//   q_dg  DeepGEMM `QuantizeToFP8` epilogue on BF16 values (`wo_a`'s output into `wo_b`): e = the exact ceiling of
//         amax / 448 from the BF16 bits (carry iff the mantissa exceeds 448's), at least 2^-22 (biased 105); codes
//         e4m3(x * 2^-e) with BF16 operands (exact), saturating.
//
// Derived from IsoExec's GLM FP8 quantizer (`glm_fp8_quantize`, IsoExec-FL `pr/glm53-fp8-kernels` 7d21f9b0): the
// group is 32 channels instead of 128, the rules are the native producers' instead of GLM's (1e-4 floor), the GLM
// expert-program kernels (layout, SwiGLU, combine) are not part of this copy. Not derived from an upstream file.

#include <cstdint>
#include <cuda_runtime.h>

namespace deep_gemm::mx_quant {

enum : uint32_t { kRuleFI = 0, kRuleDG = 1 };

__device__ __forceinline__ float bf16_bits_to_f32(const uint32_t& bits) {
    return __uint_as_float(bits << 16);
}

// Two FP32 -> two E4M3 codes (round to nearest even, saturating): `first` in the low byte
__device__ __forceinline__ uint32_t e4m3x2(const float& first, const float& second) {
    uint16_t packed;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(second), "f"(first));
    return packed;
}

// q_fi's UE8M0 byte of nm = fl(amax * fl(1/448)) (FlashInfer `float_to_ue8m0_fast`)
__device__ __forceinline__ uint32_t fi_byte(const float& nm) {
    if (not (nm > 0.f))
        return 0u;
    const uint32_t bits = __float_as_uint(nm);
    const uint32_t exponent = (bits >> 23) & 0xffu, mantissa = bits & 0x7fffffu;
    uint32_t bump = mantissa != 0u ? 1u : 0u;
    if (exponent == 0u and mantissa <= 0x400000u)
        bump = 0u;
    const uint32_t e = exponent + bump;
    return e > 254u ? 254u : e;
}

// q_fi's multiplier 2^(127 - e) (FlashInfer `ue8m0_to_inv_scale_fast`): zero for e = 0
__device__ __forceinline__ float fi_inverse(const uint32_t& e) {
    if (e == 0u)
        return 0.f;
    const int biased = 254 - static_cast<int>(e);
    return __uint_as_float(static_cast<uint32_t>(biased > 0 ? biased : 0) << 23);
}

// q_dg's UE8M0 byte of a BF16 amax (DeepGEMM `get_ue8m0_sf_exp<e4m3, bf16>`)
__device__ __forceinline__ uint32_t dg_byte(const float& amax) {
    const uint32_t bits = __float_as_uint(amax) >> 16;          // the BF16 bits (amax is a BF16 value)
    const uint32_t rounded = (bits + 0x7fu - 0x60u) >> 7;
    return (rounded > 105u + 8u ? rounded : 105u + 8u) - 8u;
}

// A CTA one 256-channel chunk of 8 x kRowsPerWarp consecutive rows: warp w takes rows w, w + 8, ... of them, a lane 8
// channels (four lanes a 32-channel group), and a warp issues the loads of all its rows before it quantizes them. Eight
// consecutive rows' scale words (MN-major) form whole 32-byte sectors. The grid is ceil(rows / (8 kRowsPerWarp)) x
// chunks CTAs (the host takes one row a warp for short batches, four for long ones; every byte is a function of its
// own 32-channel group only). codes [R, K] row-major; scales: the packed int32 words, word (row, w) at
// `w * sf_stride + row`, each written whole (bytes past K / 32 are 0). Rows past R of the aligned layout are never
// written: a row's GEMM output reads only its own scales.
constexpr uint32_t kWarpsPerBlock = 8;

template <uint32_t kRule>
__device__ __forceinline__ void quantize_8(const uint4& bits, const bool& inside, const uint32_t& lane_idx,
                                           uint8_t* codes_ptr, uint32_t* word_ptr, const bool& write_word) {
    const uint32_t w[4] = {bits.x, bits.y, bits.z, bits.w};
    float v[8];
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++ i) {
        v[2 * i] = bf16_bits_to_f32(w[i] & 0xffffu);
        v[2 * i + 1] = bf16_bits_to_f32(w[i] >> 16);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++ i)
        amax = fmaxf(amax, fabsf(v[i]));
    // the group's amax over its four lanes (an exact max)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    uint32_t byte = 0u;
    if (inside) {
        float inverse;
        if constexpr (kRule == kRuleFI) {
            byte = fi_byte(__fmul_rn(amax, 1.f / 448.f));
            inverse = fi_inverse(byte);
        } else {
            byte = dg_byte(amax);
            inverse = __uint_as_float((254u - byte) << 23);
        }
        float q[8];
        #pragma unroll
        for (int i = 0; i < 8; ++ i) {
            q[i] = __fmul_rn(v[i], inverse);
            if constexpr (kRule == kRuleFI)
                q[i] = fmaxf(-448.f, fminf(448.f, q[i]));
        }
        uint2 out;
        out.x = e4m3x2(q[0], q[1]) | (e4m3x2(q[2], q[3]) << 16);
        out.y = e4m3x2(q[4], q[5]) | (e4m3x2(q[6], q[7]) << 16);
        *reinterpret_cast<uint2*>(codes_ptr) = out;
    }
    // the four groups of a word (lanes 0-15 / 16-31) into one little-endian word: lanes of a group hold equal bytes
    uint32_t word = byte << (8 * ((lane_idx / 4) % 4));
    word |= __shfl_xor_sync(0xffffffffu, word, 4);
    word |= __shfl_xor_sync(0xffffffffu, word, 8);
    if (write_word)
        *word_ptr = word;
}

template <uint32_t K, uint32_t kRule, uint32_t kRowsPerWarp>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, 1)
mx_quantize_bf16(const uint16_t* x, uint8_t* codes, uint32_t* scales, const uint32_t rows, const uint64_t sf_stride) {
    static_assert(K % 32 == 0, "whole 32-channel groups");
    constexpr uint32_t kChunks = (K + 255) / 256;
    constexpr uint32_t kRowsPerBlock = kWarpsPerBlock * kRowsPerWarp;
    const uint32_t lane_idx = threadIdx.x % 32;
    const uint64_t first_row = static_cast<uint64_t>(blockIdx.x / kChunks) * kRowsPerBlock + threadIdx.x / 32;
    const uint32_t chunk = blockIdx.x % kChunks;
    const uint32_t k = chunk * 256 + lane_idx * 8;
    const bool inside = k < K;                                  // K % 256 != 0: the last chunk's tail lanes idle
    const uint32_t w_idx = chunk * 2 + lane_idx / 16;
    const bool write_word = lane_idx % 16 == 0 and w_idx * 128 < K;

    uint4 bits[kRowsPerWarp];
    #pragma unroll
    for (uint32_t r = 0; r < kRowsPerWarp; ++ r) {
        const uint64_t row = first_row + r * kWarpsPerBlock;
        bits[r] = make_uint4(0u, 0u, 0u, 0u);
        if (row < rows and inside)
            bits[r] = __ldg(reinterpret_cast<const uint4*>(x + row * K + k));
    }
    #pragma unroll
    for (uint32_t r = 0; r < kRowsPerWarp; ++ r) {
        const uint64_t row = first_row + r * kWarpsPerBlock;
        if (row >= rows)
            break;                                              // warp-uniform
        quantize_8<kRule>(bits[r], inside, lane_idx, codes + row * K + k, scales + w_idx * sf_stride + row, write_word);
    }
}

}  // namespace deep_gemm::mx_quant
