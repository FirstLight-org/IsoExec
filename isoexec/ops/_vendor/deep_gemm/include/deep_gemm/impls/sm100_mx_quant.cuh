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

// One CTA a row, a warp a 256-channel chunk, a lane 8 channels (four lanes a 32-channel group).
// codes [R, K] row-major; scales: bytes of the packed int32 layout, word (row, w) at `w * sf_stride + row`.
template <uint32_t K, uint32_t kRule>
__global__ void __launch_bounds__(128, 1)
mx_quantize_bf16(const uint16_t* x, uint8_t* codes, uint8_t* scales, const uint64_t sf_stride) {
    static_assert(K % 32 == 0, "whole 32-channel groups");
    const uint64_t row = blockIdx.x;
    const uint32_t warp_idx = threadIdx.x / 32, lane_idx = threadIdx.x % 32;
    for (uint32_t chunk = warp_idx; chunk * 256 < K; chunk += 4) {
        const uint32_t k = chunk * 256 + lane_idx * 8;
        const bool inside = k < K;                              // K % 256 != 0: the last chunk's tail lanes idle
        float v[8];
        float amax = 0.f;
        if (inside) {
            const uint4 bits = *reinterpret_cast<const uint4*>(x + row * K + k);
            const uint32_t w[4] = {bits.x, bits.y, bits.z, bits.w};
            #pragma unroll
            for (int i = 0; i < 4; ++ i) {
                v[2 * i] = bf16_bits_to_f32(w[i] & 0xffffu);
                v[2 * i + 1] = bf16_bits_to_f32(w[i] >> 16);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++ i)
                amax = fmaxf(amax, fabsf(v[i]));
        }
        // the group's amax over its four lanes (an exact max)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        if (not inside)
            continue;
        uint32_t byte;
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
        *reinterpret_cast<uint2*>(codes + row * K + k) = out;
        if (lane_idx % 4 == 0) {
            const uint32_t group = k / 32;
            scales[((group / 4) * sf_stride + row) * 4 + group % 4] = static_cast<uint8_t>(byte);
        }
    }
}

}  // namespace deep_gemm::mx_quant
