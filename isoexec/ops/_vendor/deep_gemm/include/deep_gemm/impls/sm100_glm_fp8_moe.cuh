#pragma once

// IsoExec GLM FP8 MoE: the small kernels around the two grouped block-scaled GEMMs of the expert program
// (isoexec/ops/moe/glm_checkpoint_sm100/ue8m0.py), launched from one host call so that the expert forward costs no
// Python launch per step. Each kernel executes the program of its Triton counterpart in that module / in
// isoexec/ops/mm/glm_fp8_sm100/ue8m0.py bit for bit (explicitly rounded operations, no contraction):
//
//   glm_fp8_layout           the psum layout of a k = 1 batch: rows grouped by local expert, every expert starting at a
//                            multiple of the token tile; the row of every route and the source of every row
//   glm_fp8_quantize         BF16 rows -> E4M3 codes and packed UE8M0 scales (activation quantizer of the reducer)
//   glm_fp8_swiglu_quantize  FP32 gate|up roots -> BF16(silu(min(g, 10)) * clamp(u, -10, 10)) -> codes and scales
//   glm_fp8_combine          the fold of a token's slots (ascending expert id, shared expert last, one rounding)
//
// Not derived from an upstream file.

#include <cstdint>
#include <cuda_runtime.h>

namespace deep_gemm::glm_fp8 {

__device__ __forceinline__ float bf16_bits_to_f32(const uint32_t& bits) {
    return __uint_as_float(bits << 16);
}

// Round to nearest even (finite values; an overflow rounds to infinity as IEEE does)
__device__ __forceinline__ uint32_t f32_to_bf16_bits(const float& value) {
    uint32_t u = __float_as_uint(value);
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}

// UE8M0 byte of the smallest power of two >= raw (raw positive, finite)
__device__ __forceinline__ uint32_t ceil_pow2_byte(const float& raw) {
    const uint32_t bits = __float_as_uint(raw);
    return ((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1u : 0u);
}

// Two FP32 -> two E4M3 codes (round to nearest even, saturating): `first` in the low byte
__device__ __forceinline__ uint32_t e4m3x2(const float& first, const float& second) {
    uint16_t packed;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(second), "f"(first));
    return packed;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

// The quantizer of one 128-channel group held by a warp, four values a lane: codes of this lane (one word) and the
// group's UE8M0 byte
__device__ __forceinline__ uint32_t quantize_group(const float x[4], uint32_t& byte) {
    const float amax = fmaxf(warp_max(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])))), 1.e-4f);
    const float raw = __fmul_rn(amax, 1.f / 448.f);
    byte = ceil_pow2_byte(raw);
    const float inverse = __uint_as_float((254u - byte) << 23);
    float q[4];
    #pragma unroll
    for (int i = 0; i < 4; ++ i)
        q[i] = fminf(448.f, fmaxf(-448.f, __fmul_rn(x[i], inverse)));
    return e4m3x2(q[0], q[1]) | (e4m3x2(q[2], q[3]) << 16);
}

// One CTA. counts / starts / cursors of the groups live in shared memory.
// layout[g]: the end row of group g (psum layout); dest[i]: the row of route i; source[r]: the route's source row
// (token[i], or i without `token`) of row r, -1 on padding rows. Rows of a group are in no particular order: a row
// reads only its own source row, so the order never reaches a value.
template <uint32_t kNumThreads>
__global__ void __launch_bounds__(kNumThreads, 1)
glm_fp8_layout(const int64_t* lids, const int64_t* token, const uint32_t num_routes, const uint32_t num_groups,
               const uint32_t alignment, const uint32_t capacity,
               int* layout, int* source, int* dest) {
    extern __shared__ uint32_t smem[];
    uint32_t* counts = smem;
    uint32_t* starts = smem + num_groups;
    uint32_t* cursors = smem + 2 * num_groups;
    for (uint32_t g = threadIdx.x; g < num_groups; g += kNumThreads)
        counts[g] = cursors[g] = 0;
    for (uint32_t r = threadIdx.x; r < capacity; r += kNumThreads)
        source[r] = -1;
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < num_routes; i += kNumThreads)
        atomicAdd(&counts[lids[i]], 1u);
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t row = 0;
        for (uint32_t g = 0; g < num_groups; ++ g) {
            starts[g] = row;
            layout[g] = static_cast<int>(row + counts[g]);
            row += (counts[g] + alignment - 1) / alignment * alignment;
        }
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < num_routes; i += kNumThreads) {
        const uint32_t g = static_cast<uint32_t>(lids[i]);
        const uint32_t row = starts[g] + atomicAdd(&cursors[g], 1u);
        dest[i] = static_cast<int>(row);
        source[row] = token != nullptr ? static_cast<int>(token[i]) : static_cast<int>(i);
    }
}

// Partition routes into contiguous CTA-sized chunks. The prefix pass assigns a disjoint
// interval to each (chunk, expert), so scattering needs only CTA-local atomics.

template <uint32_t threads>
__global__ void __launch_bounds__(threads) glm_layout_count(const int64_t* lids, uint32_t routes, uint32_t groups,
                                 uint32_t capacity, int* source, int* offsets) {
    extern __shared__ uint32_t counts[];
    for (uint32_t g = threadIdx.x; g < groups; g += blockDim.x)
        counts[g] = 0;
    __syncthreads();
    constexpr uint32_t routes_per_chunk = 4 * threads;
    const uint32_t begin = blockIdx.x * routes_per_chunk;
    for (uint32_t i = begin + threadIdx.x; i < min(routes, begin + routes_per_chunk); i += blockDim.x)
        atomicAdd(&counts[lids[i]], 1u);
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < capacity;
         r += uint64_t(gridDim.x) * blockDim.x)
        source[r] = -1;
    __syncthreads();
    for (uint32_t g = threadIdx.x; g < groups; g += blockDim.x)
        offsets[uint64_t(blockIdx.x) * groups + g] = counts[g];
}

template <uint32_t threads>
__global__ void __launch_bounds__(threads) glm_layout_prefix(uint32_t chunks, uint32_t groups, uint32_t alignment,
                                  int* offsets, int* layout) {
    extern __shared__ uint32_t starts[];
    for (uint32_t g = threadIdx.x; g < groups; g += blockDim.x) {
        uint32_t sum = 0;
        for (uint32_t c = 0; c < chunks; ++c) {
            int& slot = offsets[uint64_t(c) * groups + g];
            const uint32_t count = slot;
            slot = sum;
            sum += count;
        }
        starts[g] = sum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t row = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t count = starts[g];
            starts[g] = row;
            layout[g] = row + count;
            row += (count + alignment - 1) / alignment * alignment;
        }
    }
    __syncthreads();
    for (uint32_t g = threadIdx.x; g < groups; g += blockDim.x)
        for (uint32_t c = 0; c < chunks; ++c)
            offsets[uint64_t(c) * groups + g] += starts[g];
}

template <uint32_t threads>
__global__ void __launch_bounds__(threads) glm_layout_scatter(const int64_t* lids, const int64_t* token, uint32_t routes,
                                   uint32_t groups, const int* offsets, int* source, int* dest) {
    extern __shared__ uint32_t cursors[];
    for (uint32_t g = threadIdx.x; g < groups; g += blockDim.x)
        cursors[g] = offsets[uint64_t(blockIdx.x) * groups + g];
    __syncthreads();
    constexpr uint32_t routes_per_chunk = 4 * threads;
    const uint32_t begin = blockIdx.x * routes_per_chunk;
    for (uint32_t i = begin + threadIdx.x; i < min(routes, begin + routes_per_chunk); i += blockDim.x) {
        const uint32_t row = atomicAdd(&cursors[lids[i]], 1u);
        dest[i] = row;
        source[row] = token ? static_cast<int>(token[i]) : static_cast<int>(i);
    }
}

// One CTA a row; a warp a 128-channel group (four groups, one packed scale word, a pass over the warps).
// rows == nullptr: row r encodes x[r]; otherwise x[rows[r]], a zero row when rows[r] < 0.
template <uint32_t K>
__global__ void __launch_bounds__(128, 1)
glm_fp8_quantize(const uint16_t* x, const int* rows, uint8_t* codes, uint8_t* scales, const uint64_t sf_stride) {
    const uint32_t out_row = blockIdx.x;
    const int src_row = rows != nullptr ? rows[out_row] : static_cast<int>(out_row);
    const uint32_t warp_idx = threadIdx.x / 32, lane_idx = threadIdx.x % 32;
    for (uint32_t g = warp_idx; g < K / 128; g += 4) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (src_row >= 0) {
            const auto bits = *reinterpret_cast<const uint64_t*>(x + static_cast<uint64_t>(src_row) * K + g * 128 + lane_idx * 4);
            #pragma unroll
            for (int i = 0; i < 4; ++ i)
                v[i] = bf16_bits_to_f32(static_cast<uint32_t>(bits >> (16 * i)) & 0xffffu);
        }
        uint32_t byte;
        const uint32_t word = quantize_group(v, byte);
        *reinterpret_cast<uint32_t*>(codes + static_cast<uint64_t>(out_row) * K + g * 128 + lane_idx * 4) = word;
        if (lane_idx == 0)
            scales[((g / 4) * sf_stride + out_row) * 4 + g % 4] = static_cast<uint8_t>(byte);
    }
}

// One CTA a row of FP32 gate|up roots [2 I]
template <uint32_t I>
__global__ void __launch_bounds__(128, 1)
glm_fp8_swiglu_quantize(const float* gu, uint8_t* codes, uint8_t* scales, const uint64_t sf_stride) {
    const uint64_t row = blockIdx.x;
    const uint32_t warp_idx = threadIdx.x / 32, lane_idx = threadIdx.x % 32;
    for (uint32_t g = warp_idx; g < I / 128; g += 4) {
        const uint32_t k = g * 128 + lane_idx * 4;
        const float4 gate4 = *reinterpret_cast<const float4*>(gu + row * (2 * I) + k);
        const float4 up4 = *reinterpret_cast<const float4*>(gu + row * (2 * I) + I + k);
        const float gates[4] = {gate4.x, gate4.y, gate4.z, gate4.w}, ups[4] = {up4.x, up4.y, up4.z, up4.w};
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++ i) {
            float gate = gates[i], up = ups[i];
            gate = gate > 10.f ? 10.f : gate;
            up = up < -10.f ? -10.f : up;
            up = up > 10.f ? 10.f : up;
            const float silu = __fdiv_rn(gate, __fadd_rn(1.f, expf(-gate)));
            v[i] = bf16_bits_to_f32(f32_to_bf16_bits(__fmul_rn(silu, up)));
        }
        uint32_t byte;
        const uint32_t word = quantize_group(v, byte);
        *reinterpret_cast<uint32_t*>(codes + row * I + k) = word;
        if (lane_idx == 0)
            scales[((g / 4) * sf_stride + row) * 4 + g % 4] = static_cast<uint8_t>(byte);
    }
}

// One CTA a token. rows [T, SLOTS] (int32 rows of roots): the routed slots in ascending global expert id, then the
// shared expert's slot when SLOTS == TOPK + 1.
template <uint32_t WIDTH, uint32_t TOPK, uint32_t SLOTS>
__global__ void __launch_bounds__(256, 1)
glm_fp8_combine(const float* roots, const int* rows, const float* weights, uint16_t* out) {
    const uint64_t tok = blockIdx.x;
    int row[SLOTS];
    float weight[TOPK];
    #pragma unroll
    for (uint32_t s = 0; s < SLOTS; ++ s)
        row[s] = rows[tok * SLOTS + s];
    #pragma unroll
    for (uint32_t s = 0; s < TOPK; ++ s)
        weight[s] = weights[tok * TOPK + s];
    for (uint32_t col = threadIdx.x; col < WIDTH; col += 256) {
        float acc = 0.f;
        #pragma unroll
        for (uint32_t s = 0; s < TOPK; ++ s)
            acc = __fadd_rn(acc, __fmul_rn(roots[static_cast<uint64_t>(row[s]) * WIDTH + col], weight[s]));
        const float shared = SLOTS > TOPK ? roots[static_cast<uint64_t>(row[SLOTS - 1]) * WIDTH + col] : 0.f;
        out[tok * WIDTH + col] = static_cast<uint16_t>(f32_to_bf16_bits(__fadd_rn(acc, shared)));
    }
}

}  // namespace deep_gemm::glm_fp8
