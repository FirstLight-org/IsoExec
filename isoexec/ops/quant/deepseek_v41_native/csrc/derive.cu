// SPDX-License-Identifier: Apache-2.0
// The V4.1 low-bit trainer's codes derived on use from its BF16 masters and resident UE8M0 scales
// (quant/deepseek_v41_native/derive.py). One thread per 32-element scale block row: 32 BF16 values in, their 32
// codes (E4M3) or 16 packed bytes (E2M1, low nibble = even k), or their 32 decoded BF16 values, out. Elementwise
// with no reduction: every output byte is a function of one master value and its block's scale, so no bit depends
// on the grid, the tensor count or the device. Each operation is the one requant.py's torch program applies, in the
// same order and precision: binary32 ``x / s`` (IEEE division, built with --ftz=false: subnormal quotients kept),
// c10's E4M3 cast (torch's ``.to(float8_e4m3fn)``), torch.bucketize's comparison (``!(boundary >= v)``, so a NaN
// counts past every boundary) and the sign rule.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace v41_quant {

constexpr int kMaxTensors = 64;
constexpr int kThreads = 256;

struct Args {
  const __nv_bfloat16 *master[kMaxTensors];
  const uint8_t *scale[kMaxTensors];
  void *out[kMaxTensors];
};

// 2^(b - 127) for a UE8M0 byte b (exact; b = 0 is the subnormal 2^-127; 255 is NaN).
__device__ __forceinline__ float ue8m0(uint8_t b) {
  if (b == 255) return __int_as_float(0x7fc00000);
  return b ? __int_as_float(int(b) << 23) : __int_as_float(0x00400000);
}

__device__ __forceinline__ uint32_t e2m1(float q, bool native_sign) {
  const float v = fabsf(q);
  uint32_t nib = !(0.25f >= v);
  nib += !(0.75f >= v);
  nib += !(1.25f >= v);
  nib += !(1.75f >= v);
  nib += !(2.5f >= v);
  nib += !(3.5f >= v);
  nib += !(5.0f >= v);
  const bool neg = native_sign ? (q < 0.0f) : signbit(q);
  return nib | (uint32_t(neg) << 3);
}

__device__ __forceinline__ float e2m1_value(uint32_t nib) {
  constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float m = kMag[nib & 7];
  return (nib & 8) ? -m : m;
}

// KIND 0: E4M3 with 32 x 32 blocks (scale [ceil(N / 32), K / 32]); 1: E2M1 with 1 x 32 blocks (scale [N, K / 32]).
// VALUES: write the decoded BF16 values [N, K] instead of the codes.
template <int KIND, bool VALUES>
__global__ void __launch_bounds__(kThreads) derive_kernel(Args a, int64_t n, int64_t k, bool native_sign) {
  const int64_t blocks_per_row = k / 32;
  const int64_t item = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  if (item >= n * blocks_per_row) return;
  const int t = blockIdx.y;
  const int64_t row = item / blocks_per_row, col = item % blocks_per_row;
  const int64_t base = row * k + col * 32;
  const uint8_t b = KIND == 0 ? a.scale[t][(row / 32) * blocks_per_row + col] : a.scale[t][row * blocks_per_row + col];
  const float s = ue8m0(b);
  uint4 in[4];
  const uint4 *src = reinterpret_cast<const uint4 *>(a.master[t] + base);
#pragma unroll
  for (int i = 0; i < 4; ++i) in[i] = src[i];
  const __nv_bfloat16 *x = reinterpret_cast<const __nv_bfloat16 *>(in);
  if constexpr (VALUES) {
    __align__(16) __nv_bfloat16 out[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const float q = __bfloat162float(x[j]) / s;
      float v;
      if constexpr (KIND == 0) v = static_cast<float>(c10::Float8_e4m3fn(q));
      else v = e2m1_value(e2m1(q, native_sign));
      out[j] = __float2bfloat16_rn(v * s);
    }
    uint4 *dst = reinterpret_cast<uint4 *>(reinterpret_cast<__nv_bfloat16 *>(a.out[t]) + base);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = reinterpret_cast<const uint4 *>(out)[i];
  } else if constexpr (KIND == 0) {
    __align__(16) uint8_t out[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) out[j] = c10::Float8_e4m3fn(__bfloat162float(x[j]) / s).x;
    uint4 *dst = reinterpret_cast<uint4 *>(reinterpret_cast<uint8_t *>(a.out[t]) + base);
    dst[0] = reinterpret_cast<const uint4 *>(out)[0];
    dst[1] = reinterpret_cast<const uint4 *>(out)[1];
  } else {
    __align__(16) uint8_t out[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const uint32_t lo = e2m1(__bfloat162float(x[2 * j]) / s, native_sign);
      const uint32_t hi = e2m1(__bfloat162float(x[2 * j + 1]) / s, native_sign);
      out[j] = uint8_t(lo | (hi << 4));
    }
    *reinterpret_cast<uint4 *>(reinterpret_cast<uint8_t *>(a.out[t]) + base / 2) = reinterpret_cast<const uint4 *>(out)[0];
  }
}

void derive_cuda(const std::vector<at::Tensor> &masters, const std::vector<at::Tensor> &scales,
                 const std::vector<at::Tensor> &outs, int64_t kind, bool native_sign, bool values) {
  const int count = int(masters.size());
  TORCH_CHECK(count > 0 && count <= kMaxTensors && scales.size() == masters.size() && outs.size() == masters.size(),
              "derive: 1..", kMaxTensors, " (master, scale, out) triples");
  TORCH_CHECK(kind == 0 || kind == 1, "derive: kind 0 (E4M3, 32 x 32) or 1 (E2M1, 1 x 32)");
  const at::Tensor &m0 = masters[0];
  TORCH_CHECK(m0.is_cuda() && m0.dim() == 2 && m0.size(1) % 32 == 0, "derive: masters are CUDA [N, K], K % 32 == 0");
  const int64_t n = m0.size(0), k = m0.size(1);
  const int64_t srows = kind == 0 ? (n + 31) / 32 : n;
  Args a{};
  for (int t = 0; t < count; ++t) {
    const at::Tensor &m = masters[t], &s = scales[t], &o = outs[t];
    TORCH_CHECK(m.device() == m0.device() && s.device() == m0.device() && o.device() == m0.device(),
                "derive: one device");
    TORCH_CHECK(m.scalar_type() == at::kBFloat16 && m.is_contiguous() && m.size(0) == n && m.size(1) == k,
                "derive: every master is a contiguous BF16 [N, K] of one geometry");
    TORCH_CHECK(s.element_size() == 1 && s.is_contiguous() && s.dim() == 2 && s.size(0) == srows && s.size(1) == k / 32,
                "derive: scale bytes [", srows, ", K / 32] contiguous");
    if (values) {
      TORCH_CHECK(o.scalar_type() == at::kBFloat16 && o.is_contiguous() && o.numel() == n * k,
                  "derive: values out is a contiguous BF16 [N, K]");
    } else {
      TORCH_CHECK(o.element_size() == 1 && o.is_contiguous() && o.numel() == (kind == 0 ? n * k : n * k / 2),
                  "derive: codes out is a contiguous byte tensor of the encoding's size");
    }
    TORCH_CHECK(reinterpret_cast<uintptr_t>(m.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(o.data_ptr()) % 16 == 0,
                "derive: master and out 16-byte aligned");
    a.master[t] = reinterpret_cast<const __nv_bfloat16 *>(m.data_ptr());
    a.scale[t] = reinterpret_cast<const uint8_t *>(s.data_ptr());
    a.out[t] = o.data_ptr();
  }
  const int64_t items = n * (k / 32);
  if (items == 0) return;
  const at::cuda::CUDAGuard guard(m0.device());
  const dim3 grid(unsigned((items + kThreads - 1) / kThreads), unsigned(count));
  auto stream = at::cuda::getCurrentCUDAStream();
  if (kind == 0 && !values) derive_kernel<0, false><<<grid, kThreads, 0, stream>>>(a, n, k, native_sign);
  else if (kind == 0) derive_kernel<0, true><<<grid, kThreads, 0, stream>>>(a, n, k, native_sign);
  else if (!values) derive_kernel<1, false><<<grid, kThreads, 0, stream>>>(a, n, k, native_sign);
  else derive_kernel<1, true><<<grid, kThreads, 0, stream>>>(a, n, k, native_sign);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace v41_quant
