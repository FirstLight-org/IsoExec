// SPDX-License-Identifier: Apache-2.0
// IsoExec V4.1 low-bit MoE: the device primitives of the CPU reference (``lowbit_reference.py``), tests only, compiled
// under the profile of the canonical MegaMoE (--ftz=false --fmad=false, IEEE division). Each is written exactly as the
// kernel (``isoexec_lowbit`` in sm100_fp8_fp4_mega_moe.cuh) writes it: ex2.approx.ftz.f32, rcp.approx.ftz.f32 (native
// TRT-LLM-gen's routed SiLU) and CUDA libdevice expf (vLLM's shared SiLU, DeepGEMM's non-fast-math SiLU).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

namespace {

__global__ void k_ex2(const float* x, float* y, int64_t n) {
  const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i < n) asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y[i]) : "f"(x[i]));
}
__global__ void k_rcp(const float* x, float* y, int64_t n) {
  const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i < n) asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y[i]) : "f"(x[i]));
}
__global__ void k_expf(const float* x, float* y, int64_t n) {
  const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i < n) y[i] = expf(x[i]);
}

template <typename Kernel>
torch::Tensor run(Kernel kernel, const torch::Tensor& x) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.is_contiguous(), "x: contiguous FP32 on the device");
  auto y = torch::empty_like(x);
  const int64_t n = x.numel();
  if (n) kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(), y.data_ptr<float>(), n);
  return y;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ex2", [](const torch::Tensor& x) { return run(k_ex2, x); });
  m.def("rcp", [](const torch::Tensor& x) { return run(k_rcp, x); });
  m.def("expf", [](const torch::Tensor& x) { return run(k_expf, x); });
}
