// SPDX-License-Identifier: Apache-2.0
// A stable token-ID sort supplies the packed order within each run. Each active block folds one
// hidden tile of one run. It is the sole writer of these elements, including on repeated IDs.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace fused_glue {

__global__ void embedding_wgrad(const int64_t *ids, const int64_t *order,
                                const __nv_bfloat16 *dy, __nv_bfloat16 *dw,
                                int64_t tokens, int64_t hidden, int64_t vocab) {
  const int64_t first = blockIdx.x;
  const int64_t id = ids[first];
  if (id < 0 || id >= vocab || (first && ids[first - 1] == id)) return;
  __shared__ int64_t stop;
  if (threadIdx.x == 0) {
    int64_t lo = first + 1, hi = tokens;
    while (lo < hi) {
      const int64_t mid = lo + (hi - lo) / 2;
      if (ids[mid] == id) lo = mid + 1;
      else hi = mid;
    }
    stop = lo;
  }
  __syncthreads();
  const int64_t col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  if (col >= hidden) return;
  float acc = 0.f;
  for (int64_t i = first; i < stop; ++i) {
    const int64_t src = order[i];
    if (src >= 0 && src < tokens)
      acc = __fadd_rn(acc, __bfloat162float(dy[src * hidden + col]));
  }
  dw[id * hidden + col] = __float2bfloat16_rn(acc);
}

void embedding_wgrad_cuda(const at::Tensor &ids, const at::Tensor &order, const at::Tensor &dy, at::Tensor dw) {
  TORCH_CHECK(dy.is_cuda() && dw.device() == dy.device() && ids.device() == dy.device() &&
              order.device() == dy.device(), "embedding_wgrad requires one CUDA device");
  TORCH_CHECK(ids.is_contiguous() && order.is_contiguous() && dy.is_contiguous() && dw.is_contiguous() &&
              ids.dim() == 1 && ids.scalar_type() == at::kLong && order.scalar_type() == at::kLong &&
              order.sizes() == ids.sizes(), "embedding_wgrad requires contiguous int64 sorted IDs and order");
  TORCH_CHECK(dy.dim() == 2 && dw.dim() == 2 && dy.scalar_type() == at::kBFloat16 &&
              dw.scalar_type() == at::kBFloat16 && dy.size(0) == ids.numel() && dw.size(1) == dy.size(1),
              "embedding_wgrad requires BF16 dy[tokens,hidden] and dw[vocab,hidden]");
  if (!dy.numel()) return;
  const int threads = 128;
  TORCH_CHECK(ids.numel() <= 2147483647 && (dy.size(1) + threads - 1) / threads <= 65535,
              "embedding_wgrad grid exceeds CUDA limits");
  const c10::cuda::CUDAGuard guard(dy.device());
  const dim3 grid(ids.numel(), (dy.size(1) + threads - 1) / threads);
  embedding_wgrad<<<grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      ids.data_ptr<int64_t>(), order.data_ptr<int64_t>(), reinterpret_cast<const __nv_bfloat16 *>(dy.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(dw.data_ptr()), ids.numel(), dy.size(1), dw.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace fused_glue
