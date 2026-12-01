// SPDX-License-Identifier: Apache-2.0
// residual.glm_hyperhead_mean: y[r, h] = x[r, 0, h] + x[r, 1, h] + ... + x[r, n-1, h]  (fp32, left to
// right, stream 0 first), divided by n (IEEE div.rn), rounded once to the stream dtype.
// Backward: dx[r, s, h] = round(dy[r, h] / n) for every stream s.
// Pure elementwise: no cross-thread reduction, so there is no tree, no atomic and no dependence of any
// output bit on the row count, grid shape or SM count.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

namespace hyperhead {

template <typename T> struct Cvt;
template <> struct Cvt<float> {
  __device__ static float up(float v) { return v; }
  __device__ static float down(float v) { return v; }
};
template <> struct Cvt<__nv_bfloat16> {
  __device__ static float up(__nv_bfloat16 v) { return __bfloat162float(v); }
  __device__ static __nv_bfloat16 down(float v) { return __float2bfloat16_rn(v); }
};
template <> struct Cvt<__half> {
  __device__ static float up(__half v) { return __half2float(v); }
  __device__ static __half down(float v) { return __float2half_rn(v); }
};

// For aligned vectors a CTA owns a hidden tile. Four-stream mappings expose every source stream
// and the IEEE divisor at compile time. Each lane retains stream 0 through 3 in FP32 order.
template <typename T, int VEC, int FixedStreams = 0>
__global__ void __launch_bounds__(256) fwd_kernel(const T *__restrict__ x, T *__restrict__ y,
                                                  int64_t rows, int n, int64_t H) {
  const int64_t hv = H / VEC;
  const int streams = FixedStreams ? FixedStreams : n;
  const float fn = (float)streams;
  const int64_t vector = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (vector >= hv) return;
  const int64_t h = vector * VEC;
  for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
    const T *src = x + (r * streams) * H + h;
    float acc[VEC];
    {
      alignas(16) T v[VEC];
      *reinterpret_cast<uint4 *>(v) = *reinterpret_cast<const uint4 *>(src);
#pragma unroll
      for (int e = 0; e < VEC; ++e) acc[e] = Cvt<T>::up(v[e]);
    }
    for (int s = 1; s < streams; ++s) {
      alignas(16) T v[VEC];
      *reinterpret_cast<uint4 *>(v) = *reinterpret_cast<const uint4 *>(src + (int64_t)s * H);
#pragma unroll
      for (int e = 0; e < VEC; ++e) acc[e] = acc[e] + Cvt<T>::up(v[e]);
    }
    alignas(16) T o[VEC];
#pragma unroll
    for (int e = 0; e < VEC; ++e) o[e] = Cvt<T>::down(__fdiv_rn(acc[e], fn));
    *reinterpret_cast<uint4 *>(y + r * H + h) = *reinterpret_cast<uint4 *>(o);
  }
}

template <typename T>
__global__ void __launch_bounds__(256) fwd_scalar(const T *__restrict__ x, T *__restrict__ y,
                                                  int64_t rows, int n, int64_t H) {
  const int64_t total = rows * H;
  const float fn = (float)n;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t r = i / H, h = i - r * H;
    const T *src = x + (r * n) * H + h;
    float acc = Cvt<T>::up(src[0]);
    for (int s = 1; s < n; ++s) acc = acc + Cvt<T>::up(src[(int64_t)s * H]);
    y[i] = Cvt<T>::down(__fdiv_rn(acc, fn));
  }
}

template <typename T, int VEC, int FixedStreams = 0>
__global__ void __launch_bounds__(256) bwd_kernel(const T *__restrict__ dy, T *__restrict__ dx,
                                                  int64_t rows, int n, int64_t H) {
  const int64_t hv = H / VEC;
  const int streams = FixedStreams ? FixedStreams : n;
  const float fn = (float)streams;
  const int64_t vector = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (vector >= hv) return;
  const int64_t h = vector * VEC;
  for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
    alignas(16) T v[VEC];
    *reinterpret_cast<uint4 *>(v) = *reinterpret_cast<const uint4 *>(dy + r * H + h);
    alignas(16) T o[VEC];
#pragma unroll
    for (int e = 0; e < VEC; ++e) o[e] = Cvt<T>::down(__fdiv_rn(Cvt<T>::up(v[e]), fn));
    for (int s = 0; s < streams; ++s)
      *reinterpret_cast<uint4 *>(dx + (r * streams + s) * H + h) = *reinterpret_cast<uint4 *>(o);
  }
}

template <typename T>
__global__ void __launch_bounds__(256) bwd_scalar(const T *__restrict__ dy, T *__restrict__ dx,
                                                  int64_t rows, int n, int64_t H) {
  const int64_t total = rows * H;
  const float fn = (float)n;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t r = i / H, h = i - r * H;
    const T o = Cvt<T>::down(__fdiv_rn(Cvt<T>::up(dy[i]), fn));
    for (int s = 0; s < n; ++s) dx[(r * n + s) * H + h] = o;
  }
}

static int blocks_for(int64_t work) {
  // Grid shape never changes a value (elementwise); it only sets how much of the device is used.
  int64_t b = (work + 255) / 256;
  return (int)(b < 1 ? 1 : (b > (1 << 20) ? (1 << 20) : b));
}

template <typename T, int VEC>
static void run_fwd(const at::Tensor &x, at::Tensor &y, int64_t rows, int n, int64_t H, cudaStream_t st) {
  const T *xp = reinterpret_cast<const T *>(x.data_ptr());
  T *yp = reinterpret_cast<T *>(y.data_ptr());
  const bool aligned = (H % VEC == 0) && ((uintptr_t)xp % 16 == 0) && ((uintptr_t)yp % 16 == 0);
  if (aligned) {
    const int threads = 128;
    dim3 grid((H / VEC + threads - 1) / threads, rows < 65535 ? rows : 65535);
    if (n == 4)
      fwd_kernel<T, VEC, 4><<<grid, threads, 0, st>>>(xp, yp, rows, n, H);
    else
      fwd_kernel<T, VEC><<<grid, threads, 0, st>>>(xp, yp, rows, n, H);
  } else {
    fwd_scalar<T><<<blocks_for(rows * H), 256, 0, st>>>(xp, yp, rows, n, H);
  }
}

template <typename T, int VEC>
static void run_bwd(const at::Tensor &dy, at::Tensor &dx, int64_t rows, int n, int64_t H, cudaStream_t st) {
  const T *gp = reinterpret_cast<const T *>(dy.data_ptr());
  T *xp = reinterpret_cast<T *>(dx.data_ptr());
  const bool aligned = (H % VEC == 0) && ((uintptr_t)gp % 16 == 0) && ((uintptr_t)xp % 16 == 0);
  if (aligned) {
    const int threads = 128;
    dim3 grid((H / VEC + threads - 1) / threads, rows < 65535 ? rows : 65535);
    if (n == 4)
      bwd_kernel<T, VEC, 4><<<grid, threads, 0, st>>>(gp, xp, rows, n, H);
    else
      bwd_kernel<T, VEC><<<grid, threads, 0, st>>>(gp, xp, rows, n, H);
  } else {
    bwd_scalar<T><<<blocks_for(rows * H), 256, 0, st>>>(gp, xp, rows, n, H);
  }
}

void forward_cuda(const at::Tensor &x, at::Tensor y) {
  TORCH_CHECK(x.is_cuda() && y.device() == x.device() && x.is_contiguous() && y.is_contiguous() && x.dim() == 3, "x must be contiguous CUDA [rows, n, H]");
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t rows = x.size(0), H = x.size(2);
  const int n = (int)x.size(1);
  TORCH_CHECK(n >= 1 && y.sizes() == at::IntArrayRef({rows, H}) && y.scalar_type() == x.scalar_type(), "bad y");
  if (rows == 0 || H == 0) return;
  auto st = at::cuda::getCurrentCUDAStream().stream();
  switch (x.scalar_type()) {
  case at::kBFloat16: run_fwd<__nv_bfloat16, 8>(x, y, rows, n, H, st); break;
  case at::kHalf: run_fwd<__half, 8>(x, y, rows, n, H, st); break;
  case at::kFloat: run_fwd<float, 4>(x, y, rows, n, H, st); break;
  default: TORCH_CHECK(false, "hyperhead supports bf16, fp16 and fp32 streams");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void backward_cuda(const at::Tensor &dy, at::Tensor dx) {
  TORCH_CHECK(dy.is_cuda() && dx.device() == dy.device() && dy.is_contiguous() && dx.is_contiguous() && dx.dim() == 3 && dx.size(1) > 0, "bad dx/dy");
  const c10::cuda::CUDAGuard guard(dy.device());
  const int64_t rows = dx.size(0), H = dx.size(2);
  const int n = (int)dx.size(1);
  TORCH_CHECK(dy.sizes() == at::IntArrayRef({rows, H}) && dx.scalar_type() == dy.scalar_type(), "bad dy");
  if (rows == 0 || H == 0) return;
  auto st = at::cuda::getCurrentCUDAStream().stream();
  switch (dy.scalar_type()) {
  case at::kBFloat16: run_bwd<__nv_bfloat16, 8>(dy, dx, rows, n, H, st); break;
  case at::kHalf: run_bwd<__half, 8>(dy, dx, rows, n, H, st); break;
  case at::kFloat: run_bwd<float, 4>(dy, dx, rows, n, H, st); break;
  default: TORCH_CHECK(false, "hyperhead supports bf16, fp16 and fp32 streams");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace hyperhead
