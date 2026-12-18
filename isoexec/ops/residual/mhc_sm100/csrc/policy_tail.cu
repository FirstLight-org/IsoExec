// SPDX-License-Identifier: Apache-2.0
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include "tail.cuh"

namespace mhc {
// A row's flattened streams have their own norm reduction. Only lane ownership
// changes with the visit count. Each lane's accumulation chain stays contiguous
// in (visit, column-within-load) order, including across stream boundaries.
__device__ float policy_row_sumsq(const __nv_bfloat16 *x, int lane, int visits) {
  float sum = 0.0f;
  // Schedule eight independent vector reads before consuming them. Both
  // supported hidden widths have a whole number of groups of eight visits.
  constexpr int width = 8;
  for (int first = 0; first < visits; first += width) {
    uint4 block[width];
#pragma unroll
    for (int v = 0; v < width; ++v)
      block[v] = reinterpret_cast<const uint4 *>(x)[(first + v) * 32 + lane];
#pragma unroll
    for (int v = 0; v < width; ++v) {
      const uint4 q = block[v];
      const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float a = bf_lo(words[j]), b = bf_hi(words[j]);
        sum = __fadd_rn(sum, __fmul_rn(a, a));
        sum = __fadd_rn(sum, __fmul_rn(b, b));
      }
    }
  }
#pragma unroll
  for (int stride = 16; stride; stride >>= 1)
    sum = __fadd_rn(sum, __shfl_xor_sync(FULL, sum, stride));
  return __shfl_sync(FULL, sum, 0);
}

__global__ void all_row_sumsq(const __nv_bfloat16 *x, float *sums, int rows, int k, int visits) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows) return;
  const float sum = policy_row_sumsq(x + int64_t(row) * k, lane, visits);
  if (lane == 0) sums[row] = sum;
}

template<int Groups, int NormVisits>
__global__ void policy_tail_kernel(const __nv_bfloat16 *x, const float *partial, const float *scale,
                                   const float *base, float *pre, float *post, float *comb,
                                   __nv_bfloat16 *collapsed, float *proj, float *rstd,
                                   int rows, int hidden, int visits, float rms_eps, float eps, int iters,
                                   const __nv_bfloat16 *norm_weight, const float *saved_sums) {
  const int row = blockIdx.x, lane = threadIdx.x % 32;
  const __nv_bfloat16 *xr = x + int64_t(row) * 4 * hidden;
  __shared__ float pre_row[4];
  __shared__ float norm_partial[128];
  float mix_lane = 0.f;
  if (threadIdx.x < 32) {
    const float sum = saved_sums ? saved_sums[row] : policy_row_sumsq(xr, lane, visits);
    const float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, float(4 * hidden)), rms_eps)));
    float roots[Groups];
#pragma unroll
    for (int g = 0; g < Groups; ++g) roots[g] = lane < 24 ? partial[(int64_t(g) * rows + row) * 32 + lane] : 0.f;
    const float root = tree_sum(roots, Groups);
    mix_lane = __fmul_rn(root, inv);
    if (lane < 8) {
      const float s = sigmoid_rn(__fadd_rn(__fmul_rn(mix_lane, scale[lane < 4 ? 0 : 1]), base[lane]));
      if (lane < 4) pre[row * 4 + lane] = pre_row[lane] = __fadd_rn(s, eps);
      else post[row * 4 + lane - 4] = __fmul_rn(2.f, s);
    }
    if (proj && lane < 24) proj[row * 24 + lane] = root;
    if (rstd && lane == 0) rstd[row] = inv;
  }
  __syncthreads();
  // The collapse warps consume only pre. The first warp can execute Sinkhorn concurrently.
  if (threadIdx.x < 32) {
    float unused, coeff;
    tail_forward(lane, mix_lane, scale, base, eps, iters, unused, coeff);
    if (lane >= 16) comb[row * 16 + lane - 16] = coeff;
    return;
  }
  const int tid = threadIdx.x - 32;
  const int chunks = NormVisits ? NormVisits : hidden / (128 * 8);
  float values[NormVisits ? NormVisits * 8 : 1];
  float sum = 0.f;
  for (int k = 0; k < chunks; ++k) {
    const int q = k * 128 + tid;
    float out[8];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint4 v = reinterpret_cast<const uint4 *>(xr + s * hidden)[q];
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float a = __fmul_rn(pre_row[s], bf_lo(w[j])), b = __fmul_rn(pre_row[s], bf_hi(w[j]));
        out[2*j] = s == 0 ? a : __fadd_rn(out[2*j], a);
        out[2*j+1] = s == 0 ? b : __fadd_rn(out[2*j+1], b);
      }
    }
    if constexpr (NormVisits) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float value = __bfloat162float(__float2bfloat16_rn(out[j]));
        values[k * 8 + j] = value;
        sum = __fadd_rn(sum, __fmul_rn(value, value));
      }
    } else {
      reinterpret_cast<uint4 *>(collapsed + int64_t(row) * hidden)[q] = make_uint4(
          pack_f2_bf16(out[0], out[1]), pack_f2_bf16(out[2], out[3]),
          pack_f2_bf16(out[4], out[5]), pack_f2_bf16(out[6], out[7]));
    }
  }
  if constexpr (NormVisits) {
    norm_partial[tid] = sum;
    asm volatile("bar.sync 1, 128;" ::: "memory");
    // The four collapse warps own the norm's 128 lanes. Evaluate lane
    // xor 64 and 32 then the remaining in-warp butterfly, exactly as V2.
    const float a = __fadd_rn(norm_partial[lane], norm_partial[64 + lane]);
    const float b = __fadd_rn(norm_partial[32 + lane], norm_partial[96 + lane]);
    sum = __fadd_rn(a, b);
#pragma unroll
    for (int stride = 16; stride; stride >>= 1)
      sum = __fadd_rn(sum, __shfl_xor_sync(FULL, sum, stride));
    const float rs = __frsqrt_rn(__fadd_rn(__fdiv_rn(sum, float(hidden)), rms_eps));
#pragma unroll
    for (int k = 0; k < NormVisits; ++k) {
      const int q = k * 128 + tid;
      const uint4 ws = reinterpret_cast<const uint4 *>(norm_weight)[q];
      const uint32_t w[4] = {ws.x, ws.y, ws.z, ws.w};
      uint32_t pairs[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float lo = __bfloat162float(__float2bfloat16_rn(__fmul_rn(values[8*k+2*j], rs)));
        const float hi = __bfloat162float(__float2bfloat16_rn(__fmul_rn(values[8*k+2*j+1], rs)));
        pairs[j] = pack_f2_bf16(__fmul_rn(lo, bf_lo(w[j])), __fmul_rn(hi, bf_hi(w[j])));
      }
      reinterpret_cast<uint4 *>(collapsed + int64_t(row) * hidden)[q] =
          make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
    }
  }
}
}  // namespace mhc

namespace mhc_host {
static std::vector<at::Tensor> run_tail(const at::Tensor &x, const at::Tensor &partial,
    const at::Tensor &scale, const at::Tensor &base, int64_t lanes, int64_t visits,
    double rms_eps, double eps, int64_t iters, bool stats, const at::Tensor &norm_weight,
    int64_t norm_lanes, int64_t norm_visits, const at::Tensor &sums = {}) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 3 && x.size(1) == 4 &&
              x.scalar_type() == at::kBFloat16, "expected contiguous CUDA BF16 [rows,4,H]");
  int64_t rows = x.size(0), hidden = x.size(2);
  TORCH_CHECK(partial.device() == x.device() && partial.is_contiguous() &&
              partial.scalar_type() == at::kFloat && partial.dim() == 3 &&
              partial.size(1) == rows && partial.size(2) == 32, "expected FP32 segment roots [G,rows,32]");
  TORCH_CHECK(scale.device() == x.device() && base.device() == x.device() && scale.is_contiguous() &&
              base.is_contiguous() && scale.scalar_type() == at::kFloat && base.scalar_type() == at::kFloat &&
              scale.numel() == 3 && base.numel() == 24, "expected FP32 scale[3], base[24] on stream device");
  TORCH_CHECK(lanes == 32 && visits > 0 && visits % 8 == 0 && visits * lanes * 8 == 4 * hidden && iters >= 1,
              "unsupported policy norm layout or Sinkhorn iteration count");
  if (sums.defined())
    TORCH_CHECK(sums.dim() == 1 && sums.size(0) == rows && sums.is_contiguous() &&
                sums.device() == x.device() && sums.scalar_type() == at::kFloat, "expected FP32 per-row sums");
  if (norm_weight.defined()) {
    TORCH_CHECK(norm_weight.is_contiguous() && norm_weight.device() == x.device() &&
                norm_weight.scalar_type() == at::kBFloat16 && norm_weight.numel() == hidden,
                "invalid BF16 block norm weight");
    TORCH_CHECK(norm_lanes == 128 && norm_visits * 8 * norm_lanes == hidden &&
                (norm_visits == 4 || norm_visits == 5), "unsupported block norm layout");
  }
  const int groups = partial.size(0);
  TORCH_CHECK(groups == 1 || groups == 2 || groups == 4, "unsupported projection segment count");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto f32 = partial.options();
  at::Tensor pre = at::empty({rows,4}, f32), post = at::empty_like(pre), comb = at::empty({rows,4,4}, f32);
  at::Tensor out = at::empty({rows, hidden}, x.options());
  at::Tensor proj = at::empty({stats ? rows : 0,24}, f32), rstd = at::empty({stats ? rows : 0}, f32);
  if (rows) {
    auto launch = [&](auto count, auto nvis) {
      mhc::policy_tail_kernel<decltype(count)::value, decltype(nvis)::value><<<rows, 160, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()), partial.data_ptr<float>(),
          scale.data_ptr<float>(), base.data_ptr<float>(), pre.data_ptr<float>(), post.data_ptr<float>(),
          comb.data_ptr<float>(), reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
          stats ? proj.data_ptr<float>() : nullptr, stats ? rstd.data_ptr<float>() : nullptr,
          rows, hidden, visits, rms_eps, eps, iters,
          norm_weight.defined() ? reinterpret_cast<const __nv_bfloat16 *>(norm_weight.data_ptr()) : nullptr,
          sums.defined() ? sums.data_ptr<float>() : nullptr);
    };
    auto dispatch = [&](auto count) {
      if (!norm_weight.defined()) launch(count, std::integral_constant<int, 0>{});
      else if (norm_visits == 4) launch(count, std::integral_constant<int, 4>{});
      else launch(count, std::integral_constant<int, 5>{});
    };
    if (groups == 4) dispatch(std::integral_constant<int, 4>{});
    else if (groups == 2) dispatch(std::integral_constant<int, 2>{});
    else dispatch(std::integral_constant<int, 1>{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {pre, post, comb, out, proj, rstd};
}
std::vector<at::Tensor> policy_tail_cuda(const at::Tensor &x, const at::Tensor &partial,
    const at::Tensor &scale, const at::Tensor &base, int64_t lanes, int64_t visits,
    double rms_eps, double eps, int64_t iters, bool stats) {
  return run_tail(x, partial, scale, base, lanes, visits, rms_eps, eps, iters, stats, {}, 0, 0);
}
std::vector<at::Tensor> policy_tail_norm_cuda(const at::Tensor &x, const at::Tensor &partial,
    const at::Tensor &scale, const at::Tensor &base, int64_t lanes, int64_t visits,
    double rms_eps, double eps, int64_t iters, const at::Tensor &norm_weight, int64_t norm_lanes, int64_t norm_visits) {
  return run_tail(x, partial, scale, base, lanes, visits, rms_eps, eps, iters, false, norm_weight, norm_lanes, norm_visits);
}
at::Tensor policy_sumsq_cuda(const at::Tensor &x, int64_t lanes, int64_t visits) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 3 && x.size(1) == 4 &&
              x.scalar_type() == at::kBFloat16, "expected CUDA BF16 streams");
  const int64_t rows = x.size(0), k = 4 * x.size(2);
  TORCH_CHECK(lanes == 32 && visits > 0 && visits % 8 == 0 && visits * 8 * lanes == k,
              "unsupported independent norm schedule");
  const c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty({rows}, x.options().dtype(at::kFloat));
  if (rows) {
    mhc::all_row_sumsq<<<(rows + 3) / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()), out.data_ptr<float>(), rows, k, visits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}
std::vector<at::Tensor> policy_tail_from_sums_cuda(const at::Tensor &x, const at::Tensor &partial,
    const at::Tensor &scale, const at::Tensor &base, int64_t lanes, int64_t visits, double rms_eps, double eps,
    int64_t iters, const at::Tensor &sums, const c10::optional<at::Tensor> &weight,
    int64_t norm_lanes, int64_t norm_visits, bool stats) {
  return run_tail(x, partial, scale, base, lanes, visits, rms_eps, eps, iters, stats,
                  weight.value_or(at::Tensor()), norm_lanes, norm_visits, sums);
}
}  // namespace mhc_host
