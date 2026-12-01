// SPDX-License-Identifier: Apache-2.0
#include "fwd.cuh"
#include "plan.h"
#include "launch.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdlib>

namespace norms_sm100 {
namespace {

struct FwdArgs {
  const __nv_bfloat16 *x, *r;
  int64_t sx, sr;
  const void *w;
  __nv_bfloat16 *hout, *out;
  float *rstd;
  int64_t M;
  float eps;
};

template <int K, int L, int MODE, bool WF, bool RES>
void run_rms(const FwdArgs &a) {
  FwdPlan p = fwd_plan({L, K}, a.M);
  int rpb = p.threads / L;
  int64_t blocks = (a.M + rpb - 1) / rpb;
  auto stream = at::cuda::getCurrentCUDAStream();
#define LAUNCH(V)                                                                                  \
  if constexpr (L > 32 && K == 7 && L == 128 && V == VAR_KEEP)                                    \
    rms_fwd_v2_occ<K, L, MODE, WF, RES, true, V><<<dim3(blocks), p.threads, 0, stream>>>(           \
        a.x, a.sx, a.r, a.sr, a.w, a.hout, a.out, a.rstd, a.M, rpb, a.eps);                        \
  else if constexpr (L > 32)                                                                       \
    rms_fwd_v2<K, L, MODE, WF, RES, true, V><<<dim3(blocks), p.threads, 0, stream>>>(               \
        a.x, a.sx, a.r, a.sr, a.w, a.hout, a.out, a.rstd, a.M, rpb, a.eps);                        \
  else                                                                                             \
    rms_fwd<K, L, MODE, WF, RES, true, V><<<dim3(blocks), p.threads, 0, stream>>>(                  \
        a.x, a.sx, a.r, a.sr, a.w, a.hout, a.out, a.rstd, a.M, rpb, a.eps);                        \
  return;
  if constexpr (L > 32) {
    constexpr bool OCC = RES && K == 7 && L == 128;
    if (p.var == VAR_PREFETCH && !OCC) { LAUNCH(VAR_PREFETCH) }
    LAUNCH(VAR_KEEP)
  }
  if constexpr (L <= 32 && 8 * K >= 16) {
    if constexpr (K <= 8) {
      if (p.var == VAR_PREFETCH) { LAUNCH(VAR_PREFETCH) }
    }
    if constexpr (!RES) {
      if constexpr (K <= 20) {
        if (p.var == VAR_STREAM_PF) { LAUNCH(VAR_STREAM_PF) }
      }
      if constexpr (K >= 8) {
        if (p.var == VAR_STREAM_L2) { LAUNCH(VAR_STREAM_L2) }
        if constexpr (K <= 20) {
          if (p.var == VAR_KEEP_L2) { LAUNCH(VAR_KEEP_L2) }
        }
      }
      if (p.var != VAR_KEEP) { LAUNCH(VAR_STREAM) }
    }
  }
  LAUNCH(VAR_KEEP)
#undef LAUNCH
}

struct GatedArgs {
  const __nv_bfloat16 *x, *z;
  int64_t sx, szt, szh;
  const void *w;
  __nv_bfloat16 *out;
  float *rstd;
  int64_t M;
  int hv;
  float eps;
  bool zaligned;
};

template <int K, int L, int MODE, bool WF>
void run_gated(const GatedArgs &a) {
  int th = fwd_threads({L, K}, a.M), rpb = th / L;
  int64_t blocks = (a.M + rpb - 1) / rpb;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (a.zaligned)
    gated_fwd<K, L, MODE, WF, true, true><<<dim3(blocks), th, 0, stream>>>(
        a.x, a.sx, a.z, a.szt, a.szh, a.w, a.out, a.rstd, a.M, a.hv, rpb, a.eps);
  else
    gated_fwd<K, L, MODE, WF, true, false><<<dim3(blocks), th, 0, stream>>>(
        a.x, a.sx, a.z, a.szt, a.szh, a.w, a.out, a.rstd, a.M, a.hv, rpb, a.eps);
}

#define FWD_WIDTHS(X)                                                                              \
  X(1, 32) X(2, 32) X(3, 32) X(4, 32) X(8, 32) X(16, 32) X(20, 32) X(24, 32) X(32, 32) X(1, 16)    \
  X(3, 16) X(1, 64) X(2, 128) X(4, 128) X(5, 128) X(1, 256) X(2, 256) X(1, 512)                    \
  X(6, 32) X(28, 32) X(3, 64) X(7, 128)
#define GATED_WIDTHS(X) X(1, 16) X(3, 16) X(2, 32)

struct DualRow {
  const __nv_bfloat16 *x, *w;
  __nv_bfloat16 *out, *unit;
  float *rstd;
  int64_t stride;
  int recipe, rows_per_block;
};

template<bool SAVE, bool SHORT>
__global__ void dual_rms_kernel(DualRow left, DualRow right, int left_blocks, int64_t rows, float eps) {
  // A dependent launch may overlap only its prologue. Both activations and
  // both mutable weights are always read after the predecessor publishes them.
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const bool first = blockIdx.x < left_blocks;
  const auto &a = first ? left : right;
  const int64_t block = first ? blockIdx.x : blockIdx.x - left_blocks;
  // Select each width independently within a CTA-uniform branch. The original body
  // owns each leaf, lane chain, butterfly, precision boundary and final vector store.
  switch (a.recipe) {
#define X(K, L) case (L << 16) + K:                                                                  \
    if constexpr (!SHORT || (K <= 4 && L <= 128))                                                     \
      rms_fwd_body<K,L,3,false,false,SAVE,(K <= 8 ? VAR_PREFETCH : VAR_STREAM),true,SAVE>(               \
        a.x,a.stride,nullptr,0,a.w,a.unit,a.out,a.rstd,rows,a.rows_per_block,eps,block); return;
    FWD_WIDTHS(X)
#undef X
  }
}
} // namespace

void launch_dual_rms(const at::Tensor (&x)[2], const at::Tensor (&w)[2], const at::Tensor (&y)[2],
                     const at::Tensor (&unit)[2], const at::Tensor (&rstd)[2], double eps, bool save) {
  const int64_t rows = x[0].size(0);
  const Lanes l[2] = {fwd_lanes_active(x[0].size(1)), fwd_lanes_active(x[1].size(1))};
  int threads = std::max(fwd_threads(l[0], rows), fwd_threads(l[1], rows));
  const int minimum = std::max(32, std::max(l[0].L, l[1].L));
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  auto tiles = [&](int side) { return (rows * l[side].L + threads - 1) / threads; };
  while (threads > minimum && tiles(0) + tiles(1) < sms) threads /= 2;
  TORCH_CHECK(threads <= 512, "dual RMS block exceeds the wide-fold storage");
  DualRow d[2];
  int blocks[2];
  for (int side = 0; side < 2; ++side) {
    const auto [lanes, visits] = l[side];
    const int recipe = (lanes << 16) + visits;
    switch (recipe) {
#define X(K,L) case (L << 16) + K:
      FWD_WIDTHS(X)
#undef X
      break;
      default: TORCH_CHECK(false, "dual RMS has no instantiated recipe for width ", x[side].size(1));
    }
    const int rpb = threads / lanes;
    blocks[side] = int((rows + rpb - 1) / rpb);
    d[side] = {bf16_ptr(x[side]), bf16_ptr(w[side]), bf16_mut(y[side]), save ? bf16_mut(unit[side]) : nullptr,
               save ? rstd[side].data_ptr<float>() : nullptr, x[side].stride(0), recipe, rpb};
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  const int grid = blocks[0] + blocks[1];
  // Each visit retains eight inputs and can prefetch eight scale values. Keep
  // the long-chain variants' register and instruction footprint off short pairs.
  const bool short_chains = std::max(l[0].K, l[1].K) <= 4 && std::max(l[0].L, l[1].L) <= 128;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(threads);
  cfg.stream = stream;
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  const char *setting = std::getenv("ISOEXEC_SMALL_PDL");
  cfg.attrs = &attr;
  cfg.numAttrs = !(setting && setting[0] == '0');
  auto launch = [&](auto saved, auto compact) {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, dual_rms_kernel<decltype(saved)::value, decltype(compact)::value>,
                                      d[0], d[1], blocks[0], rows, float(eps)));
  };
  if (short_chains) {
    if (save) launch(std::true_type{}, std::true_type{});
    else launch(std::false_type{}, std::true_type{});
  } else {
    if (save) launch(std::true_type{}, std::false_type{});
    else launch(std::false_type{}, std::false_type{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_rms_fwd(const at::Tensor &x, const at::Tensor &r, const at::Tensor &w,
                    const at::Tensor &hout, const at::Tensor &out, const at::Tensor &rstd,
                    double eps, int mode) {
  Lanes l = fwd_lanes_active(x.size(1));
  FwdArgs a{bf16_ptr(x),
            r.defined() ? bf16_ptr(r) : nullptr,
            x.stride(0),
            r.defined() ? r.stride(0) : 0,
            w.defined() ? w.data_ptr() : nullptr,
            hout.defined() ? bf16_mut(hout) : nullptr,
            bf16_mut(out),
            rstd.data_ptr<float>(),
            x.size(0),
            float(eps)};
  bool wf = w.defined() && w.scalar_type() == at::kFloat, res = r.defined();
  TORCH_CHECK(mode >= 1 && mode <= 3, "norms_sm100: rms mode must be 1 (plain), 2 (1+w) or 3 (round-then-scale)");
  TORCH_CHECK(mode != 3 || (!wf && !res), "norms_sm100: round-then-scale takes a bf16 weight and no residual");
#define X(KK, LL)                                                                                    \
  if (l.K == KK && l.L == LL) {                                                                      \
    if (mode == 3) {                                                                               \
      run_rms<KK, LL, 3, false, false>(a);                                                         \
    } else if (mode == 1) {                                                                               \
      if (wf) { if (res) run_rms<KK, LL, 1, true, true>(a); else run_rms<KK, LL, 1, true, false>(a); } \
      else { if (res) run_rms<KK, LL, 1, false, true>(a); else run_rms<KK, LL, 1, false, false>(a); }  \
    } else {                                                                                       \
      if (wf) { if (res) run_rms<KK, LL, 2, true, true>(a); else run_rms<KK, LL, 2, true, false>(a); } \
      else { if (res) run_rms<KK, LL, 2, false, true>(a); else run_rms<KK, LL, 2, false, false>(a); }  \
    }                                                                                              \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                                                                \
    return;                                                                                        \
  }
  FWD_WIDTHS(X)
#undef X
  TORCH_CHECK(false, "norms_sm100: width ", x.size(1), " recipe v", fwd_recipe(x.size(1)),
              " (L=", l.L, ", K=", l.K, ") has no instantiated forward kernel");
}

void launch_gated_fwd(const at::Tensor &x, const at::Tensor &z, const at::Tensor &w,
                      const at::Tensor &out, const at::Tensor &rstd, double eps, int mode) {
  Lanes l = fwd_lanes(x.size(1));
  GatedArgs a{bf16_ptr(x), bf16_ptr(z),          x.stride(0), z.stride(0), z.stride(1),
              w.defined() ? w.data_ptr() : nullptr, bf16_mut(out), rstd.data_ptr<float>(),
              x.size(0),   int(z.size(1)),       float(eps),
              aligned16(z)};
  bool wf = w.defined() && w.scalar_type() == at::kFloat;
#define X(KK, LL)                                                                                    \
  if (l.K == KK && l.L == LL) {                                                                      \
    if (mode == 0) run_gated<KK, LL, 0, false>(a);                                                   \
    else if (mode == 1) { if (wf) run_gated<KK, LL, 1, true>(a); else run_gated<KK, LL, 1, false>(a); } \
    else { if (wf) run_gated<KK, LL, 2, true>(a); else run_gated<KK, LL, 2, false>(a); }               \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                                                                \
    return;                                                                                        \
  }
  GATED_WIDTHS(X)
#undef X
  TORCH_CHECK(false, "norms_sm100: width ", x.size(1), " has no instantiated gated kernel");
}

} // namespace norms_sm100
