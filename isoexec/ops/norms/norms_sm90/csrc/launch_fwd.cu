// SPDX-License-Identifier: Apache-2.0
// Forward launchers: validated tensors in, one CTA launch out.
#include "fwd.cuh"
#include "plan.h"
#include "launch.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace norms_sm90 {
namespace {

// Launch with programmatic stream serialization when fwd_pdl() (plan.h): the kernels wait for the
// predecessor grid before their first global access (pdl_wait), so only the launch overlaps.
template <typename... KArgs, typename... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, int threads, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = fwd_pdl() ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...));
}

struct FwdArgs {
  const __nv_bfloat16 *x, *r;
  int64_t sx, sr;
  const void *w;
  __nv_bfloat16 *hout, *out;
  float *rstd;
  int64_t M;
  float eps;
};

template <int K, int L, int A, int MODE, bool WF, bool RES>
void run_rms(const FwdArgs &a) {
  auto stream = at::cuda::getCurrentCUDAStream();
#define RUN(KERNEL, GRID, TH, ...)                                                                    \
  do {                                                                                               \
    if (a.rstd)                                                                                      \
      launch(KERNEL<__VA_ARGS__, true>, GRID, TH, stream, a.x, a.sx, a.r, a.sr, a.w, a.hout, a.out, a.rstd, a.M, a.eps); \
    else                                                                                             \
      launch(KERNEL<__VA_ARGS__, false>, GRID, TH, stream, a.x, a.sx, a.r, a.sr, a.w, a.hout, a.out, a.rstd, a.M, a.eps); \
    return;                                                                                          \
  } while (0)
  switch (fwd_plan(a.M, K, A, RES)) {
  case Plan::Quad:
    if constexpr (L == 32 && A == 4)
      RUN(rms_fwd_quad, dim3(a.M), 128, K, MODE, WF, RES);
    break;
  case Plan::Wide:
    if constexpr (L == 32 && K >= 4)
      RUN(rms_fwd_wide, dim3(a.M), 128, K, 4, MODE, WF, RES, A);
    break;
  case Plan::Staged:
    if constexpr (L == 32 && K >= 4)
      RUN(rms_fwd_staged, dim3(a.M), 128, K, 4, MODE, WF, RES, A);
    break;
  case Plan::Narrow:
    break;
  }
#undef RUN
  int th = fwd_threads({L, K, A}, a.M), rpb = th / L;
  int64_t blocks = (a.M + rpb - 1) / rpb;
  if (a.rstd)
    launch(rms_fwd<K, L, MODE, WF, RES, true, A>, dim3(blocks), th, stream, a.x, a.sx, a.r, a.sr, a.w, a.hout, a.out, a.rstd, a.M, rpb, a.eps);
  else
    launch(rms_fwd<K, L, MODE, WF, RES, false, A>, dim3(blocks), th, stream, a.x, a.sx, a.r, a.sr, a.w, a.hout, a.out, a.rstd, a.M, rpb, a.eps);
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
  uint64_t hv_mul;
  int hv_shift;
};

template <int K, int L, int MODE, bool WF, int R>
void run_gated_r(const GatedArgs &a) {
  int th = fwd_threads({L, K, 1}, a.M), rpb = th / L;
  int64_t blocks = (a.M + int64_t(rpb) * R - 1) / (int64_t(rpb) * R);
  auto stream = at::cuda::getCurrentCUDAStream();
#define G(SV, ZA)                                                                                    \
  launch(gated_fwd<K, L, MODE, WF, SV, ZA, R>, dim3(blocks), th, stream, \
      a.x, a.sx, a.z, a.szt, a.szh, a.w, a.out, a.rstd, a.M, a.hv, a.hv_mul, a.hv_shift, rpb, a.eps, int(gated_stream_once(a.M)))
  if (a.rstd) { if (a.zaligned) G(true, true); else G(true, false); }
  else { if (a.zaligned) G(false, true); else G(false, false); }
#undef G
}

template <int K, int L, int MODE, bool WF>
void run_gated(const GatedArgs &a) {
  switch (gated_rows_per_group(a.M, K)) {
  case 2: run_gated_r<K, L, MODE, WF, 2>(a); break;
  case 4: run_gated_r<K, L, MODE, WF, 4>(a); break;
  default: run_gated_r<K, L, MODE, WF, 1>(a); break;
  }
}

// Instantiated (K, L, A) of the forward, each fwd_lanes(8 * L * K) (tests/test_schedule_policy_cpu.py): N in
// {256, 512, 768, 1024, 2048, 4096, 5120, 6144, 8192} at L = 32 and {128, 384} at L = 16.
#define FWD_WIDTHS(X)                                                                              \
  X(1, 32, 1) X(2, 32, 2) X(3, 32, 1) X(4, 32, 4) X(8, 32, 4) X(16, 32, 4) X(20, 32, 4) X(24, 32, 4) \
  X(32, 32, 4) X(1, 16, 1) X(3, 16, 1)
// Instantiated (K, L) of the gated forward, each gated_lanes(8 * L * K) (A = 1). The GDN value head width is
// 128; 384 and 512 exist for the test battery.
#define GATED_WIDTHS(X) X(1, 16) X(3, 16) X(2, 32)

} // namespace

void launch_rms_fwd(const at::Tensor &x, const at::Tensor &r, const at::Tensor &w,
                    const at::Tensor &hout, const at::Tensor &out, const at::Tensor &rstd,
                    double eps, int mode) {
  Lanes l = fwd_lanes(x.size(1));
  FwdArgs a{bf16_ptr(x),
            r.defined() ? bf16_ptr(r) : nullptr,
            x.stride(0),
            r.defined() ? r.stride(0) : 0,
            w.defined() ? w.data_ptr() : nullptr,
            hout.defined() ? bf16_mut(hout) : nullptr,
            bf16_mut(out),
            rstd.defined() ? rstd.data_ptr<float>() : nullptr,
            x.size(0),
            float(eps)};
  bool wf = w.defined() && w.scalar_type() == at::kFloat, res = r.defined();
  TORCH_CHECK(mode == 1 || mode == 2, "norms_sm90: rms mode must be 1 (plain) or 2 (1+w)");
#define X(KK, LL, AA)                                                                                \
  if (l.K == KK && l.L == LL && l.A == AA) {                                                         \
    if (mode == 1) {                                                                               \
      if (wf) { if (res) run_rms<KK, LL, AA, 1, true, true>(a); else run_rms<KK, LL, AA, 1, true, false>(a); } \
      else { if (res) run_rms<KK, LL, AA, 1, false, true>(a); else run_rms<KK, LL, AA, 1, false, false>(a); }  \
    } else {                                                                                       \
      if (wf) { if (res) run_rms<KK, LL, AA, 2, true, true>(a); else run_rms<KK, LL, AA, 2, true, false>(a); } \
      else { if (res) run_rms<KK, LL, AA, 2, false, true>(a); else run_rms<KK, LL, AA, 2, false, false>(a); }  \
    }                                                                                              \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                                                                \
    return;                                                                                        \
  }
  FWD_WIDTHS(X)
#undef X
  TORCH_CHECK(false, "norms_sm90: width ", x.size(1), " has no instantiated forward kernel");
}

void launch_gated_fwd(const at::Tensor &x, const at::Tensor &z, const at::Tensor &w,
                      const at::Tensor &out, const at::Tensor &rstd, double eps, int mode) {
  // x [M, N] (row stride free), z [T, hv, N] (token and head strides free).
  Lanes l = gated_lanes(x.size(1));
  GatedArgs a{bf16_ptr(x), bf16_ptr(z),          x.stride(0), z.stride(0), z.stride(1),
              w.defined() ? w.data_ptr() : nullptr, bf16_mut(out), rstd.defined() ? rstd.data_ptr<float>() : nullptr,
              x.size(0),   int(z.size(1)),       float(eps),
              aligned16(z)};
  TORCH_CHECK(x.size(0) < (int64_t(1) << 31), "norms_sm90: gated norm takes fewer than 2^31 rows");
  {
    int s = 0;
    while ((int64_t(1) << s) < a.hv)
      ++s;
    a.hv_shift = 31 + s;
    a.hv_mul = ((uint64_t(1) << (31 + s)) + uint64_t(a.hv) - 1) / uint64_t(a.hv);
  }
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
  TORCH_CHECK(false, "norms_sm90: width ", x.size(1), " has no instantiated gated kernel");
}

} // namespace norms_sm90
