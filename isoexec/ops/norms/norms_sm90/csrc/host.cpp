// SPDX-License-Identifier: Apache-2.0
// Host entry points: argument normalization, allocation, C++ autograd, pybind.
//
// Every public call is one C++ call from Python: no Python-side checks, no Python autograd.Function.
// Nothing here synchronizes with the device, so all entry points are CUDA-graph capturable.
#include "launch.h"
#include "plan.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <optional>
#include <torch/extension.h>

namespace norms_sm90 {
namespace {

using at::Tensor;
using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

void activate(const Tensor &t) {
  // Autograd may call backward on a fresh host thread; make sure a context is current.
  CUcontext context;
  TORCH_CHECK(cuCtxGetCurrent(&context) == CUDA_SUCCESS);
  if (!context)
    C10_CUDA_CHECK(cudaSetDevice(t.get_device()));
}

bool aligned(const Tensor &t, int64_t row_stride) {
  return uintptr_t(t.data_ptr()) % 16 == 0 && (row_stride * t.element_size()) % 16 == 0;
}

// [..., N] -> [M, N] with unit column stride and 16-byte-aligned rows (copies only if needed).
Tensor rows(const Tensor &t, int64_t n, const char *what) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16, "norms_sm90: ", what,
              " must be a CUDA bfloat16 tensor, got ", t.dtype(), " on ", t.device());
  TORCH_CHECK(t.dim() >= 1 && t.size(-1) == n, "norms_sm90: ", what, " last dim must be ", n);
  Tensor r = t.dim() == 2 ? t : t.reshape({-1, n});
  if (r.size(0) > 1 || r.dim() != 2) {
    if (r.stride(1) != 1 || !aligned(r, r.stride(0)))
      r = r.contiguous();
  } else if (r.stride(1) != 1 || uintptr_t(r.data_ptr()) % 16) {
    r = r.contiguous();
  }
  if (!aligned(r, r.size(0) > 1 ? r.stride(0) : n))
    r = r.clone(at::MemoryFormat::Contiguous);
  return r;
}

Tensor weight(const std::optional<Tensor> &w, int64_t n) {
  if (!w)
    return Tensor();
  TORCH_CHECK(w->is_cuda() && (w->scalar_type() == at::kBFloat16 || w->scalar_type() == at::kFloat),
              "norms_sm90: weight must be CUDA bfloat16 or float32");
  TORCH_CHECK(w->numel() == n, "norms_sm90: weight must have ", n, " elements");
  Tensor r = w->reshape({n});
  if (!r.is_contiguous() || uintptr_t(r.data_ptr()) % 16)
    r = r.clone(at::MemoryFormat::Contiguous);
  return r;
}

// z [T, hv, N]: unit feature stride, aligned token/head strides.
Tensor gate(const Tensor &z, int64_t n) {
  TORCH_CHECK(z.is_cuda() && z.scalar_type() == at::kBFloat16 && z.dim() == 3 && z.size(2) == n,
              "norms_sm90: gate must be CUDA bfloat16 [T, hv, N]");
  // 128-bit loads need 16-byte alignment; 32-bit loads need 4. Below that (an odd element offset)
  // the gate is copied.
  // The copy is a fresh allocation: contiguous() would return a contiguous view on an odd element offset
  // unchanged (e.g. buf[1:].view(T, hv, N)), and the kernel's 32-bit loads would fault on it.
  if (z.stride(2) != 1 || uintptr_t(z.data_ptr()) % 4 || (z.stride(0) * 2) % 4 || (z.stride(1) * 2) % 4)
    return z.clone(at::MemoryFormat::Contiguous);
  return z;
}

// Tests/benchmarks: force a band cap (exercises other execution plans of the same backward).
Bands override_bands(Lanes l, int64_t rows, int64_t max_bands) {
  int64_t rpi = l.L <= 32 ? 128 / l.L : 1;
  int64_t units = (rows + rpi - 1) / rpi;
  int64_t bands = units < max_bands ? units : max_bands;
  int64_t iters = (units + bands - 1) / bands;
  return {(units + iters - 1) / iters, int(iters)};
}

// The weight a backward kernel reads: the forward's normalized weight (weight() above), so a strided or
// misaligned w gives the same dx/dw as its contiguous copy. dw comes back in w's own shape.
Tensor bwd_weight(const Tensor &w) { return w.defined() ? weight(w, w.numel()) : Tensor(); }
Tensor as_weight_grad(const Tensor &dw, const Tensor &w) { return dw.defined() ? dw.view(w.sizes()) : dw; }

struct FwdOut {
  Tensor out, h, rstd;
};

// save: also return rstd (the autograd forward); the inference forward neither allocates nor stores it.
FwdOut rms_forward(const Tensor &x, const std::optional<Tensor> &r, const std::optional<Tensor> &w,
                   double eps, int mode, bool save = true) {
  int64_t n = x.size(-1);
  const c10::cuda::CUDAGuard guard(x.device());
  Tensor x2 = rows(x, n, "x"), r2, w2 = weight(w, n);
  if (r) {
    TORCH_CHECK(r->sizes() == x.sizes(), "norms_sm90: residual shape must match x");
    r2 = rows(*r, n, "residual");
  }
  auto opts = x2.options();
  int64_t m = x2.size(0);
  FwdOut o{at::empty({m, n}, opts), r ? at::empty({m, n}, opts) : Tensor(),
           save ? at::empty({m}, opts.dtype(at::kFloat)) : Tensor()};
  if (m)
    launch_rms_fwd(x2, r2, w2, o.h, o.out, o.rstd, eps, mode);
  o.out = o.out.view(x.sizes());
  if (r)
    o.h = o.h.view(x.sizes());
  return o;
}

// Returns (dx, dw) where dx already includes dres.
std::pair<Tensor, Tensor> rms_backward(const Tensor &dy, const Tensor &x, const Tensor &rstd,
                                       const Tensor &w, const Tensor &dres, int mode,
                                       int64_t max_bands, bool dres_after_round = false) {
  int64_t n = x.size(-1);
  const c10::cuda::CUDAGuard guard(x.device());
  activate(x);
  Tensor dyc = dy.scalar_type() == at::kBFloat16 ? dy : dy.to(at::kBFloat16);
  Tensor x2 = rows(x, n, "x"), dy2 = rows(dyc, n, "grad"), dr2;
  if (dres.defined())
    dr2 = rows(dres.scalar_type() == at::kBFloat16 ? dres : dres.to(at::kBFloat16), n, "dres");
  int64_t m = x2.size(0);
  Tensor dx = at::empty({m, n}, x2.options());
  Tensor dw;
  if (!m)
    return {dx.view(x.sizes()), w.defined() ? at::zeros_like(w) : Tensor()};
  Bands b = bwd_bands(bwd_lanes(n), m, n, false);
  if (max_bands > 0)
    b = override_bands(bwd_lanes(n), m, max_bands);
  Tensor dwp = at::empty({b.bands, n}, x2.options().dtype(at::kFloat));
  launch_rms_bwd(dy2, x2, rstd.reshape({m}), w, dr2, dx, dwp, mode, b.bands, b.iters, dres_after_round);
  if (w.defined()) {
    Tensor folded = at::empty({n}, dwp.options());
    launch_dw_fold(dwp, folded);
    dw = w.scalar_type() == at::kFloat ? folded : folded.to(w.scalar_type());
  }
  return {dx.view(x.sizes()), dw};
}

std::pair<Tensor, Tensor> gated_forward(const Tensor &x, const Tensor &z,
                                        const std::optional<Tensor> &w, double eps, int mode,
                                        bool save = true) {
  TORCH_CHECK(x.dim() == 3 && z.sizes() == x.sizes(),
              "norms_sm90: gated norm takes x and z of shape [T, hv, N]");
  int64_t n = x.size(2);
  const c10::cuda::CUDAGuard guard(x.device());
  Tensor x2 = rows(x, n, "x"), z3 = gate(z, n), w2 = weight(w, n);
  int64_t m = x2.size(0);
  Tensor out = at::empty({m, n}, x2.options());
  Tensor rstd = save ? at::empty({m}, x2.options().dtype(at::kFloat)) : Tensor();
  if (m)
    launch_gated_fwd(x2, z3, w2, out, rstd, eps, mode);
  return {out.view({x.size(0), x.size(1) * n}), rstd};
}

struct GatedGrads {
  Tensor dx, dz, dw;
};

GatedGrads gated_backward(const Tensor &dy, const Tensor &x, const Tensor &z, const Tensor &rstd,
                          const Tensor &w, int mode, int64_t max_bands) {
  int64_t n = x.size(2);
  const c10::cuda::CUDAGuard guard(x.device());
  activate(x);
  Tensor x2 = rows(x, n, "x"), z3 = gate(z, n);
  Tensor dyc = dy.scalar_type() == at::kBFloat16 ? dy : dy.to(at::kBFloat16);
  Tensor dy2 = rows(dyc.reshape({-1, n}), n, "grad");
  int64_t m = x2.size(0);
  GatedGrads g{at::empty({m, n}, x2.options()), at::empty({m, n}, x2.options()), Tensor()};
  if (m) {
    Bands b = bwd_bands(bwd_lanes(n), m, n, true);
    if (max_bands > 0)
      b = override_bands(bwd_lanes(n), m, max_bands);
    Tensor dwp = w.defined() ? at::empty({b.bands, n}, x2.options().dtype(at::kFloat)) : Tensor();
    launch_gated_bwd(dy2, x2, z3, rstd.reshape({m}), w, g.dx, g.dz, dwp, mode, b.bands, b.iters);
    if (w.defined()) {
      Tensor folded = at::empty({n}, dwp.options());
      launch_dw_fold(dwp, folded);
      g.dw = w.scalar_type() == at::kFloat ? folded : folded.to(w.scalar_type());
    }
  } else if (w.defined()) {
    g.dw = at::zeros_like(w);
  }
  g.dx = g.dx.view(x.sizes());
  g.dz = g.dz.view(x.sizes());
  return g;
}

constexpr int64_t kMaxBands = 0; // 0: use the measured plan (plan.h)

struct RMSNormFn : public torch::autograd::Function<RMSNormFn> {
  static variable_list forward(AutogradContext *ctx, Tensor x, Tensor w, double eps, int64_t mode) {
    FwdOut o = rms_forward(x, std::nullopt, w, eps, int(mode));
    ctx->save_for_backward({x, w, o.rstd});
    ctx->saved_data["mode"] = mode;
    return {o.out};
  }
  static variable_list backward(AutogradContext *ctx, variable_list grads) {
    auto s = ctx->get_saved_variables();
    if (!grads[0].defined())
      return {Tensor(), Tensor(), Tensor(), Tensor()};
    auto [dx, dw] = rms_backward(grads[0], s[0], s[2], bwd_weight(s[1]), Tensor(),
                                 int(ctx->saved_data["mode"].toInt()), kMaxBands);
    return {dx, as_weight_grad(dw, s[1]), Tensor(), Tensor()};
  }
};

struct AddRMSNormFn : public torch::autograd::Function<AddRMSNormFn> {
  static variable_list forward(AutogradContext *ctx, Tensor x, Tensor r, Tensor w, double eps,
                               int64_t mode) {
    FwdOut o = rms_forward(x, r, w, eps, int(mode));
    ctx->save_for_backward({o.h, w, o.rstd});
    ctx->saved_data["mode"] = mode;
    return {o.out, o.h};
  }
  static variable_list backward(AutogradContext *ctx, variable_list grads) {
    auto s = ctx->get_saved_variables();
    Tensor dy = grads[0], dh = grads[1], dtot, dw;
    if (dy.defined()) {
      std::tie(dtot, dw) = rms_backward(dy, s[0], s[2], bwd_weight(s[1]), dh,
                                        int(ctx->saved_data["mode"].toInt()), kMaxBands);
    } else {
      dtot = dh;
    }
    return {dtot, dtot, as_weight_grad(dw, s[1]), Tensor(), Tensor()};
  }
};

struct GatedNormFn : public torch::autograd::Function<GatedNormFn> {
  static variable_list forward(AutogradContext *ctx, Tensor x, Tensor z, Tensor w, double eps,
                               int64_t mode) {
    auto [out, rstd] = gated_forward(x, z, w.defined() ? std::optional<Tensor>(w) : std::nullopt, eps, int(mode));
    ctx->save_for_backward({x, z, w, rstd});
    ctx->saved_data["mode"] = mode;
    return {out};
  }
  static variable_list backward(AutogradContext *ctx, variable_list grads) {
    auto s = ctx->get_saved_variables();
    if (!grads[0].defined())
      return {Tensor(), Tensor(), Tensor(), Tensor(), Tensor()};
    GatedGrads g = gated_backward(grads[0], s[0], s[1], s[3], bwd_weight(s[2]),
                                  int(ctx->saved_data["mode"].toInt()), kMaxBands);
    return {g.dx, g.dz, as_weight_grad(g.dw, s[2]), Tensor(), Tensor()};
  }
};

bool wants_grad(std::initializer_list<const std::optional<Tensor> *> ts) {
  if (!torch::autograd::GradMode::is_enabled())
    return false;
  for (auto *t : ts)
    if (*t && (*t)->requires_grad())
      return true;
  return false;
}

Tensor opt(const std::optional<Tensor> &t) { return t ? *t : Tensor(); }

} // namespace

// ---- public ops ----------------------------------------------------------------------------------

Tensor rms_norm(const Tensor &x, const std::optional<Tensor> &w, double eps, bool zero_centered) {
  TORCH_CHECK(w, "norms_sm90.rms_norm requires a weight");
  int64_t mode = zero_centered ? 2 : 1;
  std::optional<Tensor> xo = x;
  if (wants_grad({&xo, &w}))
    return RMSNormFn::apply(x, *w, eps, mode)[0];
  return rms_forward(x, std::nullopt, w, eps, int(mode), false).out;
}

std::tuple<Tensor, Tensor> add_rms_norm(const Tensor &x, const Tensor &residual,
                                        const std::optional<Tensor> &w, double eps,
                                        bool zero_centered) {
  TORCH_CHECK(w, "norms_sm90.add_rms_norm requires a weight");
  int64_t mode = zero_centered ? 2 : 1;
  std::optional<Tensor> xo = x, ro = residual;
  if (wants_grad({&xo, &ro, &w})) {
    auto o = AddRMSNormFn::apply(x, residual, *w, eps, mode);
    return {o[0], o[1]};
  }
  FwdOut o = rms_forward(x, residual, w, eps, int(mode), false);
  return {o.out, o.h};
}

Tensor gated_rms_norm(const Tensor &x, const Tensor &z, const std::optional<Tensor> &w, double eps,
                      bool zero_centered) {
  int64_t mode = !w ? 0 : zero_centered ? 2 : 1;
  std::optional<Tensor> xo = x, zo = z;
  if (wants_grad({&xo, &zo, &w}))
    return GatedNormFn::apply(x, z, opt(w), eps, mode)[0];
  return gated_forward(x, z, w, eps, int(mode), false).first;
}

// ---- raw kernels (tests, benchmarks) ------------------------------------------------------------

std::tuple<Tensor, Tensor, Tensor> raw_rms_fwd(const Tensor &x, const std::optional<Tensor> &r,
                                               const std::optional<Tensor> &w, double eps,
                                               bool zero_centered) {
  FwdOut o = rms_forward(x, r, w, eps, zero_centered ? 2 : 1);
  return {o.out, o.h, o.rstd};
}

std::tuple<Tensor, Tensor> raw_rms_bwd(const Tensor &dy, const Tensor &x, const Tensor &rstd,
                                       const std::optional<Tensor> &w,
                                       const std::optional<Tensor> &dres, bool zero_centered,
                                       int64_t max_bands, bool dres_after_round) {
  auto [dx, dw] = rms_backward(dy, x, rstd, weight(w, x.size(-1)), opt(dres), zero_centered ? 2 : 1,
                               max_bands, dres_after_round);
  return {dx, dw};
}

std::tuple<Tensor, Tensor> raw_gated_fwd(const Tensor &x, const Tensor &z,
                                         const std::optional<Tensor> &w, double eps,
                                         bool zero_centered) {
  auto [out, rstd] = gated_forward(x, z, w, eps, !w ? 0 : zero_centered ? 2 : 1);
  return {out, rstd};
}

std::tuple<Tensor, Tensor, Tensor> raw_gated_bwd(const Tensor &dy, const Tensor &x, const Tensor &z,
                                                 const Tensor &rstd, const std::optional<Tensor> &w,
                                                 bool zero_centered, int64_t max_bands) {
  GatedGrads g = gated_backward(dy, x, z, rstd, weight(w, x.size(-1)), !w ? 0 : zero_centered ? 2 : 1,
                                max_bands);
  return {g.dx, g.dz, g.dw};
}

std::tuple<int, int, int, int> recipe(int64_t n) {
  Lanes f = fwd_lanes(n), b = bwd_lanes(n);
  return {f.L * f.A, f.K / f.A, b.L, b.K}; // the fold's lanes L * A and leaves per lane K / A
}

} // namespace norms_sm90

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace norms_sm90;
  m.attr("RECIPE_VERSION") = 2;
  m.attr("GATED_RECIPE_VERSION") = 1;
  m.def("rms_norm", &rms_norm, py::arg("x"), py::arg("weight"), py::arg("eps"), py::arg("zero_centered"));
  m.def("add_rms_norm", &add_rms_norm, py::arg("x"), py::arg("residual"), py::arg("weight"), py::arg("eps"),
        py::arg("zero_centered"));
  m.def("gated_rms_norm", &gated_rms_norm, py::arg("x"), py::arg("z"), py::arg("weight"), py::arg("eps"),
        py::arg("zero_centered"));
  m.def("raw_rms_fwd", &raw_rms_fwd);
  m.def("raw_rms_bwd", &raw_rms_bwd, py::arg("dy"), py::arg("x"), py::arg("rstd"), py::arg("w"), py::arg("dres"),
        py::arg("zero_centered"), py::arg("max_bands"), py::arg("dres_after_round") = false);
  m.def("raw_gated_fwd", &raw_gated_fwd);
  m.def("raw_gated_bwd", &raw_gated_bwd);
  m.def("recipe", &recipe);
  // The recipe's domain (a fold exists). What is BUILT is narrower: ops.RMS_WIDTHS / ops.GATED_WIDTHS, checked
  // against the instantiation tables (tests/test_widths_built_cpu.py) and against this extension's launches
  // (tests/test_widths_built_gpu.py).
  m.def("fwd_supported", &fwd_supported);
  // Execution plan only (tests/benchmarks): 0 measured plan, 1 narrow, 2 wide, 3 staged, 4 quad. Returns the old value.
  m.def("set_gated_rows", [](int v) { int old = gated_rows_override(); gated_rows_override() = v; return old; });
  m.def("set_gated_once", [](int v) { int old = gated_once_override(); gated_once_override() = v; return old; });
  m.def("set_fwd_plan", [](int v) { int old = fwd_plan_override(); fwd_plan_override() = v; return old; });
}
