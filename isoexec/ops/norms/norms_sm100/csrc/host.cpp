// SPDX-License-Identifier: Apache-2.0
#include "launch.h"
#include "plan.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <optional>
#include <torch/extension.h>

namespace norms_sm100 {
namespace {

using at::Tensor;
using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

void activate(const Tensor &t) {
  CUcontext context;
  TORCH_CHECK(cuCtxGetCurrent(&context) == CUDA_SUCCESS);
  if (!context)
    C10_CUDA_CHECK(cudaSetDevice(t.get_device()));
}

bool aligned(const Tensor &t, int64_t row_stride) {
  return uintptr_t(t.data_ptr()) % 16 == 0 && (row_stride * t.element_size()) % 16 == 0;
}

Tensor rows(const Tensor &t, int64_t n, const char *what) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16, "norms_sm100: ", what,
              " must be a CUDA bfloat16 tensor, got ", t.dtype(), " on ", t.device());
  TORCH_CHECK(t.dim() >= 1 && t.size(-1) == n, "norms_sm100: ", what, " last dim must be ", n);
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
              "norms_sm100: weight must be CUDA bfloat16 or float32");
  TORCH_CHECK(w->numel() == n, "norms_sm100: weight must have ", n, " elements");
  Tensor r = w->reshape({n});
  if (!r.is_contiguous() || uintptr_t(r.data_ptr()) % 16)
    r = r.clone(at::MemoryFormat::Contiguous);
  return r;
}

Tensor gate(const Tensor &z, int64_t n) {
  TORCH_CHECK(z.is_cuda() && z.scalar_type() == at::kBFloat16 && z.dim() == 3 && z.size(2) == n,
              "norms_sm100: gate must be CUDA bfloat16 [T, hv, N]");
  if (z.stride(2) != 1 || uintptr_t(z.data_ptr()) % 4 || (z.stride(0) * 2) % 4 || (z.stride(1) * 2) % 4)
    return z.contiguous();
  return z;
}

Bands override_bands(Lanes l, int64_t rows, int64_t max_bands) {
  int64_t rpi = l.L <= 32 ? 128 / l.L : 1;
  int64_t units = (rows + rpi - 1) / rpi;
  int64_t bands = units < max_bands ? units : max_bands;
  int64_t iters = (units + bands - 1) / bands;
  return {(units + iters - 1) / iters, int(iters)};
}

struct FwdOut {
  Tensor out, h, rstd;
};

FwdOut rms_forward(const Tensor &x, const std::optional<Tensor> &r, const std::optional<Tensor> &w,
                   double eps, int mode) {
  // The RMS kernels have no no-weight instance (launch_rms_fwd takes modes 1..3, each reads w): refuse
  // here, before any launch, as the public rms_norm / add_rms_norm do. (Gated norm has mode 0.)
  TORCH_CHECK(w.has_value() && w->defined(), "norms_sm100: rms norm requires a weight (got None)");
  int64_t n = x.size(-1);
  const c10::cuda::CUDAGuard guard(x.device());
  Tensor x2 = rows(x, n, "x"), r2, w2 = weight(w, n);
  if (r) {
    TORCH_CHECK(r->sizes() == x.sizes(), "norms_sm100: residual shape must match x");
    r2 = rows(*r, n, "residual");
  }
  auto opts = x2.options();
  int64_t m = x2.size(0);
  FwdOut o{at::empty({m, n}, opts), r ? at::empty({m, n}, opts) : Tensor(),
           at::empty({m}, opts.dtype(at::kFloat))};
  if (m)
    launch_rms_fwd(x2, r2, w2, o.h, o.out, o.rstd, eps, mode);
  o.out = o.out.view(x.sizes());
  if (r)
    o.h = o.h.view(x.sizes());
  return o;
}

// ``want_dw`` false (the weight takes no gradient): the band partials are not folded and dw is undefined.
std::pair<Tensor, Tensor> rms_backward(const Tensor &dy, const Tensor &x, const Tensor &rstd,
                                       const Tensor &w, const Tensor &dres, int mode,
                                       int64_t max_bands, bool want_dw = true) {
  // launch_rms_bwd takes modes 1..2, each reads w: refuse a missing weight before any launch.
  TORCH_CHECK(w.defined(), "norms_sm100: rms norm backward requires a weight (got None)");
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
  launch_rms_bwd(dy2, x2, rstd.reshape({m}), w, dr2, dx, dwp, mode, b.bands, b.iters);
  if (w.defined() && want_dw) {
    Tensor folded = at::empty({n}, dwp.options());
    launch_dw_fold(dwp, folded);
    dw = w.scalar_type() == at::kFloat ? folded : folded.to(w.scalar_type());
  }
  return {dx.view(x.sizes()), dw};
}

std::pair<Tensor, Tensor> gated_forward(const Tensor &x, const Tensor &z,
                                        const std::optional<Tensor> &w, double eps, int mode) {
  TORCH_CHECK(x.dim() == 3 && z.sizes() == x.sizes(),
              "norms_sm100: gated norm takes x and z of shape [T, hv, N]");
  int64_t n = x.size(2);
  const c10::cuda::CUDAGuard guard(x.device());
  Tensor x2 = rows(x, n, "x"), z3 = gate(z, n), w2 = weight(w, n);
  int64_t m = x2.size(0);
  Tensor out = at::empty({m, n}, x2.options());
  Tensor rstd = at::empty({m}, x2.options().dtype(at::kFloat));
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
    // GLM's tracked round-before-scale form normalizes with a ones weight that takes no gradient: no dw fold.
    auto [dx, dw] = rms_backward(grads[0], s[0], s[2], s[1], Tensor(), int(ctx->saved_data["mode"].toInt()),
                                 kMaxBands, ctx->needs_input_grad(1));
    return {dx, dw, Tensor(), Tensor()};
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
      std::tie(dtot, dw) =
          rms_backward(dy, s[0], s[2], s[1], dh, int(ctx->saved_data["mode"].toInt()), kMaxBands);
    } else {
      dtot = dh;
    }
    return {dtot, dtot, dw, Tensor(), Tensor()};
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
    GatedGrads g = gated_backward(grads[0], s[0], s[1], s[3], s[2], int(ctx->saved_data["mode"].toInt()), kMaxBands);
    return {g.dx, g.dz, g.dw, Tensor(), Tensor()};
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


Tensor rms_norm(const Tensor &x, const std::optional<Tensor> &w, double eps, bool zero_centered) {
  TORCH_CHECK(w, "norms_sm100.rms_norm requires a weight");
  int64_t mode = zero_centered ? 2 : 1;
  std::optional<Tensor> xo = x;
  if (wants_grad({&xo, &w}))
    return RMSNormFn::apply(x, *w, eps, mode)[0];
  return rms_forward(x, std::nullopt, w, eps, int(mode)).out;
}

std::vector<Tensor> dual_rms_round_scale(const Tensor &left, const Tensor &right, const Tensor &wl,
                                          const Tensor &wr, double eps, bool save) {
  TORCH_CHECK(left.dim() == 2 && right.dim() == 2 && left.size(0) == right.size(0),
              "dual RMS expects two matrices with the same number of rows");
  TORCH_CHECK(left.is_cuda() && right.device() == left.device() && wl.device() == left.device() &&
              wr.device() == left.device(), "dual RMS tensors must be on the same CUDA device");
  const c10::cuda::CUDAGuard guard(left.device());
  const Tensor inputs[2] = {left, right}, weights[2] = {wl, wr};
  Tensor x[2], w[2], y[2], unit[2], rstd[2];
  for (int i = 0; i < 2; ++i) {
    const int64_t n = inputs[i].size(1);
    TORCH_CHECK(n > 0 && weights[i].dim() == 1 && weights[i].scalar_type() == at::kBFloat16,
                "dual RMS expects nonempty feature dimensions and one BF16 weight vector per operand");
    x[i] = rows(inputs[i], n, "x");
    w[i] = weight(weights[i], n);
    y[i] = at::empty(inputs[i].sizes(), inputs[i].options());
    if (save) {
      unit[i] = at::empty_like(y[i]);
      rstd[i] = at::empty({inputs[i].size(0)}, inputs[i].options().dtype(at::kFloat));
    }
  }
  if (left.size(0)) launch_dual_rms(x, w, y, unit, rstd, eps, save);
  if (save) return {y[0],y[1],unit[0],unit[1],rstd[0],rstd[1]};
  return {y[0],y[1]};
}

Tensor rms_norm_round_scale(const Tensor &x, const Tensor &w, double eps) {
  TORCH_CHECK(w.scalar_type() == at::kBFloat16, "norms_sm100.rms_norm_round_scale: bf16 weight");
  TORCH_CHECK(!(at::GradMode::is_enabled() && (x.requires_grad() || w.requires_grad())),
              "norms_sm100.rms_norm_round_scale is forward-only");
  return rms_forward(x, std::nullopt, std::optional<Tensor>(w), eps, 3).out;
}

std::tuple<Tensor, Tensor> add_rms_norm(const Tensor &x, const Tensor &residual,
                                        const std::optional<Tensor> &w, double eps,
                                        bool zero_centered) {
  TORCH_CHECK(w, "norms_sm100.add_rms_norm requires a weight");
  int64_t mode = zero_centered ? 2 : 1;
  std::optional<Tensor> xo = x, ro = residual;
  if (wants_grad({&xo, &ro, &w})) {
    auto o = AddRMSNormFn::apply(x, residual, *w, eps, mode);
    return {o[0], o[1]};
  }
  FwdOut o = rms_forward(x, residual, w, eps, int(mode));
  return {o.out, o.h};
}

Tensor gated_rms_norm(const Tensor &x, const Tensor &z, const std::optional<Tensor> &w, double eps,
                      bool zero_centered) {
  int64_t mode = !w ? 0 : zero_centered ? 2 : 1;
  std::optional<Tensor> xo = x, zo = z;
  if (wants_grad({&xo, &zo, &w}))
    return GatedNormFn::apply(x, z, opt(w), eps, mode)[0];
  return gated_forward(x, z, w, eps, int(mode)).first;
}


std::tuple<Tensor, Tensor, Tensor> raw_rms_fwd(const Tensor &x, const std::optional<Tensor> &r,
                                               const std::optional<Tensor> &w, double eps,
                                               bool zero_centered) {
  FwdOut o = rms_forward(x, r, w, eps, zero_centered ? 2 : 1);
  return {o.out, o.h, o.rstd};
}

std::tuple<Tensor, Tensor> raw_rms_bwd(const Tensor &dy, const Tensor &x, const Tensor &rstd,
                                       const std::optional<Tensor> &w,
                                       const std::optional<Tensor> &dres, bool zero_centered,
                                       int64_t max_bands) {
  auto [dx, dw] = rms_backward(dy, x, rstd, weight(w, x.size(-1)), opt(dres), zero_centered ? 2 : 1,
                               max_bands);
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
  Lanes f = fwd_lanes_active(n), b = bwd_lanes(n);
  return {f.L, f.K, b.L, b.K};
}

std::tuple<int, int, int, int> active_recipe(int64_t n) {
  Lanes f = fwd_lanes_active(n);
  return {fwd_recipe(n), f.L, f.K, 8 * f.K};
}

int recipe_default(int64_t n) { return fwd_recipe_default(n); }

std::tuple<int, int, int, int64_t, int, int, int, int, int> plan(int64_t n, int64_t rows) {
  FwdPlan f = fwd_plan(fwd_lanes_active(n), rows);
  Bands b = bwd_bands(bwd_lanes(n), rows, n, false);
  FoldPlan fo = fold_plan(b.bands, n);
  return {f.threads, f.var, bwd_var(bwd_lanes(n), rows), b.bands, b.iters,
          fo.threads, fo.cpt, fo.unroll, fo.mode};
}

} // namespace norms_sm100

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace norms_sm100;
  m.attr("RECIPE_VERSION") = 1;             // v1, the forward/backward recipe this package shipped
  m.attr("RECIPE_VERSIONS") = py::make_tuple(1, 2); // both declared forward recipes (plan.h)
  m.def("rms_norm", &rms_norm, py::arg("x"), py::arg("weight"), py::arg("eps"), py::arg("zero_centered"));
  m.def("dual_rms_round_scale", &dual_rms_round_scale);
  m.def("rms_norm_round_scale", &rms_norm_round_scale, py::arg("x"), py::arg("weight"), py::arg("eps"));
  m.def("add_rms_norm", &add_rms_norm, py::arg("x"), py::arg("residual"), py::arg("weight"), py::arg("eps"),
        py::arg("zero_centered"));
  m.def("gated_rms_norm", &gated_rms_norm, py::arg("x"), py::arg("z"), py::arg("weight"), py::arg("eps"),
        py::arg("zero_centered"));
  m.def("raw_rms_fwd", &raw_rms_fwd);
  m.def("raw_rms_bwd", &raw_rms_bwd);
  m.def("raw_gated_fwd", &raw_gated_fwd);
  m.def("raw_gated_bwd", &raw_gated_bwd);
  m.def("recipe", &recipe);
  m.def("active_recipe", &active_recipe, py::arg("n"));
  m.def("recipe_default", &recipe_default, py::arg("n"));
  m.def("fwd_supported", &fwd_supported);
  m.def("plan", &plan, py::arg("n"), py::arg("rows"));
}
