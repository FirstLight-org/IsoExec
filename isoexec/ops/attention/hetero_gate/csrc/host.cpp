// SPDX-License-Identifier: Apache-2.0
// Host entry of the heterogeneous class's attention.gate: out = rn_bf16(x * sigmoid(g)), one launch, no device
// sync (capturable). Operands are bf16 CUDA tensors of one shape; an operand whose rows are dense (every
// dimension after the first laid out contiguously -- the gate as a column block of the packed q|k|v|gate
// projection output is one) is read in place.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace hetero_gate {

bool launch_gate_rows(const __nv_bfloat16 *x, const __nv_bfloat16 *g, __nv_bfloat16 *out, int64_t rows,
                      int64_t cols, int64_t ldx, int64_t ldg, cudaStream_t stream);
void launch_gate(const __nv_bfloat16 *x, const __nv_bfloat16 *g, __nv_bfloat16 *out, int64_t n,
                 cudaStream_t stream);
bool launch_gate_bwd_rows(const __nv_bfloat16 *dy, const __nv_bfloat16 *x, const __nv_bfloat16 *g,
                          __nv_bfloat16 *dx, __nv_bfloat16 *dg, int64_t rows, int64_t cols, int64_t ldy,
                          int64_t ldx, int64_t ldg, cudaStream_t stream);
void launch_gate_bwd(const __nv_bfloat16 *dy, const __nv_bfloat16 *x, const __nv_bfloat16 *g, __nv_bfloat16 *dx,
                     __nv_bfloat16 *dg, int64_t n, cudaStream_t stream);

using at::Tensor;

namespace {

const __nv_bfloat16 *P(const Tensor &t) { return reinterpret_cast<const __nv_bfloat16 *>(t.data_ptr()); }
__nv_bfloat16 *W(Tensor &t) { return reinterpret_cast<__nv_bfloat16 *>(t.data_ptr()); }

// Rows are dense: dims 1.. have contiguous strides, so element (r, c) is at r * stride(0) + c.
bool row_dense(const Tensor &t) {
  if (t.dim() < 2)
    return false;
  int64_t expect = 1;
  for (int64_t d = t.dim() - 1; d >= 1; --d) {
    if (t.size(d) != 1 && t.stride(d) != expect)
      return false;
    expect *= t.size(d);
  }
  return true;
}

void check(const char *who, const Tensor &a, const Tensor &b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.device() == b.device(), who, ": CUDA tensors on one device required");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16, who,
              ": bfloat16 operands required, got ", a.dtype(), "/", b.dtype());
  TORCH_CHECK(a.sizes() == b.sizes(), who, ": operands must have one shape, got ", a.sizes(), " vs ", b.sizes());
}

} // namespace

Tensor sigmoid_gate(const Tensor &x, const Tensor &g) {
  check("hetero_gate.sigmoid_gate", x, g);
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  Tensor out = at::empty(x.sizes(), x.options().memory_format(at::MemoryFormat::Contiguous));
  if (x.numel() == 0)
    return out;
  if (row_dense(x) && row_dense(g)) {
    const int64_t rows = x.size(0), cols = x.numel() / rows;
    if (launch_gate_rows(P(x), P(g), W(out), rows, cols, rows > 1 ? x.stride(0) : cols,
                         rows > 1 ? g.stride(0) : cols, stream))
      return out;
  }
  Tensor xc = x.contiguous(), gc = g.contiguous();
  if (!launch_gate_rows(P(xc), P(gc), W(out), 1, xc.numel(), xc.numel(), xc.numel(), stream))
    launch_gate(P(xc), P(gc), W(out), xc.numel(), stream);
  return out;
}

std::tuple<Tensor, Tensor> sigmoid_gate_bwd(const Tensor &dy, const Tensor &x, const Tensor &g) {
  check("hetero_gate.sigmoid_gate_bwd", x, g);
  check("hetero_gate.sigmoid_gate_bwd", dy, x);
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  auto opts = x.options().memory_format(at::MemoryFormat::Contiguous);
  Tensor dx = at::empty(x.sizes(), opts), dg = at::empty(x.sizes(), opts);
  if (x.numel() == 0)
    return {dx, dg};
  if (row_dense(dy) && row_dense(x) && row_dense(g)) {
    const int64_t rows = x.size(0), cols = x.numel() / rows;
    if (launch_gate_bwd_rows(P(dy), P(x), P(g), W(dx), W(dg), rows, cols, rows > 1 ? dy.stride(0) : cols,
                             rows > 1 ? x.stride(0) : cols, rows > 1 ? g.stride(0) : cols, stream))
      return {dx, dg};
  }
  Tensor dyc = dy.contiguous(), xc = x.contiguous(), gc = g.contiguous();
  const int64_t n = xc.numel();
  if (!launch_gate_bwd_rows(P(dyc), P(xc), P(gc), W(dx), W(dg), 1, n, n, n, n, stream))
    launch_gate_bwd(P(dyc), P(xc), P(gc), W(dx), W(dg), n, stream);
  return {dx, dg};
}

} // namespace hetero_gate

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("RECIPE_VERSION") = 1;
  m.def("sigmoid_gate", &hetero_gate::sigmoid_gate, py::arg("x"), py::arg("g"));
  m.def("sigmoid_gate_bwd", &hetero_gate::sigmoid_gate_bwd, py::arg("dy"), py::arg("x"), py::arg("g"));
}
