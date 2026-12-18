// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>

namespace moe100 {
void score_cuda(const at::Tensor &, const at::Tensor &, at::Tensor);
void mechanics_cuda(const at::Tensor &, const c10::optional<at::Tensor> &, at::Tensor,
                    at::Tensor, double);
void plan_cuda(const at::Tensor &, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
               at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t);
void tiles_cuda(const at::Tensor &, at::Tensor, at::Tensor, int64_t, int64_t);
void gather_cuda(const at::Tensor &, const at::Tensor &, const at::Tensor &, at::Tensor,
                 at::Tensor, int64_t);
void activation_cuda(const at::Tensor &, const at::Tensor &, at::Tensor);
void combine_cuda(const at::Tensor &, const at::Tensor &, at::Tensor);
void combine_lowbit_cuda(const at::Tensor &, const at::Tensor &, const at::Tensor &,
                         const at::Tensor &, const at::Tensor &, at::Tensor);
void fc1_glu_cuda(const at::Tensor &, const at::Tensor &, const at::Tensor &,
                  const at::Tensor &, const at::Tensor &, at::Tensor);
at::Tensor projection_maps_cuda(const std::vector<at::Tensor> &, int64_t);
void segmented_linear_cuda(const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
                           at::Tensor, int64_t, int64_t, int64_t, bool);
void fc1_cuda(const at::Tensor &, const at::Tensor &, const at::Tensor &,
              const at::Tensor &, at::Tensor);
void fc2_cuda(const at::Tensor &, const at::Tensor &, const at::Tensor &,
              const at::Tensor &, at::Tensor, int64_t);
} // namespace moe100

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("score", &moe100::score_cuda);
  m.def("mechanics", &moe100::mechanics_cuda);
  m.def("plan", &moe100::plan_cuda);
  m.def("tiles", &moe100::tiles_cuda);
  m.def("gather", &moe100::gather_cuda);
  m.def("activation", &moe100::activation_cuda);
  m.def("combine", &moe100::combine_cuda);
  m.def("combine_lowbit", &moe100::combine_lowbit_cuda);
  m.def("fc1_glu", &moe100::fc1_glu_cuda);
  namespace py = pybind11;
  m.def("projection_maps", &moe100::projection_maps_cuda, py::arg("weights"), py::arg("tile_width") = 64);
  m.def("segmented_linear", &moe100::segmented_linear_cuda, py::arg("x"), py::arg("maps"), py::arg("tiles"),
        py::arg("total"), py::arg("out"), py::arg("segments"), py::arg("projection_width"), py::arg("token_tile") = 0,
        py::arg("clamped_gu") = false);
  m.def("fc1", &moe100::fc1_cuda);
  m.def("fc2", &moe100::fc2_cuda);
}
