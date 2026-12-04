// SPDX-License-Identifier: Apache-2.0
// The class's token draw with temperature / top-k / top-p (draw.cu; recipe ops/logprobs/hetero_recipe_draw.py).
#include <torch/extension.h>

void topkp_draw_cuda(const at::Tensor &x, const at::Tensor &req_of_row, const at::Tensor &req_temp,
                     const at::Tensor &req_topk, const at::Tensor &req_topp, const at::Tensor &req_seed,
                     const at::Tensor &row_pos, int64_t nan_col, bool select, at::Tensor out);
at::Tensor mass_probe_cuda(const at::Tensor &y, const at::Tensor &M);
at::Tensor target_probe_cuda(const at::Tensor &p, const at::Tensor &Z);
at::Tensor bucket_probe_cuda(const at::Tensor &like);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("topkp_draw", &topkp_draw_cuda);
  m.def("mass_probe", &mass_probe_cuda);
  m.def("target_probe", &target_probe_cuda);
  m.def("bucket_probe", &bucket_probe_cuda);
}
