// SPDX-License-Identifier: Apache-2.0
// The engine token gather / trainer sampled-path extension (logprobs_sm90/_rows_extension.py; kernels in rows.cu).
#include <torch/extension.h>

#include <vector>

at::Tensor token_rows_cuda(const at::Tensor &x, const at::Tensor &ids, const c10::optional<at::Tensor> &temperature);
std::vector<at::Tensor> sampled_local_cuda(const at::Tensor &x, const at::Tensor &t, int64_t leaves_local,
                                           int64_t vocab_start);
std::vector<at::Tensor> sampled_merge_cuda(const at::Tensor &gathered, int64_t world, const at::Tensor &valid,
                                           const at::Tensor &raw);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("token_rows", &token_rows_cuda);
  m.def("sampled_local", &sampled_local_cuda);
  m.def("sampled_merge", &sampled_merge_cuda);
}
