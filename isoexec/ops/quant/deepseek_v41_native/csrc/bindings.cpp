// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>

namespace v41_quant {
void derive_cuda(const std::vector<at::Tensor> &masters, const std::vector<at::Tensor> &scales,
                 const std::vector<at::Tensor> &outs, int64_t kind, bool native_sign, bool values);
}  // namespace v41_quant

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("derive", &v41_quant::derive_cuda); }
