#pragma once

// IsoExec MXFP8 activation quantizer bindings (see include/deep_gemm/impls/sm100_mx_quant.cuh). Derived from the GLM
// FP8 quantizer binding (IsoExec-FL `pr/glm53-fp8-kernels` 7d21f9b0, `glm_fp8_quantize`); not derived from an
// upstream file.

#include <pybind11/pybind11.h>
#include <torch/python.h>

#include "../jit_kernels/impls/sm100_mx_quant.hpp"

namespace deep_gemm::mx_quant {

// Packed UE8M0 scales [rows, ceil(K / 128)] of 32-channel groups: MN-major, row stride 1, whole aligned columns
// allocated (the quantizer writes every word of the rows; padding rows stay unwritten)
static torch::Tensor packed_scales(const int64_t& rows, const int64_t& k, const torch::Device& device) {
    const int64_t aligned = align<int64_t>(rows, 4), packs = ceil_div<int64_t>(k, 128);
    return torch::empty({aligned * packs}, torch::TensorOptions().dtype(torch::kInt).device(device))
        .as_strided({rows, packs}, {1, aligned});
}

// BF16 rows [M, K] -> (E4M3 codes [M, K], packed scales). rule 0: q_fi; rule 1: q_dg. `out` reuses buffers.
static std::tuple<torch::Tensor, torch::Tensor> mx_quantize(
        const torch::Tensor& x, const int& rule,
        const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& out) {
    DG_HOST_ASSERT(x.dim() == 2 and x.scalar_type() == torch::kBFloat16 and x.is_contiguous());
    DG_HOST_ASSERT(x.size(1) >= 32 and x.size(1) % 32 == 0);
    const int64_t m = x.size(0), k = x.size(1);
    torch::Tensor codes, scales;
    if (out.has_value()) {
        std::tie(codes, scales) = out.value();
        DG_HOST_ASSERT(codes.scalar_type() == torch::kFloat8_e4m3fn and codes.is_contiguous());
        DG_HOST_ASSERT(codes.size(0) == m and codes.size(1) == k);
        DG_HOST_ASSERT(scales.scalar_type() == torch::kInt and scales.dim() == 2 and scales.size(0) == m);
        DG_HOST_ASSERT(scales.size(1) == ceil_div<int64_t>(k, 128) and scales.stride(0) == 1);
        DG_HOST_ASSERT(scales.stride(1) == align<int64_t>(m, 4));
    } else {
        codes = torch::empty({m, k}, torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(x.device()));
        scales = packed_scales(m, k, x.device());
    }
    if (m > 0)
        sm100_mx_quantize_bf16(x, codes, scales, rule);
    return {codes, scales};
}

static void register_apis(pybind11::module_& m) {
    m.def("mx_quantize", &mx_quantize, py::arg("x"), py::arg("rule"), py::arg("out") = std::nullopt);
}

} // namespace deep_gemm::mx_quant
