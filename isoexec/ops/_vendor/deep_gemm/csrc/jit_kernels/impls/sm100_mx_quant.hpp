#pragma once

// IsoExec MXFP8 activation quantizer: JIT host code of impls/sm100_mx_quant.cuh; not derived from an upstream file.

#include <format>
#include <torch/python.h>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/math.hpp"

namespace deep_gemm {

// Explicitly rounded arithmetic: no contraction or relaxed math anywhere in the translation unit
static deep_jit::cuda::CompilerOptions mx_quant_compiler_options() {
    return deep_jit::cuda::CompilerOptions{
        .fast_math = false,
        .extra_nvcc_flags = {"--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true"}
    };
}

static void sm100_mx_quantize_bf16(const torch::Tensor& x, const torch::Tensor& codes, const torch::Tensor& scales,
                                   const int& rule) {
    DG_HOST_ASSERT(rule == 0 or rule == 1);
    // Rows per warp change ownership only, never bytes
    const int64_t rows = codes.size(0);
    const int rows_per_warp = rows >= 2048 ? 4 : 1;
    const auto kernel = jit->compile("sm100_mx_quantize_bf16", std::format(R"(
#include <deep_gemm/impls/sm100_mx_quant.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::mx_quant::mx_quantize_bf16<{}, {}, {}>);
}};
)", x.size(1), rule, rows_per_warp), mx_quant_compiler_options());
    const int64_t blocks = ceil_div<int64_t>(rows, 8 * rows_per_warp) * ceil_div<int64_t>(x.size(1), 256);
    jit->launch(kernel, {
            .num_smem_bytes = 0,
            .grid_dim = dim3(static_cast<unsigned>(blocks), 1, 1),
            .block_dim = dim3(256, 1, 1),
        },
        x.data_ptr(), codes.data_ptr(), scales.data_ptr(), static_cast<uint32_t>(rows),
        static_cast<uint64_t>(scales.stride(1)));
}

} // namespace deep_gemm
