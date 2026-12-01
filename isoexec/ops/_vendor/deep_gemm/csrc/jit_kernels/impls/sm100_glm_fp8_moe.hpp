#pragma once

// IsoExec GLM FP8 MoE: JIT host code of impls/sm100_glm_fp8_moe.cuh (see that header).

#include <format>
#include <torch/python.h>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/math.hpp"

namespace deep_gemm {

// Explicitly rounded arithmetic; the flags keep the rest of the translation unit from contracting or relaxing anything
static deep_jit::cuda::CompilerOptions glm_fp8_compiler_options() {
    return deep_jit::cuda::CompilerOptions{
        .fast_math = false,
        .extra_nvcc_flags = {"--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true"}
    };
}

static constexpr int kGlmFp8LayoutThreads = 1024;

static void sm100_glm_fp8_layout(const torch::Tensor& lids, const std::optional<torch::Tensor>& token,
                                 const int& num_groups, const int& alignment, const int& capacity,
                                 const torch::Tensor& layout, const torch::Tensor& source, const torch::Tensor& dest) {
    constexpr uint32_t threads = 256, chunk_size = 4 * threads;
    const uint32_t routes = static_cast<uint32_t>(lids.size(0));
    const uint32_t chunks = ceil_div(routes, chunk_size);
    // At small route counts, one launch costs less than three graph nodes and a workspace.
    if (routes >= 32 * chunk_size) {
        const auto compile_phase = [&](const char* phase) {
            return jit->compile(std::string("sm100_glm_layout_") + phase, std::format(R"(
#include <deep_gemm/impls/sm100_glm_fp8_moe.cuh>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::glm_fp8::glm_layout_{}<{}>);
}};
)", phase, threads), glm_fp8_compiler_options());
        };
        const auto count = compile_phase("count");
        const auto prefix = compile_phase("prefix");
        const auto scatter = compile_phase("scatter");
        const auto offsets = torch::empty({static_cast<int64_t>(chunks), num_groups}, layout.options());
        const uint32_t groups = num_groups;
        const int smem = num_groups * static_cast<int>(sizeof(uint32_t));
        jit->launch(count, {.num_smem_bytes = smem, .grid_dim = dim3(chunks), .block_dim = dim3(threads)},
                    lids.data_ptr(), routes, groups, static_cast<uint32_t>(capacity), source.data_ptr(), offsets.data_ptr());
        jit->launch(prefix, {.num_smem_bytes = smem, .grid_dim = dim3(1), .block_dim = dim3(threads)},
                    chunks, groups, static_cast<uint32_t>(alignment), offsets.data_ptr(), layout.data_ptr());
        jit->launch(scatter, {.num_smem_bytes = smem, .grid_dim = dim3(chunks), .block_dim = dim3(threads)},
                    lids.data_ptr(), token.has_value() ? token->data_ptr() : nullptr, routes, groups, offsets.data_ptr(),
                    source.data_ptr(), dest.data_ptr());
        return;
    }
    const auto kernel = jit->compile("sm100_glm_fp8_layout", std::format(R"(
#include <deep_gemm/impls/sm100_glm_fp8_moe.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::glm_fp8::glm_fp8_layout<{}>);
}};
)", kGlmFp8LayoutThreads), glm_fp8_compiler_options());
    jit->launch(kernel, {
            .num_smem_bytes = 3 * num_groups * static_cast<int>(sizeof(uint32_t)),
            .grid_dim = dim3(1, 1, 1),
            .block_dim = dim3(kGlmFp8LayoutThreads, 1, 1),
        },
        lids.data_ptr(), token.has_value() ? token->data_ptr() : nullptr,
        static_cast<uint32_t>(lids.size(0)), static_cast<uint32_t>(num_groups),
        static_cast<uint32_t>(alignment), static_cast<uint32_t>(capacity),
        layout.data_ptr(), source.data_ptr(), dest.data_ptr());
}

static void sm100_glm_fp8_quantize(const torch::Tensor& x, const std::optional<torch::Tensor>& rows,
                                   const torch::Tensor& codes, const torch::Tensor& scales) {
    const auto kernel = jit->compile("sm100_glm_fp8_quantize", std::format(R"(
#include <deep_gemm/impls/sm100_glm_fp8_moe.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::glm_fp8::glm_fp8_quantize<{}>);
}};
)", x.size(1)), glm_fp8_compiler_options());
    jit->launch(kernel, {
            .num_smem_bytes = 0,
            .grid_dim = dim3(static_cast<unsigned>(codes.size(0)), 1, 1),
            .block_dim = dim3(128, 1, 1),
        },
        x.data_ptr(), rows.has_value() ? rows->data_ptr() : nullptr, codes.data_ptr(), scales.data_ptr(),
        static_cast<uint64_t>(scales.stride(1)));
}

static void sm100_glm_fp8_swiglu_quantize(const torch::Tensor& gu, const torch::Tensor& codes, const torch::Tensor& scales) {
    const auto kernel = jit->compile("sm100_glm_fp8_swiglu_quantize", std::format(R"(
#include <deep_gemm/impls/sm100_glm_fp8_moe.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::glm_fp8::glm_fp8_swiglu_quantize<{}>);
}};
)", codes.size(1)), glm_fp8_compiler_options());
    jit->launch(kernel, {
            .num_smem_bytes = 0,
            .grid_dim = dim3(static_cast<unsigned>(codes.size(0)), 1, 1),
            .block_dim = dim3(128, 1, 1),
        },
        gu.data_ptr(), codes.data_ptr(), scales.data_ptr(), static_cast<uint64_t>(scales.stride(1)));
}

static void sm100_glm_fp8_combine(const torch::Tensor& roots, const torch::Tensor& rows, const torch::Tensor& weights,
                                  const torch::Tensor& out) {
    const auto kernel = jit->compile("sm100_glm_fp8_combine", std::format(R"(
#include <deep_gemm/impls/sm100_glm_fp8_moe.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::glm_fp8::glm_fp8_combine<{}, {}, {}>);
}};
)", out.size(1), weights.size(1), rows.size(1)), glm_fp8_compiler_options());
    jit->launch(kernel, {
            .num_smem_bytes = 0,
            .grid_dim = dim3(static_cast<unsigned>(out.size(0)), 1, 1),
            .block_dim = dim3(256, 1, 1),
        },
        roots.data_ptr(), rows.data_ptr(), weights.data_ptr(), out.data_ptr());
}

} // namespace deep_gemm
