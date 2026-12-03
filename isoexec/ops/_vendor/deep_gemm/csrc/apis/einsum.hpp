#pragma once

#include <format>
#include <variant>

#include <pybind11/pybind11.h>
#include <torch/python.h>

#include "../utils/exception.hpp"
#include "../utils/layout.hpp"
#include "../utils/compatibility.hpp"
#include "gemm.hpp"

// IsoExec (pruned to BF16): only `bhr,hdr->bhd` on the SM100 BF16 GEMM family is vendored; the other
// expressions and the SM90 / cuBLASLt / bmk_bnk_mn implementations are not part of this copy. `fp8_einsum` is
// vendored for `bhr,hdr->bhd` on SM100 only (the V4.1 attention's FP8 `wo_a`, below)
#include "../jit_kernels/impls/sm100_bf16_gemm.hpp"
// IsoExec (V4.1 FP8 `wo_a`): `fp8_einsum` with `bhr,hdr->bhd` on the SM100 FP8 GEMM family
#include "../jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp"
#include "layout.hpp"

namespace deep_gemm::einsum {

static void bhr_hdr_bhd(const torch::Tensor& A, const torch::Tensor& B, const torch::Tensor& D,
                        const std::optional<torch::Tensor>& C,
                        const std::shared_ptr<EpilogueClass>& epilogue_class) {
    const auto [b , h  , r ] = get_shape<3>(A);
    const auto [h_, d  , r_] = get_shape<3>(B);
    const auto [b_, h__, d_] = get_shape<3>(D);
    DG_HOST_ASSERT(b == b_ and h == h_ and r == r_ and d == d_ and h == h__);

    DG_HOST_ASSERT(A.scalar_type() == torch::kBFloat16 and A.stride(2) == 1);
    DG_HOST_ASSERT(B.scalar_type() == torch::kBFloat16 and B.stride(2) == 1);
    DG_HOST_ASSERT(D.stride(2) == 1);

    // Early return for trivial cases
    if (h == 0 or gemm::early_return(b, d, r, D, C))
        return;

    const auto resolved_epilogue_class = resolve_epilogue_class(epilogue_class, C, D);

    // Dispatch implementation (IsoExec: SM100 DeepGEMM kernel only; no cuBLASLt or SM90 dispatch)
    const auto arch_major = jit->device.get_arch_major();
    if (arch_major == 10) {
        sm100_bf16_bhr_hdr_bhd(A, B, C, D, b, h, r, d, "nk", resolved_epilogue_class);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }
}

static void einsum(const std::string& expr,
                   const torch::Tensor& a,
                   const torch::Tensor& b,
                   const torch::Tensor& d,
                   const std::optional<torch::Tensor>& c,
                   const std::shared_ptr<EpilogueClass>& epilogue_class) {
    DG_HOST_ASSERT(a.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(b.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16 or d.scalar_type() == torch::kFloat);
    if (c.has_value()) {
        DG_HOST_ASSERT(d.scalar_type() == c->scalar_type());
    }

    // Some hardcoded Einstein sum kernels
    // TODO: support any expression
    // TODO: canonicalize expression
    if (expr == "bhr,hdr->bhd") {
        bhr_hdr_bhd(a, b, d, c, epilogue_class);
    } else {
        DG_HOST_UNREACHABLE(std::format("Unsupported einsum expression: {}", expr));
    }
}

// IsoExec (V4.1 FP8 `wo_a`): upstream's `fp8_bmm` / `fp8_einsum`, SM100 branch and `bhr,hdr->bhd` only, with the
// FP8 output pair of DeepGEMM 2.8.1 (vllm-project/DeepGEMM 82ca617): `FP8QuantizationEpilogue` (2.8.1's
// `QuantizeToFP8`) and `use_128x4_sfd_layout`
// The D output is either a plain BF16/FP32 tensor, or an FP8 `(d, sfd)` pair
// quantized with dynamic per-32 packed UE8M0 SFs
static void fp8_bmm(const torch::Tensor& a, const torch::Tensor& sfa,
                    const torch::Tensor& b, const torch::Tensor& sfb,
                    const std::variant<torch::Tensor, std::pair<torch::Tensor, torch::Tensor>>& d,
                    const std::optional<torch::Tensor>& c,
                    std::optional<std::tuple<int, int, int>> recipe,
                    const std::string& compiled_dims,
                    const std::shared_ptr<EpilogueClass>& epilogue_class,
                    const bool& use_128x4_sfd_layout) {
    // The FP8 output pair and a user `FP8Quantization` are two spellings of the same epilogue
    const auto d_fp8 = std::get_if<std::pair<torch::Tensor, torch::Tensor>>(&d);
    const auto d_tensor = d_fp8 != nullptr ? d_fp8->first : std::get<torch::Tensor>(d);
    auto merged_epilogue_class = epilogue_class;
    std::optional<torch::Tensor> sfd;
    if (d_fp8 != nullptr) {
        DG_HOST_ASSERT(epilogue_class == nullptr and "The FP8 output pair supports no other epilogue");
        sfd = d_fp8->second;
        merged_epilogue_class = std::make_shared<FP8QuantizationEpilogue>(d_fp8->second, use_128x4_sfd_layout);
    } else {
        DG_HOST_ASSERT(not use_128x4_sfd_layout and "The 128x4 SFD layout requires the FP8 output pair");
        sfd = merged_epilogue_class != nullptr ? merged_epilogue_class->output_sfd() : std::nullopt;
    }

    // Shape must be `[B, M, K] @ [B, N, K].T`
    const auto major_a = a.stride(-1) == 1 ? cute::UMMA::Major::K : cute::UMMA::Major::MN;
    const auto major_b = b.stride(-1) == 1 ? cute::UMMA::Major::K : cute::UMMA::Major::MN;
    DG_HOST_ASSERT(a.stride(-1) == 1 or a.stride(-2) == 1);
    DG_HOST_ASSERT(b.stride(-1) == 1 or b.stride(-2) == 1);
    DG_HOST_ASSERT(d_tensor.stride(-1) == 1);

    // Type and shape checks
    const auto [batch_size  , m , k ] = get_shape<3>(a);
    const auto [batch_size_ , n , k_] = get_shape<3>(b);
    const auto [batch_size__, m_, n_] = get_shape<3>(d_tensor);
    DG_HOST_ASSERT(batch_size == batch_size_ and batch_size == batch_size__);
    DG_HOST_ASSERT(m == m_ and n == n_ and k == k_);
    DG_HOST_ASSERT(a.scalar_type() == torch::kFloat8_e4m3fn);
    DG_HOST_ASSERT(b.scalar_type() == torch::kFloat8_e4m3fn);
    if (sfd.has_value()) {
        // The SF layout matches a per-token cast of D viewed as a 2D `(m, batch_size * n)`
        // matrix, where each row concatenates the `n` columns of all batches. This requires:
        //  - `d.stride(0) == n`: the batches are contiguous along the columns of the view
        //  - `n % 128 == 0`: each batch is quantized independently, so neither an SF group
        //    nor a packed 4-SF word may cross a batch boundary
        DG_HOST_ASSERT(jit->device.get_arch_major() == 10);
        DG_HOST_ASSERT(d_tensor.stride(0) == n and n % 128 == 0);
        if (use_128x4_sfd_layout) {
            // The 128x4 tiled layout: rows past `m` in the last tile are left unwritten
            DG_HOST_ASSERT(sfd->scalar_type() == torch::kInt and sfd->is_contiguous());
            DG_HOST_ASSERT(sfd->size(0) == ceil_div(m, 128) and sfd->size(1) == batch_size * n / 128 and sfd->size(2) == 128);
        } else {
            check_sf_layout(sfd.value(), m, batch_size * n, 1, 32, std::nullopt, true, false, torch::kInt);
        }
    }

    // Early return for trivial cases
    if (batch_size == 0 or gemm::early_return(m, n, k, d_tensor, c, sfd))
        return;

    // Transform scaling factors
    const auto [transformed_sfa, transformed_sfb, gran_k_a, gran_k_b] = layout::transform_sf_pair_into_required_layout(
        sfa, sfb, m, n, k, recipe, std::nullopt, std::nullopt, batch_size, batch_size, false);

    // Dispatch implementation (IsoExec: SM100 only; the SM90 branch is not vendored)
    const auto arch_major = jit->device.get_arch_major();
    if (arch_major == 10) {
        sm100_fp8_bmm(a, transformed_sfa, b, transformed_sfb, c, d_tensor, batch_size, m, n, k,
                      gran_k_a, gran_k_b, major_a, major_b, compiled_dims,
                      resolve_epilogue_class(merged_epilogue_class, c, d_tensor));
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }
}

static void fp8_einsum(const std::string& expr,
                       const std::pair<torch::Tensor, torch::Tensor>& a,
                       const std::pair<torch::Tensor, torch::Tensor>& b,
                       const std::variant<torch::Tensor, std::pair<torch::Tensor, torch::Tensor>>& d,
                       const std::optional<torch::Tensor>& c,
                       const std::tuple<int, int, int>& recipe,
                       const std::shared_ptr<EpilogueClass>& epilogue_class,
                       const bool& use_128x4_sfd_layout) {
    // Some hardcoded Einstein sum kernels
    // NOTES: only `bhr,hdr->bhd` accepts an FP8 `(d, sfd)` output pair (IsoExec: the only vendored expression)
    if (expr == "bhr,hdr->bhd") {
        // Permute dims to satisfy the order of (batch_size, m, n, k)
        // (batch_size, m, n, k): (h, b, d, r)
        // NOTES: the FP8 output SF columns are flattened over D's last two dims (matching a
        //        per-token cast of `d.flatten(1, 2)`), so the SF layout is invariant under
        //        the `(b, h)` permute of the data dims
        const auto perm_a = a.first.permute({1, 0, 2});
        const auto perm_sfa = a.second.permute({1, 0, 2});
        auto perm_d = d;
        if (const auto d_fp8 = std::get_if<std::pair<torch::Tensor, torch::Tensor>>(&perm_d))
            d_fp8->first = d_fp8->first.permute({1, 0, 2});
        else
            std::get<torch::Tensor>(perm_d) = std::get<torch::Tensor>(perm_d).permute({1, 0, 2});
        const auto perm_c = c.has_value() ? std::make_optional(c.value().permute({1, 0, 2})) : std::nullopt;
        fp8_bmm(perm_a, perm_sfa, b.first, b.second, perm_d, perm_c, recipe, "nk", epilogue_class, use_128x4_sfd_layout);
    } else {
        DG_HOST_UNREACHABLE(std::format("Unsupported einsum expression: {}", expr));
    }
}

static void register_apis(pybind11::module_& m) {
    m.def("einsum", &einsum,
          py::arg("expr"), py::arg("a"), py::arg("b"),
          py::arg("d"), py::arg("c") = std::nullopt,
          py::arg("epilogue") = nullptr);
    // IsoExec (V4.1 FP8 `wo_a`): upstream's binding plus DeepGEMM 2.8.1's `use_128x4_sfd_layout`
    m.def("fp8_einsum", &fp8_einsum,
          py::arg("expr"), py::arg("a"), py::arg("b"),
          py::arg("d"), py::arg("c") = std::nullopt,
          py::arg("recipe") = std::make_tuple(1, 128, 128),
          py::arg("epilogue") = nullptr,
          py::arg("use_128x4_sfd_layout") = false);
}

} // namespace deep_gemm::einsum
