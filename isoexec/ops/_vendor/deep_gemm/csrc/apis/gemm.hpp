#pragma once

#include "../utils/compatibility.hpp"

// IsoExec (pruned to BF16): only the SM100 BF16 GEMM family is vendored; the FP8/FP4, SM90 and cuBLASLt
// implementations and their bindings are not part of this copy (see PROVENANCE.md, "Pruned to BF16").
#include "../jit_kernels/impls/sm100_bf16_gemm.hpp"
#include "../jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp"

namespace deep_gemm::gemm {

static bool early_return(const int& m, const int &n, const int& k,
                         const torch::Tensor& d, const std::optional<torch::Tensor>& c,
                         const std::optional<torch::Tensor>& sfd = std::nullopt) {
    // Do nothing if the problem is empty
    if (m == 0 or n == 0)
        return true;

    // Checks
    // NOTES: quantized D never accumulates
    DG_HOST_ASSERT(not sfd.has_value() or not c.has_value());
    const bool is_cd_same = c.has_value() and c->data_ptr() == d.data_ptr();
    if (is_cd_same)
        DG_HOST_ASSERT(c->sizes() == d.sizes() and c->strides() == d.strides());
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16 or d.scalar_type() == torch::kFloat or
                   d.scalar_type() == torch::kFloat8_e4m3fn);
    // NOTES: an FP8 D must come with SFD, and vice versa; kernels without SFD support must not receive FP8 D
    DG_HOST_ASSERT((d.scalar_type() == torch::kFloat8_e4m3fn) == sfd.has_value());
    if (c.has_value()) {
        check_major_type_cd(c.value());
        DG_HOST_ASSERT(d.scalar_type() == c.value().scalar_type());
    }

    // No accumulation
    if (k == 0) {
        if (not is_cd_same)
            c.has_value() ? d.copy_(c.value()) : d.zero_();
        // A zero D dequantizes to zero regardless of the SF content
        if (sfd.has_value())
            sfd->zero_();
        return true;
    }

    // With accumulation, do copy before GEMM (assuming the GEMM kernel does not support different C/D)
    if (c.has_value() and not is_cd_same)
        d.copy_(c.value());
    return false;
}

static void bf16_gemm_nt(const torch::Tensor& a,
                         const torch::Tensor& b,
                         const torch::Tensor& d,
                         const std::optional<torch::Tensor>& c,
                         const std::string& compiled_dims,
                         const std::optional<float>& alpha,
                         const std::shared_ptr<EpilogueClass>& epilogue_class) {
    // Shape must be `[M, K] @ [N, K].T`
    const auto major_a = get_major_type_ab(a);
    const auto major_b = get_major_type_ab(b);

    // C/D must be N-major
    check_major_type_cd(d);

    // Type and shape checks
    const auto [m , k ] = get_shape<2>(a);
    const auto [n , k_] = get_shape<2>(b);
    const auto [m_, n_] = get_shape<2>(d);
    DG_HOST_ASSERT(m == m_ and n == n_ and k == k_);
    DG_HOST_ASSERT(a.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(b.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16 or d.scalar_type() == torch::kFloat);

    // Early return for trivial cases
    if (early_return(m, n, k, d, c))
        return;

    const auto resolved_epilogue_class = resolve_epilogue_class(epilogue_class, c, d, alpha);

    // IsoExec (pruned to BF16): SM100 DeepGEMM kernel only; the cuBLASLt (non-deterministic mode) and SM90
    // dispatches are not vendored
    const auto arch_major = jit->device.get_arch_major();
    if (arch_major == 10) {
        sm100_bf16_gemm(a, b, c, d, m, n, k, major_a, major_b, compiled_dims, resolved_epilogue_class);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }
}

// IsoExec leaf tree: ``d = tree_L(a[:, l*K/L:(l+1)*K/L] @ b[:, l*K/L:(l+1)*K/L].T)``, each leaf ONE ascending chain from
// a non-accumulating first UMMA (FP32 accumulator), the leaves folded by the balanced adjacent-pair tree in the
// epilogue, one rounding of the root (BF16 RNE) or the FP32 root. K-major A and B, SM100, deterministic mode.
static void bf16_gemm_nt_leaves(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                                const int& num_leaves) {
    const auto major_a = get_major_type_ab(a);
    const auto major_b = get_major_type_ab(b);
    check_major_type_cd(d);
    const auto [m , k ] = get_shape<2>(a);
    const auto [n , k_] = get_shape<2>(b);
    const auto [m_, n_] = get_shape<2>(d);
    DG_HOST_ASSERT(m == m_ and n == n_ and k == k_);
    DG_HOST_ASSERT(a.scalar_type() == torch::kBFloat16 and b.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16 or d.scalar_type() == torch::kFloat);
    DG_HOST_ASSERT(major_a == cute::UMMA::Major::K and major_b == cute::UMMA::Major::K);
    DG_HOST_ASSERT(num_leaves >= 1 and num_leaves <= 8 and (num_leaves & (num_leaves - 1)) == 0);
    DG_HOST_ASSERT(k % num_leaves == 0 and (k / num_leaves) % 64 == 0);
    DG_HOST_ASSERT(heuristics_runtime->get_deterministic_algorithms());
    DG_HOST_ASSERT(jit->device.get_arch_major() == 10);
    if (early_return(m, n, k, d, std::nullopt))
        return;
    const auto epilogue_class = resolve_epilogue_class(nullptr, std::nullopt, d, std::nullopt);
    sm100_bf16_gemm(a, b, std::nullopt, d, m, n, k, major_a, major_b, "nk", epilogue_class, num_leaves);
}

static int check_k_grouped_args(const std::optional<std::vector<int>>& ks_cpu,
                                const torch::Tensor& grouped_layout,
                                const int& num_groups,
                                const bool& use_psum_layout,
                                const int& k_alignment,
                                const int& sum_k_if_ks_cpu_missing = 0) {
    DG_HOST_ASSERT(grouped_layout.is_contiguous());
    DG_HOST_ASSERT(grouped_layout.scalar_type() == torch::kInt);
    DG_HOST_ASSERT(static_cast<int>(grouped_layout.numel()) == num_groups);

    if (ks_cpu.has_value() and not ks_cpu.value().empty()) {
        DG_HOST_ASSERT(static_cast<int>(ks_cpu.value().size()) == num_groups);
        int sum_k = 0;
        for (const auto k: ks_cpu.value()) {
            DG_HOST_ASSERT(k % k_alignment == 0);
            sum_k += k;
        }
        return sum_k;
    }
    DG_HOST_ASSERT(use_psum_layout);
    return sum_k_if_ks_cpu_missing;
}

// IsoExec: the upstream SM100 BF16 grouped GEMMs (m-grouped contiguous NT / NN, k-grouped TN contiguous) for the
// MoE trainer (forward, dgrad, wgrad on device-resident group layouts; the k-grouped form with the psum layout reads
// no host counts). Upstream code, SM90 branches removed.
static void m_grouped_bf16_gemm_nt_contiguous(const torch::Tensor& a, const torch::Tensor& b,
                                              const torch::Tensor& d, const torch::Tensor& grouped_layout,
                                              const std::string& compiled_dims,
                                              const bool& use_psum_layout,
                                              const bool& ensure_zero_padding,
                                              const std::optional<int>& expected_m_for_psum_layout,
                                              const std::shared_ptr<EpilogueClass>& epilogue_class) {
    // Shape must be `[M, K] @ [G, N, K].mT`
    const auto major_a = get_major_type_ab(a);
    const auto major_b = get_major_type_ab(b);
    DG_HOST_ASSERT(major_a == cute::UMMA::Major::K);
    DG_HOST_ASSERT(grouped_layout.is_contiguous());

    // Type and shape checks
    const auto [m, k] = get_shape<2>(a);
    const auto [num_groups, n, k_] = get_shape<3>(b);
    const auto [m_, n_] = get_shape<2>(d);
    DG_HOST_ASSERT(m == m_ and n == n_ and k == k_);
    DG_HOST_ASSERT(n > 0 and k > 0 and num_groups > 0);
    DG_HOST_ASSERT(a.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(b.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(grouped_layout.scalar_type() == torch::kInt);

    // Layout checks
    if (use_psum_layout) {
        const auto [num_groups_] = get_shape<1>(grouped_layout);
        DG_HOST_ASSERT(num_groups == num_groups_);
    } else {
        const auto [m__] = get_shape<1>(grouped_layout);
        DG_HOST_ASSERT(m == m__);
        DG_HOST_ASSERT(not expected_m_for_psum_layout.has_value());
    }

    // D must be N-major
    check_major_type_cd(d);

    // Do nothing if empty
    if (m == 0)
        return;

    // Dispatch implementation
    const auto arch_major = jit->device.get_arch_major();
    if (arch_major == 10) {
        sm100_m_grouped_bf16_gemm_contiguous(a, b, d, grouped_layout,
                                             num_groups, m, n, k, major_a, major_b, compiled_dims,
                                             use_psum_layout, ensure_zero_padding, expected_m_for_psum_layout,
                                             resolve_epilogue_class(epilogue_class, std::nullopt, d));
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }
}

static void m_grouped_bf16_gemm_nn_contiguous(const torch::Tensor& a, const torch::Tensor& b,
                                              const torch::Tensor& d, const torch::Tensor& grouped_layout,
                                              const std::string& compiled_dims,
                                              const bool& use_psum_layout,
                                              const bool& ensure_zero_padding,
                                              const std::shared_ptr<EpilogueClass>& epilogue_class) {
    m_grouped_bf16_gemm_nt_contiguous(a, b.transpose(1, 2),
                                      d, grouped_layout, compiled_dims, use_psum_layout, ensure_zero_padding, std::nullopt, epilogue_class);
}

static void k_grouped_bf16_gemm_tn_contiguous(const torch::Tensor& a,
                                              const torch::Tensor& b,
                                              const torch::Tensor& d,
                                              const std::optional<std::vector<int>>& ks_cpu,
                                              const torch::Tensor& grouped_layout,
                                              const std::optional<torch::Tensor>& c,
                                              const std::string& compiled_dims,
                                              const bool& use_psum_layout,
                                              const std::shared_ptr<EpilogueClass>& epilogue_class,
                                              const std::optional<int>& config_k = std::nullopt) {
    // Shape checks
    const auto [num_groups, m, n] = get_shape<3>(d);
    const auto [sum_k_ , m_] = get_shape<2>(a);
    const auto [sum_k__, n_] = get_shape<2>(b);

    const auto k_alignment = heuristics_runtime->get_mk_alignment_for_contiguous_layout();
    DG_HOST_ASSERT(k_alignment % 128 == 0);
    const int sum_k = check_k_grouped_args(ks_cpu, grouped_layout, num_groups,
                                           use_psum_layout, k_alignment, static_cast<int>(a.size(0)));
    DG_HOST_ASSERT(m == m_ and n == n_ and sum_k == sum_k_ and sum_k == sum_k__);

    // Contiguity checks
    DG_HOST_ASSERT(a.is_contiguous());
    DG_HOST_ASSERT(b.is_contiguous());
    DG_HOST_ASSERT(d.is_contiguous());
    DG_HOST_ASSERT(not c.has_value() or c.value().is_contiguous());

    // Early return for trivial cases
    if (early_return(m, n, sum_k, d, c))
        return;

    // Dispatch implementation
    const auto arch_major = jit->device.get_arch_major();
    if (arch_major == 10) {
        sm100_bf16_k_grouped_gemm(a, b, c, d, m, n, grouped_layout,
                                  cute::UMMA::Major::MN, cute::UMMA::Major::MN, compiled_dims, use_psum_layout,
                                  resolve_epilogue_class(epilogue_class, c, d), config_k);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }
}

// IsoExec FP8 block-scaled chain GEMM (upstream's SM100 FP8 kernel, impls/sm100_fp8_fp4_gemm_1d1d.cuh, with the
// IsoExec segment tree): `d[M, N] = a[M, K] @ b[N, K].T` on E4M3 codes, one UE8M0 scale per `gran_k` K elements (128:
// GLM; 32: V4.1 MXFP8). `sfa` / `sfb` are already in the kernel's layout: int32, four UE8M0 bytes (ascending K groups,
// little endian) per element, MN-major and TMA-aligned -- element (row, j) at `j * align(rows, 4) + row`; `sfb` has one
// row per weight row (`[G, N, packs]` with strides `(packs * align(N, 4), 1, align(N, 4))` when grouped). With
// `grouped_layout` (int32 [G], DeepGEMM's psum layout: the end row of each group, every group starting at the aligned
// end of its predecessor): `b[G, N, K]`.
// `num_segments` equal K segments are each one UMMA chain and are merged by the adjacent-pair FP32 tree.
static void fp8_ue8m0_gemm_nt(const torch::Tensor& a, const torch::Tensor& sfa,
                              const torch::Tensor& b, const torch::Tensor& sfb,
                              const torch::Tensor& d,
                              const int& num_segments,
                              const std::optional<torch::Tensor>& grouped_layout,
                              const int& m_alignment,
                              const bool& ensure_zero_padding,
                              const std::string& compiled_dims,
                              const int& cluster_ctas = 0, const int& pipeline_stages = 0, const bool indexed_groups = false,
                              const int& gran_k = 128) {
    const bool grouped = grouped_layout.has_value();
    DG_HOST_ASSERT(gran_k == 32 or gran_k == 128);
    DG_HOST_ASSERT(cluster_ctas >= 0 and cluster_ctas <= 2 and pipeline_stages >= 0);
    DG_HOST_ASSERT(grouped or (cluster_ctas == 0 and pipeline_stages == 0 and not indexed_groups));
    // The contiguous-layout alignment (the token tile) of this launch only; it selects tiles, never values
    struct AlignmentScope {
        int prev;
        explicit AlignmentScope(const int& value): prev(heuristics_runtime->get_mk_alignment_for_contiguous_layout()) {
            if (value > 0)
                heuristics_runtime->set_mk_alignment_for_contiguous_layout(value);
        }
        ~AlignmentScope() { heuristics_runtime->set_mk_alignment_for_contiguous_layout(prev); }
    } alignment_scope(grouped ? m_alignment : 0);
    DG_HOST_ASSERT(m_alignment == 0 or (grouped and m_alignment % 16 == 0 and m_alignment <= 256));
    check_major_type_cd(d);
    const auto [m , k ] = get_shape<2>(a);
    const auto [m_, n ] = get_shape<2>(d);
    int num_groups = 1;
    if (grouped) {
        if (b.dim() == 5) {
            // Packed storage [expert, N/128, K/128, row-in-tile, col-in-tile].
            const auto [g, nb, kb, tile_n, tile_k] = get_shape<5>(b);
            DG_HOST_ASSERT(gran_k == 128 and tile_n == 128 and tile_k == 128 and nb * 128 == n and kb * 128 == k);
            num_groups = g;
        } else {
            const auto [g, n_, k_] = get_shape<3>(b);
            DG_HOST_ASSERT(n == n_ and k == k_);
            num_groups = g;
        }
        DG_HOST_ASSERT(num_groups > 0);
        const auto g = num_groups;
        const auto [layout_size] = get_shape<1>(grouped_layout.value());
        DG_HOST_ASSERT(layout_size == g);
        DG_HOST_ASSERT(grouped_layout->scalar_type() == torch::kInt and grouped_layout->is_contiguous());
        DG_HOST_ASSERT(m % heuristics_runtime->get_mk_alignment_for_contiguous_layout() == 0);
    } else {
        const auto [n_, k_] = get_shape<2>(b);
        DG_HOST_ASSERT(n == n_ and k == k_);
    }
    DG_HOST_ASSERT(m == m_);
    DG_HOST_ASSERT(a.scalar_type() == torch::kFloat8_e4m3fn and b.scalar_type() == torch::kFloat8_e4m3fn);
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16 or d.scalar_type() == torch::kFloat);
    DG_HOST_ASSERT(a.is_contiguous() and b.is_contiguous());
    DG_HOST_ASSERT(k >= 128 and k % 128 == 0 and n > 0);
    DG_HOST_ASSERT(num_segments == 1 or num_segments == 2 or num_segments == 4 or num_segments == 8);
    DG_HOST_ASSERT(k % (128 * num_segments) == 0);
    // Packed UE8M0 scales, MN-major and TMA-aligned
    const int packed_k = ceil_div(k, 4 * gran_k);
    DG_HOST_ASSERT(sfa.scalar_type() == torch::kInt and sfb.scalar_type() == torch::kInt);
    DG_HOST_ASSERT(sfa.dim() == 2 and sfa.size(0) == m and sfa.size(1) == packed_k);
    DG_HOST_ASSERT(sfa.stride(0) == 1 and sfa.stride(1) == align(m, 4));
    if (grouped) {
        DG_HOST_ASSERT(sfb.dim() == 3 and sfb.size(0) == num_groups and sfb.size(1) == n and sfb.size(2) == packed_k);
        DG_HOST_ASSERT(sfb.stride(0) == packed_k * align(n, 4) and sfb.stride(1) == 1 and sfb.stride(2) == align(n, 4));
    } else {
        DG_HOST_ASSERT(sfb.dim() == 2 and sfb.size(0) == n and sfb.size(1) == packed_k);
        DG_HOST_ASSERT(sfb.stride(0) == 1 and sfb.stride(1) == align(n, 4));
    }
    DG_HOST_ASSERT(jit->device.get_arch_major() == 10);
    if (m == 0)
        return;
    const auto epilogue_class = resolve_epilogue_class(nullptr, std::nullopt, d, std::nullopt);
    if (grouped) {
        sm100_m_grouped_fp8_fp4_gemm_contiguous_1d1d(a, sfa, b, sfb, d, grouped_layout.value(), num_groups, m, n, k,
                                                     gran_k, gran_k, cute::UMMA::Major::K, cute::UMMA::Major::K,
                                                     compiled_dims, true, ensure_zero_padding, std::nullopt,
                                                     epilogue_class, num_segments, cluster_ctas, pipeline_stages, indexed_groups);
    } else {
        sm100_fp8_fp4_gemm_1d1d(a, sfa, b, sfb, std::nullopt, d, m, n, k, gran_k, gran_k,
                                cute::UMMA::Major::K, cute::UMMA::Major::K, compiled_dims, epilogue_class,
                                num_segments);
    }
}

static void register_apis(pybind11::module_& m) {
    // BF16 GEMMs
    m.def("bf16_gemm_nt", &bf16_gemm_nt,
          py::arg("a"), py::arg("b"), py::arg("d"),
          py::arg("c") = std::nullopt,
          py::arg("compiled_dims") = "nk",
          py::arg("alpha") = std::nullopt,
          py::arg("epilogue") = nullptr);
    m.def("bf16_gemm_nt_leaves", &bf16_gemm_nt_leaves,
          py::arg("a"), py::arg("b"), py::arg("d"), py::arg("num_leaves"));
    m.def("fp8_ue8m0_gemm_nt", &fp8_ue8m0_gemm_nt,
          py::arg("a"), py::arg("sfa"), py::arg("b"), py::arg("sfb"), py::arg("d"),
          py::arg("num_segments") = 1,
          py::arg("grouped_layout") = std::nullopt,
          py::arg("m_alignment") = 0,
          py::arg("ensure_zero_padding") = true,
          py::arg("compiled_dims") = "nk",
          py::arg("cluster_ctas") = 0, py::arg("pipeline_stages") = 0, py::arg("indexed_groups") = false,
          py::arg("gran_k") = 128);
    m.def("m_grouped_bf16_gemm_nt_contiguous", &m_grouped_bf16_gemm_nt_contiguous,
          py::arg("a"), py::arg("b"), py::arg("d"), py::arg("grouped_layout"),
          py::arg("compiled_dims") = "nk",
          py::arg("use_psum_layout") = false,
          py::arg("ensure_zero_padding") = true,
          py::arg("expected_m_for_psum_layout") = std::nullopt,
          py::arg("epilogue") = nullptr);
    m.def("m_grouped_bf16_gemm_nn_contiguous", &m_grouped_bf16_gemm_nn_contiguous,
          py::arg("a"), py::arg("b"), py::arg("d"), py::arg("grouped_layout"),
          py::arg("compiled_dims") = "nk",
          py::arg("use_psum_layout") = false,
          py::arg("ensure_zero_padding") = true,
          py::arg("epilogue") = nullptr);
    m.def("k_grouped_bf16_gemm_tn_contiguous", &k_grouped_bf16_gemm_tn_contiguous,
          py::arg("a"), py::arg("b"), py::arg("d"),
          py::arg("ks_cpu"), py::arg("grouped_layout"),
          py::arg("c") = std::nullopt,
          py::arg("compiled_dims") = "mn",
          py::arg("use_psum_layout") = false,
          py::arg("epilogue") = nullptr,
          py::arg("config_k") = std::nullopt);
}

} // namespace deep_gemm::gemm
