#pragma once

// IsoExec GLM FP8 MoE bindings (see include/deep_gemm/impls/sm100_glm_fp8_moe.cuh and
// isoexec/ops/moe/glm_checkpoint_sm100/ue8m0.py). Not derived from an upstream file.

#include <algorithm>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/python.h>

#include "gemm.hpp"
#include "../jit_kernels/impls/sm100_glm_fp8_moe.hpp"

namespace deep_gemm::glm_moe {

// Zeroed packed UE8M0 scales [rows, ceil(K / 512)]: MN-major, row stride 1, whole aligned columns allocated
static torch::Tensor packed_scales(const int64_t& rows, const int64_t& k, const torch::Device& device) {
    const int64_t aligned = align<int64_t>(rows, 4), packs = ceil_div<int64_t>(k, 512);
    return torch::zeros({aligned * packs}, torch::TensorOptions().dtype(torch::kInt).device(device))
        .as_strided({rows, packs}, {1, aligned});
}

// BF16 rows -> (E4M3 codes [R, K], packed scales). `rows` (int32 [R]): output row r encodes x[rows[r]] (zero row
// when negative); without it R = M.
static std::tuple<torch::Tensor, torch::Tensor> glm_fp8_quantize(const torch::Tensor& x,
                                                                 const std::optional<torch::Tensor>& rows) {
    DG_HOST_ASSERT(x.dim() == 2 and x.scalar_type() == torch::kBFloat16 and x.is_contiguous());
    DG_HOST_ASSERT(x.size(1) >= 128 and x.size(1) % 128 == 0);
    DG_HOST_ASSERT(not rows.has_value() or (rows->scalar_type() == torch::kInt and rows->dim() == 1 and rows->is_contiguous()));
    const int64_t count = rows.has_value() ? rows->size(0) : x.size(0);
    const auto codes = torch::empty({count, x.size(1)}, torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(x.device()));
    const auto scales = packed_scales(count, x.size(1), x.device());
    if (count > 0)
        sm100_glm_fp8_quantize(x, rows, codes, scales);
    return {codes, scales};
}

// FP32 gate|up roots [R, 2 I] -> (codes [R, I], packed scales) of BF16(silu(min(g, 10)) * clamp(u, -10, 10))
static std::tuple<torch::Tensor, torch::Tensor> glm_fp8_swiglu_quantize(const torch::Tensor& gu) {
    DG_HOST_ASSERT(gu.dim() == 2 and gu.scalar_type() == torch::kFloat and gu.is_contiguous());
    DG_HOST_ASSERT(gu.size(1) % 256 == 0);
    const int64_t rows = gu.size(0), inter = gu.size(1) / 2;
    const auto codes = torch::empty({rows, inter}, torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(gu.device()));
    const auto scales = packed_scales(rows, inter, gu.device());
    if (rows > 0)
        sm100_glm_fp8_swiglu_quantize(gu, codes, scales);
    return {codes, scales};
}

// The fold of every token's slots: rows [T, top_k] or [T, top_k + 1] (int32 rows of roots [R, H] FP32)
static torch::Tensor glm_fp8_combine(const torch::Tensor& roots, const torch::Tensor& rows, const torch::Tensor& weights) {
    DG_HOST_ASSERT(roots.dim() == 2 and roots.scalar_type() == torch::kFloat and roots.is_contiguous());
    DG_HOST_ASSERT(rows.dim() == 2 and rows.scalar_type() == torch::kInt and rows.is_contiguous());
    DG_HOST_ASSERT(weights.dim() == 2 and weights.scalar_type() == torch::kFloat and weights.is_contiguous());
    DG_HOST_ASSERT(rows.size(0) == weights.size(0) and (rows.size(1) == weights.size(1) or rows.size(1) == weights.size(1) + 1));
    const auto out = torch::empty({rows.size(0), roots.size(1)}, torch::TensorOptions().dtype(torch::kBFloat16).device(roots.device()));
    if (rows.size(0) > 0)
        sm100_glm_fp8_combine(roots, rows, weights, out);
    return out;
}

// The single-rank expert program on a k = 1 batch: route i is BF16 row x[token[i]] (x[i] without `token`) through
// local expert lids[i]. Returns (roots [R, H] FP32 in expert-major psum rows, dest int32 [n] the row of every route).
static std::tuple<torch::Tensor, torch::Tensor> glm_fp8_expert_rows(
        const torch::Tensor& x, const std::optional<torch::Tensor>& token, const torch::Tensor& lids,
        const torch::Tensor& gate_up, const torch::Tensor& gate_up_sf,
        const torch::Tensor& down, const torch::Tensor& down_sf,
        const int& alignment, const int& gate_segments, const int& down_segments,
        const bool& ensure_zero_padding) {
    DG_HOST_ASSERT(x.dim() == 2 and x.scalar_type() == torch::kBFloat16 and x.is_contiguous());
    DG_HOST_ASSERT(lids.dim() == 1 and lids.scalar_type() == torch::kLong and lids.is_contiguous());
    DG_HOST_ASSERT(not token.has_value() or (token->scalar_type() == torch::kLong and token->is_contiguous() and
                                             token->dim() == 1 and token->size(0) == lids.size(0)));
    DG_HOST_ASSERT(gate_up.dim() == 3 and down.dim() == 3 and gate_up.size(0) == down.size(0));
    DG_HOST_ASSERT(gate_up.size(2) == x.size(1) and down.size(2) * 2 == gate_up.size(1));
    DG_HOST_ASSERT(alignment >= 16 and alignment % 16 == 0 and alignment <= 256);
    const int64_t n = lids.size(0), groups = gate_up.size(0), width = down.size(1);
    DG_HOST_ASSERT(n > 0 and groups <= 4096);
    const auto options = [&](const torch::Dtype& dtype) { return torch::TensorOptions().dtype(dtype).device(x.device()); };
    // Static row capacity: every route, plus one partial tile of padding per group that can be active
    const int64_t capacity = align<int64_t>(n + std::min(groups, n) * (alignment - 1), alignment);
    const auto layout = torch::empty({groups}, options(torch::kInt));
    const auto source = torch::empty({capacity}, options(torch::kInt));
    const auto dest = torch::empty({n}, options(torch::kInt));
    sm100_glm_fp8_layout(lids, token, static_cast<int>(groups), alignment, static_cast<int>(capacity), layout, source, dest);
    const auto [a, sa] = glm_fp8_quantize(x, source);
    const auto gu = torch::empty({capacity, gate_up.size(1)}, options(torch::kFloat));
    gemm::fp8_ue8m0_gemm_nt(a, sa, gate_up, gate_up_sf, gu, gate_segments, layout, alignment, ensure_zero_padding, "nk");
    const auto [hq, hs] = glm_fp8_swiglu_quantize(gu);
    const auto roots = torch::empty({capacity, width}, options(torch::kFloat));
    gemm::fp8_ue8m0_gemm_nt(hq, hs, down, down_sf, roots, down_segments, layout, alignment, ensure_zero_padding, "nk");
    return {roots, dest};
}

// Grouped dgrad of the GLM expert backward: `d[M, N] (FP32) = a[M, K] @ b[g][K, N]` for the rows of every group g of
// the psum layout (`grouped_layout[G]`: the end row of each group, groups starting at multiples of `alignment`),
// BF16 operands, one launch. Upstream's SM100 m-grouped BF16 GEMM (`m_grouped_bf16_gemm_nn_contiguous`) with its
// FP32 store (the binding upstream exposes asserts a BF16 output).
static void glm_bf16_grouped_dgrad(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                                   const torch::Tensor& grouped_layout, const int& alignment) {
    struct AlignmentScope {
        int prev;
        explicit AlignmentScope(const int& value): prev(heuristics_runtime->get_mk_alignment_for_contiguous_layout()) {
            heuristics_runtime->set_mk_alignment_for_contiguous_layout(value);
        }
        ~AlignmentScope() { heuristics_runtime->set_mk_alignment_for_contiguous_layout(prev); }
    } alignment_scope(alignment);
    DG_HOST_ASSERT(alignment >= 16 and alignment % 16 == 0 and alignment <= 256);
    const auto bt = b.transpose(1, 2);                          // [G, N, K] view of b [G, K, N]
    const auto major_a = get_major_type_ab(a);
    const auto major_b = get_major_type_ab(bt);
    DG_HOST_ASSERT(major_a == cute::UMMA::Major::K);
    const auto [m, k] = get_shape<2>(a);
    const auto [num_groups, n, k_] = get_shape<3>(bt);
    const auto [m_, n_] = get_shape<2>(d);
    DG_HOST_ASSERT(m == m_ and n == n_ and k == k_ and m % alignment == 0);
    DG_HOST_ASSERT(a.scalar_type() == torch::kBFloat16 and b.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(d.scalar_type() == torch::kFloat and d.is_contiguous() and a.is_contiguous() and b.is_contiguous());
    DG_HOST_ASSERT(grouped_layout.scalar_type() == torch::kInt and grouped_layout.is_contiguous());
    DG_HOST_ASSERT(static_cast<int>(grouped_layout.numel()) == num_groups);
    check_major_type_cd(d);
    if (m == 0)
        return;
    sm100_m_grouped_bf16_gemm_contiguous(a, bt, d, grouped_layout, num_groups, m, n, k, major_a, major_b, "nk",
                                         true, true, std::nullopt, resolve_epilogue_class(nullptr, std::nullopt, d));
}

// Grouped wgrad: `d[g] ([G, M, N]) = a[rows of g]^T @ b[rows of g]` over the psum layout (groups starting at
// multiples of 128 rows, zero rows between), BF16 operands `a [R, M]`, `b [R, N]`, one launch: upstream's SM100
// k-grouped BF16 GEMM (`k_grouped_bf16_gemm_tn_contiguous`) on the device-resident layout (no host counts).
// `d` is FP32 (the root) or BF16 (the kernel's store rounds the FP32 root once: the bits of casting the FP32 output).
//
// Launch configuration by BUCKET, so that every configuration a run can reach is known and prebuilt: the kernel's
// heuristics see `bucket * G` rows, where `bucket = glm_bf16_wgrad_bucket(rows, G)` is the mean rows per group
// rounded up onto the fixed ladder 128 * 2^j, j = 0 .. 10 (clamped at the top). A configuration only chooses tiles
// and stages; it never enters a value. `bucket` (a ladder value) overrides the rule: the prebuild sweep calls every
// ladder value on small operands.
static constexpr int kGlmWgradBucketBase = 128;
static constexpr int kGlmWgradBucketSteps = 11;

static int glm_bf16_wgrad_bucket(const int64_t& rows, const int64_t& groups) {
    const int64_t mean = ceil_div<int64_t>(std::max<int64_t>(rows, 1), std::max<int64_t>(groups, 1));
    int bucket = kGlmWgradBucketBase;
    for (int j = 1; j < kGlmWgradBucketSteps and bucket < mean; ++ j)
        bucket *= 2;
    return bucket;
}

static std::vector<int> glm_bf16_wgrad_buckets() {
    std::vector<int> ladder;
    for (int j = 0, bucket = kGlmWgradBucketBase; j < kGlmWgradBucketSteps; ++ j, bucket *= 2)
        ladder.push_back(bucket);
    return ladder;
}

static void glm_bf16_grouped_wgrad(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                                   const torch::Tensor& grouped_layout, const std::optional<int>& bucket) {
    struct AlignmentScope {
        int prev;
        AlignmentScope(): prev(heuristics_runtime->get_mk_alignment_for_contiguous_layout()) {
            heuristics_runtime->set_mk_alignment_for_contiguous_layout(128);
        }
        ~AlignmentScope() { heuristics_runtime->set_mk_alignment_for_contiguous_layout(prev); }
    } alignment_scope;
    DG_HOST_ASSERT(a.scalar_type() == torch::kBFloat16 and b.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT((d.scalar_type() == torch::kFloat or d.scalar_type() == torch::kBFloat16) and a.size(0) % 128 == 0);
    const int64_t groups = grouped_layout.numel();
    const int chosen = bucket.has_value() ? bucket.value() : glm_bf16_wgrad_bucket(a.size(0), groups);
    const auto ladder = glm_bf16_wgrad_buckets();
    DG_HOST_ASSERT(std::find(ladder.begin(), ladder.end(), chosen) != ladder.end());
    gemm::k_grouped_bf16_gemm_tn_contiguous(a, b, d, std::nullopt, grouped_layout, std::nullopt, "mn", true, nullptr,
                                            static_cast<int>(chosen * groups));
}

static void register_apis(pybind11::module_& m) {
    m.def("glm_bf16_grouped_dgrad", &glm_bf16_grouped_dgrad,
          py::arg("a"), py::arg("b"), py::arg("d"), py::arg("grouped_layout"), py::arg("alignment"));
    m.def("glm_bf16_grouped_wgrad", &glm_bf16_grouped_wgrad,
          py::arg("a"), py::arg("b"), py::arg("d"), py::arg("grouped_layout"), py::arg("bucket") = std::nullopt);
    m.def("glm_bf16_wgrad_bucket", &glm_bf16_wgrad_bucket, py::arg("rows"), py::arg("groups"));
    m.def("glm_bf16_wgrad_buckets", &glm_bf16_wgrad_buckets);
    m.def("glm_fp8_quantize", &glm_fp8_quantize, py::arg("x"), py::arg("rows") = std::nullopt);
    m.def("glm_fp8_swiglu_quantize", &glm_fp8_swiglu_quantize, py::arg("gu"));
    m.def("glm_fp8_combine", &glm_fp8_combine, py::arg("roots"), py::arg("rows"), py::arg("weights"));
    m.def("glm_fp8_expert_rows", &glm_fp8_expert_rows,
          py::arg("x"), py::arg("token"), py::arg("lids"),
          py::arg("gate_up"), py::arg("gate_up_sf"), py::arg("down"), py::arg("down_sf"),
          py::arg("alignment"), py::arg("gate_segments") = 1, py::arg("down_segments") = 1,
          py::arg("ensure_zero_padding") = false);
}

} // namespace deep_gemm::glm_moe
