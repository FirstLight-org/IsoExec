#pragma once

#include <functional>
#include <string>
#include <pybind11/functional.h>

#include <deep_gemm/common/types.cuh>
#include <deep_gemm/scheduler/mega_moe.cuh>

#include "../runtime/runtime.hpp"
#include "../jit_kernels/impls/sm100_bf16_mega_moe.hpp"
#include "../jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp"
#include "locality_domain.hpp"

namespace deep_gemm::mega {

static int get_token_alignment_for_mega_moe() {
    return layout::kLCMCandidateBlockM;
}

static int get_block_m_for_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const std::string& mma_type) {
    DG_HOST_ASSERT(num_tokens >= 0);
    const auto mma_kind = parse_mma_kind(mma_type);
    const auto [cluster_size, block_m, store_block_m_l1, store_block_m_l2, block_k, num_epilogue_threads] =
        get_block_config_for_mega_moe(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens, mma_kind);
    return block_m;
}

// Ring capacity: worst-case live pool blocks over all candidate BLOCK_M; mirrors the kernel assert.
// (IsoExec: a function of its own, shared by the buffer sizing and the compile-only entry.)
static int get_num_ring_tokens_for_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden) {
    // TODO: we temporarily assume the SM count is consistent with the runtime value
    const auto num_sms = get_num_sms_for_mega_moe();
    const auto num_experts_per_rank = num_experts / num_ranks;
    const auto num_active_topk = std::min(num_topk, num_experts_per_rank);
    const auto num_max_routed_tokens = num_max_tokens_per_rank * num_ranks * num_active_topk;

    // Iterate all block candidates to get the maximum ring size
    int num_ring_tokens = 0;
    for (const auto& block_m: layout::kCandidateBlockM) {
        const auto num_pool_blocks = ceil_div(num_max_routed_tokens, block_m) + num_experts_per_rank;
        const auto num_live_pool_blocks = sched::get_num_max_live_pool_blocks(
            num_pool_blocks, num_sms, hidden, intermediate_hidden);
        num_ring_tokens = std::max(num_ring_tokens, num_live_pool_blocks * block_m);
    }
    return math::align(num_ring_tokens, layout::kLCMCandidateBlockM);
}

static std::tuple<int64_t, std::function<std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                                    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                                    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>(const torch::Tensor&)>>
get_symm_buffer_size_for_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    const int& num_shared_experts = 0, const bool fp32_returns = false, const bool replicated = false) {
    DG_HOST_ASSERT(num_experts % num_ranks == 0);
    DG_HOST_ASSERT(activation == "swiglu");
    DG_HOST_ASSERT(num_shared_experts >= 0);

    // Shared
    const int shared_intermediate_hidden = intermediate_hidden * num_shared_experts;
    const auto num_ring_tokens = get_num_ring_tokens_for_mega_moe(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden);

    // Parse MMA type
    const auto mma_kind = parse_mma_kind(mma_type);
    const auto with_sf = is_mma_with_sf(mma_kind);

    // Compute num_sf_ring_tokens (max across all candidate block sizes)
    int num_sf_ring_tokens = 0;
    if (with_sf) {
        for (auto block_m: layout::kCandidateBlockM) {
            num_sf_ring_tokens = std::max(
                num_sf_ring_tokens,
                layout::get_num_sf_ring_tokens(num_ring_tokens, block_m));
        }
    }

    // All buffers
    const auto mega_buffer = layout::MegaMoEBuffer(
        nullptr, hidden, intermediate_hidden,
        num_ranks, num_experts, num_max_tokens_per_rank,
        num_topk, num_ring_tokens, num_sf_ring_tokens, with_sf,
        num_shared_experts, fp32_returns, replicated
    );

    // Check SF buffer requirements
    if (with_sf) {
        DG_HOST_ASSERT(hidden % 128 == 0 and intermediate_hidden % 128 == 0);
        DG_HOST_ASSERT(shared_intermediate_hidden % 128 == 0);
        DG_HOST_ASSERT(num_sf_ring_tokens % 4 == 0);
    }

    // Slice function: creates tensor views from the raw buffer.
    // NOTES: `x_sf` is K-major, while `l1_acts_sf` and `l2_acts_sf` are M-major
    auto slice_input_buffers = [=](const torch::Tensor& buffer) {
        auto x = torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.input_token_buffer.base)),
            {num_max_tokens_per_rank, hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device()));
        auto x_sf = with_sf ? torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.input_sf_buffer.base)),
            {num_max_tokens_per_rank, hidden / 128},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto topk_idx = torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.input_topk_idx_buffer.base)),
            {num_max_tokens_per_rank, num_topk},
            torch::TensorOptions().dtype(torch::kInt64).device(buffer.device()));
        auto topk_weights = torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.input_topk_weights_buffer.base)),
            {num_max_tokens_per_rank, num_topk},
            torch::TensorOptions().dtype(torch::kFloat32).device(buffer.device()));

        auto shared_l1_acts = x;
        auto shared_l1_acts_sf = (with_sf and num_shared_experts > 0) ? torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.shared_l1_sf_buffer.base)),
            {layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank), hidden / 128},
            {1, layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank)},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto shared_l2_acts = num_shared_experts > 0 ? torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.shared_l2_token_buffer.base)),
            {static_cast<int64_t>(mega_buffer.shared_l2_token_buffer.num_max_tokens_per_rank), shared_intermediate_hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device())) : torch::Tensor();
        auto shared_l2_acts_sf = (with_sf and num_shared_experts > 0) ? torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.shared_l2_sf_buffer.base)),
            {layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank), shared_intermediate_hidden / 128},
            {1, layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank)},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();

        auto l1_acts = torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.l1_token_buffer.base)),
            {num_ring_tokens, hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device()));
        auto l1_acts_sf = with_sf ? torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.l1_sf_buffer.base)),
            {num_sf_ring_tokens, hidden / 128},
            {1, num_sf_ring_tokens},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto l2_acts = torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.l2_token_buffer.base)),
            {num_ring_tokens, intermediate_hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device()));
        auto l2_acts_sf = with_sf ? torch::from_blob(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.l2_sf_buffer.base)),
            {num_sf_ring_tokens, intermediate_hidden / 128},
            {1, num_sf_ring_tokens},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        return std::make_tuple(x, x_sf, topk_idx, topk_weights,
                               shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                               l1_acts, l1_acts_sf, l2_acts, l2_acts_sf);
    };
    return {mega_buffer.get_num_bytes(), slice_input_buffers};
}

// IsoExec adaptation: canonical low-bit specialization (V4.1 Flash at vLLM 0.33's precision): routing weights applied
// in the combine, ascending-expert / shared-last combine, per-launch readiness tag. Upstream default remains false.
template <bool kIsoexecCanonical = false>
static void fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const std::tuple<torch::Tensor, torch::Tensor>& l1_weights_tuple,
    const std::tuple<torch::Tensor, torch::Tensor>& l2_weights_tuple,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l1_weights_tuple_opt,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l2_weights_tuple_opt,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const std::tuple<int, int, int>& recipe,
    const std::string& activation,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math,
    const int& isoexec_routed_act,
    const bool& isoexec_replicated
) {
    const auto [l1_weights, l1_weights_sf] = l1_weights_tuple;
    const auto [l2_weights, l2_weights_sf] = l2_weights_tuple;

    // Config checks
    const auto num_tokens = static_cast<int>(y.size(0));
    const auto [rm, rn, rk] = recipe;
    DG_HOST_ASSERT(rm == 1 and rn == 1 and rk == 32);
    DG_HOST_ASSERT(activation == "swiglu");
    DG_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == shared_l2_weights_tuple_opt.has_value());

    // Activation checks
    const auto activation_clamp =
        activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DG_HOST_ASSERT(activation_clamp >= 0);

    // Tensor checks
    const auto arch_major = jit->device.get_arch_major();
    const auto [num_experts_per_rank, intermediate_hidden_2, hidden] = check_weights_layout_3d(l1_weights);
    const auto [num_experts_per_rank_, hidden_, intermediate_hidden] = check_weights_layout_3d(l2_weights);
    DG_HOST_ASSERT(is_localized(l1_weights) == is_localized(l2_weights));
    const auto weight_dtype = l1_weights.scalar_type();
    DG_HOST_ASSERT(weight_dtype == torch::kFloat8_e4m3fn or weight_dtype == kPackedFP4);
    DG_HOST_ASSERT(l2_weights.scalar_type() == weight_dtype);
    DG_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);
    DG_HOST_ASSERT(num_experts_per_rank == num_experts_per_rank_);
    DG_HOST_ASSERT(hidden == hidden_);
    DG_HOST_ASSERT(intermediate_hidden_2 == 2 * intermediate_hidden);

    // Check weight SF layout for UE8M0 packing, MN-major, and TMA alignment
    constexpr int kGranMN = 1, kGranK = 32;
    check_sf_layout(l1_weights_sf, intermediate_hidden * 2, hidden, kGranMN, kGranK,
                    num_experts_per_rank, true, false, torch::kInt);
    check_sf_layout(l2_weights_sf, hidden, intermediate_hidden, kGranMN, kGranK,
                    num_experts_per_rank, true, false, torch::kInt);

    int num_shared_experts = 0, shared_intermediate_hidden = 0;
    torch::Tensor shared_l1_weights, shared_l1_weights_sf, shared_l2_weights, shared_l2_weights_sf;
    if (shared_l1_weights_tuple_opt.has_value()) {
        std::tie(shared_l1_weights, shared_l1_weights_sf) = shared_l1_weights_tuple_opt.value();
        std::tie(shared_l2_weights, shared_l2_weights_sf) = shared_l2_weights_tuple_opt.value();
        const auto [shared_l1_n, shared_l1_k] = check_weights_layout_2d(shared_l1_weights);
        const auto [shared_l2_n, shared_l2_k] = check_weights_layout_2d(shared_l2_weights);
        DG_HOST_ASSERT(is_localized(shared_l1_weights) == is_localized(l1_weights));
        DG_HOST_ASSERT(is_localized(shared_l2_weights) == is_localized(l2_weights));
        shared_intermediate_hidden = shared_l2_k;
        num_shared_experts = shared_intermediate_hidden / intermediate_hidden;

        DG_HOST_ASSERT(shared_intermediate_hidden % intermediate_hidden == 0);
        DG_HOST_ASSERT(shared_l1_n == shared_intermediate_hidden * 2);
        DG_HOST_ASSERT(shared_l1_k == hidden);
        DG_HOST_ASSERT(shared_l2_n == hidden);
        DG_HOST_ASSERT(shared_l1_weights.scalar_type() == torch::kFloat8_e4m3fn);
        DG_HOST_ASSERT(shared_l2_weights.scalar_type() == torch::kFloat8_e4m3fn);
        check_sf_layout(shared_l1_weights_sf, shared_intermediate_hidden * 2, hidden, kGranMN, kGranK,
                        std::nullopt, true, false, torch::kInt);
        check_sf_layout(shared_l2_weights_sf, hidden, shared_intermediate_hidden, kGranMN, kGranK,
                        std::nullopt, true, false, torch::kInt);
    }

    if constexpr (kIsoexecCanonical) {
        DG_HOST_ASSERT(num_shared_experts <= 1);
        DG_HOST_ASSERT(weight_dtype == kPackedFP4);
        DG_HOST_ASSERT(isoexec_routed_act == 0 or isoexec_routed_act == 1);
    } else {
        DG_HOST_ASSERT(isoexec_routed_act == 0 and not isoexec_replicated);
    }

    // Check stats counter
    if (cumulative_local_expert_recv_stats.has_value()) {
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->numel() == num_experts_per_rank);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->is_contiguous());
    }

    // Check buffer bytes
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts_ = num_experts_per_rank * num_ranks;
    const auto [num_required_bytes, slice] = get_symm_buffer_size_for_mega_moe(
        num_ranks, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        weight_dtype == torch::kFloat8_e4m3fn ? "fp8xfp8" : "fp8xfp4",
        activation, num_shared_experts
    );
    DG_HOST_ASSERT(sym_buffer.nbytes() >= static_cast<size_t>(num_required_bytes));
    DG_HOST_ASSERT(num_experts == num_experts_);

    // Already registered tensors
    const auto [x, x_sf, topk_idx, topk_weights,
                shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                l1_acts, l1_acts_sf, l2_acts, l2_acts_sf] = slice(sym_buffer);

    // Dispatch into different architectures
    if (arch_major == 10) {
        sm100_fp8_fp4_mega_moe(y,
                               l1_acts, l1_acts_sf,
                               l2_acts, l2_acts_sf,
                               shared_l1_acts, shared_l1_acts_sf,
                               shared_l2_acts, shared_l2_acts_sf,
                               l1_weights, l2_weights,
                               l1_weights_sf, l2_weights_sf,
                               shared_l1_weights, shared_l2_weights,
                               shared_l1_weights_sf, shared_l2_weights_sf,
                               locality_domain::get_balanced_sm_locality_domains(),
                               cumulative_local_expert_recv_stats,
                               sym_buffer_ptrs,
                               rank_idx, num_max_tokens_per_rank,
                               num_experts_per_rank,
                               num_shared_experts,
                               num_tokens, num_topk,
                               hidden, intermediate_hidden,
                               activation_clamp, kIsoexecCanonical ? false : fast_math,
                               kIsoexecCanonical, isoexec_routed_act, isoexec_replicated);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }

    // Zero the entire symmetric buffer for debug mode
    // NOTES: caller must re-copy inputs into the buffer before each kernel call
    if (deep_jit::get_env<int>("DG_COMM_KERNEL_DEBUG"))
        sym_buffer.zero_();
}

// IsoExec adaptation: explicit canonical BF16 forward specialization (``deepseek_v41_bf16_actor_v1``): L1 weights in
// the master [gate | up] layout (no interleaved copy), canonical weighted SwiGLU, ascending-expert / shared-last combine
// from the first contribution, per-launch readiness tag. Upstream default remains false.
template <bool kIsoexecCanonical = false>
static void bf16_mega_moe(
    const torch::Tensor& y,
    const torch::Tensor& l1_weights,
    const torch::Tensor& l2_weights,
    const std::optional<torch::Tensor>& shared_l1_weights_opt,
    const std::optional<torch::Tensor>& shared_l2_weights_opt,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const std::string& activation,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math, const bool& weight_after_down, const int& gate_segments
) {
    // Config checks
    const auto num_tokens = static_cast<int>(y.size(0));
    DG_HOST_ASSERT(activation == "swiglu");
    DG_HOST_ASSERT(gate_segments == 1 or (weight_after_down and gate_segments == 2));
    DG_HOST_ASSERT(not weight_after_down or kIsoexecCanonical);
    DG_HOST_ASSERT(shared_l1_weights_opt.has_value() == shared_l2_weights_opt.has_value());

    // Activation checks
    const auto activation_clamp =
        activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DG_HOST_ASSERT(activation_clamp >= 0);

    // Tensor checks
    const auto arch_major = jit->device.get_arch_major();
    const auto [num_experts_per_rank, intermediate_hidden_2, hidden] = check_weights_layout_3d(l1_weights);
    const auto [num_experts_per_rank_, hidden_, intermediate_hidden] = check_weights_layout_3d(l2_weights);
    DG_HOST_ASSERT(is_localized(l1_weights) == is_localized(l2_weights));
    DG_HOST_ASSERT(l1_weights.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(l2_weights.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);
    DG_HOST_ASSERT(num_experts_per_rank == num_experts_per_rank_);
    DG_HOST_ASSERT(hidden == hidden_);
    DG_HOST_ASSERT(intermediate_hidden_2 == 2 * intermediate_hidden);

    int num_shared_experts = 0, shared_intermediate_hidden = 0;
    torch::Tensor shared_l1_weights, shared_l2_weights;
    if (shared_l1_weights_opt.has_value()) {
        shared_l1_weights = shared_l1_weights_opt.value();
        shared_l2_weights = shared_l2_weights_opt.value();
        const auto [shared_l1_n, shared_l1_k] = check_weights_layout_2d(shared_l1_weights);
        const auto [shared_l2_n, shared_l2_k] = check_weights_layout_2d(shared_l2_weights);
        DG_HOST_ASSERT(is_localized(shared_l1_weights) == is_localized(l1_weights));
        DG_HOST_ASSERT(is_localized(shared_l2_weights) == is_localized(l2_weights));
        shared_intermediate_hidden = shared_l2_k;
        num_shared_experts = shared_intermediate_hidden / intermediate_hidden;

        DG_HOST_ASSERT(shared_intermediate_hidden % intermediate_hidden == 0);
        DG_HOST_ASSERT(shared_l1_n == shared_intermediate_hidden * 2);
        DG_HOST_ASSERT(shared_l1_k == hidden);
        DG_HOST_ASSERT(shared_l2_n == hidden);
        DG_HOST_ASSERT(shared_l1_weights.scalar_type() == torch::kBFloat16);
        DG_HOST_ASSERT(shared_l2_weights.scalar_type() == torch::kBFloat16);
    }

    if constexpr (kIsoexecCanonical) {
        DG_HOST_ASSERT(num_shared_experts <= 1);
        DG_HOST_ASSERT(not is_localized(l1_weights));
        DG_HOST_ASSERT(intermediate_hidden % 8 == 0);
    }

    // Check stats counter
    if (cumulative_local_expert_recv_stats.has_value()) {
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->numel() == num_experts_per_rank);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->is_contiguous());
    }

    // Check buffer bytes
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts_ = num_experts_per_rank * num_ranks;
    const auto [num_required_bytes, slice] = get_symm_buffer_size_for_mega_moe(
        num_ranks, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        "bf16xbf16", activation, num_shared_experts, weight_after_down and num_ranks > 1
    );
    DG_HOST_ASSERT(sym_buffer.nbytes() >= static_cast<size_t>(num_required_bytes));
    DG_HOST_ASSERT(num_experts == num_experts_);

    // Already registered tensors
    const auto [x, _x_sf, topk_idx, topk_weights,
                shared_l1_acts, _shared_l1_acts_sf, shared_l2_acts, _shared_l2_acts_sf,
                l1_acts, _l1_acts_sf, l2_acts, _l2_acts_sf] = slice(sym_buffer);

    // Dispatch into different architectures
    if (arch_major == 10) {
        sm100_bf16_mega_moe(y,
                            l1_acts, l2_acts,
                            shared_l1_acts, shared_l2_acts,
                            l1_weights, l2_weights,
                            shared_l1_weights, shared_l2_weights,
                            locality_domain::get_balanced_sm_locality_domains(),
                            cumulative_local_expert_recv_stats,
                            sym_buffer_ptrs,
                            rank_idx, num_max_tokens_per_rank,
                            num_experts_per_rank,
                            num_shared_experts,
                            num_tokens, num_topk,
                            hidden, intermediate_hidden,
                            activation_clamp, kIsoexecCanonical ? false : fast_math, kIsoexecCanonical,
                            weight_after_down, gate_segments);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }

    // Zero the entire symmetric buffer for debug mode
    // NOTES: caller must re-copy inputs into the buffer before each kernel call
    if (deep_jit::get_env<int>("DG_COMM_KERNEL_DEBUG"))
        sym_buffer.zero_();
}

// IsoExec replicated-input BF16 MegaMoE (colocated TP = EP): every rank passes ALL rows `x [M, H]` and the router's
// output for them (`topk_idx` int32 / `topk_weights` fp32 [M, >= k], equal row strides); rank r owns the home rows
// [home_begin, home_end) (its shared expert rows and combine rows) and writes the replicated output `y [M, H]`.
// The canonical post-down schedule only (BF16 returns, ascending global expert id, shared last).
static void bf16_mega_moe_isoexec_replicated(
    const torch::Tensor& y, const torch::Tensor& x,
    const torch::Tensor& topk_idx, const torch::Tensor& topk_weights,
    const int& home_begin, const int& home_end,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const torch::Tensor& shared_l1_weights, const torch::Tensor& shared_l2_weights,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const std::optional<float>& activation_clamp_opt,
    const int& gate_segments, const bool& broadcast, const int& shared_early_rows
) {
    const auto num_rows = static_cast<int>(x.size(0));
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    DG_HOST_ASSERT(num_rows > 0 and y.size(0) == num_rows);
    DG_HOST_ASSERT(0 <= home_begin and home_begin <= home_end and home_end <= num_rows);
    DG_HOST_ASSERT(home_begin == static_cast<int>(static_cast<int64_t>(num_rows) * rank_idx / num_ranks));
    DG_HOST_ASSERT(home_end == static_cast<int>(static_cast<int64_t>(num_rows) * (rank_idx + 1) / num_ranks));
    DG_HOST_ASSERT(home_end - home_begin <= num_max_tokens_per_rank and num_rows <= num_max_tokens_per_rank * num_ranks);
    DG_HOST_ASSERT(gate_segments == 1 or gate_segments == 2);
    DG_HOST_ASSERT(x.scalar_type() == torch::kBFloat16 and y.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(x.dim() == 2 and x.stride(1) == 1 and x.stride(0) % 8 == 0 and reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0);
    DG_HOST_ASSERT(y.dim() == 2 and y.is_contiguous() and y.size(1) == x.size(1) and reinterpret_cast<uintptr_t>(y.data_ptr()) % 16 == 0);
    DG_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt and topk_weights.scalar_type() == torch::kFloat);
    DG_HOST_ASSERT(topk_idx.dim() == 2 and topk_weights.dim() == 2 and topk_idx.size(0) == num_rows and topk_weights.size(0) == num_rows);
    DG_HOST_ASSERT(topk_idx.size(1) >= num_topk and topk_weights.size(1) >= num_topk);
    DG_HOST_ASSERT(topk_idx.stride(1) == 1 and topk_weights.stride(1) == 1 and topk_idx.stride(0) == topk_weights.stride(0));

    const auto activation_clamp = activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DG_HOST_ASSERT(activation_clamp >= 0);
    const auto [num_experts_per_rank, intermediate_hidden_2, hidden] = check_weights_layout_3d(l1_weights);
    const auto [num_experts_per_rank_, hidden_, intermediate_hidden] = check_weights_layout_3d(l2_weights);
    DG_HOST_ASSERT(not is_localized(l1_weights) and not is_localized(l2_weights));
    DG_HOST_ASSERT(l1_weights.scalar_type() == torch::kBFloat16 and l2_weights.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(num_experts_per_rank == num_experts_per_rank_ and hidden == hidden_ and x.size(1) == hidden);
    DG_HOST_ASSERT(intermediate_hidden_2 == 2 * intermediate_hidden and intermediate_hidden % 8 == 0);
    DG_HOST_ASSERT(num_experts_per_rank * num_ranks == num_experts);
    const auto [shared_l1_n, shared_l1_k] = check_weights_layout_2d(shared_l1_weights);
    const auto [shared_l2_n, shared_l2_k] = check_weights_layout_2d(shared_l2_weights);
    DG_HOST_ASSERT(shared_l2_k == intermediate_hidden and shared_l1_n == 2 * intermediate_hidden);
    DG_HOST_ASSERT(shared_l1_k == hidden and shared_l2_n == hidden);
    DG_HOST_ASSERT(not is_localized(shared_l1_weights) and not is_localized(shared_l2_weights));
    DG_HOST_ASSERT(shared_l1_weights.scalar_type() == torch::kBFloat16 and shared_l2_weights.scalar_type() == torch::kBFloat16);

    const auto [num_required_bytes, slice] = get_symm_buffer_size_for_mega_moe(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
        "bf16xbf16", "swiglu", 1, false, true);
    DG_HOST_ASSERT(sym_buffer.nbytes() >= static_cast<size_t>(num_required_bytes));
    const auto [x_buffer, _x_sf, _topk_idx, _topk_weights,
                _shared_l1_acts, _shared_l1_acts_sf, shared_l2_acts, _shared_l2_acts_sf,
                l1_acts, _l1_acts_sf, l2_acts, _l2_acts_sf] = slice(sym_buffer);

    // Every rank computes its column share of the shared expert for all rows, reading them in place
    const auto num_home = home_end - home_begin;
    const auto& shared_l1_acts = x;
    DG_HOST_ASSERT((2 * intermediate_hidden) % (256 * num_ranks) == 0 and hidden % (256 * num_ranks) == 0);
    const layout::ReplicatedArgs args{
        x.data_ptr(), topk_idx.data_ptr<int>(), topk_weights.data_ptr<float>(),
        static_cast<uint64_t>(x.stride(0)), static_cast<uint32_t>(topk_idx.stride(0)),
        static_cast<uint32_t>(num_rows), static_cast<uint32_t>(home_begin), static_cast<uint32_t>(home_end),
        static_cast<uint32_t>(num_rows <= static_cast<int>(layout::kIsoexecBroadcastRows) and broadcast),
        static_cast<uint32_t>(std::max(shared_early_rows, 0))};
    DG_HOST_ASSERT(jit->device.get_arch_major() == 10);
    sm100_bf16_mega_moe(y,
                        l1_acts, l2_acts,
                        shared_l1_acts, shared_l2_acts,
                        l1_weights, l2_weights,
                        shared_l1_weights, shared_l2_weights,
                        locality_domain::get_balanced_sm_locality_domains(),
                        std::nullopt,
                        sym_buffer_ptrs,
                        rank_idx, num_max_tokens_per_rank,
                        num_experts_per_rank,
                        1,
                        num_home, num_topk,
                        hidden, intermediate_hidden,
                        activation_clamp, false, true,
                        true, gate_segments,
                        &args, (num_rows + num_ranks - 1) / num_ranks);
}

// IsoExec compile-only entry (the prebuilt sweep): JIT-compile (or load from the cache) the canonical BF16 MegaMoE
// kernel that `bf16_mega_moe_isoexec` (`replicated` false) or `bf16_mega_moe_isoexec_replicated` (true) launches for
// an `num_tokens`-row call on a `num_ranks`-rank group (one shared expert; `num_tokens`: the per-rank rows the tile
// heuristic reads, the replicated launch's `ceil(rows / num_ranks)`), with no buffer, peer or launch. The kernel is a
// template of host integers and of this device's SM count and arch only, so one GPU compiles the kernels of any EP
// degree. Same config and source as the launch (`compile_sm100_bf16_mega_moe`). Returns the tile's BLOCK_M.
static int bf16_mega_moe_isoexec_compile(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const std::optional<float>& activation_clamp_opt,
    const bool& weight_after_down, const int& gate_segments, const bool& replicated
) {
    DG_HOST_ASSERT(num_ranks > 0 and num_experts % num_ranks == 0);
    DG_HOST_ASSERT(num_max_tokens_per_rank % get_token_alignment_for_mega_moe() == 0);
    DG_HOST_ASSERT(num_tokens > 0 and num_tokens <= num_max_tokens_per_rank);
    DG_HOST_ASSERT(gate_segments == 1 or (weight_after_down and gate_segments == 2));
    DG_HOST_ASSERT(not replicated or weight_after_down);
    DG_HOST_ASSERT(intermediate_hidden % 8 == 0);
    if (replicated)
        DG_HOST_ASSERT((2 * intermediate_hidden) % (256 * num_ranks) == 0 and hidden % (256 * num_ranks) == 0);
    const auto activation_clamp = activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DG_HOST_ASSERT(activation_clamp >= 0);
    DG_HOST_ASSERT(jit->device.get_arch_major() == 10);

    const auto num_experts_per_rank = num_experts / num_ranks;
    const auto num_ring_tokens = get_num_ring_tokens_for_mega_moe(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden);
    const auto config = get_mega_moe_config(
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens, num_topk,
        hidden, intermediate_hidden,
        num_ring_tokens, 0, MmaKind::BF16);
    DG_HOST_ASSERT(config.store_block_m_l1 == config.store_block_m_l2);
    compile_sm100_bf16_mega_moe(config, num_max_tokens_per_rank, hidden, intermediate_hidden,
                                num_experts, 1, num_topk,
                                get_num_sms_for_mega_moe(), num_ranks,
                                activation_clamp, false, true, weight_after_down, gate_segments, replicated);
    return config.block_m;
}

static void register_apis(pybind11::module_& m) {
    m.def("get_token_alignment_for_mega_moe", &get_token_alignment_for_mega_moe);
    m.def("get_block_m_for_mega_moe", &get_block_m_for_mega_moe);
    m.def("get_symm_buffer_size_for_mega_moe", &get_symm_buffer_size_for_mega_moe,
          py::arg("num_ranks"), py::arg("num_experts"), py::arg("num_max_tokens_per_rank"), py::arg("num_topk"),
          py::arg("hidden"), py::arg("intermediate_hidden"), py::arg("mma_type"), py::arg("activation"),
          py::arg("num_shared_experts") = 0, py::arg("fp32_returns") = false, py::arg("replicated") = false);
    m.def("bf16_mega_moe_isoexec_compile", &bf16_mega_moe_isoexec_compile,
          py::arg("num_ranks"), py::arg("num_experts"), py::arg("num_max_tokens_per_rank"), py::arg("num_tokens"),
          py::arg("num_topk"), py::arg("hidden"), py::arg("intermediate_hidden"), py::arg("activation_clamp"),
          py::arg("weight_after_down"), py::arg("gate_segments"), py::arg("replicated"));
    m.def("bf16_mega_moe_isoexec_replicated", &bf16_mega_moe_isoexec_replicated,
          py::arg("y"), py::arg("x"), py::arg("topk_idx"), py::arg("topk_weights"),
          py::arg("home_begin"), py::arg("home_end"),
          py::arg("l1_weights"), py::arg("l2_weights"), py::arg("shared_l1_weights"), py::arg("shared_l2_weights"),
          py::arg("sym_buffer"), py::arg("sym_buffer_ptrs"), py::arg("rank_idx"),
          py::arg("num_max_tokens_per_rank"), py::arg("num_experts"), py::arg("num_topk"),
          py::arg("activation_clamp"), py::arg("gate_segments") = 1, py::arg("broadcast") = true,
          py::arg("shared_early_rows") = 0);
    auto bind_bf16 = [&](const char* name, auto function) {
        m.def(name, function, py::arg("y"), py::arg("l1_weights"), py::arg("l2_weights"),
              py::arg("shared_l1_weights"), py::arg("shared_l2_weights"), py::arg("expert_recv_stats"),
              py::arg("sym_buffer"), py::arg("sym_buffer_ptrs"), py::arg("rank_idx"),
              py::arg("num_max_tokens_per_rank"), py::arg("num_experts"), py::arg("num_topk"),
              py::arg("activation"), py::arg("activation_clamp"), py::arg("fast_math"),
              py::arg("weight_after_down") = false, py::arg("gate_segments") = 1);
    };
    bind_bf16("bf16_mega_moe", &bf16_mega_moe<false>);
    bind_bf16("bf16_mega_moe_isoexec", &bf16_mega_moe<true>);
    m.def("fp8_fp4_mega_moe", [](const torch::Tensor& y,
                                 const std::tuple<torch::Tensor, torch::Tensor>& l1_weights,
                                 const std::tuple<torch::Tensor, torch::Tensor>& l2_weights,
                                 const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l1_weights,
                                 const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l2_weights,
                                 const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
                                 const torch::Tensor& sym_buffer,
                                 const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
                                 const int& num_max_tokens_per_rank,
                                 const int& num_experts, const int& num_topk,
                                 const std::tuple<int, int, int>& recipe,
                                 const std::string& activation,
                                 const std::optional<float>& activation_clamp,
                                 const bool& fast_math) {
        fp8_fp4_mega_moe<false>(y, l1_weights, l2_weights, shared_l1_weights, shared_l2_weights,
                                cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs, rank_idx,
                                num_max_tokens_per_rank, num_experts, num_topk, recipe, activation,
                                activation_clamp, fast_math, 0, false);
    });
    m.def("fp8_fp4_mega_moe_isoexec", &fp8_fp4_mega_moe<true>);
}

} // namespace deep_gemm::mega
