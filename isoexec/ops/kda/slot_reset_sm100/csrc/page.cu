// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <limits>

namespace {
constexpr int kThreads = 128;
constexpr int kRows = 32;

// A group of up to 32 request rows shares a stripe grid. On ordinary decode rows
// one ballot per CTA finishes the work; on a boundary all stripes copy the live
// pages. Completed source pages are immutable and each writable destination has
// one request owner, as required by the engine cache.
template <class Word>
__global__ void move_decode_pages(Word* pages, int64_t page_stride, int64_t page_words,
                                  int64_t capacity, const int* table, int64_t row_stride,
                                  int64_t col_stride, int64_t columns, const int64_t* positions,
                                  int64_t pos_stride, const bool* valid, int64_t valid_stride,
                                  int64_t rows, int64_t block_size, int stripes, int* slots) {
    __shared__ int srcs[kRows], dsts[kRows];
    __shared__ unsigned live;
    const int stripe = blockIdx.x % stripes;
    const int64_t first = int64_t(blockIdx.x / stripes) * kRows;
    if (threadIdx.x < kRows) {
        const int lane = threadIdx.x;
        const int64_t row = first + lane;
        int src = -1, dst = 0;
        bool copy = false;
        if (row < rows && valid[row * valid_stride]) {
            const int64_t pos = positions[row * pos_stride];
            const int64_t col = pos >= 0 ? pos / block_size : columns;
            if (col < columns) {
                const int* entry = table + row * row_stride + col * col_stride;
                dst = *entry;
                if (dst <= 0 || dst >= capacity) dst = 0;
                if (dst && pos % block_size == 0) {
                    if (pos == 0) copy = true;
                    else {
                        src = entry[-col_stride];
                        copy = src > 0 && src < capacity && src != dst;
                    }
                }
            }
        }
        if (row < rows && stripe == 0) slots[row] = dst;
        srcs[lane] = src;
        dsts[lane] = dst;
        const unsigned mask = __ballot_sync(0xffffffffu, copy);
        if (lane == 0) live = mask;
    }
    __syncthreads();
    for (unsigned mask = live; mask; mask &= mask - 1) {
        const int lane = __ffs(mask) - 1;
        const int src = srcs[lane], dst = dsts[lane];
        Word* output = pages + int64_t(dst) * page_stride;
        const int64_t start = int64_t(stripe) * blockDim.x + threadIdx.x;
        const int64_t step = int64_t(stripes) * blockDim.x;
        if (src < 0) {
            for (int64_t i = start; i < page_words; i += step) output[i] = Word{};
        } else {
            const Word* input = pages + int64_t(src) * page_stride;
            for (int64_t i = start; i < page_words; i += step) output[i] = input[i];
        }
    }
}

template <class Word>
void launch_pages(const torch::Tensor& pages, const torch::Tensor& table, const torch::Tensor& pos,
                  const torch::Tensor& valid, int64_t block_size, torch::Tensor& slots) {
    const int64_t words = pages.size(1) / sizeof(Word);
    const int stripes = std::min<int64_t>(128, (words + kThreads - 1) / kThreads);
    const int64_t groups = (pos.numel() + kRows - 1) / kRows;
    TORCH_CHECK(groups <= std::numeric_limits<int>::max() / stripes, "page transition grid exceeds CUDA limit");
    move_decode_pages<<<unsigned(groups * stripes), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<Word*>(pages.data_ptr()), pages.stride(0) / sizeof(Word), words, pages.size(0),
        table.data_ptr<int>(), table.stride(0), table.stride(1), table.size(1), pos.data_ptr<int64_t>(),
        pos.stride(0), valid.data_ptr<bool>(), valid.stride(0), pos.numel(), block_size, stripes, slots.data_ptr<int>());
}
}  // namespace

torch::Tensor transition_decode_pages(torch::Tensor pages, torch::Tensor table, torch::Tensor pos,
                                      torch::Tensor valid, int64_t block_size) {
    TORCH_CHECK(pages.is_cuda() && pages.device() == table.device() && pages.device() == pos.device() &&
                pages.device() == valid.device(), "page transition tensors must share one CUDA device");
    TORCH_CHECK(pages.scalar_type() == at::kByte && pages.dim() == 2 && pages.stride(1) == 1 &&
                pages.size(1) > 0 && pages.stride(0) >= pages.size(1), "expected disjoint, row-contiguous byte pages");
    TORCH_CHECK(table.scalar_type() == at::kInt && table.dim() == 2 && table.size(1) > 0 &&
                pos.scalar_type() == at::kLong && pos.dim() == 1 && valid.scalar_type() == at::kBool &&
                valid.dim() == 1 && pos.numel() <= table.size(0) && pos.numel() == valid.numel() && block_size > 0,
                "expected a nonempty int32 page table, matching int64 positions and bool mask, and a positive block size");
    c10::cuda::CUDAGuard guard(pages.device());
    auto slots = at::empty({pos.numel()}, table.options());
    if (pos.numel()) {
        if (uintptr_t(pages.data_ptr()) % 16 == 0 && pages.stride(0) % 16 == 0 && pages.size(1) % 16 == 0)
            launch_pages<uint4>(pages, table, pos, valid, block_size, slots);
        else
            launch_pages<uint8_t>(pages, table, pos, valid, block_size, slots);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return slots;
}
