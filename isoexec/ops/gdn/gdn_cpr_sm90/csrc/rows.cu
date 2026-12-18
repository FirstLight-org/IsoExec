// SPDX-License-Identifier: Apache-2.0
// Decode-step row bookkeeping for GDN CPR pools, in one launch per step (the same kernel as gdn_cpr_sm100).
//
// Per pool it computes what the decode step otherwise runs as an ATen/Triton chain per layer:
//   rows   = slot2row[clamp(slots, 0, map_n - 1)]
//   lane32 = where(rows32 > 0, rows32, -1)                 (the null row 0 is the core's NULL lane)
//   clock += 1; last_used[rows] = clock                    (the LRU stamp)
//   pos32  = the record position of row (head 0, copy 0), 0 for the null row   (optional: the decode
//            kernel's position hint; it re-reads its own copy and traps on a mismatch, decode.cu)
// Index arithmetic only: no value is rounded. The LRU stamp is written before the recurrent decode
// rather than after it; nothing in between reads `clock` or `last_used` (the host reads them only
// between steps) and `slot2row` is written only by the host between steps, so the state after the
// step is the same. No atomics: duplicate rows (the null row 0 of padded lanes) store the same value.
//
// One CTA per pool, up to kMaxPools pools per launch, all sharing the step's slot ids.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "state.cuh"

namespace gdn_cpr {
namespace {

constexpr int kMaxPools = 40;

struct PoolRows {
  const int64_t *map;
  int64_t map_n;
  int *rows32;
  int *lane32;
  int64_t *clock;
  int64_t *last_used;
  const char *pos_base;   // the pool's record bytes + Rec::POS (nullptr: no positions)
  int64_t pos_stride;     // bytes per row (hv records)
  int *pos32;
};

struct BatchRows {
  PoolRows p[kMaxPools];
};

template <class S>
__global__ void decode_rows_kernel(const S *__restrict__ slots, int64_t sstride, int n,
                                   const __grid_constant__ BatchRows B) {
  const PoolRows &P = B.p[blockIdx.x];
  // Every thread reads the old clock before thread 0 advances it (the barrier below).
  const int64_t c = P.clock[0] + 1;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    int64_t s = static_cast<int64_t>(slots[int64_t(i) * sstride]);
    s = s < 0 ? 0 : (s > P.map_n - 1 ? P.map_n - 1 : s);
    const int64_t r = P.map[s];
    const int r32 = static_cast<int>(r);
    P.rows32[i] = r32;
    P.lane32[i] = r32 > 0 ? r32 : -1;
    P.last_used[r] = c;
    if (P.pos_base != nullptr) P.pos32[i] = r32 > 0 ? *reinterpret_cast<const int *>(P.pos_base + r * P.pos_stride) : 0;
  }
  __syncthreads();
  if (threadIdx.x == 0)
    P.clock[0] = c;
}

// The positions of `lanes` (record rows, negative = NULL lane -> 0) in each of up to kMaxPools pools.
struct BatchPos {
  const char *pos_base[kMaxPools];
  int64_t pos_stride[kMaxPools];
  int *pos32[kMaxPools];
};
__global__ void decode_positions_kernel(const int *__restrict__ lanes, int n, const __grid_constant__ BatchPos B) {
  const int k = blockIdx.x;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int r = lanes[i];
    // The standalone convention (ops.py: negative = NULL, row 0 is a row like any other), the same one decode
    // applies to slot_in. Only decode_rows maps the engine's null row 0 to the NULL lane -1 first.
    B.pos32[k][i] = r >= 0 ? *reinterpret_cast<const int *>(B.pos_base[k] + int64_t(r) * B.pos_stride[k]) : 0;
  }
}

inline int64_t record_pos_offset() { return Rec::POS; }
inline int64_t record_bytes() { return Rec::BYTES; }

void pos_of(const at::Tensor &records, at::Tensor &pos32, int64_t n, const char **base, int64_t *stride, int **out) {
  TORCH_CHECK(records.is_cuda() && records.dim() == 3 && records.scalar_type() == at::kByte && records.is_contiguous() &&
                  records.size(2) == record_bytes(),
              "gdn_cpr_sm90.decode_rows: records must be the pool's contiguous uint8 [rows, hv, RECORD_BYTES] tensor");
  TORCH_CHECK(pos32.scalar_type() == at::kInt && pos32.numel() == n && pos32.is_contiguous(),
              "gdn_cpr_sm90.decode_rows: pos32 must be contiguous int32 [n]");
  *base = static_cast<const char *>(records.data_ptr()) + record_pos_offset();
  *stride = records.size(1) * records.size(2);
  *out = pos32.data_ptr<int>();
}

PoolRows pool_of(const at::Tensor &map, at::Tensor &rows32, at::Tensor &lane32, const at::Tensor &clock,
                 const at::Tensor &last_used, int64_t n) {
  TORCH_CHECK(map.is_cuda() && map.dim() == 1 && map.scalar_type() == at::kLong && map.numel() > 0 &&
                  map.stride(0) == 1,
              "gdn_cpr_sm90.decode_rows: slot2row must be a non-empty contiguous CUDA int64 vector");
  TORCH_CHECK(rows32.scalar_type() == at::kInt && lane32.scalar_type() == at::kInt && rows32.numel() == n &&
                  lane32.numel() == n && rows32.is_contiguous() && lane32.is_contiguous(),
              "gdn_cpr_sm90.decode_rows: rows32/lane32 must be contiguous int32 [n]");
  TORCH_CHECK(clock.scalar_type() == at::kLong && clock.numel() == 1 && last_used.scalar_type() == at::kLong &&
                  last_used.dim() == 1 && last_used.is_contiguous(),
              "gdn_cpr_sm90.decode_rows: clock must be an int64 scalar and last_used a contiguous int64 vector");
  return PoolRows{map.data_ptr<int64_t>(), map.numel(), rows32.data_ptr<int>(), lane32.data_ptr<int>(),
                  clock.data_ptr<int64_t>(), last_used.data_ptr<int64_t>(), nullptr, 0, nullptr};
}

}  // namespace

// maps / rows32s / lane32s / clocks / last_useds: one entry per pool, in the same order.
void decode_rows(const at::Tensor &slots, const std::vector<at::Tensor> &maps, std::vector<at::Tensor> rows32s,
                 std::vector<at::Tensor> lane32s, const std::vector<at::Tensor> &clocks,
                 const std::vector<at::Tensor> &last_useds, const std::vector<at::Tensor> &records,
                 std::vector<at::Tensor> pos32s) {
  TORCH_CHECK(slots.is_cuda() && slots.dim() == 1 &&
                  (slots.scalar_type() == at::kInt || slots.scalar_type() == at::kLong),
              "gdn_cpr_sm90.decode_rows: slots must be a 1-D CUDA int32/int64 tensor");
  const size_t L = maps.size();
  TORCH_CHECK(rows32s.size() == L && lane32s.size() == L && clocks.size() == L && last_useds.size() == L,
              "gdn_cpr_sm90.decode_rows: one map/rows32/lane32/clock/last_used per pool");
  TORCH_CHECK(records.size() == pos32s.size() && (records.empty() || records.size() == L),
              "gdn_cpr_sm90.decode_rows: records/pos32 must be empty or one per pool");
  const int64_t n = slots.numel();
  if (n == 0 || L == 0)
    return;
  const c10::cuda::CUDAGuard guard(slots.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  // Lanes beyond one block loop in-thread: one CTA per pool, so each clock advances exactly once.
  const int threads = n >= 1024 ? 1024 : (n <= 32 ? 32 : int((n + 31) / 32 * 32));
  for (size_t base = 0; base < L; base += kMaxPools) {
    const int cnt = int(L - base < size_t(kMaxPools) ? L - base : size_t(kMaxPools));
    BatchRows B{};
    for (int j = 0; j < cnt; ++j)
    {
      B.p[j] = pool_of(maps[base + j], rows32s[base + j], lane32s[base + j], clocks[base + j],
                       last_useds[base + j], n);
      if (!records.empty())
        pos_of(records[base + j], pos32s[base + j], n, &B.p[j].pos_base, &B.p[j].pos_stride, &B.p[j].pos32);
    }
    if (slots.scalar_type() == at::kInt)
      decode_rows_kernel<int><<<cnt, threads, 0, stream>>>(slots.data_ptr<int>(), slots.stride(0), int(n), B);
    else
      decode_rows_kernel<int64_t><<<cnt, threads, 0, stream>>>(slots.data_ptr<int64_t>(), slots.stride(0),
                                                                int(n), B);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

// Positions only (lanes already resolved): one launch for every pool of a step, as decode_rows does.
void decode_positions(const at::Tensor &lanes, const std::vector<at::Tensor> &records, std::vector<at::Tensor> pos32s) {
  TORCH_CHECK(lanes.is_cuda() && lanes.dim() == 1 && lanes.scalar_type() == at::kInt && lanes.is_contiguous(),
              "gdn_cpr_sm90.decode_positions: lanes must be a contiguous CUDA int32 vector");
  TORCH_CHECK(records.size() == pos32s.size(), "gdn_cpr_sm90.decode_positions: one pos32 per pool");
  const int64_t n = lanes.numel();
  if (n == 0 || records.empty()) return;
  const c10::cuda::CUDAGuard guard(lanes.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = n >= 1024 ? 1024 : (n <= 32 ? 32 : int((n + 31) / 32 * 32));
  for (size_t base = 0; base < records.size(); base += kMaxPools) {
    const int cnt = int(records.size() - base < size_t(kMaxPools) ? records.size() - base : size_t(kMaxPools));
    BatchPos B{};
    for (int j = 0; j < cnt; ++j) pos_of(records[base + j], pos32s[base + j], n, &B.pos_base[j], &B.pos_stride[j], &B.pos32[j]);
    decode_positions_kernel<<<cnt, threads, 0, stream>>>(lanes.data_ptr<int>(), int(n), B);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

}  // namespace gdn_cpr
