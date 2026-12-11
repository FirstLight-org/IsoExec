// SPDX-License-Identifier: Apache-2.0
// Engine token gather and trainer sampled-path entry points: a further extension built from this directory
// (logprobs_sm90/_rows_extension.py). It includes logprobs.cu, so the leaf states (leaf_state_body via
// leaf_state / leaf_state_split) and the row merge (merge_leaves) are that file's code, not a copy, and
// logprobs.cu stays the source sm100 mirrors. Nothing here reduces: every value is the recipe's
// (v - M) - L32 at one column, with (M, L32) from merge_leaves over the G leaf states in leaf order.

#include "logprobs.cu"

#include <vector>

namespace logprobs_sm90 {
namespace {

// Engine token logprobs, merge fused into the gather: the (M, L32) of merge_write_rows (thread 0 evaluates
// merge_leaves on the packed leaf states) and out[row, k] = (v - M) - L32 at column ids[row, k], the
// expression the full-row write evaluates at that column, so the result is full_rows(x)[row, ids[row, k]]
// bit for bit without writing the [rows, V] row. An id outside [0, V) gives NaN.
template <class T, bool TEMP, class I>
__global__ __launch_bounds__(128) void merge_gather_rows(float *__restrict__ out, const T *__restrict__ x,
                                                         int64_t stride, int64_t vocab,
                                                         const I *__restrict__ ids, int64_t is0, int64_t is1,
                                                         int K, const float *__restrict__ leaves,
                                                         const float *__restrict__ temp) {
  int row = blockIdx.x;
  __shared__ float ml[2];
  if (threadIdx.x == 0) {
    float M;
    double ls;
    merge_leaves(leaves + int64_t(row) * 2 * G, leaves + int64_t(row) * 2 * G + G, M, ls);
    ml[0] = M;
    ml[1] = float(ls);
  }
  __syncthreads();
  float M = ml[0], L32 = ml[1];
  float t = 1.f;
  if constexpr (TEMP)
    t = *temp;
  const T *xr = x + int64_t(row) * stride;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    int64_t c = int64_t(ids[int64_t(row) * is0 + int64_t(k) * is1]);
    out[int64_t(row) * K + k] =
        (c >= 0 && c < vocab) ? __fsub_rn(__fsub_rn(value<T, TEMP>(xr[c], t), M), L32) : __builtin_nanf("");
  }
}

// Trainer sampled path, per rank: route each target to this shard. local_t = t - vocab_start when the target is
// valid and in the shard, else -1; valid = 0 <= t < vocab; raw = widen(x[row, local_t]) when in the shard, else
// -0.0 (the all-reduce's neutral element across ranks).
template <class T>
__global__ __launch_bounds__(128) void route_targets(const T *__restrict__ x, int64_t stride,
                                                     const int64_t *__restrict__ t, int64_t vocab_start,
                                                     int64_t width, int64_t vocab, int rows,
                                                     int64_t *__restrict__ local_t, bool *__restrict__ valid,
                                                     float *__restrict__ raw) {
  int row = blockIdx.x * 128 + threadIdx.x;
  if (row >= rows)
    return;
  int64_t tg = t[row];
  bool ok = tg >= 0 && tg < vocab;
  bool in = ok && tg >= vocab_start && tg < vocab_start + width;
  int64_t lt = in ? tg - vocab_start : -1;
  local_t[row] = lt;
  valid[row] = ok;
  raw[row] = in ? widen(x[int64_t(row) * stride + lt]) : -0.0f;
}

// Row merge reading the rank-ordered gathered leaf states [world, 2, rows, ll] (M plane, S plane) directly:
// leaf g = w * ll + j. Loads the G leaves and evaluates merge_leaves, so the bits are merge_rows'. Sampled value
// v = raw[row] (the all-reduced owner value); out = valid ? (v - M) - L32 : 0; lse = M + logS (double).
__global__ __launch_bounds__(128) void merge_gathered(const float *__restrict__ st, int world, int ll, int rows,
                                                      const bool *__restrict__ valid,
                                                      const float *__restrict__ raw, float *__restrict__ out,
                                                      double *__restrict__ lse) {
  int row = blockIdx.x * 128 + threadIdx.x;
  if (row >= rows)
    return;
  float mg[G], sg[G];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    int w = g / ll, j = g % ll;
    const float *base = st + int64_t(w) * 2 * rows * ll;
    mg[g] = base[int64_t(row) * ll + j];
    sg[g] = base[int64_t(rows) * ll + int64_t(row) * ll + j];
  }
  float M;
  double ls;
  merge_leaves(mg, sg, M, ls);
  float L32 = float(ls);
  lse[row] = double(M) + ls;
  out[row] = valid[row] ? __fsub_rn(__fsub_rn(raw[row], M), L32) : 0.f;
}

}  // namespace
}  // namespace logprobs_sm90

using namespace logprobs_sm90;

// Engine token logprobs in one call: two launches (leaf states; fused merge + gather of ids [rows, K]),
// [rows, K] fp32 out. Bitwise full_rows_cuda(x, temperature).gather(1, ids) for ids in [0, V).
at::Tensor token_rows_cuda(const at::Tensor &x, const at::Tensor &ids, const c10::optional<at::Tensor> &temperature) {
  check_rows(x);
  const at::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(ids.is_cuda() && ids.dim() == 2 && ids.size(0) == x.size(0) &&
                  (ids.scalar_type() == at::kLong || ids.scalar_type() == at::kInt),
              "logprobs_sm90: ids must be CUDA int64/int32 [rows, K]");
  int rows = x.size(0), V = x.size(1), K = ids.size(1);
  auto fopt = x.options().dtype(at::kFloat);
  auto out = at::empty({rows, K}, fopt);
  if (rows == 0 || K == 0)
    return out;
  TORCH_CHECK(V % (G * STRIP) == 0, "logprobs_sm90: vocab must be a multiple of 64");
  int L = V / G;
  auto leaves = at::empty({rows, 2 * G}, fopt);
  const float *tp = temp_ptr(temperature);
  bool xbf = x.dtype() == at::kBFloat16, i64 = ids.scalar_type() == at::kLong;
  auto stream = at::cuda::getCurrentCUDAStream();
  float *lp = leaves.data_ptr<float>();
  int threads = K >= 128 ? 128 : (K > 32 ? 64 : 32);
#define TOK(T, TEMP)                                                                                 \
  {                                                                                                  \
    leaf_state_split<T, TEMP><<<dim3(rows, G), LANES, 0, stream>>>(                                  \
        reinterpret_cast<const T *>(x.data_ptr()), x.stride(0), L, lp, tp);                          \
    if (i64)                                                                                         \
      merge_gather_rows<T, TEMP, int64_t><<<rows, threads, 0, stream>>>(                             \
          out.data_ptr<float>(), reinterpret_cast<const T *>(x.data_ptr()), x.stride(0), V,          \
          ids.data_ptr<int64_t>(), ids.stride(0), ids.stride(1), K, lp, tp);                         \
    else                                                                                             \
      merge_gather_rows<T, TEMP, int32_t><<<rows, threads, 0, stream>>>(                             \
          out.data_ptr<float>(), reinterpret_cast<const T *>(x.data_ptr()), x.stride(0), V,          \
          ids.data_ptr<int32_t>(), ids.stride(0), ids.stride(1), K, lp, tp);                         \
    return out;                                                                                      \
  }
  if (xbf && tp) TOK(bf16, true)
  if (xbf && !tp) TOK(bf16, false)
  if (!xbf && tp) TOK(float, true)
  TOK(float, false)
#undef TOK
}

// Trainer sampled forward, this rank's half: leaf states into st [2, rows, ll] (M plane, S plane) and the target
// routing (local_t, valid, raw). One call, two launches. vocab = width * G / ll.
std::vector<at::Tensor> sampled_local_cuda(const at::Tensor &x, const at::Tensor &t, int64_t leaves_local,
                                           int64_t vocab_start) {
  check_rows(x);
  const at::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kLong && t.dim() == 1 && t.size(0) == x.size(0) &&
                  t.is_contiguous(), "logprobs_sm90: target must be contiguous int64 [rows]");
  int rows = x.size(0), V = x.size(1);
  TORCH_CHECK(leaves_local > 0 && G % leaves_local == 0 && V % (leaves_local * STRIP) == 0,
              "logprobs_sm90: leaf geometry");
  auto fopt = x.options().dtype(at::kFloat);
  auto st = at::empty({2, rows, leaves_local}, fopt);
  auto local_t = at::empty({rows}, t.options());
  auto valid = at::empty({rows}, t.options().dtype(at::kBool));
  auto raw = at::empty({rows}, fopt);
  if (rows == 0)
    return {st, local_t, valid, raw};
  int L = V / leaves_local;
  int64_t vocab = int64_t(V) * (G / leaves_local);
  auto stream = at::cuda::getCurrentCUDAStream();
  float *mp = st.data_ptr<float>(), *sp = mp + int64_t(rows) * leaves_local;
#define LOCAL(T)                                                                                     \
  {                                                                                                  \
    leaf_state<T, false><<<dim3(rows, leaves_local), LANES, 0, stream>>>(                            \
        reinterpret_cast<const T *>(x.data_ptr()), x.stride(0), L, mp, sp, int(leaves_local), nullptr); \
    route_targets<T><<<(rows + 127) / 128, 128, 0, stream>>>(                                        \
        reinterpret_cast<const T *>(x.data_ptr()), x.stride(0), t.data_ptr<int64_t>(), vocab_start, V, \
        vocab, rows, local_t.data_ptr<int64_t>(), valid.data_ptr<bool>(), raw.data_ptr<float>());    \
  }
  if (x.dtype() == at::kBFloat16)
    LOCAL(bf16)
  else
    LOCAL(float)
#undef LOCAL
  return {st, local_t, valid, raw};
}

// Trainer sampled forward, the merge: gathered [world, 2, rows, ll] rank-ordered leaf states (world 1: st),
// valid and raw (all-reduced across ranks). Returns (out fp32 [rows], lse fp64 [rows]).
std::vector<at::Tensor> sampled_merge_cuda(const at::Tensor &gathered, int64_t world, const at::Tensor &valid,
                                           const at::Tensor &raw) {
  const at::cuda::CUDAGuard guard(gathered.device());
  int rows = raw.size(0);
  TORCH_CHECK(world > 0 && G % world == 0 && gathered.is_contiguous() && gathered.dtype() == at::kFloat &&
                  gathered.numel() == int64_t(2) * rows * G, "logprobs_sm90: gathered leaf states");
  auto out = at::empty({rows}, raw.options());
  auto lse = at::empty({rows}, raw.options().dtype(at::kDouble));
  if (rows == 0)
    return {out, lse};
  merge_gathered<<<(rows + 127) / 128, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      gathered.data_ptr<float>(), int(world), int(G / world), rows, valid.data_ptr<bool>(), raw.data_ptr<float>(),
      out.data_ptr<float>(), lse.data_ptr<double>());
  return {out, lse};
}
