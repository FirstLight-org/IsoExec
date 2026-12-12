// SPDX-License-Identifier: Apache-2.0
// Host-side recipe table and launch-plan helpers (no device code).
#pragma once
#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <cstdint>
#include <cstdlib>

namespace norms_sm90 {

// RECIPE (forward): the numerical schedule of isoexec/ops/schedule_policy.py::NORMS_SM90. Lv interleaved
// lanes = the largest power of two <= policy.lanes(accumulators) dividing N / 8 (one segment per row), run as
// L threads of A chains (Lv = L * A) over K chunks of 8 columns per thread. RMSNorm and add + RMSNorm
// (recipe v2): 128 accumulators, so Lv = 128 at N % 1024 == 0, 64 at N % 1024 == 512, 32 at
// N % 512 == 256;
// the gated out-norm (recipe v1): 32 accumulators. N = 128 and 384 give 16 lanes under both. Changing this
// changes the arithmetic and requires a recipe version bump.
struct Lanes {
  int L, K, A;
};

inline bool fwd_supported(int64_t n) { return n > 0 && (n % 256 == 0 || n == 128 || n == 384); }

// Chains per thread for K chunks of a 32-thread row: Lv / 32 = the largest power of two <= cap / 32 dividing K.
constexpr int fwd_chains(int K, int cap) { return cap >= 128 && K % 4 == 0 ? 4 : cap >= 64 && K % 2 == 0 ? 2 : 1; }

inline Lanes fold_lanes(int64_t n, int cap) {
  if (n % 256 == 0)
    return {32, int(n / 256), fwd_chains(int(n / 256), cap)};
  TORCH_CHECK(n == 128 || n == 384, "norms_sm90: unsupported width ", n,
              " (the forward recipes cover N % 256 == 0, 128 and 384)");
  return {16, int(n / 128), 1};
}

// RMSNorm and fused add + RMSNorm (recipe v2): policy.lanes(128).
constexpr int kRmsAccumulators = 128;
inline Lanes fwd_lanes(int64_t n) { return fold_lanes(n, kRmsAccumulators); }
// Gated out-norm (recipe v1): policy.lanes(32).
constexpr int kGatedAccumulators = 32;
inline Lanes gated_lanes(int64_t n) { return fold_lanes(n, kGatedAccumulators); }

// Backward lanes: a shape-dependent execution choice; fixed for identical inputs.
inline Lanes bwd_lanes(int64_t n) {
  if (n % 1024 == 0)
    return {128, int(n / 1024), 1};
  if (n % 256 == 0)
    return {32, int(n / 256), 1};
  TORCH_CHECK(n == 128 || n == 384, "norms_sm90: unsupported width ", n);
  return {16, int(n / 128), 1};
}

// EXECUTION PLAN (forward): threads per CTA (rows per block = threads / L). Never enters the
// arithmetic. Narrow rows pack 8 rows into a 128-thread CTA once there are enough of them.
inline int fwd_threads(Lanes l, int64_t rows) { return l.L >= 32 || rows < 256 ? 32 : 128; }

// EXECUTION PLAN (forward): which kernel runs a row. Never enters the arithmetic -- all of them run the same
// lane chains on the same values in the same order (fwd.cuh).
//   Quad    A = 4 (Lv = 128): one row per 4-warp CTA, warp q runs chain q on its own chunks, one barrier
//           (rms_fwd_quad). Measured on H100 (section51 norms bench, 2026-12-11) the fastest at hidden 2048
//           and 5120 from 64 rows to 16k rows (decode 5120 x 80: 2.34 us vs 2.72 for v1's best plan).
//   Narrow  one row per warp, its threads running all A chains (rms_fwd), many rows of a moderate width;
//   Wide    one row per 4-warp CTA, one warp folds the whole row as it arrives while the others join,
//           store and normalize their chunks (rms_fwd_wide): the latency plan for few rows at A < 4;
//   Staged  one row per 4-warp CTA, each operand read once, squares staged in shared memory
//           (rms_fwd_staged): the bandwidth plan for many wide rows at A < 4.
// At A < 4 the thresholds are v1's (measured 2026-12-10): K = 8 Wide through 1024 rows with the residual
// join and 4096 without; K >= 16 Wide through 1024 rows, Staged above. ``fwd_plan_override`` forces one plan
// (tests and benchmarks: 1 narrow, 2 wide, 3 staged, 4 quad where A = 4).
enum class Plan { Narrow, Wide, Staged, Quad };
inline int &fwd_plan_override() { static int v = 0; return v; }
inline Plan fwd_plan(int64_t rows, int K, int A, bool res = false) {
  switch (fwd_plan_override()) {
  case 1: return Plan::Narrow;
  case 2: if (K >= 4) return Plan::Wide; break;
  case 3: if (K >= 4) return Plan::Staged; break;
  case 4: if (A == 4) return Plan::Quad; break;
  default: break;
  }
  if (A == 4)
    return Plan::Quad;
  if (K < 4)
    return Plan::Narrow;
  if (K <= 8)
    return rows <= (res ? 1024 : 4096) ? Plan::Wide : Plan::Narrow;
  return rows <= 1024 ? Plan::Wide : Plan::Staged;
}

// EXECUTION PLAN (gated forward): rows per lane group (1, 2 or 4). Never enters the arithmetic.
inline int &gated_rows_override() { static int v = 0; return v; }
inline int gated_rows_per_group(int64_t rows, int K) {
  if (gated_rows_override())
    return gated_rows_override();
  return rows >= 16384 ? 2 : 1;
}

// EXECUTION PLAN (gated forward): load x and the gate with an L2 evict_first policy (a cache hint; never
// enters the arithmetic). Measured on H100 (section51 norms bench, 128-wide value heads, 2026-12-10): the
// hint wins at 16k rows (-3%) and 64k-96k rows (35B 16k-token prefill 18.7 -> 16.0 us, 27B 4k-token
// 27.4 -> 25.3 us) and loses at 36k-41k rows (35B 10240-token chunk, 27B veRL 3072 x 12: +6-7%) and from
// 160k rows (27B 8192-token chunk, 35B trainer 20480 x 8: +3%). ``gated_once_override`` forces it
// (-1 measured choice, 0 off, 1 on; tests and benchmarks).
inline int &gated_once_override() { static int v = -1; return v; }
inline bool gated_stream_once(int64_t rows) {
  if (gated_once_override() >= 0)
    return gated_once_override() != 0;
  return rows < 32768 || (rows >= 49152 && rows <= 131072);
}

// A 16-byte-aligned gate row (base and both strides) may use 128-bit loads; otherwise the kernel
// reads it with 32-bit loads (the host has already ensured 4-byte alignment).
inline bool aligned16(const at::Tensor &z) {
  return uintptr_t(z.data_ptr()) % 16 == 0 && (z.stride(0) * 2) % 16 == 0 && (z.stride(1) * 2) % 16 == 0;
}

// ISOEXEC_NORMS_SM90_PDL (default on, like ISOEXEC_MM_SM90_PDL): forward kernels are launched with
// programmatic stream serialization. Schedule only (see common.cuh::pdl_wait).
inline bool fwd_pdl() {
  static const bool on = [] {
    const char *e = std::getenv("ISOEXEC_NORMS_SM90_PDL");
    return !(e && (e[0] == '0' || e[0] == 'f' || e[0] == 'n'));
  }();
  return on;
}

struct Bands {
  int64_t bands;
  int iters;
};

// EXECUTION PLAN (backward): retain the existing measured band plan. Each 128-thread CTA
// iterates `iters` times over 128/L rows (one row for L = 128). The deterministic dW change
// does not retune this plan; its <=1024 bands bound FP32 partial storage to 4096*N bytes.
inline Bands bwd_bands(Lanes l, int64_t rows, int64_t n, bool gated) {
  int64_t rpi = l.L <= 32 ? 128 / l.L : 1;
  int64_t units = (rows + rpi - 1) / rpi;
  int64_t target = rows * n / (gated ? 16384 : 65536), p2 = 256;
  while (p2 < 1024 && p2 * 3 / 2 < target)
    p2 *= 2;
  int64_t bands = units < p2 ? units : p2;
  int64_t iters = (units + bands - 1) / bands;
  bands = (units + iters - 1) / iters;
  return {bands, int(iters)};
}

} // namespace norms_sm90
