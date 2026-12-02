// Torch binding + tile heuristic for the sm90 hetero_gemm_chain_v1 / hetero_gemm_segtree_v1 GEMM
// (see gemm_sm90.cuh). Everything here is ownership (tile, splits, swizzle, workspace): bits never depend on it.
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "gemm_sm90.cuh"
#include "../segtree.cuh"

namespace hetero_gemm_sm90 {
namespace {

struct ConfigInfo {
  const char *name;
  int bm, bn, cm, cn;   // tile, cluster
  double eff;           // relative per-tile throughput (heuristic only)
  int maxl;             // segment-tree levels held per tile (hetero_gemm_segtree_v1)
  int park;             // 1: those levels live in a per-CTA global slot (ParkedStack), 0: in registers
  int acc;              // FP32 accumulators per consumer thread (sizes the park slot)
  cutlass::Status (*bf16)(const RunArgs &);
  cutlass::Status (*f32)(const RunArgs &);
  size_t (*ws_bf16)(const RunArgs &);
  size_t (*ws_f32)(const RunArgs &);
  int (*grid)(const RunArgs &);
};

#define CFG(I, NAME, BM, BN, CM, CN, EFF, MAXL, PARK, ACC)                                                      \
  {NAME, BM, BN, CM, CN, EFF, MAXL, PARK, ACC, run_cfg##I##_bf16, run_cfg##I##_f32, ws_cfg##I##_bf16,          \
   ws_cfg##I##_f32, grid_cfg##I}
const ConfigInfo kConfigs[kNumConfigs] = {
    CFG(0, "coop 128x256x64 c1x2", 128, 256, 1, 2, 1.00, 0, 0, 128),
    CFG(1, "coop 128x256x64 c2x1", 128, 256, 2, 1, 0.99, 0, 0, 128),
    CFG(2, "coop 128x128x64 c1x2", 128, 128, 1, 2, 0.88, 0, 0, 64),
    CFG(3, "pingpong 128x128x64 c1x2", 128, 128, 1, 2, 0.90, 0, 0, 128),
    CFG(4, "pingpong 64x128x64 c1x1", 64, 128, 1, 1, 0.78, 0, 0, 64),
    CFG(5, "pingpong 64x64x64 c1x1", 64, 64, 1, 1, 0.62, 0, 0, 32),
    CFG(6, "coop 128x128x64 c1x2 seg1", 128, 128, 1, 2, 0.87, 1, 0, 64),
    CFG(7, "coop 128x128x64 c1x2 park2", 128, 128, 1, 2, 0.85, 2, 1, 64),
    CFG(8, "pingpong 64x128x64 c1x1 seg1", 64, 128, 1, 1, 0.77, 1, 0, 64),
    CFG(9, "pingpong 64x64x64 c1x1 seg2", 64, 64, 1, 1, 0.61, 2, 0, 32),
    CFG(10, "coop 128x256x64 c1x2 park1", 128, 256, 1, 2, 0.97, 1, 1, 128),
    CFG(11, "coop 128x256x64 c2x1 park1", 128, 256, 2, 1, 0.96, 1, 1, 128),
    CFG(12, "pingpong 128x128x64 c1x2 park1", 128, 128, 1, 2, 0.87, 1, 1, 128),
    CFG(13, "coop 256x128x64 c2x1 park1", 256, 128, 2, 1, 0.95, 1, 1, 128),
};
constexpr int kNumV1Configs = 6;   // S = 1 heuristic: the hetero_gemm_chain_v1 table, unchanged
//: the S > 1 twin of each v1 config: same tile and schedule, segment tree on the side (registers or parked)
constexpr int kSegTwin[kNumV1Configs] = {10, 11, 6, 12, 8, 9};
constexpr int kBlockK16 = 4;       // K16 steps per pipeline stage (BK = 64) in every config
#undef CFG

int sm_count(int device) {
  static int counts[64] = {0};
  if (!counts[device]) cudaDeviceGetAttribute(&counts[device], cudaDevAttrMultiProcessorCount, device);
  return counts[device];
}

int ilog2(int64_t n) { return n <= 1 ? 0 : 1 + ilog2(n >> 1); }

//: Ownership only (bits never depend on it): waves x tile area / per-tile efficiency. `ctas_per_tile` > 1 for
//: K splits across CTAs.
double v1_cost(const ConfigInfo &c, int64_t M, int64_t N, int sms, int64_t ctas_per_tile = 1) {
  const int64_t tm = (M + c.bm - 1) / c.bm, tn = (N + c.bn - 1) / c.bn;
  // the persistent grid is a multiple of the cluster size; clusters cover cm x cn tiles
  const int64_t clusters = ((tm + c.cm - 1) / c.cm) * ((tn + c.cn - 1) / c.cn) * ctas_per_tile;
  const int64_t slots = sms / (c.cm * c.cn);
  const int64_t waves = (clusters + slots - 1) / slots;
  // per-SM work per wave is one bm x bn tile (a cluster occupies cm*cn SMs)
  return double(waves) * c.bm * c.bn / c.eff;
}

int choose_impl(int64_t M, int64_t N, int64_t K, int sms) {
  (void)K;
  int best = 0;
  double best_cost = 1e300;
  for (int i = 0; i < kNumV1Configs; ++i) {
    const double cost = v1_cost(kConfigs[i], M, N, sms);
    if (cost < best_cost * 0.999) {
      best_cost = cost;
      best = i;
    }
  }
  return best;
}

struct Choice {
  int cfg, splits, swizzle;
};

//: Why a config cannot run S segments with `splits` K splits on this K; nullptr if it can. The messages are
//: capacity markers (gemm/suite.py lists such variants as skipped, never as passed).
const char *cannot(const ConfigInfo &c, int64_t K, int64_t S, int64_t splits) {
  const int lspc = ilog2(S / splits);
  if (c.maxl < lspc) return "segments in registers (or parked) exceed the config's levels";
  if (c.park && lspc > 0 && (K / S / 16) % kBlockK16) return "parked segments need K/S % 64 == 0";
  // Belt-and-braces for the R5 K-tail fault (H100 R5: parked configs trapped when a CTA's K range ends in a
  // partial 64-wide tile). Fixed in kchain_mainloop.hpp (lspc = 0 runs the plain chain loop); this guard stays
  // on until the H100 confirms the fix with HETERO_SM90_PARK_KTAIL_GUARD=0. Auto never reaches it (at S > 1 the
  // check above already holds; at S = 1 auto picks configs 0-5).
  static const int ktail_guard = [] {
    const char *e = getenv("HETERO_SM90_PARK_KTAIL_GUARD");
    return e ? atoi(e) : 1;
  }();
  if (ktail_guard && c.park && ((K / splits + 15) / 16) % kBlockK16)
    return "parked configs need a full last 64-wide K tile per CTA";
  return nullptr;
}

//: Persistent-scheduler swizzle (ownership only). Rule: 2 when the operands overflow L2 (50 MB on H100) and the
//: tile grid is large in both dims, else 1. OFF by default (always 1) until the H100 sweep settles it: the R2/R4
//: tile sweeps disagree with themselves by more than the effect (8192^3: auto = cfg 0 swizzle 1 timed 1467 us,
//: the same config timed 1708 us later in the same run; swizzle 2 won 8192x14336x4096 by 10% but lost 8192^3).
//: HETERO_SM90_AUTO_SWIZZLE=1 enables the rule; explicit `swizzle` arguments always win.
int choose_swizzle(const ConfigInfo &c, int64_t M, int64_t N, int64_t K) {
  static const int enabled = [] {
    const char *e = getenv("HETERO_SM90_AUTO_SWIZZLE");
    return e ? atoi(e) : 0;
  }();
  if (!enabled) return 1;
  const int64_t tm = (M + c.bm - 1) / c.bm, tn = (N + c.bn - 1) / c.bn;
  const double bytes = 2.0 * double(M + N) * double(K);
  return (bytes > 50e6 && tm >= 8 && tn >= 8) ? 2 : 1;
}

//: (config, splits, swizzle) for S segments (S = 1: hetero_gemm_chain_v1, the v1 pick). Ownership only.
//: S > 1 (hetero_gemm_segtree_v1), on one model whose unit is one bm x bn tile area at full K on one SM:
//:  * splits = 1, the twin of the v1 pick (kSegTwin: same tile and schedule, segment tree on the side). The
//:    128-accumulator tiles (coop 128x256, ping-pong 128x128) park segment 0 in an L2-resident per-CTA slot;
//:    the others keep it in registers. Every other seg-capable config is costed the same way.
//:  * splits > 1: that many CTAs per tile on K/splits each (raw FP32 subtree roots in a workspace, then the
//:    combine kernel): wins when the grid does not fill the machine (small M x narrow N); pays the workspace
//:    round trip, M N (8 splits + 2) bytes at ~2.5 TB/s, plus ~3 us of launch and tail, converted at ~5.5 TFLOP/s
//:    per SM.
//:  * 64-row ping-pong tiles (configs 4, 5, 8, 9) on tall M (>= 16 row tiles, i.e. M > 960) are priced
//:    kTallM64Penalty x: measured 1.4-1.8x slower than the model there (H100 R5 sweep: 1024x1024x14336 cfg 8
//:    70.8 us vs coop 128x128 splits 2 48.2 us; 1024x2048x4096 cfg 8 47.5 vs cfg 6 29.6; 1024x1024x28672 cfg 8
//:    162 vs 89) while at M <= 512 they are often the best plan. Replay over the 56 swept shapes: auto within
//:    1.094x of the best candidate for any factor in [1.1, 2.0] (was 1.515x at 1024x1024x14336).
//:    The S = 1 (v1) pick is unchanged.
constexpr double kTallM64Penalty = 1.5;
Choice choose_seg(int64_t M, int64_t N, int64_t K, int64_t S, int sms) {
  const int c1 = choose_impl(M, N, K, sms);
  if (S <= 1) return {c1, 1, choose_swizzle(kConfigs[c1], M, N, K)};
  const double K0 = 256.0;   // per-tile fixed cost in K elements (prologue / epilogue / pipeline fill)
  Choice best{-1, 1, 1};
  double best_cost = 1e300;
  auto consider = [&](int i, int64_t splits, double cost) {
    if (cannot(kConfigs[i], K, S, splits)) return;
    if (cost < best_cost * 0.999) {
      best_cost = cost;
      best = {i, int(splits), 1};
    }
  };
  auto tile_cost = [&](int i, int64_t splits) {
    const ConfigInfo &c = kConfigs[i];
    const double x = v1_cost(c, M, N, sms, splits);
    return c.bm == 64 && (M + 63) / 64 >= 16 ? x * kTallM64Penalty : x;
  };
  int twin = kSegTwin[c1];
  if (cannot(kConfigs[twin], K, S, 1)) twin = kConfigs[c1].bm >= 128 ? 6 : (kConfigs[c1].bn >= 128 ? 8 : 9);
  consider(twin, 1, tile_cost(twin, 1) * 0.998);   // near-ties go to the twin
  for (int i = kNumV1Configs; i < kNumConfigs; ++i) consider(i, 1, tile_cost(i, 1));
  const double unit_s = 2.0 * (double(K) + K0) / 5.5e12;
  for (int64_t splits = 2; splits <= S; splits *= 2) {
    const double combine_s = double(M) * double(N) * (8.0 * splits + 2.0) / 2.5e12 + 3e-6;
    const double frac = (double(K) / splits + K0) / (double(K) + K0);
    for (int i = 0; i < kNumConfigs; ++i) consider(i, splits, tile_cost(i, splits) * frac + combine_s / unit_s);
  }
  if (best.cfg < 0) best = {c1, int(S), 1};   // splits = S always fits a v1 config
  best.swizzle = choose_swizzle(kConfigs[best.cfg], M, N, K);
  return best;
}

//: Tree over SPL K-split subtree roots (workspace [SPL][M][ldw] FP32, index order), one RNE rounding or raw.
template <int SPL, bool F32OUT>
__global__ void __launch_bounds__(256) combine_kernel(const float *__restrict__ ws, void *__restrict__ out, int M, int N,
                                                      int64_t ldw, int64_t ldc) {
  const int64_t i = int64_t(blockIdx.x) * 256 + threadIdx.x;
  if (i >= int64_t(M) * N) return;
  const int64_t r = i / N, c = i % N;
  const int64_t zs = int64_t(M) * ldw;
  float v[SPL];
#pragma unroll
  for (int z = 0; z < SPL; ++z) v[z] = ws[z * zs + r * ldw + c];
  const float x = hetero_segtree::reduce<SPL>(v);
  if constexpr (F32OUT) {
    static_cast<float *>(out)[r * ldc + c] = x;
  } else {
    uint32_t pk;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pk) : "f"(0.0f), "f"(x));
    static_cast<uint16_t *>(out)[r * ldc + c] = uint16_t(pk & 0xffffu);
  }
}

template <int SPL>
void combine(const at::Tensor &ws, at::Tensor &out, int M, int N, cudaStream_t st) {
  const int64_t total = int64_t(M) * N;
  const int blocks = int((total + 255) / 256);
  if (out.scalar_type() == at::kFloat)
    combine_kernel<SPL, true><<<blocks, 256, 0, st>>>(ws.data_ptr<float>(), out.data_ptr(), M, N, N, out.stride(0));
  else
    combine_kernel<SPL, false><<<blocks, 256, 0, st>>>(ws.data_ptr<float>(), out.data_ptr(), M, N, N, out.stride(0));
}

//: a [M,K] bf16, b [N,K] bf16 (row-major, 16-byte row pitch), out [M, ldc] bf16/fp32 with ldc >= n and
//: ldc 16-byte aligned; only columns [0, n) are written. cfg < 0: heuristic. swizzle <= 0: heuristic; raster:
//: scheduler knob. S: segments (hetero_gemm_segtree_v1; 1 = hetero_gemm_chain_v1); splits <= 0: heuristic.
//: Returns [config, splits, swizzle].
std::vector<int64_t> run_gemm(const at::Tensor &a, const at::Tensor &b, at::Tensor out, int64_t n, int64_t cfg,
                              int64_t swizzle, int64_t raster, int64_t S, int64_t splits) {
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2, "gemm_sm90: 2-D");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16, "gemm_sm90: bf16 operands");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat, "gemm_sm90: bf16/fp32 out");
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K && n == N && out.size(0) == M && out.size(1) >= N, "gemm_sm90: shapes");
  TORCH_CHECK(K > 0 && K % 8 == 0, "gemm_sm90: K % 8 == 0");
  TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1 && out.stride(1) == 1, "gemm_sm90: unit inner stride");
  TORCH_CHECK(a.stride(0) % 8 == 0 && b.stride(0) % 8 == 0, "gemm_sm90: 16-byte operand row pitch");
  const bool f32 = out.scalar_type() == at::kFloat;
  TORCH_CHECK(out.stride(0) % (f32 ? 4 : 8) == 0, "gemm_sm90: 16-byte output row pitch");
  TORCH_CHECK(S >= 1 && S <= 32 && (S & (S - 1)) == 0, "gemm_sm90: segments S power of two <= 32");
  TORCH_CHECK(S == 1 || K % (16 * S) == 0, "gemm_sm90: segments need K % (16 S) == 0");
  if (M == 0 || N == 0) return {-1, 0, 0};
  const c10::cuda::CUDAGuard guard(a.device());
  const int sms = sm_count(a.device().index());
  if (cfg < 0 || splits <= 0) {
    const Choice ch = choose_seg(M, N, K, S, sms);
    if (cfg < 0) cfg = ch.cfg;
    if (splits <= 0) {
      // a forced config keeps the heuristic's splits if it can take them, else the fewest it can
      splits = ch.splits;
      while (splits < S && cannot(kConfigs[cfg], K, S, splits)) splits *= 2;
      if (cannot(kConfigs[cfg], K, S, splits)) splits = S;
    }
  }
  TORCH_CHECK(cfg < kNumConfigs, "gemm_sm90: config ", cfg);
  TORCH_CHECK(splits >= 1 && S % splits == 0, "gemm_sm90: splits must divide S");
  const ConfigInfo &c = kConfigs[cfg];
  if (const char *why = cannot(c, K, S, splits))
    TORCH_CHECK(false, "gemm_sm90: config ", c.name, " (", c.park ? "parked" : "register", " stack, 2^", c.maxl,
                " segments): S / splits = ", S / splits, ": ", why, " (use more splits or another config)");
  if (swizzle <= 0) swizzle = choose_swizzle(c, M, N, K);
  const int lspc = ilog2(S / splits);
  RunArgs r{};
  r.a = a.data_ptr();
  r.b = b.data_ptr();
  r.d = out.data_ptr();
  r.M = int(M);
  r.N = int(N);
  r.K = int(K);
  r.lda = a.stride(0);
  r.ldb = b.stride(0);
  r.ldd = out.stride(0);
  r.sm_count = sms;
  r.swizzle = int(swizzle);
  r.raster = int(raster);
  r.stream = at::cuda::getCurrentCUDAStream();
  // this launch's K range per batch, and its segments: K/splits elements, 2^lspc segments of K/S each
  r.K = int(K / splits);
  r.seg_k16 = S == 1 ? int((K + 15) / 16) : int(K / S / 16);
  r.lspc = lspc;
  at::Tensor part;   // splits > 1: [splits][M][N] FP32 subtree roots
  const bool raw = f32 || splits > 1;
  if (splits > 1) {
    part = at::empty({splits, M, N}, a.options().dtype(at::kFloat));
    r.d = part.data_ptr();
    r.ldd = N;
    r.L = int(splits);
    r.bsd = M * N;
  }
  at::Tensor park;   // parked configs with lspc > 0: one slot per persistent CTA, reused by every tile it runs
  if (c.park && lspc > 0) {
    r.park_slots = c.grid(r);
    park = at::empty({int64_t(r.park_slots) * lspc * 2 * cutlass::NumThreadsPerWarpGroup * c.acc},
                     a.options().dtype(at::kFloat));
    r.park = park.data_ptr<float>();
  }
  const size_t ws = raw ? c.ws_f32(r) : c.ws_bf16(r);
  at::Tensor wst;
  if (ws) {
    wst = at::empty({int64_t(ws)}, a.options().dtype(at::kByte));
    r.workspace = wst.data_ptr();
  }
  const cutlass::Status st = raw ? c.f32(r) : c.bf16(r);
  TORCH_CHECK(st == cutlass::Status::kSuccess, "gemm_sm90: config ", c.name, " failed: ",
              cutlass::cutlassGetStatusString(st));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (splits > 1) {
    switch (splits) {
    case 2: combine<2>(part, out, int(M), int(N), r.stream); break;
    case 4: combine<4>(part, out, int(M), int(N), r.stream); break;
    case 8: combine<8>(part, out, int(M), int(N), r.stream); break;
    case 16: combine<16>(part, out, int(M), int(N), r.stream); break;
    default: combine<32>(part, out, int(M), int(N), r.stream); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {cfg, splits, swizzle};
}

//: [config, splits, swizzle] the heuristic picks for (M, N, K, S) on this device.
std::vector<int64_t> choose(int64_t M, int64_t N, int64_t K, int64_t S) {
  int dev = 0;
  cudaGetDevice(&dev);
  const Choice c = choose_seg(M, N, K, S, sm_count(dev));
  return {c.cfg, c.splits, c.swizzle};
}

//: [config, splits, swizzle] for an explicit SM count (host-only planning; no device needed).
std::vector<int64_t> choose_for(int64_t M, int64_t N, int64_t K, int64_t S, int64_t sms) {
  const Choice c = choose_seg(M, N, K, S, int(sms));
  return {c.cfg, c.splits, c.swizzle};
}

//: "" if config i can run (K, S, splits), else the reason.
std::string config_cannot(int64_t i, int64_t K, int64_t S, int64_t splits) {
  TORCH_CHECK(i >= 0 && i < kNumConfigs, "config index");
  const char *w = cannot(kConfigs[i], K, S, splits);
  return w ? w : "";
}

int64_t config_maxl(int64_t i) {
  TORCH_CHECK(i >= 0 && i < kNumConfigs, "config index");
  return kConfigs[i].maxl;
}

std::string config_name(int64_t i) {
  TORCH_CHECK(i >= 0 && i < kNumConfigs, "config index");
  return kConfigs[i].name;
}

int64_t num_configs() { return kNumConfigs; }

}  // namespace
}  // namespace hetero_gemm_sm90

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm", &hetero_gemm_sm90::run_gemm,
        "hetero_gemm_chain_v1 / segtree_v1 wgmma GEMM; returns [config, splits, swizzle]", py::arg("a"), py::arg("b"),
        py::arg("out"), py::arg("n"), py::arg("cfg") = -1, py::arg("swizzle") = 0, py::arg("raster") = 0,
        py::arg("S") = 1, py::arg("splits") = 0);
  m.def("choose", &hetero_gemm_sm90::choose, py::arg("M"), py::arg("N"), py::arg("K"), py::arg("S") = 1);
  m.def("choose_for", &hetero_gemm_sm90::choose_for, py::arg("M"), py::arg("N"), py::arg("K"), py::arg("S"),
        py::arg("sms"));
  m.def("config_cannot", &hetero_gemm_sm90::config_cannot);
  m.def("config_maxl", &hetero_gemm_sm90::config_maxl);
  m.def("config_name", &hetero_gemm_sm90::config_name);
  m.def("num_configs", &hetero_gemm_sm90::num_configs);
}
