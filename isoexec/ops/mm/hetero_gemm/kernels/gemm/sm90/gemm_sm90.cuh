// hetero_gemm_chain_v1 on Hopper (sm_90a): CUTLASS 3.x warp-specialized persistent GEMM
// (TMA + mbarrier pipeline, cooperative or ping-pong consumers, persistent tile scheduler -- never
// stream-K or split-K) with the K-chain mainloop of kchain_mainloop.hpp and an identity epilogue
// (one RNE FP32->BF16 conversion, or raw FP32).
//
//   C[M,N] = A[M,K] · B[N,K]^T; A row-major (K-major), B = W [N,K] row-major (K-major, i.e. CUTLASS
//   ColumnMajor KxN), D row-major [M, ldc]. No C operand (beta = 0, ElementC = void).
//
// hetero_gemm_segtree_v1: configs with MaxL > 0 evaluate up to 2^MaxL segments of the launch's K range in
// registers, or, for Park configs, with the stored subtree roots parked in an L2-resident per-CTA global slot
// (kchain_mainloop.hpp); binding.cu splits K across launches (FP32 workspace + combine kernel) for the
// remaining tree levels.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp>
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>
#include <cutlass/util/packed_stride.hpp>

#include "kchain_mainloop.hpp"

namespace hetero_gemm_sm90 {

using namespace cute;

struct RunArgs {
  const void *a;
  const void *b;
  void *d;
  int M, N, K;
  int64_t lda, ldb, ldd;   // row pitches in elements
  int sm_count;
  int swizzle;             // persistent scheduler max_swizzle_size (1, 2, 4, 8)
  int raster;              // 0 heuristic, 1 along M, 2 along N
  void *workspace;         // >= workspace_size() bytes (0 for these configs)
  cudaStream_t stream;
  int seg_k16;             // K16 steps per segment (MaxL > 0 configs; ceil(K/16) for one segment)
  int lspc;                // log2(segments in this launch's K range); must be <= the config's MaxL
  int L = 1;               // batches: splits of K (A, B batch stride = K elements: overlapping K-offset views)
  int64_t bsd = 0;         // D batch stride (elements) when L > 1
  float *park = nullptr;   // Park configs with lspc > 0: park_slots * lspc * consumer threads * accumulators floats
  int park_slots = 0;      // >= the launch grid (grid_cfg<i>)
};

template <class ElementD, class TileShape, class ClusterShape, class MainloopSchedule, class EpilogueSchedule,
          int MaxL = 0, int Park = 0>
struct Gemm {
  using ElementA = cutlass::bfloat16_t;
  using ElementB = cutlass::bfloat16_t;
  using ElementAcc = float;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutD = cutlass::layout::RowMajor;
  static constexpr int kAlignAB = 8;
  static constexpr int kAlignD = 16 / sizeof(ElementD);
  static constexpr auto kRound = cutlass::FloatRoundStyle::round_to_nearest;

  // D = convert_rn(acc): identity on the FP32 accumulator, one RNE rounding (no alpha / beta / C).
  using Fusion = cutlass::epilogue::fusion::Sm90EVT<
      cutlass::epilogue::fusion::Sm90Compute<cutlass::epilogue::thread::Identity, ElementD, ElementAcc, kRound>,
      cutlass::epilogue::fusion::Sm90AccFetch>;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAcc, ElementAcc, void, LayoutD, kAlignD, ElementD,
      LayoutD, kAlignD, EpilogueSchedule, Fusion>::CollectiveOp;

  using StdMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, ElementA, LayoutA, kAlignAB, ElementB, LayoutB, kAlignAB,
      ElementAcc, TileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      MainloopSchedule>::CollectiveOp;
  using CollectiveMainloop = typename cutlass::gemm::collective::ToKChain<StdMainloop, MaxL, Park>::type;

  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop,
                                                      CollectiveEpilogue, cutlass::gemm::PersistentScheduler>;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  using StrideA = typename Kernel::StrideA;
  using StrideB = typename Kernel::StrideB;
  using StrideC = typename Kernel::StrideC;
  using StrideD = typename Kernel::StrideD;

  static typename Device::Arguments arguments(const RunArgs &r) {
    StrideA sa = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(r.M, r.K, r.L));
    StrideB sb = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(r.N, r.K, r.L));
    StrideD sd = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(r.M, r.N, r.L));
    cute::get<0>(sa) = r.lda;
    cute::get<0>(sb) = r.ldb;
    cute::get<0>(sd) = r.ldd;
    if (r.L > 1) {
      // batch z = K range [z*K, (z+1)*K) of the full operands: same rows, K offset z*K (TMA bounds the view
      // at K, so a partial last K tile reads zeros, never the next batch's elements)
      cute::get<2>(sa) = int64_t(r.K);
      cute::get<2>(sb) = int64_t(r.K);
      cute::get<2>(sd) = r.bsd;
    }
    cutlass::KernelHardwareInfo hw;
    cudaGetDevice(&hw.device_id);
    hw.sm_count = r.sm_count;
    typename CollectiveMainloop::Arguments ml{};
    ml.ptr_A = static_cast<const ElementA *>(r.a);
    ml.dA = sa;
    ml.ptr_B = static_cast<const ElementB *>(r.b);
    ml.dB = sb;
    ml.seg_k16 = r.seg_k16;
    ml.lspc = r.lspc;
    ml.park = r.park;
    ml.park_slots = r.park_slots;
    typename Device::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {r.M, r.N, r.K, r.L},
        ml,
        {{}, nullptr, StrideC{}, static_cast<ElementD *>(r.d), sd},
        hw};
    args.scheduler.max_swizzle_size = r.swizzle;
    using Raster = typename cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90::RasterOrderOptions;
    args.scheduler.raster_order = r.raster == 1 ? Raster::AlongM : (r.raster == 2 ? Raster::AlongN : Raster::Heuristic);
    return args;
  }

  static size_t workspace_size(const RunArgs &r) { return Device::get_workspace_size(arguments(r)); }

  //: CTAs the persistent launch uses (sizes the Park slot array).
  static int grid_ctas(const RunArgs &r) {
    const dim3 g = Device::get_grid_shape(arguments(r));
    return int(g.x * g.y * g.z);
  }

  static cutlass::Status run(const RunArgs &r) {
    Device op;
    auto args = arguments(r);
    cutlass::Status st = op.can_implement(args);
    if (st != cutlass::Status::kSuccess) return st;
    st = op.initialize(args, r.workspace, r.stream);
    if (st != cutlass::Status::kSuccess) return st;
    return op.run(r.stream);
  }
};

// Tile configurations (ownership only: every one computes the same chain).
using Coop = cutlass::gemm::KernelTmaWarpSpecializedCooperative;
using CoopEpi = cutlass::epilogue::TmaWarpSpecializedCooperative;
using PP = cutlass::gemm::KernelTmaWarpSpecializedPingpong;
using PPEpi = cutlass::epilogue::TmaWarpSpecialized;

// One entry point per config, defined in cfg_<i>.cu (separate translation units build in parallel).
#define HETERO_SM90_DECLARE(I)                                                                            \
  cutlass::Status run_cfg##I##_bf16(const RunArgs &r);                                                   \
  cutlass::Status run_cfg##I##_f32(const RunArgs &r);                                                    \
  size_t ws_cfg##I##_bf16(const RunArgs &r);                                                             \
  size_t ws_cfg##I##_f32(const RunArgs &r);                                                              \
  int grid_cfg##I(const RunArgs &r);
#define HETERO_SM90_DEFINE_PARK(I, TILE, CLUSTER, SCHED, EPI, MAXL, PARK)                                 \
  cutlass::Status run_cfg##I##_bf16(const RunArgs &r) {                                                   \
    return Gemm<cutlass::bfloat16_t, TILE, CLUSTER, SCHED, EPI, MAXL, PARK>::run(r);                      \
  }                                                                                                       \
  cutlass::Status run_cfg##I##_f32(const RunArgs &r) {                                                    \
    return Gemm<float, TILE, CLUSTER, SCHED, EPI, MAXL, PARK>::run(r);                                    \
  }                                                                                                       \
  size_t ws_cfg##I##_bf16(const RunArgs &r) {                                                             \
    return Gemm<cutlass::bfloat16_t, TILE, CLUSTER, SCHED, EPI, MAXL, PARK>::workspace_size(r);           \
  }                                                                                                       \
  size_t ws_cfg##I##_f32(const RunArgs &r) {                                                              \
    return Gemm<float, TILE, CLUSTER, SCHED, EPI, MAXL, PARK>::workspace_size(r);                         \
  }                                                                                                       \
  int grid_cfg##I(const RunArgs &r) { return Gemm<float, TILE, CLUSTER, SCHED, EPI, MAXL, PARK>::grid_ctas(r); }
#define HETERO_SM90_DEFINE_SEG(I, TILE, CLUSTER, SCHED, EPI, MAXL) \
  HETERO_SM90_DEFINE_PARK(I, TILE, CLUSTER, SCHED, EPI, MAXL, 0)
#define HETERO_SM90_DEFINE(I, TILE, CLUSTER, SCHED, EPI) HETERO_SM90_DEFINE_SEG(I, TILE, CLUSTER, SCHED, EPI, 0)

// Config table: cfg_<i>.cu instantiates config i; binding.cu holds the names and the heuristic.
//   0 coop     128x256x64 cluster 1x2   (large shapes; cuBLAS's usual H100 bf16 tile)
//   1 coop     128x256x64 cluster 2x1
//   2 coop     128x128x64 cluster 1x2   (medium)
//   3 pingpong 128x128x64 cluster 1x2
//   4 pingpong  64x128x64 cluster 1x1   (small M)
//   5 pingpong   64x64x64 cluster 1x1   (decode: more CTAs along N)
// segtree configs (hetero_gemm_segtree_v1, S > 1; also valid for S = 1): MaxL tree levels in registers
//   6 coop     128x128x64 cluster 1x2   MaxL 1  (2 accumulator fragments: 128 regs / consumer thread)
//   7 coop     128x128x64 cluster 1x2   MaxL 2 parked (a 3-fragment register stack spills once the K-tile loop keeps wgmmas in flight)
//   8 pingpong  64x128x64 cluster 1x1   MaxL 1  (pingpong: one warpgroup holds the whole tile; MaxL 2 spills)
//   9 pingpong   64x64x64 cluster 1x1   MaxL 2  (MaxL 3 spills)
// parked segtree configs: the stored subtree roots live in a per-CTA global slot (L2-resident), so the tile keeps
// one accumulator fragment -- the 128-accumulator tiles of the chain table, now at S > 1 (MaxL 1: S / splits <= 2; MaxL 4 spilled: ptxas hoists the fold loads)
//  10 coop     128x256x64 cluster 1x2   park   (twin of 0)
//  11 coop     128x256x64 cluster 2x1   park   (twin of 1)
//  12 pingpong 128x128x64 cluster 1x2   park   (twin of 3)
//  13 coop     256x128x64 cluster 2x1   park   (cuBLAS's other large H100 tile; S = 1 runs the plain chain)
constexpr int kNumConfigs = 14;
HETERO_SM90_DECLARE(0)
HETERO_SM90_DECLARE(1)
HETERO_SM90_DECLARE(2)
HETERO_SM90_DECLARE(3)
HETERO_SM90_DECLARE(4)
HETERO_SM90_DECLARE(5)
HETERO_SM90_DECLARE(6)
HETERO_SM90_DECLARE(7)
HETERO_SM90_DECLARE(8)
HETERO_SM90_DECLARE(9)
HETERO_SM90_DECLARE(10)
HETERO_SM90_DECLARE(11)
HETERO_SM90_DECLARE(12)
HETERO_SM90_DECLARE(13)

}  // namespace hetero_gemm_sm90
