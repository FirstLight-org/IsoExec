// hetero_gemm_chain_v1 (kernels/RECIPE.md §1) mainloop for Hopper.
//
// A thin subclass of CUTLASS's `CollectiveMma<MainloopSm90TmaGmmaWarpSpecialized<...>>`
// (include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp, BSD-3-Clause,
// Copyright (c) 2023 - 2025 NVIDIA CORPORATION & AFFILIATES; the consumer loop below is adapted
// from that file's `mma()`). Everything else -- TMA producer, smem layouts, pipeline, barriers,
// the cooperative / ping-pong kernels and the persistent tile scheduler -- is CUTLASS's own.
//
// The single numerical change: the upstream consumer issues every K16 `wgmma` of the last K tile,
// i.e. ceil(K/BK)*BK/16 steps, the trailing ones on TMA zero fill. The recipe fixes the chain at
// exactly ceil(K/16) steps (an all-zero K16 step is not provably a bit-identity: it can turn an
// accumulator -0 into +0), so the last K tile issues only `k_tail_blocks` = ceil((K - (ktiles-1)*BK)/16)
// steps. The chain is otherwise CUTLASS's: one FP32 register accumulator per output, ascending K,
// first wgmma with scale-d = 0 (GMMA::ScaleOut::Zero), one K tile per pipeline stage.
//
// hetero_gemm_segtree_v1 (kernels/RECIPE.md §1.1), MaxL > 0: this CTA's K range holds spc = 2^lspc <= 2^MaxL
// segments of seg_k16 K16 steps each. The chain restarts from zero (ScaleOut::Zero) at every segment start;
// at every segment end the batch is drained (warpgroup_wait<0>) and the FP32 accumulator fragment is pushed
// into hetero_segtree::Stack (gemm/segtree.cuh: the balanced adjacent-pair tree evaluated in registers as the
// leaves arrive in index order). After the last segment the fragment holds the subtree root, which the
// identity epilogue rounds once (or, with splits > 1, writes raw to the FP32 workspace for the combine
// kernel). MaxL = 0 is the hetero_gemm_chain_v1 loop, unchanged. Register cost: (MaxL + 1) accumulator
// fragments per consumer thread, so only tiles with <= 64 accumulators per thread carry a register stack.
//
// Park = 1 (hetero_segtree::ParkedStack): the stored left-sibling roots live in a per-CTA, per-thread global
// workspace slot instead of registers (reused by every tile the persistent CTA runs, so it stays L2-resident),
// which lets the 128-accumulator 128x256 cooperative tile run S = 2: segment 0 is parked (one 16-byte store per
// 4 accumulators), the accumulator restarts from zero for segment 1, and at its end add(parked seg 0, seg 1)
// is formed in registers before the identity epilogue rounds once. Same tree, same adds, same order.
//
// Segment boundaries on K-tile boundaries (seg_k16 % (BK/16) == 0: every published-rule shape with BK = 64)
// take a loop whose K tiles are issued exactly like the chain's (all K16 wgmmas of a tile back to back, one
// commit, branch-free inside the tile); the segment end (drain + push) happens between tiles. Other segment
// lengths use the per-K16 loop (a segment may end inside a K tile), which issues each wgmma separately. Parked
// configs carry only the aligned segment loop (one segment loop in the kernel keeps ptxas from serializing the
// wgmmas and the 128-accumulator tile within registers); binding.cu refuses them for unaligned segment lengths
// when they fold (lspc > 0). With one segment per launch (lspc = 0) they run the plain chain loop, which takes a
// partial last K tile.
#pragma once

#include "../segtree.cuh"

#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>

namespace cutlass::gemm {

template <int Stages_, class ClusterShape_ = cute::Shape<cute::_1, cute::_1, cute::_1>,
          class KernelSchedule = KernelTmaWarpSpecializedCooperative, int MaxL_ = 0, int Park_ = 0>
struct MainloopSm90TmaGmmaWarpSpecializedKChain {
  constexpr static int Stages = Stages_;
  constexpr static int MaxL = MaxL_;   // segment-tree levels held on the side (0: plain chain)
  constexpr static int Park = Park_;   // 0: levels in registers (Stack), 1: in a global slot (ParkedStack)
  using ClusterShape = ClusterShape_;
  using ArchTag = arch::Sm90;
  using Schedule = KernelSchedule;
};

}  // namespace cutlass::gemm

namespace cutlass::gemm::collective {

#define HETERO_KCHAIN_PARAMS class TileShape_, class ElementA_, class StrideA_, class ElementB_, class StrideB_, class TiledMma_, class GmemTiledCopyA_, class SmemLayoutAtomA_, class SmemCopyAtomA_, class TransformA_, class GmemTiledCopyB_, class SmemLayoutAtomB_, class SmemCopyAtomB_, class TransformB_
#define HETERO_KCHAIN_ARGS TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_

template <int Stages, class ClusterShape, class KernelSchedule, int MaxL, int Park, HETERO_KCHAIN_PARAMS>
struct CollectiveMma<MainloopSm90TmaGmmaWarpSpecializedKChain<Stages, ClusterShape, KernelSchedule, MaxL, Park>,
                     HETERO_KCHAIN_ARGS>
    : CollectiveMma<MainloopSm90TmaGmmaWarpSpecialized<Stages, ClusterShape, KernelSchedule>, HETERO_KCHAIN_ARGS> {
  using Base = CollectiveMma<MainloopSm90TmaGmmaWarpSpecialized<Stages, ClusterShape, KernelSchedule>, HETERO_KCHAIN_ARGS>;
  using DispatchPolicy = MainloopSm90TmaGmmaWarpSpecializedKChain<Stages, ClusterShape, KernelSchedule, MaxL, Park>;
  using TileShape = typename Base::TileShape;
  using TiledMma = typename Base::TiledMma;
  using SmemLayoutA = typename Base::SmemLayoutA;
  using SmemLayoutB = typename Base::SmemLayoutB;
  using MainloopPipeline = typename Base::MainloopPipeline;
  using PipelineState = typename Base::PipelineState;
  using TensorStorage = typename Base::TensorStorage;
  //: Base arguments + the segment structure of this launch's K range (ignored when MaxL == 0).
  struct Arguments : Base::Arguments {
    int seg_k16 = 0;   // K16 steps per segment (= ceil(K/16) for one segment)
    int lspc = 0;      // log2(segments in this launch's K range), <= MaxL
    float *park = nullptr;   // Park: >= park_slots * lspc * (consumer threads) * (accumulators/thread) floats
    int park_slots = 0;      // Park: CTAs the slot array covers (>= the launch grid)
  };

  static constexpr int kBlockK = cute::size<2>(TileShape{});
  static_assert(kBlockK % 16 == 0, "K block per stage is a multiple of 16");

  struct Params : Base::Params {
    int k_tail_blocks;   // K16 steps issued in the last K tile, 1 .. kBlockK/16
    int seg_k16;         // MaxL > 0: K16 steps per segment
    int lspc;            // MaxL > 0: log2(segments)
    float *park;         // Park: slot array
    int park_slots;
  };

  template <class ProblemShape>
  static Params to_underlying_arguments(ProblemShape const &problem_shape, Arguments const &args, void *workspace) {
    auto problem_shape_MNKL = cute::append<4>(problem_shape, 1);
    const int K = int(cute::get<2>(problem_shape_MNKL));
    const int k_tiles = (K + kBlockK - 1) / kBlockK;
    const int rem = K - (k_tiles - 1) * kBlockK;
    return Params{Base::to_underlying_arguments(problem_shape, args, workspace), (rem + 15) / 16, args.seg_k16,
                  args.lspc, args.park, args.park_slots};
  }

  template <class FrgTensorC>
  CUTLASS_DEVICE void mma(MainloopPipeline pipeline, PipelineState smem_pipe_read, FrgTensorC &accum, int k_tile_count,
                          int thread_idx, TensorStorage &shared_tensors, Params const &mainloop_params) {
    using namespace cute;
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    static_assert(Base::K_PIPE_MMAS == 1, "this consumer loop keeps exactly one K tile of wgmma in flight");

    Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.data()), SmemLayoutA{});   // (BLK_M,BLK_K,PIPE)
    Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.data()), SmemLayoutB{});   // (BLK_N,BLK_K,PIPE)

    constexpr int MmaWarpGroups = size(TiledMma{}) / NumThreadsPerWarpGroup;
    Layout warp_group_thread_layout = make_layout(Int<MmaWarpGroups>{}, Int<NumThreadsPerWarpGroup>{});
    int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / NumThreadsPerWarpGroup, 0);

    TiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_slice(warp_group_thread_layout(warp_group_idx));
    Tensor tCsA = thread_mma.partition_A(sA);   // (MMA,MMA_M,MMA_K,PIPE)
    Tensor tCsB = thread_mma.partition_B(sB);   // (MMA,MMA_N,MMA_K,PIPE)
    Tensor tCrA = thread_mma.make_fragment_A(tCsA);
    Tensor tCrB = thread_mma.make_fragment_B(tCsB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(accum));
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<2>(accum));
    CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCsB));
    constexpr int KB = decltype(size<2>(tCrA))::value;   // K16 blocks per K tile
    static_assert(KB * 16 == kBlockK, "one wgmma K16 per k_block");

    const int tail = mainloop_params.k_tail_blocks;
    PipelineState smem_pipe_release = smem_pipe_read;
    assert(k_tile_count >= 1);

    if constexpr (MaxL > 0) {
      // ---- segmented chain: restart at every segment start, fold at every segment end (see header comment)
      constexpr int W = decltype(cute::size(accum))::value;
      struct View {   // x[i] -> accumulator register i, for hetero_segtree::Stack
        FrgTensorC &t;
        CUTLASS_DEVICE float &operator[](int i) { return t(i); }
      } view{accum};
      // Park: CUTLASS's sm90 warp-specialized kernels run one producer warp group (threads 0..127) and two
      // consumer warp groups (cooperative: one tile; ping-pong: one tile each), so the consumer threads are
      // threadIdx.x - 128 in [0, 256) and both ping-pong consumers get disjoint regions of the CTA's slot. The
      // slot address is recomputed at each push (from kernel parameters) so it holds no register in the loop.
      constexpr int kParkThreads = 2 * NumThreadsPerWarpGroup;
      struct NoStack {};
      cute::conditional_t<Park != 0, NoStack, hetero_segtree::Stack<MaxL, W>> reg_stack;
      const int seg_k16 = mainloop_params.seg_k16;
      auto push = [&](int seg) {
        const int levels = mainloop_params.lspc;
        if constexpr (Park != 0) {
          if (levels == 0) return;   // one segment in this launch: nothing is stored or folded
          const int blk = int(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z));
          if (blk >= mainloop_params.park_slots || blockDim.x != NumThreadsPerWarpGroup + kParkThreads)
            __trap();   // the host sized the slots from the launch grid
          hetero_segtree::ParkedStack<MaxL, W, kParkThreads> parked{
              reinterpret_cast<float4 *>(mainloop_params.park) + int64_t(blk) * levels * (W / 4) * kParkThreads +
              (int(threadIdx.x) - NumThreadsPerWarpGroup)};
          parked.push(view, seg, levels);
        } else {
          reg_stack.push(view, seg, levels);
        }
      };
      tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
      warpgroup_fence_operand(accum);
      if (seg_k16 % KB == 0) {
        // segment boundaries on K-tile boundaries: the chain's tile loop (KB wgmmas back to back per tile; no
        // partial last tile, since K16 steps = segments * seg_k16 is a multiple of KB), segment end between tiles
        // loop state kept minimal (the 128-accumulator tiles run at the register limit): the next segment-end
        // tile; the segment index and length are re-derived from the kernel parameters at the (rare) segment end
        int seg_end = seg_k16 / KB - 1;
        CUTLASS_PRAGMA_NO_UNROLL
        for (int k_tile = 0; k_tile < k_tile_count; ++k_tile) {
          auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
          pipeline.consumer_wait(smem_pipe_read, barrier_token);
          const int read_stage = smem_pipe_read.index();
          warpgroup_fence_operand(accum);
          warpgroup_arrive();
          CUTLASS_PRAGMA_UNROLL
          for (int kb = 0; kb < KB; ++kb) {
            cute::gemm(tiled_mma, tCrA(_, _, kb, read_stage), tCrB(_, _, kb, read_stage), accum);
            tiled_mma.accumulate_ = GMMA::ScaleOut::One;
          }
          warpgroup_commit_batch();
          if (k_tile == seg_end) {
            // segment end: drain, push the leaf (the root after the last one), restart from zero
            warpgroup_wait<0>();
            warpgroup_fence_operand(accum);
            const int seg_tiles = mainloop_params.seg_k16 / KB;
            push(k_tile / seg_tiles);
            seg_end += seg_tiles;
            tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
            warpgroup_fence_operand(accum);
          }
          if (k_tile > 0) {
            warpgroup_wait<1>();
            warpgroup_fence_operand(accum);
            pipeline.consumer_release(smem_pipe_release);
            ++smem_pipe_release;
          }
          ++smem_pipe_read;
        }
        warpgroup_fence_operand(accum);
        return;
      }
      if constexpr (Park != 0) {
        // Parked configs take only K-tile-aligned segments when they fold (lspc > 0; binding.cu checks before
        // launch). With one segment in this launch (lspc == 0: S = 1, or splits = S) nothing is parked or folded
        // and the segment is this launch's whole K range, i.e. exactly the plain chain below, which handles a
        // partial last K tile (seg_k16 = ceil(K/16) not a multiple of KB). Before R6 this case trapped
        // (H100 R5: cfg 7/10-13 with ceil(K/splits/16) % 4 != 0 -> cudaErrorLaunchFailure).
        if (mainloop_params.lspc != 0) {
          __trap();
          return;
        }
      } else {
      int step = 0, seg = 0;   // K16 step within the current segment, segment index
      CUTLASS_PRAGMA_NO_UNROLL
      for (int k_tile = 0; k_tile < k_tile_count; ++k_tile) {
        auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
        pipeline.consumer_wait(smem_pipe_read, barrier_token);
        const int read_stage = smem_pipe_read.index();
        const int nkb = k_tile == k_tile_count - 1 ? tail : KB;
        warpgroup_fence_operand(accum);
        warpgroup_arrive();
        CUTLASS_PRAGMA_UNROLL
        for (int kb = 0; kb < KB; ++kb) {
          if (kb < nkb) {
            cute::gemm(tiled_mma, tCrA(_, _, kb, read_stage), tCrB(_, _, kb, read_stage), accum);
            tiled_mma.accumulate_ = GMMA::ScaleOut::One;
            if (++step == seg_k16) {
              // segment end: drain, push the leaf (the root after the last one), restart from zero
              warpgroup_commit_batch();
              warpgroup_wait<0>();
              warpgroup_fence_operand(accum);
              push(seg);
              ++seg;
              step = 0;
              tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
              warpgroup_fence_operand(accum);
              warpgroup_arrive();
            }
          }
        }
        warpgroup_commit_batch();
        if (k_tile > 0) {
          warpgroup_wait<1>();
          warpgroup_fence_operand(accum);
          pipeline.consumer_release(smem_pipe_release);
          ++smem_pipe_release;
        }
        ++smem_pipe_read;
      }
      warpgroup_fence_operand(accum);
      return;
      }   // Park == 0
    }

    // The chain: accumulate_ is Zero for the very first wgmma of the tile's K loop, One afterwards.
    tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
    warpgroup_fence_operand(accum);

    // All K tiles but the last: KB wgmma each (identical to upstream).
    int k_tile = 0;
    CUTLASS_PRAGMA_NO_UNROLL
    for (; k_tile < k_tile_count - 1; ++k_tile) {
      auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
      pipeline.consumer_wait(smem_pipe_read, barrier_token);
      const int read_stage = smem_pipe_read.index();
      warpgroup_fence_operand(accum);
      warpgroup_arrive();
      CUTLASS_PRAGMA_UNROLL
      for (int kb = 0; kb < KB; ++kb) {
        cute::gemm(tiled_mma, tCrA(_, _, kb, read_stage), tCrB(_, _, kb, read_stage), accum);
        tiled_mma.accumulate_ = GMMA::ScaleOut::One;
      }
      warpgroup_commit_batch();
      if (k_tile > 0) {
        // the previous tile's wgmma batch has retired: release its stage to the producer
        warpgroup_wait<1>();
        warpgroup_fence_operand(accum);
        pipeline.consumer_release(smem_pipe_release);
        ++smem_pipe_release;
      }
      ++smem_pipe_read;
    }

    // Last K tile: exactly `tail` K16 steps (1..KB); the high end of the last one is TMA zero fill.
    {
      auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
      pipeline.consumer_wait(smem_pipe_read, barrier_token);
      const int read_stage = smem_pipe_read.index();
      warpgroup_fence_operand(accum);
      warpgroup_arrive();
      CUTLASS_PRAGMA_UNROLL
      for (int kb = 0; kb < KB; ++kb) {
        if (kb < tail) {
          cute::gemm(tiled_mma, tCrA(_, _, kb, read_stage), tCrB(_, _, kb, read_stage), accum);
          tiled_mma.accumulate_ = GMMA::ScaleOut::One;
        }
      }
      warpgroup_commit_batch();
      if (k_tile > 0) {
        warpgroup_wait<1>();
        warpgroup_fence_operand(accum);
        pipeline.consumer_release(smem_pipe_release);
        ++smem_pipe_release;
      }
      ++smem_pipe_read;
    }
    warpgroup_fence_operand(accum);
    // mma_tail() (inherited) waits for the last batch and releases the last stage, as upstream.
  }
};

//: CollectiveMma<MainloopSm90TmaGmmaWarpSpecialized<...>, ...> -> the K-chain variant, same arguments.
template <class Std, int MaxL = 0, int Park = 0>
struct ToKChain;
template <int S, class CS, class KS, int MaxL, int Park, HETERO_KCHAIN_PARAMS>
struct ToKChain<CollectiveMma<MainloopSm90TmaGmmaWarpSpecialized<S, CS, KS>, HETERO_KCHAIN_ARGS>, MaxL, Park> {
  using type = CollectiveMma<MainloopSm90TmaGmmaWarpSpecializedKChain<S, CS, KS, MaxL, Park>, HETERO_KCHAIN_ARGS>;
};
#undef HETERO_KCHAIN_PARAMS
#undef HETERO_KCHAIN_ARGS

}  // namespace cutlass::gemm::collective
