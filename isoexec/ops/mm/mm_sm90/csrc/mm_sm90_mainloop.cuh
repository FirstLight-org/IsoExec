// The sm90 segment-tree mainloop: CUTLASS's TMA warp-specialized GMMA collective with a segmented
// consumer. Producer side (TMA loads, pipeline, descriptors) is the stock collective, inherited.
//
// What this adds is the program of recipe sm90_wgmma_segtree_v1 (see ../segments.py):
//   * the K extent a CTA walks is cut into segments of `seg_k_tiles` K blocks;
//   * every segment starts from zero (wgmma scale-d = 0 on its first k16 step) and is accumulated
//     in ascending K, one k16 wgmma after the other, in fp32;
//   * when kLevels > 0, segment roots are pushed into a binary counter of fp32 register fragments,
//     which evaluates the balanced adjacent-pair tree over the segment index with the left operand
//     carrying the lower indices (pik.plan.combine_order). `round_leaf` rounds every segment root
//     to bf16 (and back) before it enters the tree: the pik bf16-leaf contract.
//   * the lowest tree levels (the busiest) wait in registers, the top kStashLevels in a per-CTA global,
//     L2-resident slot, so a tile whose accumulator fills the register file can still fold 2^kLevels
//     segments.
//     A level's value is stored and reloaded by the same thread, element for element: the fp32 bits
//     in the tree are the register bits; only where they wait between adds moves.
// With kLevels == 0 the segment structure is a single chain (S = 1 per batch) and the consumer's
// instruction stream is the stock collective's.
#pragma once

#include <cuda_bf16.h>

#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"

namespace isoexec_mm_sm90 {

using namespace cute;

// kAlignSmem: place the operand stages on a 1024-byte boundary. The stock TensorStorage is only 128-byte aligned
// and the kernel puts it right after the epilogue's storage, so a tile whose epilogue storage is not a 1024-byte
// multiple (co_128x176: 8448 B) put the TMA destinations at 0x2200 / 0x16200, off the 128B-swizzle repeat the
// CUDA programming guide requires (1024 B; checked by Alloy's ptx_wgmma.py). Gemm (mm_sm90_config.cuh) sets it
// only for the configurations whose stock layout is misaligned, so every other layout is unchanged.
template <class Base, int kLevels, int kStashLevels = 0, bool kAlignSmem = false>
struct SegTreeMainloop : Base {
  using typename Base::DispatchPolicy;
  using typename Base::TiledMma;
  using typename Base::SmemLayoutA;
  using typename Base::SmemLayoutB;
  using typename Base::MainloopPipeline;
  using typename Base::PipelineState;
  using Base::K_PIPE_MMAS;

  static constexpr int Levels = kLevels;
  static constexpr int StashLevels = kStashLevels;
  static constexpr int RegLevels = kLevels - kStashLevels;
  static_assert(kStashLevels >= 0 && RegLevels >= 0, "the stash holds the top levels of the tree");
  static constexpr int TileElems = size<0>(typename Base::TileShape{}) * size<1>(typename Base::TileShape{});
  struct alignas(1024) AlignedTensorStorage : Base::TensorStorage {};
  using TensorStorage = cute::conditional_t<kAlignSmem, AlignedTensorStorage, typename Base::TensorStorage>;

  struct Arguments : Base::Arguments {
    int seg_k_tiles = 0;   // K blocks per segment; 0 = the whole K extent is one segment
    int round_leaf = 0;    // round each segment root to bf16 before the tree (pik bf16 leaves)
    float* stash = nullptr;  // kStashLevels > 0: [stash_ctas][kStashLevels][fragment] fp32 per CTA
    int stash_ctas = 0;
    int early_trigger = 0;  // griddepcontrol.launch_dependents when the consumer starts (schedule only)
  };

  struct Params : Base::Params {
    int seg_k_tiles;
    int round_leaf;
    float* stash;
    int stash_ctas;
    int early_trigger;
  };

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape const& problem_shape, Arguments const& args,
                                                  void* workspace) {
    Params p;
    static_cast<typename Base::Params&>(p) = Base::to_underlying_arguments(
        problem_shape, static_cast<typename Base::Arguments const&>(args), workspace);
    p.seg_k_tiles = args.seg_k_tiles;
    p.round_leaf = args.round_leaf;
    p.stash = args.stash;
    p.stash_ctas = args.stash_ctas;
    p.early_trigger = args.early_trigger;
    return p;
  }

  // The stash bypasses L1 (.cg): it is reread once, by its writer, a few segments later.
  CUTLASS_DEVICE static void stash_store(float* p, float a, float b, float c, float d) {
    __stcg(reinterpret_cast<float4*>(p), make_float4(a, b, c, d));
  }
  CUTLASS_DEVICE static float4 stash_load(float const* p) { return __ldcg(reinterpret_cast<float4 const*>(p)); }

  template <class Frg>
  CUTLASS_DEVICE static void round_bf16(Frg& f) {
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(f); ++i) {
      f(i) = __bfloat162float(__float2bfloat16_rn(f(i)));
    }
  }

  template <class Frg>
  CUTLASS_DEVICE static void add_into(Frg& dst, Frg const& lhs, Frg const& rhs) {
    // dst = lhs + rhs, one fp32 add per element (built with --fmad=false; no contraction possible)
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(dst); ++i) {
      dst(i) = __fadd_rn(lhs(i), rhs(i));
    }
  }

  template <class FrgTensorC>
  CUTLASS_DEVICE void mma(MainloopPipeline pipeline, PipelineState smem_pipe_read, FrgTensorC& accum,
                          int k_tile_count, int thread_idx, TensorStorage& shared_tensors,
                          Params const& mainloop_params) {
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    if (mainloop_params.early_trigger) {
      // the dependent grid (rp_chunk_comm) may become resident on the SMs this grid leaves free; it never reads
      // this grid's outputs except through the chunk counters' release/acquire
      cutlass::arch::launch_dependent_grids();
    }

    Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.data()), SmemLayoutA{});
    Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.data()), SmemLayoutB{});

    constexpr int MmaWarpGroups = size(TiledMma{}) / cutlass::NumThreadsPerWarpGroup;
    Layout warp_group_thread_layout = make_layout(Int<MmaWarpGroups>{}, Int<cutlass::NumThreadsPerWarpGroup>{});
    int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);

    TiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_slice(warp_group_thread_layout(warp_group_idx));
    Tensor tCsA = thread_mma.partition_A(sA);
    Tensor tCsB = thread_mma.partition_B(sB);
    Tensor tCrA = thread_mma.make_fragment_A(tCsA);
    Tensor tCrB = thread_mma.make_fragment_B(tCsB);

    // Binary-counter stack of segment subtree roots: stack[l] holds a complete subtree of 2^l
    // segments while bit l of `filled` is set.
    using AccType = typename FrgTensorC::value_type;
    Tensor stack = make_tensor<AccType>(make_shape(Int<(RegLevels > 0 ? RegLevels : 1)>{}, size(accum)));
    uint32_t filled = 0;
    // Global stash of the levels >= RegLevels: this CTA's slot, laid out [level][fragment / 4][thread][4] so
    // that every 16-byte store and load of a warp is contiguous. Written and read by the owning thread only.
    float* stash_base = nullptr;
    constexpr int kFrag = decltype(size(accum))::value;
    constexpr int kThreads = MmaWarpGroups * cutlass::NumThreadsPerWarpGroup;
    if constexpr (kStashLevels > 0) {
      const int cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
      if (cta >= mainloop_params.stash_ctas) __trap();  // the host sized the stash for fewer CTAs
      stash_base = mainloop_params.stash + static_cast<int64_t>(cta) * kStashLevels * kFrag * kThreads;
    }
    static_assert(kStashLevels == 0 || kFrag * kThreads == TileElems, "a tree level is one accumulator tile");
    auto level_ptr = [&](int l) -> float* { return stash_base + (l - RegLevels) * TileElems; };

    const int seg_tiles = (mainloop_params.seg_k_tiles > 0) ? mainloop_params.seg_k_tiles : k_tile_count;
    const int prologue = min(K_PIPE_MMAS, k_tile_count);
    PipelineState smem_pipe_release = smem_pipe_read;

    int in_seg = 0;  // K blocks of the current segment already issued
    CUTLASS_PRAGMA_NO_UNROLL
    for (int t = 0; t < k_tile_count; ++t) {
      auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
      pipeline.consumer_wait(smem_pipe_read, barrier_token);
      int read_stage = smem_pipe_read.index();

      warpgroup_fence_operand(accum);
      warpgroup_arrive();
      CUTLASS_PRAGMA_UNROLL
      for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
        // a segment starts from zero: scale-d = 0 on its first k16 step, 1 on every later one
        tiled_mma.accumulate_ = (in_seg == 0 && k_block == 0) ? GMMA::ScaleOut::Zero : GMMA::ScaleOut::One;
        cute::gemm(tiled_mma, tCrA(_, _, k_block, read_stage), tCrB(_, _, k_block, read_stage), accum);
      }
      warpgroup_commit_batch();
      ++in_seg;

      if constexpr (kLevels > 0) {
        if (in_seg == seg_tiles) {
          // segment root complete: drain the wgmma batch, then push it into the tree
          warpgroup_wait<0>();
          warpgroup_fence_operand(accum);
          in_seg = 0;
          if (seg_tiles != k_tile_count) {
            if (mainloop_params.round_leaf) {
              round_bf16(accum);
            }
            // carry: while level l is occupied, accum = stack[l] + accum (lower indices on the left).
            // No early exit: a `break` keeps nvcc from unrolling, which puts the register levels in local
            // memory (dynamic index); `carrying` turns the rest of the unrolled levels off instead.
            bool carrying = true;
            CUTLASS_PRAGMA_UNROLL
            for (int l = 0; l < kLevels; ++l) {
              if (!carrying) {
              } else if (filled & (1u << l)) {
                if (l < RegLevels) {
                  Tensor slot = stack(l, _);
                  CUTLASS_PRAGMA_UNROLL
                  for (int i = 0; i < size(accum); ++i) {
                    accum(i) = __fadd_rn(slot(i), accum(i));
                  }
                } else {
                  float const* src = level_ptr(l);
                  CUTLASS_PRAGMA_UNROLL
                  for (int i = 0; i < kFrag; i += 4) {
                    float4 v = stash_load(src + ((i / 4) * kThreads + thread_idx) * 4);
                    accum(i) = __fadd_rn(v.x, accum(i));
                    accum(i + 1) = __fadd_rn(v.y, accum(i + 1));
                    accum(i + 2) = __fadd_rn(v.z, accum(i + 2));
                    accum(i + 3) = __fadd_rn(v.w, accum(i + 3));
                  }
                }
                filled &= ~(1u << l);
              } else {
                // first free level: park the subtree here unless it is the final root
                if (t + 1 < k_tile_count) {
                  if (l < RegLevels) {
                    Tensor slot = stack(l, _);
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < size(accum); ++i) {
                      slot(i) = accum(i);
                    }
                  } else {
                    float* dst = level_ptr(l);
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < kFrag; i += 4) {
                      stash_store(dst + ((i / 4) * kThreads + thread_idx) * 4, accum(i), accum(i + 1), accum(i + 2),
                                  accum(i + 3));
                    }
                  }
                  filled |= (1u << l);
                }
                carrying = false;
              }
            }
          }
          warpgroup_fence_operand(accum);
        } else {
          warpgroup_wait<K_PIPE_MMAS>();
          warpgroup_fence_operand(accum);
        }
      } else {
        warpgroup_wait<K_PIPE_MMAS>();
        warpgroup_fence_operand(accum);
      }

      if (t >= prologue) {
        pipeline.consumer_release(smem_pipe_release);
        ++smem_pipe_release;
      }
      ++smem_pipe_read;
    }
    warpgroup_fence_operand(accum);
  }
};

}  // namespace isoexec_mm_sm90
