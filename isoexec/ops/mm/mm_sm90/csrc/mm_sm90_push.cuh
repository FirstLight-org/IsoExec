// Push epilogue: the row-parallel reduction's wire transport fused into the GEMM's epilogue.
//
// The finished fp32 accumulator of a tile is this rank's tree node (the same registers the stock epilogue
// stores to D). Instead of storing the whole tile into the local D plane for a separate all-reduce kernel
// to read and push, every element is routed to the rank that owns its row in the Lamport two-shot layout
// of pik/csrc/owner_lamport.cu (row r is owned by rank r % W):
//   * own rows: a plain store into the local D plane (the consumer reads its own operand there, as today);
//   * other rows: one strong store (st.volatile = relaxed.sys) of the element's bit pattern into the
//     owner's wire receive area, generation ctl[0] % 3, sender slot = this rank,
//       offset = gen * gen1 + rank * slot + ((row / W) * N + col) * 4,
//     the element equal to the Lamport sentinel 0xFFFFFFFF (a NaN) sent as the canonical NaN 0x7FFFFFFF.
// The epilogue routes bits only: no element is added, converted or reordered (the fp32 -> fp32 identity of
// the stock epilogue is a copy). The cross-rank tree levels and the single root rounding stay in the
// consumer kernel (owner_lamport.cu `reduce8`).
//
// Memory-model obligations (checked by the PTX checker):
//   * griddepcontrol.wait precedes the ctl read and the first remote store: under PDL this kernel may start
//     before its predecessor (and transitively the previous call's consumer, which re-arms and advances
//     the generation) completes.
//   * every remote store is a strong store of whole elements. The consumer tests each 4-byte element for
//     the sentinel (owner_lamport.cu `pending<float>`), so element-wise single-copy atomicity is what the
//     protocol needs; a vector store is not assumed atomic as a whole (the PTX model treats it as
//     per-element accesses), and a narrower-than-element store would let a torn element pass the test.
#pragma once

#include <cstdint>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/detail.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"

namespace isoexec_mm_sm90 {

constexpr int kPushMaxWorld = 16;

struct PushArgs {
  char* recv[kPushMaxWorld];  // every rank's wire receive area (3 generations of gen1 bytes), symmetric
  const unsigned long long* ctl;  // LOCAL control words of the consumer (ctl[0] = generation counter)
  int64_t gen1;   // bytes per generation
  int64_t slot;   // bytes per sender slot (owner_lamport.cu slot_bytes<float, 1>(M, N, W, 2))
  int rank;
  int log2_world;
  int oneshot;  // 0: two-shot (row r to its owner r % W only); 1: one-shot (every row to every peer, li = row)
  int own_slot;  // 1: this rank's own rows go to its OWN wire slot (strong stores) instead of the local plane --
                 // the early consumer (owner_lamport.cu prepushed == 2) polls them before this grid completes
};

__device__ __forceinline__ void push_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t push_desentinel(uint32_t u) { return u == 0xFFFFFFFFu ? 0x7FFFFFFFu : u; }

__device__ __forceinline__ void push_st1(char* p, uint32_t a) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(a) : "memory");
}

__device__ __forceinline__ void push_st4(char* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

__device__ __forceinline__ void push_st2(char* p, uint32_t a, uint32_t b) {
  asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};" ::"l"(p), "r"(a), "r"(b) : "memory");
}

// kSwap: the CUTLASS problem is (N, M) -- m indexes D's columns, n its rows (Gemm::kSwap).
template <class StrideD_, bool kSwap>
class PushEpilogue {
 public:
  using EpilogueSchedule = cutlass::gemm::EpilogueDefault;
  using DispatchPolicy = EpilogueSchedule;
  using ElementOutput = float;
  using ElementAccumulator = float;
  using ElementCompute = float;
  using ElementScalar = float;
  using ElementC = void;
  using ElementD = float;
  using StrideC = StrideD_;
  using StrideD = StrideD_;
  using GmemElementC = float;
  using GmemTiledCopyC = void;
  using GmemTiledCopyD = void;
  struct ThreadEpilogueOp {};  // GemmUniversalAdapter names it; the push epilogue has no thread functor

  // 1024-byte aligned: in the persistent pingpong / cooperative kernels the pipeline storage precedes the mainloop
  // tensors, and the stock epilogue's storage is what kept the 128B-swizzled TMA tiles 1024-byte aligned
  // (flagged by the CUTLASS push-K1 check, project-x gemm/ptx_push_k1.py).
  struct alignas(1024) SharedStorage {};
  using TensorStorage = SharedStorage;

  struct Arguments {
    float* ptr_D = nullptr;  // local D plane [rows, ldd] (own rows land here)
    int64_t ldd = 0;
    PushArgs push{};
  };
  using Params = Arguments;

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape const&, Arguments const& args, void*) {
    return args;
  }
  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&) {
    return 0;
  }
  template <class ProblemShape>
  static cutlass::Status initialize_workspace(ProblemShape const&, Arguments const&, void*, cudaStream_t,
                                              cutlass::CudaHostAdapter* = nullptr) {
    return cutlass::Status::kSuccess;
  }
  template <class ProblemShape>
  static bool can_implement(ProblemShape const&, Arguments const& args) {
    return args.ptr_D != nullptr && args.push.ctl != nullptr;
  }

  CUTLASS_HOST_DEVICE
  PushEpilogue(Params const& p, SharedStorage const& = SharedStorage()) : params(p) {}

  CUTLASS_DEVICE bool is_source_needed() { return false; }

  template <class ProblemShapeMNKL, class BlockShapeMNK, class BlockCoordMNKL, class FrgEngine, class FrgLayout,
            class TiledMma, class ResidueMNK>
  CUTLASS_DEVICE void operator()(ProblemShapeMNKL problem_shape_mnkl, BlockShapeMNK blk_shape_MNK,
                                 BlockCoordMNKL blk_coord_mnkl, cute::Tensor<FrgEngine, FrgLayout> const& acc,
                                 TiledMma tiled_mma, ResidueMNK, int thread_idx, char*) {
    using namespace cute;
    const int PM = int(get<0>(problem_shape_mnkl));
    const int PN = int(get<1>(problem_shape_mnkl));
    auto [m_coord, n_coord, k_coord, l_coord] = blk_coord_mnkl;
    Tensor cD = local_tile(make_identity_tensor(make_shape(PM, PN)), take<0, 2>(blk_shape_MNK),
                           make_coord(m_coord, n_coord));
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCcD = thr_mma.partition_C(cD);
    static_assert(is_static<FrgLayout>::value, "accumulator layout must be static");
    CUTE_STATIC_ASSERT_V(size(tCcD) == size(acc), "one coordinate per accumulator element");

    const PushArgs& pa = params.push;
    const int W = 1 << pa.log2_world;
    const int64_t cols = kSwap ? PM : PN;  // D's row length (N of the row-parallel output)
    // Obligation 1: nothing generation-dependent and nothing remote before the grid dependency resolves.
    push_pdl_wait();
    const unsigned long long call = __ldcg(pa.ctl);
    const int64_t base = int64_t(call % 3ull) * pa.gen1 + int64_t(pa.rank) * pa.slot;

    // One element at D (row, col): own row -> the local plane; other rows -> the owner's slot.
    // Routing of one element / one 4-column group of D row `row`: two-shot -- own rows to the local plane, other
    // rows to the owner's slot at local row index row / W; one-shot -- the local plane AND every peer's slot at
    // local row index row.
    auto one = [&](int row, int col, float v) {
      const int owner = row & (W - 1);
      if (pa.own_slot) {
        if (pa.oneshot || owner == pa.rank)
          push_st1(pa.recv[pa.rank] + base + ((int64_t(pa.oneshot ? row : row >> pa.log2_world) * cols + col) << 2),
                   push_desentinel(__float_as_uint(v)));
      } else if (pa.oneshot || owner == pa.rank) {
        params.ptr_D[int64_t(row) * params.ldd + col] = v;
      }
      if (pa.oneshot) {
        const int64_t off = base + ((int64_t(row) * cols + col) << 2);
        for (int p = 0; p < W; ++p)
          if (p != pa.rank) push_st1(pa.recv[p] + off, push_desentinel(__float_as_uint(v)));
      } else if (owner != pa.rank) {
        push_st1(pa.recv[owner] + base + ((int64_t(row >> pa.log2_world) * cols + col) << 2),
                 push_desentinel(__float_as_uint(v)));
      }
    };
    auto four = [&](int row, int col, float v0, float v1, float v2, float v3) {
      const int owner = row & (W - 1);
      const uint32_t u0 = push_desentinel(__float_as_uint(v0)), u1 = push_desentinel(__float_as_uint(v1));
      const uint32_t u2 = push_desentinel(__float_as_uint(v2)), u3 = push_desentinel(__float_as_uint(v3));
      if (pa.own_slot) {
        if (pa.oneshot || owner == pa.rank)
          push_st4(pa.recv[pa.rank] + base + ((int64_t(pa.oneshot ? row : row >> pa.log2_world) * cols + col) << 2),
                   u0, u1, u2, u3);
      } else if (pa.oneshot || owner == pa.rank) {
        *reinterpret_cast<float4*>(params.ptr_D + int64_t(row) * params.ldd + col) = make_float4(v0, v1, v2, v3);
      }
      if (pa.oneshot) {
        const int64_t off = base + ((int64_t(row) * cols + col) << 2);
        for (int p = 0; p < W; ++p)
          if (p != pa.rank) push_st4(pa.recv[p] + off, u0, u1, u2, u3);
      } else if (owner != pa.rank) {
        push_st4(pa.recv[owner] + base + ((int64_t(row >> pa.log2_world) * cols + col) << 2), u0, u1, u2, u3);
      }
    };
    if constexpr (!kSwap) {
      // The wgmma C fragment holds, per group of 4 elements, the column pair (c, c + 1) of rows r and r + 8;
      // the neighbouring lane (lane ^ 1) holds (c + 2, c + 3) of the same rows. One shuffle exchange gives the
      // even lane 4 consecutive columns of row r and the odd lane those of row r + 8: one 16-byte strong store
      // each (four whole elements; each element is what the consumer tests). The layout is verified from the
      // coordinates on both lanes (the decision is the same on both); otherwise every element is stored alone.
      static_assert(decltype(size(acc))::value % 4 == 0, "groups of 4");
      const int lane = thread_idx & 31;
      const bool odd = lane & 1;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(acc); i += 4) {
        const int r0 = get<0>(tCcD(i)), c0 = get<1>(tCcD(i));
        const bool shape = get<0>(tCcD(i + 1)) == r0 && get<1>(tCcD(i + 1)) == c0 + 1 &&
                           get<0>(tCcD(i + 2)) == r0 + 8 && get<1>(tCcD(i + 2)) == c0 &&
                           get<0>(tCcD(i + 3)) == r0 + 8 && get<1>(tCcD(i + 3)) == c0 + 1;
        const float s0 = odd ? acc(i) : acc(i + 2), s1 = odd ? acc(i + 1) : acc(i + 3);
        const float g0 = __shfl_xor_sync(0xffffffffu, s0, 1), g1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        const int pr = __shfl_xor_sync(0xffffffffu, r0, 1), pc = __shfl_xor_sync(0xffffffffu, c0, 1);
        const int pshape = __shfl_xor_sync(0xffffffffu, int(shape), 1);
        const int lo = odd ? pc : c0;  // the 4-column group's first column
        const bool quad = shape && pshape && pr == r0 && (odd ? pc + 2 == c0 : pc == c0 + 2) && (lo & 3) == 0 &&
                          lo + 3 < PN;
        if (quad) {
          const int row = odd ? r0 + 8 : r0;
          const float v0 = odd ? g0 : acc(i), v1 = odd ? g1 : acc(i + 1);
          const float v2 = odd ? acc(i + 2) : g0, v3 = odd ? acc(i + 3) : g1;
          if (row < PM) four(row, lo, v0, v1, v2, v3);
        } else {
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < 4; ++j) {
            const int row = get<0>(tCcD(i + j)), col = get<1>(tCcD(i + j));
            if (row < PM && col < PN) one(row, col, acc(i + j));
          }
        }
      }
    } else {
      // Swapped: a thread's adjacent elements are adjacent D rows (tokens) of one column -- no wider unit to
      // form without a cross-lane transpose, which measured slower than the scalar strong stores.
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(acc); ++i) {
        const int col = get<0>(tCcD(i)), row = get<1>(tCcD(i));
        if (col < PM && row < PN) one(row, col, acc(i));
      }
    }
  }

 private:
  Params params;
};

}  // namespace isoexec_mm_sm90
