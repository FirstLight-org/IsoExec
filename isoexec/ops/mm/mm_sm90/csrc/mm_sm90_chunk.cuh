// Row-parallel region at large M as ONE stream of two launches (no side stream, no copy engine; capture-safe):
//
//   K1  the mm_sm90 cooperative node GEMM (the policy tree's rank NODE in fp32, the mainloop of leaf_node, same
//       config, same bits) on sm_count - R SMs, with the "chunk" epilogue: the tile's fp32 accumulator is stored
//       straight from registers into the local node plane (16-byte stores), then the CTA counts the tile into its
//       row chunk's counter (bar.sync over the consumer warpgroups, fence, red.release.gpu). The mainloop issues
//       griddepcontrol.launch_dependents at its start, so K2 becomes resident on the R free SMs at once.
//   K2  rp_chunk_comm<W> (PDL secondary of K1, never griddepcontrol.wait), R CTAs. Row chunk c (CR rows) is owned
//       by rank c % W (local chunk index q = c / W): rank-uniform and M-independent. Each CTA b owns the same
//       fixed slice b of every chunk on every rank and walks the chunks in order, three lagged phases:
//         push(c)    c not mine: wait my tile counter of c (ld.acquire.gpu), copy slice b of my node rows of c into
//                    the owner's receive area recv[q][slot = me] (16-byte stores over NVLink), then
//                    st.release.sys pflag_owner[q][me][b] = epoch.
//         fold(c)    c mine: wait my tile counter and every peer's pflag[q][p][b] == epoch (ld.acquire.sys), fold
//                    slice b over the W slots in rank order (my slot read from my node plane) with the policy's
//                    cross-rank tree (adjacent pairs, __fadd_rn) and ONE RNE to bf16, store the root into out and
//                    into my symmetric root area T[q], then st.release.sys gflag[q][b] = epoch.
//         gather(c)  c not mine: wait gflag_owner[q][b] == epoch (remote ld.acquire.sys), copy slice b of the
//                    owner's T[q] into my out rows (NVLink reads).
//       The fold only routes the policy's own tree: the wire is the fp32 node, the arithmetic is rp_owner_fold's.
//
// Ordering / reuse (no ring: recv covers all of M):
//   * every wait of K2 is on K1 (which never waits) or on a strictly earlier phase of another CTA, so K2 cannot
//     deadlock once its CTAs are resident (at the latest when K1 ends);
//   * the epoch (ctl[0] + 1) is read by every CTA at its start; the last CTA to finish resets the tile counters and
//     advances ctl[0]. Every rank makes the same sequence of calls, so epochs agree;
//   * the next call's K1 is launched without PDL: it starts after this K2 completed.
//     All-reduce: this rank then pulled every slice of every chunk from every owner, so every owner finished folding
//     (reading recv) and its T[q] of this call is no longer needed: the next call's pushes into recv and folds into
//     T are safe on every rank.
//     Reduce-scatter (no gather): finishing call e says nothing about an owner having finished ITS folds of call e,
//     so a fast rank's call e + 1 pushes could land in recv while a slow owner still reads call e there (the bug
//     before recv_half). recv is therefore two halves, call e on half e & 1. A push of call e + 2 into owner o's half
//     is preceded by this rank finishing call e + 1, which needed o's call e + 1 pushes (every rank owns rows, every
//     peer pushes to every owner), which o issues from its K2(e + 1), which starts after o's K2(e) completed, i.e.
//     after o's last read of half e & 1: the WAR is ordered through flags and stream order, no extra handshake.
//     The flag words stay shared by both halves: a fold of call e that sees a peer's flag at e + 1 sees that peer's
//     call e pushes too (stream order before its K2(e + 1) release), and those sit in the other half, untouched.
//     Every rank allocates the same capacity, so recv_half agrees; it changes only at a collective re-allocation.
//   * `out` and the node plane are written by K2 / K1 only; the caller allocates `out` before K1 and keeps it alive.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "cute/tensor.hpp"
#include "cutlass/arch/barrier.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/detail.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"

namespace isoexec_mm_sm90 {

struct ChunkArgs {
  float* node = nullptr;      // local fp32 node plane [M, N], row pitch ldd
  int64_t ldd = 0;
  unsigned* cnt = nullptr;    // local tile counters, one per row chunk
  int chunk_rows = 0;         // CR, a multiple of the tile's BM
};

__device__ __forceinline__ void chunk_red_release_gpu(unsigned* p, unsigned v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
// K1: one tile of the chunk is stored. Called by ONE thread after a barrier over every thread that stored the tile:
// the fence makes the barrier-ordered stores cumulative, the release add publishes them to K2's ld.acquire.gpu.
__device__ __forceinline__ void chunk_tile_done(unsigned* cnt_of_chunk) {
  __threadfence();
  chunk_red_release_gpu(cnt_of_chunk, 1u);
}
// K1: count the tile at (row0, col0) of the PM x PN problem into its row chunk -- only if it is a tile of the problem.
// The persistent scheduler rounds the tile grid up to a multiple of swizzle x cluster in both modes and runs the
// padded tiles' mainloop and epilogue too (stores predicated off): counting those let K2's wait (ceil(rows / BM) x
// tiles_n per chunk) complete on padded counts before a real tile's stores, and padded M tiles past the last chunk
// counted into counters no call resets (the W = 2 / M 2056 first-call bug). One thread, after the tile's barrier.
__device__ __forceinline__ void chunk_count_tile(unsigned* cnt, int row0, int col0, int PM, int PN, int chunk_rows) {
  if (row0 < PM && col0 < PN) chunk_tile_done(cnt + row0 / chunk_rows);
}

// Register-direct fp32 store of the accumulator tile + per-chunk tile count. Cooperative kernels only (the two
// consumer warpgroups share one tile, so one named barrier over both orders every store before the count).
template <class StrideD_>
class ChunkEpilogue {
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
  struct ThreadEpilogueOp {};
  // 1024-byte aligned: keeps the mainloop's 128B-swizzled TMA tiles 1024-byte aligned (see mm_sm90_push.cuh)
  struct alignas(1024) SharedStorage {};
  using TensorStorage = SharedStorage;
  struct Arguments {
    ChunkArgs chunk{};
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
    return args.chunk.node != nullptr && args.chunk.cnt != nullptr && args.chunk.chunk_rows > 0;
  }

  CUTLASS_HOST_DEVICE
  ChunkEpilogue(Params const& p, SharedStorage const& = SharedStorage()) : params(p) {}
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
    static_assert(decltype(size(acc))::value % 4 == 0, "groups of 4");
    float* node = params.chunk.node;
    const int64_t ldd = params.chunk.ldd;
    // The wgmma C fragment holds, per group of 4, the column pair (c, c + 1) of rows r and r + 8; lane ^ 1 holds
    // (c + 2, c + 3). One shuffle exchange gives the even lane 4 consecutive columns of row r and the odd lane those
    // of row r + 8 (layout verified from the coordinates; otherwise every element is stored alone). Bits are copied.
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
      const int lo = odd ? pc : c0;
      const bool quad =
          shape && pshape && pr == r0 && (odd ? pc + 2 == c0 : pc == c0 + 2) && (lo & 3) == 0 && lo + 3 < PN;
      if (quad) {
        const int row = odd ? r0 + 8 : r0;
        const float v0 = odd ? g0 : acc(i), v1 = odd ? g1 : acc(i + 1);
        const float v2 = odd ? acc(i + 2) : g0, v3 = odd ? acc(i + 3) : g1;
        if (row < PM) *reinterpret_cast<float4*>(node + int64_t(row) * ldd + lo) = make_float4(v0, v1, v2, v3);
      } else {
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 4; ++j) {
          const int row = get<0>(tCcD(i + j)), col = get<1>(tCcD(i + j));
          if (row < PM && col < PN) node[int64_t(row) * ldd + col] = acc(i + j);
        }
      }
    }
    // Every consumer thread's stores of this tile precede the count (barrier + fence, then a gpu-scope release);
    // a padded tile of the persistent grid (outside PM x PN) is not counted (chunk_count_tile).
    cutlass::arch::NamedBarrier::sync(size(tiled_mma), cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
    if (thread_idx == 0) {
      chunk_count_tile(params.chunk.cnt, int(m_coord) * int(size<0>(blk_shape_MNK)),
                       int(n_coord) * int(size<1>(blk_shape_MNK)), PM, PN, params.chunk.chunk_rows);
    }
  }

  // The adapter's TMA-epilogue entry points this class does not use (nothing to load, nothing in flight).
  Params params;
};

// ------------------------------------------------------------------------------------------------ K2
constexpr int kChunkMaxWorld = 8;

struct ChunkComm {
  const float* node;                       // my node plane [M, N]
  unsigned* cnt;                           // my tile counters [n_chunks]
  float* recv[kChunkMaxWorld];             // every rank's receive area [nq][W][CR][N] fp32
  __nv_bfloat16* T[kChunkMaxWorld];        // every rank's root area [nq][CR][N] bf16
  unsigned* pflag[kChunkMaxWorld];         // every rank's push flags [nq][W][R]
  unsigned* gflag[kChunkMaxWorld];         // every rank's root flags [nq][R]
  __nv_bfloat16* out;                      // my output [M, N]
  unsigned* ctl;                           // my control words: [0] epoch, [1] finished CTAs
  int64_t M, N;
  int CR, me, n_chunks, tiles_n, BM, lag_fold, lag_gather;
  int gather;                              // 1: all-reduce (chunk c owned by c % W, roots gathered); 0: reduce-scatter
                                           // (rank o owns the rows [o M / W, (o + 1) M / W), out is [M / W, N])
  int n_push, n_fold;                      // role split of the grid: [0, n_push) push, [n_push, n_push + n_fold)
                                           // fold, the rest gather; 0 = every CTA runs all three phases in turn
  int natural;                             // reduce-scatter only: 1 = the node plane is in x's row order (owner
                                           // blocks contiguous; the serial form, K2 after K1), 0 = piece order
  int64_t recv_half;                       // reduce-scatter: recv is two halves of recv_half floats, call epoch e
                                           // pushes into / folds from half e & 1 (see "Ordering / reuse"); 0 for
                                           // the all-reduce (its gather phase orders the reuse)
};

__device__ __forceinline__ unsigned chunk_ld_acquire_gpu(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned chunk_ld_acquire_sys(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void chunk_st_release_sys(unsigned* p, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void chunk_st16(void* p, uint4 v) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

// One CTA of K2: CTA `bid` of `nblk`, output `out` (the kernel passes blockIdx.x / gridDim.x / a.out; the checker's
// protocol model runs the same body for several ranks and calls in one launch).
template <int W>
__device__ __forceinline__ void rp_chunk_comm_cta(const ChunkComm& a, __nv_bfloat16* const out, const int bid,
                                                  const int nblk) {
  __shared__ unsigned s_epoch;
  // roles: with a split, each role's CTAs walk the chunks on their own (push ahead of fold ahead of gather) and CTA j
  // of a role handles slice j of every chunk; slice j of a push, of a fold and of a gather are the same elements, so
  // fold CTA j waits only for push CTA j of every peer, and gather CTA j for fold CTA j of the owner.
  const bool split = a.n_push > 0;
  const int n_gather = split ? nblk - a.n_push - a.n_fold : 0;
  const int role = !split ? -1 : (bid < a.n_push ? 0 : bid < a.n_push + a.n_fold ? 1 : 2);
  const int R = !split ? nblk : role == 0 ? a.n_push : role == 1 ? a.n_fold : n_gather;
  const int b = !split ? bid : role == 0 ? bid : role == 1 ? bid - a.n_push : bid - a.n_push - a.n_fold;
  if (threadIdx.x == 0) s_epoch = a.ctl[0] + 1u;
  __syncthreads();
  const unsigned epoch = s_epoch;
  const int64_t N = a.N;
  const int64_t chunk_elems = int64_t(a.CR) * N;
  const int64_t rbase = (epoch & 1u) ? a.recv_half : 0;   // this call's half of every rank's recv
  // K1's tile counters are per global chunk g (rows [g CR, (g + 1) CR)), whatever the ownership
  auto grows_of = [&](int g) -> int64_t {
    const int64_t r0 = int64_t(g) * a.CR;
    return (a.M - r0 < a.CR) ? (a.M - r0) : a.CR;
  };
  auto gtiles_of = [&](int g) -> unsigned {
    return unsigned((grows_of(g) + a.BM - 1) / a.BM) * unsigned(a.tiles_n);
  };
  // pieces (the unit pushed, folded, gathered): all-reduce, piece c = global chunk c, owner c % W, q = c / W;
  // reduce-scatter, rank o's block of Mr = M / W rows in nb pieces of <= CR rows: piece c = o nb + q
  const int64_t Mr = a.gather ? a.M : a.M / W;
  const int nb = a.gather ? 0 : int((Mr + a.CR - 1) / a.CR);
  const int n_pieces = a.gather ? a.n_chunks : W * nb;
  const int nq = a.gather ? (a.n_chunks + W - 1) / W : nb;
  auto owner_of = [&](int c) -> int { return a.gather ? c % W : c / nb; };
  auto q_of = [&](int c) -> int { return a.gather ? c / W : c % nb; };
  auto piece_at = [&](int q, int o) -> int { return a.gather ? q * W + o : o * nb + q; };
  // first row in the node plane. Reduce-scatter: K1 ran over x with its rows permuted into piece order (q major:
  // piece (q, o) at rows q W CR + o rows_q, rows_q = the pieces' height at q), so K1 finishes the pieces in the
  // order they are pushed and a full piece is exactly K1's global chunk q W + o. natural (the serial form, K2 after
  // K1): K1 ran over x in its own order, piece (q, o) at rows o Mr + q CR. wait_tiles follows row0_of either way.
  auto row0_of = [&](int c) -> int64_t {
    if (a.gather) return int64_t(c) * a.CR;
    if (a.natural) return int64_t(owner_of(c)) * Mr + int64_t(q_of(c)) * a.CR;  // owner o's block, piece q
    const int64_t q = q_of(c), rq = (Mr - q * a.CR < a.CR) ? (Mr - q * a.CR) : a.CR;
    return q * W * a.CR + int64_t(owner_of(c)) * rq;
  };
  auto rows_of = [&](int c) -> int64_t {
    const int64_t r0 = a.gather ? row0_of(c) : int64_t(q_of(c)) * a.CR;   // within the M (or Mr) extent
    const int64_t lim = a.gather ? a.M : Mr;
    return (lim - r0 < a.CR) ? (lim - r0) : a.CR;
  };
  auto orow0_of = [&](int c) -> int64_t {          // first row in out ([M, N] or [Mr, N])
    return a.gather ? row0_of(c) : int64_t(q_of(c)) * a.CR;
  };
  // slice b of a piece, in units of 8 elements (N % 8 == 0)
  auto slice = [&](int c, int64_t& u0, int64_t& u1) {
    const int64_t n8 = rows_of(c) * N / 8;
    u0 = n8 * b / R;
    u1 = n8 * (b + 1) / R;
  };
  // the rows of piece c are complete in my node plane: every global chunk they touch has all its tiles counted
  auto wait_tiles_t0 = [&](int c) {
    const int64_t r0 = row0_of(c), r1 = r0 + rows_of(c);
    for (int g = int(r0 / a.CR); int64_t(g) * a.CR < r1; ++g) {
      const unsigned need = gtiles_of(g);
      while (chunk_ld_acquire_gpu(a.cnt + g) < need) {
      }
    }
  };
  auto wait_tiles = [&](int c) {
    if (threadIdx.x == 0) wait_tiles_t0(c);
  };
  auto push = [&](int c) {
    const int o = owner_of(c), q = q_of(c);
    wait_tiles(c);
    __syncthreads();
    int64_t u0, u1;
    slice(c, u0, u1);
    const uint4* src = reinterpret_cast<const uint4*>(a.node + row0_of(c) * N);
    uint4* dst = reinterpret_cast<uint4*>(a.recv[o] + rbase + (int64_t(q) * W + a.me) * chunk_elems);
    // 16-byte units [2*u0, 2*u1): four per thread per iteration, every load issued before the stores
    const int64_t e0 = 2 * u0, e1 = 2 * u1, step = 4 * int64_t(blockDim.x);
    int64_t e = e0 + threadIdx.x;
    for (; e + 3 * int64_t(blockDim.x) < e1; e += step) {
      uint4 v[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) v[k] = __ldcg(src + e + k * int64_t(blockDim.x));
#pragma unroll
      for (int k = 0; k < 4; ++k) chunk_st16(dst + e + k * int64_t(blockDim.x), v[k]);
    }
    for (; e < e1; e += blockDim.x) chunk_st16(dst + e, __ldcg(src + e));
    // every thread's stores, then one release (cumulative over the barrier) publishes the slice
    __syncthreads();
    if (threadIdx.x == 0) chunk_st_release_sys(a.pflag[o] + (int64_t(q) * W + a.me) * R + b, epoch);
  };
  auto fold = [&](int c) {
    const int q = q_of(c);
    if (threadIdx.x == 0) {
      wait_tiles_t0(c);
      for (int p = 0; p < W; ++p) {
        if (p == a.me) continue;
        const unsigned* f = a.pflag[a.me] + (int64_t(q) * W + p) * R + b;
        while (static_cast<int>(chunk_ld_acquire_sys(f) - epoch) < 0) {
        }
      }
    }
    __syncthreads();
    int64_t u0, u1;
    slice(c, u0, u1);
    const float4* P[W];
#pragma unroll
    for (int p = 0; p < W; ++p)
      P[p] = reinterpret_cast<const float4*>(p == a.me ? a.node + row0_of(c) * N
                                                        : a.recv[a.me] + rbase + (int64_t(q) * W + p) * chunk_elems);
    uint4* o1 = reinterpret_cast<uint4*>(out + orow0_of(c) * N);
    uint4* o2 = reinterpret_cast<uint4*>(a.T[a.me] + int64_t(q) * chunk_elems);
    for (int64_t u = u0 + threadIdx.x; u < u1; u += blockDim.x) {
      float4 v[W], h[W];
#pragma unroll
      for (int p = 0; p < W; ++p) {
        v[p] = __ldcg(P[p] + 2 * u);
        h[p] = __ldcg(P[p] + 2 * u + 1);
      }
      // the policy's cross-rank tree: balanced adjacent pairs, left operand the lower rank (pik.plan.combine_order)
#pragma unroll
      for (int st = 1; st < W; st *= 2) {
#pragma unroll
        for (int i = 0; i < W; i += 2 * st) {
          v[i].x = __fadd_rn(v[i].x, v[i + st].x);
          v[i].y = __fadd_rn(v[i].y, v[i + st].y);
          v[i].z = __fadd_rn(v[i].z, v[i + st].z);
          v[i].w = __fadd_rn(v[i].w, v[i + st].w);
          h[i].x = __fadd_rn(h[i].x, h[i + st].x);
          h[i].y = __fadd_rn(h[i].y, h[i + st].y);
          h[i].z = __fadd_rn(h[i].z, h[i + st].z);
          h[i].w = __fadd_rn(h[i].w, h[i + st].w);
        }
      }
      __nv_bfloat162 r0 = __floats2bfloat162_rn(v[0].x, v[0].y), r1 = __floats2bfloat162_rn(v[0].z, v[0].w);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(h[0].x, h[0].y), r3 = __floats2bfloat162_rn(h[0].z, h[0].w);
      uint4 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&r0);
      pk.y = *reinterpret_cast<uint32_t*>(&r1);
      pk.z = *reinterpret_cast<uint32_t*>(&r2);
      pk.w = *reinterpret_cast<uint32_t*>(&r3);
      o1[u] = pk;
      if (a.gather) o2[u] = pk;
    }
    __syncthreads();
    if (threadIdx.x == 0 && a.gather) chunk_st_release_sys(a.gflag[a.me] + int64_t(q) * R + b, epoch);
  };
  auto gather = [&](int c) {
    const int o = owner_of(c), q = q_of(c);
    if (threadIdx.x == 0) {
      const unsigned* f = a.gflag[o] + int64_t(q) * R + b;
      while (static_cast<int>(chunk_ld_acquire_sys(f) - epoch) < 0) {
      }
    }
    __syncthreads();
    int64_t u0, u1;
    slice(c, u0, u1);
    const uint4* src = reinterpret_cast<const uint4*>(a.T[o] + int64_t(q) * chunk_elems);
    uint4* dst = reinterpret_cast<uint4*>(out + orow0_of(c) * N);
    const int64_t step = 4 * int64_t(blockDim.x);
    int64_t u = u0 + threadIdx.x;
    for (; u + 3 * int64_t(blockDim.x) < u1; u += step) {
      uint4 v[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) v[k] = __ldcg(src + u + k * int64_t(blockDim.x));
#pragma unroll
      for (int k = 0; k < 4; ++k) dst[u + k * int64_t(blockDim.x)] = v[k];
    }
    for (; u < u1; u += blockDim.x) dst[u] = __ldcg(src + u);
    __syncthreads();
  };
  const int nC = a.n_chunks;
  if (split) {
    // Within each group of W consecutive chunks (one per owner) a push / gather CTA starts at position b % W: at any
    // moment CTAs with different b move bytes to / from different peers, so every NVLink is busy instead of all
    // CTAs of a rank streaming to one owner. Order only: the slices, flags and waits are those of the plain walk.
    for (int q = 0; q < nq; ++q) {
      for (int k = 0; k < W; ++k) {
        const int o = role == 1 ? k : (k + b) % W;
        const int c = piece_at(q, o);
        if (c >= n_pieces) continue;
        if (role == 0 && o != a.me) push(c);
        if (role == 1 && o == a.me) fold(c);
        if (role == 2 && a.gather && o != a.me) gather(c);
      }
    }
  } else {
    const int last = n_pieces - 1 + (a.gather ? a.lag_gather : a.lag_fold);
    for (int s = 0; s <= last; ++s) {
      if (s < n_pieces && owner_of(s) != a.me) push(s);
      const int f = s - a.lag_fold;
      if (f >= 0 && f < n_pieces && owner_of(f) == a.me) fold(f);
      const int g = s - a.lag_gather;
      if (a.gather && g >= 0 && g < n_pieces && owner_of(g) != a.me) gather(g);
    }
  }
  // retire: the last CTA resets the tile counters and advances the epoch. Fence-fence synchronization through the
  // ctl[1] counter: each CTA's release fence before its add, the last CTA's acquire fence after reading the final
  // count, so every CTA's reads of cnt / ctl[0] happen before the reset (PTX check, roles > 0).
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned done = atomicAdd(a.ctl + 1, 1u);
    if (done == unsigned(nblk) - 1u) {
      __threadfence();
      for (int c = 0; c < nC; ++c) a.cnt[c] = 0u;
      atomicExch(a.ctl + 1, 0u);  // the word the other CTAs added to atomically: reset atomically
      __threadfence();
      a.ctl[0] = epoch;
    }
  }
}

template <int W>
__global__ void __launch_bounds__(512) rp_chunk_comm(ChunkComm a) {
  rp_chunk_comm_cta<W>(a, a.out, int(blockIdx.x), int(gridDim.x));
}

}  // namespace isoexec_mm_sm90
