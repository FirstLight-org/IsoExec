// SPDX-License-Identifier: Apache-2.0
//
// Derived from IsoExec `isoexec/ops/mm/mm_sm100/general/csrc/gen.cu` (Apache-2.0; recipe
// `sm100_tcgen05_chain_v1`, itself structured after TileFoundry's `tcgen05_gemm.cu`, MIT).
// Changes for project-x kernels/: K-major x K-major only, no K segments / combine kernel / batch
// axis, K % 8 == 0 instead of K % 64 == 0 (exact ceil(K/16) UMMA steps, TMA zero fill of the high
// end of the last K16 slice), host-side tile heuristic, recipe renamed.
//
// hetero_gemm_chain_v1 (kernels/RECIPE.md §1) on Blackwell:
//
//   C[M,N] = A[M,K] · B[N,K]^T, BF16 K-major operands, FP32 accumulator in tensor memory.
//
// NUMERICAL PROGRAM: one ascending chain of ceil(K/16) `tcgen05.mma.kind::f16` K16 steps into an
// FP32 TMEM accumulator, the first with the accumulate predicate clear; when K % 16 != 0 the last
// step's slice is zero-padded at the high end by the TMA's out-of-bounds fill (the tensor map
// carries the true K); trailing all-out-of-range K16 steps of the last 64-wide stage are NOT issued.
// One RNE rounding to BF16 (cvt.rn.bf16x2.f32 via __floats2bfloat162_rn) or the raw FP32
// accumulator. No split-K / stream-K: invariant in M, N, tile, CTA pairing, grid and raster.
//
// hetero_gemm_segtree_v1 (kernels/RECIPE.md §1.1), S > 1 segments of K/S (K % (16 S) == 0): every segment
// is the same chain from zero (accumulate predicate clear on its first step) over its own K range. A work
// item is (m tile, n tile, z): it owns the aligned run of spc = S / splits segments [z*spc, (z+1)*spc), each
// in its own TMEM accumulator (spc x BN columns per accumulator generation). The epilogue evaluates the
// subtree over the run on chip (hetero_segtree::Stack, gemm/segtree.cuh -- level-l node z of the full tree).
// splits == 1: that is the root; it is rounded once and stored. splits > 1: the FP32 subtree root goes to a
// workspace; one integer atomicAdd per output tile counts arrivals (never data), and the LAST CTA to arrive
// evaluates the remaining log2(splits) levels over the roots in index order and rounds once. spc / splits
// / tile / grid are ownership: the tree is fixed by S alone. No floating-point atomics.
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/copy_sm100.hpp>
#include <cute/arch/copy_sm100_tma.hpp>
#include <cute/arch/mma_sm100_desc.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/numeric_types.h>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <torch/extension.h>

#include "../segtree.cuh"

namespace hetero_gemm_sm100 {
namespace {

using Barrier = cutlass::arch::ClusterTransactionBarrier;
constexpr uint32_t kBM = 128;     // UMMA M per CTA (cta_group::1), 256 per pair (cta_group::2)
constexpr uint32_t kAtomK = 64;   // K per stage: one 128-byte swizzle row of bf16
constexpr uint32_t kUmmaK = 16;
constexpr uint32_t kEpiWarp0 = 4;
constexpr uint32_t kEpiWarps = 8;
constexpr uint32_t kThreads = 32 * (kEpiWarp0 + kEpiWarps);
constexpr uint32_t kGens = 2;     // accumulator pipeline depth (TMEM 512 columns >= 2 x 256)

__device__ __forceinline__ uint32_t lane_id() {
  uint32_t v;
  asm("mov.u32 %0, %%laneid;" : "=r"(v));
  return v;
}
__device__ __forceinline__ uint32_t ld_shared_u32(const uint32_t *p) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "l"(__cvta_generic_to_shared(p)));
  return v;
}

//: 128-byte-swizzled K-major shared descriptor: 8-row groups 1024 B apart (SBO), LBO unused.
__device__ __forceinline__ uint64_t make_desc(const void *base) {
  cute::UMMA::SmemDescriptor d;
  d.desc_ = 0;
  d.version_ = 1;
  d.lbo_mode_ = 0;
  d.layout_type_ = static_cast<uint8_t>(cute::UMMA::LayoutType::SWIZZLE_128B);
  d.start_address_ = static_cast<uint16_t>(cute::cast_smem_ptr_to_uint(base) >> 4);
  d.base_offset_ = 0;
  d.stride_byte_offset_ = static_cast<uint16_t>(1024u >> 4);
  d.leading_byte_offset_ = 0;
  return d.desc_;
}

__device__ __forceinline__ void umma(uint64_t a, uint64_t b, uint32_t c, uint32_t scale, uint32_t idesc_hi) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(c),
               "l"(a), "l"(b), "r"(idesc_hi), "r"(scale));
}

__device__ __forceinline__ void umma2(uint64_t a, uint64_t b, uint32_t c, uint32_t scale, uint32_t idesc_hi) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(c),
               "l"(a), "l"(b), "r"(idesc_hi), "r"(scale));
}

//: C consecutive TMEM columns (C = 4, 8, 16) of this warp's 32 lanes; completion via tcgen05.wait::ld.
template <int C>
__device__ __forceinline__ void tmem_ld(uint32_t addr, uint32_t (&v)[C]) {
  if constexpr (C == 4) {
    cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b4x::copy(addr, v[0], v[1], v[2], v[3]);
  } else if constexpr (C == 8) {
    cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b8x::copy(addr, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
  } else {
    static_assert(C == 16, "4, 8 or 16 columns");
    cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b16x::copy(addr, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                                                             v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
  }
}

//: Subtree over SPC segment accumulators (TMEM columns taddr + sg * seg_cols + [0, 32)) of 32 columns: all
//: SPC loads of a 64/SPC-column slice are in flight behind one wait, then the level-order tree per column.
template <int SPC>
__device__ __forceinline__ void subtree32(uint32_t taddr, uint32_t seg_cols, uint32_t (&raw)[32]) {
  constexpr int C = 64 / SPC > 16 ? 16 : 64 / SPC;
#pragma unroll
  for (int cb = 0; cb < 32; cb += C) {
    uint32_t t[SPC][C];
#pragma unroll
    for (int sg = 0; sg < SPC; ++sg)
      tmem_ld<C>(taddr + uint32_t(sg) * seg_cols + uint32_t(cb), t[sg]);
    cutlass::arch::fence_view_async_tmem_load();
#pragma unroll
    for (int i = 0; i < C; ++i) {
      float v[SPC];
#pragma unroll
      for (int sg = 0; sg < SPC; ++sg) v[sg] = __uint_as_float(t[sg][i]);
      raw[cb + i] = __float_as_uint(hetero_segtree::reduce<SPC>(v));
    }
  }
}

//: Top levels: tree over SPL split roots w[z * split_stride + [0, 32)] (FP32, other CTAs' results: ld.cg),
//: all SPL loads of a 64/SPL-column slice in flight at once.
template <int SPL>
__device__ __forceinline__ void fold32(const float *w, uint64_t split_stride, uint32_t (&raw)[32]) {
  constexpr int C = 64 / SPL > 16 ? 16 : 64 / SPL;
#pragma unroll
  for (int cb = 0; cb < 32; cb += C) {
    float4 f[SPL][C / 4];
#pragma unroll
    for (int z = 0; z < SPL; ++z)
#pragma unroll
      for (int q = 0; q < C / 4; ++q)
        f[z][q] = __ldcg(reinterpret_cast<const float4 *>(w + z * split_stride + cb) + q);
#pragma unroll
    for (int q = 0; q < C / 4; ++q) {
      float a[SPL], b[SPL], c[SPL], d[SPL];
#pragma unroll
      for (int z = 0; z < SPL; ++z) {
        a[z] = f[z][q].x;
        b[z] = f[z][q].y;
        c[z] = f[z][q].z;
        d[z] = f[z][q].w;
      }
      raw[cb + 4 * q] = __float_as_uint(hetero_segtree::reduce<SPL>(a));
      raw[cb + 4 * q + 1] = __float_as_uint(hetero_segtree::reduce<SPL>(b));
      raw[cb + 4 * q + 2] = __float_as_uint(hetero_segtree::reduce<SPL>(c));
      raw[cb + 4 * q + 3] = __float_as_uint(hetero_segtree::reduce<SPL>(d));
    }
  }
}

__device__ __forceinline__ void tmem_ld32(uint32_t addr, uint32_t (&v)[32]) {
  cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b32x::copy(
      addr, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14],
      v[15], v[16], v[17], v[18], v[19], v[20], v[21], v[22], v[23], v[24], v[25], v[26], v[27], v[28], v[29],
      v[30], v[31]);
}

struct Problem {
  uint32_t M, N;
  uint32_t atoms;      // ceil(seg_k / 64): 64-wide K atoms (one 128-byte swizzle row) per segment
  uint32_t k16;        // ceil(seg_k / 16): the K16 steps of a segment's chain; step g is issued iff g < k16
  uint32_t seg_k;      // K elements per segment: K / S (K for S = 1)
  uint32_t spc;        // segments per work item (aligned run; power of two), each its own TMEM accumulator
  uint32_t lspc;       // log2(spc)
  uint32_t splits;     // S / spc: work items per output tile (> 1: workspace + last-CTA fold)
  uint32_t lsplits;    // log2(splits)
  uint32_t gens;       // accumulator generations in TMEM (2: epilogue overlaps the next item's mainloop)
  uint32_t tmem_cols;  // allocated TMEM columns (power of two >= gens * spc * BN)
  uint32_t ldw;        // workspace row pitch (floats): n_tiles * BN
  uint64_t ws_split;   // workspace floats per split: m_tiles * 128 * CL * ldw
  float *ws;           // splits > 1: [splits][m_tiles*128*CL][ldw] FP32 subtree roots
  int *counters;       // splits > 1: one arrival counter per 128-row x BN output tile, zero between launches
  uint32_t m_tiles, n_tiles;
  uint64_t ldc;        // output row pitch (elements)
  void *out;           // bf16 or fp32 [M, ldc]
  uint32_t tma_store;  // 1: the epilogue leaves through 32x32 TMA stores (``cm``)
  uint32_t f32out;     // 1: raw FP32 accumulator out
  uint32_t a_rows;     // rows the A TMA box delivers (M < 128 with cta_group::1: M rounded up to 8)
  uint32_t group;      // tile raster: groups of `group` m tiles, m fastest inside a group (L2 reuse)
};

constexpr uint32_t kEpiBuf = 4096;  // per epilogue warp: one 32-row x 32-column staging tile

//: ``BN``: UMMA N (multiple of 16). ``KA``: 64-wide K atoms per pipeline stage (1, 2, 4): fewer, larger
//: stages amortize the per-stage barrier round trip, which bounds decode-shaped launches.
//: Persistent; items are (m tile, n tile) in grouped raster order.
template <uint32_t BN, uint32_t STAGES, uint32_t CL, uint32_t KA>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel(Problem p, const __grid_constant__ CUtensorMap am,
                                                          const __grid_constant__ CUtensorMap bm,
                                                          const __grid_constant__ CUtensorMap cm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  // CL = 2: a CTA pair (cta_group::2) takes a 256-row item; CTA r owns rows r*128.. of A and of the
  // accumulator and loads half of the B tile; the leader issues every UMMA (M = 256).
  constexpr uint32_t LBN = BN / CL;
  constexpr uint32_t kAtomA = kBM * kAtomK * 2u;   // one A atom: 128 rows x 128 B
  constexpr uint32_t kAtomB = LBN * kAtomK * 2u;
  constexpr uint32_t kSmemA = KA * kAtomA;
  constexpr uint32_t kSmemB = KA * kAtomB;
  constexpr uint32_t kPerStage = kSmemA + kSmemB;
  static_assert(KA == 1 || KA == 2 || KA == 4, "atoms per stage");
  static_assert(CL == 1 || CL == 2, "cluster");
  static_assert(BN % 16 == 0 && BN >= 16 && BN <= 256, "UMMA N");
  static_assert(CL == 1 || BN % 32 == 0, "2-CTA N");
  static_assert(kPerStage % 1024 == 0, "stage alignment");
  using Allocator = cute::conditional_t<CL == 1, cute::TMEM::Allocator1Sm, cute::TMEM::Allocator2Sm>;

  extern __shared__ __align__(1024) uint8_t smem[];
  auto smem_a = [&](uint32_t s) { return smem + s * kPerStage; };
  auto smem_b = [&](uint32_t s) { return smem + s * kPerStage + kSmemA; };
  auto bar = reinterpret_cast<Barrier *>(smem + STAGES * kPerStage);
  auto full = [&](uint32_t s) { return bar + s; };
  auto empty = [&](uint32_t s) { return bar + STAGES + s; };
  auto acc_full = [&](uint32_t g) { return bar + 2 * STAGES + g; };
  auto acc_empty = [&](uint32_t g) { return bar + 2 * STAGES + kGens + g; };
  auto tmem_slot = reinterpret_cast<uint32_t *>(bar + 2 * STAGES + 2 * kGens);
  uint8_t *epi_smem = smem + STAGES * kPerStage + 1024;   // 8 x kEpiBuf, 1024-aligned

  const uint32_t warp = __shfl_sync(0xffffffffu, threadIdx.x / 32u, 0);
  const uint32_t lane = lane_id();
  const uint32_t rank = CL == 1 ? 0u : cute::block_rank_in_cluster();
  const bool leader = rank == 0;
  if (warp == 0 && lane == 0) {
    cute::prefetch_tma_descriptor(&am);
    cute::prefetch_tma_descriptor(&bm);
    if (p.tma_store)
      cute::prefetch_tma_descriptor(&cm);
  }
  if (warp == 1) {
    for (uint32_t i = lane; i < 2 * STAGES + 2 * kGens; i += 32) {   // up to 68 barriers
      if (i < STAGES)
        full(i)->init(CL);
      else if (i < 2 * STAGES)
        empty(i - STAGES)->init(1);
      else if (i < 2 * STAGES + kGens)
        acc_full(i - 2 * STAGES)->init(1);
      else
        acc_empty(i - 2 * STAGES - kGens)->init(CL * kEpiWarps);
    }
    cutlass::arch::fence_barrier_init();
  }
  // TMEM allocation: CL = 2 allocates only after the cluster rendezvous (a cta_group::2 allocation is
  // a pair protocol that is defined only once both CTAs have started; see the upstream comment).
  if constexpr (CL == 1) {
    if (warp == 2) {
      Allocator().allocate(int(p.tmem_cols), tmem_slot);
      Allocator().release_allocation_lock();
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __syncthreads();
  } else {
    cute::cluster_arrive();
    cute::cluster_wait();
    if (warp == 2) {
      Allocator().allocate(int(p.tmem_cols), tmem_slot);
      Allocator().release_allocation_lock();
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __syncthreads();
  }
  uint32_t tmem_base = 0;
  if (warp == 1 || warp == 2 || warp >= kEpiWarp0) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    tmem_base = ld_shared_u32(tmem_slot);
  }

  const uint32_t items = p.m_tiles * p.n_tiles * p.splits;
  const uint32_t kstages = (p.atoms + KA - 1) / KA;   // pipeline stages per segment
  const uint32_t unit0 = blockIdx.x / CL, units = gridDim.x / CL;
  // item -> (m0, n0) of its output tile (grouped raster over tiles) and z, its run of segments
  auto decode = [&](uint32_t item, uint32_t &m0, uint32_t &n0) {
    item = item >> p.lsplits;
    const uint32_t per_group = p.group * p.n_tiles;
    const uint32_t grp = item / per_group;
    const uint32_t first_m = grp * p.group;
    const uint32_t gsz = min(p.group, p.m_tiles - first_m);
    const uint32_t r = item - grp * per_group;
    const uint32_t nt = r / gsz;
    m0 = (first_m + (r - nt * gsz)) * kBM * CL;
    n0 = nt * BN;
  };

  if (warp == 0) {
    if (cute::elect_one_sync()) {
      uint32_t slot = 0, phase = 0, issued = 0;
      const uint64_t hint = uint64_t(cute::TMA::CacheHintSm100::EVICT_NORMAL);
      auto load = [&](const CUtensorMap *map, uint64_t *fb, uint8_t *dst, int32_t c0, int32_t c1) {
        if constexpr (CL == 1)
          cute::SM90_TMA_LOAD_2D::copy(map, fb, hint, dst, c0, c1);
        else
          cute::SM100_TMA_2SM_LOAD_2D::copy(map, fb, hint, dst, c0, c1);
      };
      for (uint32_t item = unit0; item < items; item += units) {
        uint32_t m0, n0;
        decode(item, m0, n0);
        const uint32_t am0 = m0 + rank * kBM, bn0 = n0 + rank * LBN;
        const uint32_t z = item & (p.splits - 1u);
        for (uint32_t sg = 0; sg < p.spc; ++sg)
        for (uint32_t ks = 0; ks < kstages; ++ks) {
          const uint32_t kbase = (z * p.spc + sg) * p.seg_k;   // this segment's first K element
          if (issued >= STAGES)
            empty(slot)->wait(phase ^ 1u);
          auto *fb = reinterpret_cast<uint64_t *>(full(slot));
          const uint32_t a_first = ks * KA;
          const uint32_t n_atoms = min(KA, p.atoms - a_first);   // atoms wholly past the segment are not fetched
          for (uint32_t j = 0; j < n_atoms; ++j) {
            const int32_t k = int32_t(kbase + (a_first + j) * kAtomK);
            // the maps carry the true K: columns >= K arrive as +0 (the high-end K-tail padding)
            load(&am, fb, smem_a(slot) + j * kAtomA, k, int32_t(am0));
            load(&bm, fb, smem_b(slot) + j * kAtomB, k, int32_t(bn0));
          }
          if (leader)
            full(slot)->arrive_and_expect_tx(n_atoms * (kAtomB + p.a_rows * kAtomK * 2u) * CL);
          else
            full(slot)->arrive(0u);
          ++issued;
          if (++slot == STAGES) {
            slot = 0;
            phase ^= 1u;
          }
        }
      }
    }
  } else if (warp == 1) {
    if (leader) {
      const uint64_t idesc = cute::UMMA::make_runtime_instr_desc(
          cute::UMMA::make_instr_desc<cutlass::bfloat16_t, cutlass::bfloat16_t, float, kBM * CL, BN,
                                      cute::UMMA::Major::K, cute::UMMA::Major::K>());
      const uint32_t idesc_hi = uint32_t(idesc >> 32);
      const uint64_t a0 = make_desc(smem_a(0));
      const uint64_t b0 = make_desc(smem_b(0));
      constexpr uint32_t kStep = 32u >> 4;   // one K16 step moves 32 B along the swizzled row
      auto commit = [&](Barrier *b) {
        if constexpr (CL == 1)
          cutlass::arch::umma_arrive(reinterpret_cast<uint64_t *>(b));
        else
          cutlass::arch::umma_arrive_multicast_2x1SM(reinterpret_cast<uint64_t *>(b), 3);
      };
      uint32_t slot = 0, phase = 0, gen = 0;
      for (uint32_t item = unit0; item < items; item += units) {
        const uint32_t g = gen % p.gens, use = gen / p.gens;
        if (use)
          acc_empty(g)->wait((use - 1u) & 1u);
        asm volatile("tcgen05.fence::after_thread_sync;");
        for (uint32_t sg = 0; sg < p.spc; ++sg)
        for (uint32_t ks = 0; ks < kstages; ++ks) {
          const uint32_t acc = tmem_base + (g * p.spc + sg) * BN;   // segment sg's own accumulator
          full(slot)->wait(phase);
          asm volatile("tcgen05.fence::after_thread_sync;");
          const uint32_t g0 = ks * KA * (kAtomK / kUmmaK);   // segment-local index of this stage's first K16 step
          if (cute::elect_one_sync()) {
            const uint64_t ad = a0 + uint64_t((slot * kPerStage) >> 4);
            const uint64_t bd = b0 + uint64_t((slot * kPerStage) >> 4);
#pragma unroll
            for (uint32_t kk = 0; kk < KA * (kAtomK / kUmmaK); ++kk) {
              // ascending K: atom kk / 4 of the stage, K16 slice kk % 4 of that atom
              const uint64_t da = ad + (kk / 4u) * (kAtomA >> 4) + (kk % 4u) * kStep;
              const uint64_t db = bd + (kk / 4u) * (kAtomB >> 4) + (kk % 4u) * kStep;
              if (g0 + kk < p.k16) {
                if constexpr (CL == 1)
                  umma(da, db, acc, (g0 + kk > 0) ? 1u : 0u, idesc_hi);
                else
                  umma2(da, db, acc, (g0 + kk > 0) ? 1u : 0u, idesc_hi);
              }
            }
          }
          __syncwarp();
          commit(empty(slot));
          if (++slot == STAGES) {
            slot = 0;
            phase ^= 1u;
          }
        }
        commit(acc_full(g));
        ++gen;
      }
    }
  } else if (warp >= kEpiWarp0) {
    const uint32_t quarter = warp & 3u;
    const uint32_t sub = (warp - kEpiWarp0) >> 2;
    __shared__ int s_last;   // splits > 1: this CTA is the last to arrive at the current output tile
    // One 32-row x 32-column sub-tile (lane = row) of FP32 values -> output: one RNE rounding (bf16) or raw.
    auto emit = [&](uint32_t (&raw)[32], uint32_t col, uint32_t rbase, uint32_t row) {
      if (p.tma_store) {
        // Stage this warp's 32 x 32 sub-tile in shared memory (lane = row, swizzled to the map's
        // pattern) and let one TMA store write it; the map clips rows past M and columns past N.
        if (lane == 0)
          cute::tma_store_wait<0>();   // the previous store has finished reading the buffer
        __syncwarp();
        uint8_t *buf = epi_smem + (warp - kEpiWarp0) * kEpiBuf;
        if (!p.f32out) {
          __align__(16) __nv_bfloat162 v[16];
#pragma unroll
          for (uint32_t i = 0; i < 16; ++i)
            v[i] = __floats2bfloat162_rn(__uint_as_float(raw[2 * i]), __uint_as_float(raw[2 * i + 1]));
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j)
            *reinterpret_cast<uint4 *>(buf + lane * 64u + ((j ^ ((lane >> 1) & 3u)) << 4)) =
                reinterpret_cast<const uint4 *>(v)[j];
        } else {
#pragma unroll
          for (uint32_t j = 0; j < 8; ++j)
            *reinterpret_cast<uint4 *>(buf + lane * 128u + ((j ^ (lane & 7u)) << 4)) =
                make_uint4(raw[4 * j], raw[4 * j + 1], raw[4 * j + 2], raw[4 * j + 3]);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) {
          cute::SM90_TMA_STORE_2D::copy(&cm, buf, int32_t(col), int32_t(rbase));
          cute::tma_store_arrive();
        }
        return;
      }
      if (row < p.M && col < p.N) {
        if (!p.f32out) {
          __nv_bfloat16 *dst = static_cast<__nv_bfloat16 *>(p.out) + uint64_t(row) * p.ldc + col;
          __align__(16) __nv_bfloat162 v[16];
#pragma unroll
          for (uint32_t i = 0; i < 16; ++i)
            v[i] = __floats2bfloat162_rn(__uint_as_float(raw[2 * i]), __uint_as_float(raw[2 * i + 1]));
          const __nv_bfloat16 *e = reinterpret_cast<const __nv_bfloat16 *>(v);
          for (uint32_t i = 0; i < 32u && col + i < p.N; ++i)
            dst[i] = e[i];
        } else {
          float *dst = static_cast<float *>(p.out) + uint64_t(row) * p.ldc + col;
          for (uint32_t i = 0; i < 32u && col + i < p.N; ++i)
            dst[i] = __uint_as_float(raw[i]);
        }
      }
    };
    uint32_t gen = 0;
    for (uint32_t item = unit0; item < items; item += units) {
      uint32_t m0, n0;
      decode(item, m0, n0);
      const uint32_t z = item & (p.splits - 1u);
      const uint32_t g = gen % p.gens;
      acc_full(g)->wait((gen / p.gens) & 1u);
      asm volatile("tcgen05.fence::after_thread_sync;");
      const uint32_t rbase = m0 + rank * kBM + quarter * 32u;
      const uint32_t row = rbase + lane;
      const uint32_t tmem_row = tmem_base + ((quarter * 32u) << 16) + g * p.spc * BN;
#pragma unroll 1
      for (uint32_t c = sub * 32u; c < BN; c += 64u) {
        uint32_t raw[32];
        if (p.spc == 1) {
          tmem_ld32(tmem_row + c, raw);
          cutlass::arch::fence_view_async_tmem_load();
        } else {
          // subtree over this item's spc segment accumulators (leaves in index order)
          const uint32_t ta = tmem_row + c;
          switch (p.spc) {
          case 2: subtree32<2>(ta, BN, raw); break;
          case 4: subtree32<4>(ta, BN, raw); break;
          case 8: subtree32<8>(ta, BN, raw); break;
          default: subtree32<16>(ta, BN, raw); break;
          }
        }
        const uint32_t col = n0 + c;
        if (p.splits == 1) {
          emit(raw, col, rbase, row);
        } else if (row < p.M) {
          // subtree root z -> workspace (padded: every row / column of the tile exists, no bounds checks)
          float *w = p.ws + z * p.ws_split + uint64_t(row) * p.ldw + col;
#pragma unroll
          for (uint32_t j = 0; j < 8; ++j)
            __stcg(reinterpret_cast<float4 *>(w) + j,
                   make_float4(__uint_as_float(raw[4 * j]), __uint_as_float(raw[4 * j + 1]),
                               __uint_as_float(raw[4 * j + 2]), __uint_as_float(raw[4 * j + 3])));
        }
      }
      asm volatile("tcgen05.fence::before_thread_sync;");
      __syncwarp();
      if (lane == 0) {
        if constexpr (CL == 1)
          acc_empty(g)->arrive();
        else
          acc_empty(g)->arrive(0u);
      }
      if (p.splits > 1) {
        // arrival count for this CTA's 128-row x BN output tile; the last CTA evaluates the top levels
        __threadfence();
        asm volatile("bar.sync 1, %0;" ::"r"(kEpiWarps * 32u) : "memory");
        if (warp == kEpiWarp0 && lane == 0) {
          int *cnt = p.counters + ((m0 / kBM) + rank) * p.n_tiles + n0 / BN;
          const int prev = atomicAdd(cnt, 1);
          s_last = prev == int(p.splits) - 1;
          if (s_last)
            *cnt = 0;   // all splits have arrived: re-arm for the next launch
        }
        asm volatile("bar.sync 1, %0;" ::"r"(kEpiWarps * 32u) : "memory");
        if (s_last) {
          __threadfence();
#pragma unroll 1
          for (uint32_t c = sub * 32u; c < BN; c += 64u) {
            if (rbase >= p.M)
              break;   // this warp's 32 rows are all past M (warp-uniform)
            const uint32_t col = n0 + c;
            const float *w = p.ws + uint64_t(row < p.M ? row : p.M - 1) * p.ldw + col;   // rows >= M: clipped
            uint32_t raw[32];
            switch (p.splits) {
            case 2: fold32<2>(w, p.ws_split, raw); break;
            case 4: fold32<4>(w, p.ws_split, raw); break;
            case 8: fold32<8>(w, p.ws_split, raw); break;
            default: fold32<16>(w, p.ws_split, raw); break;
            }
            emit(raw, col, rbase, row);
          }
        }
      }
      ++gen;
    }
  }
  if (warp >= kEpiWarp0 && lane == 0)
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  // Teardown: every TMEM access of both CTAs is ordered before the pair's dealloc.
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  if constexpr (CL == 2) {
    cute::cluster_arrive();
    cute::cluster_wait();
  } else {
    __syncthreads();
  }
  if (warp == 2) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    Allocator().free(tmem_base, p.tmem_cols);
  }
#else
  if (threadIdx.x == 0)
    __trap();
#endif
}

// ------------------------------------------------------------------------------------- host ---

PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void *ptr = nullptr;
    cudaDriverEntryPointQueryResult status{};
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &status) ==
                        cudaSuccess && ptr,
                "gemm_sm100: cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}

//: rank-2 map: dims {inner, outer}, element stride {outer}, box {box_inner, box_rows}. Host cache of
//: encoded maps (a map is a pure function of its arguments). Bounded; cleared when full.
struct MapKey {
  uint64_t v[7];
  bool operator==(const MapKey &o) const { return std::memcmp(v, o.v, sizeof v) == 0; }
};
struct MapKeyHash {
  size_t operator()(const MapKey &k) const {
    uint64_t h = 1469598103934665603ull;
    for (uint64_t x : k.v) h = (h ^ x) * 1099511628211ull;
    return size_t(h);
  }
};

CUtensorMap make_map(const void *base, uint64_t inner, uint64_t outer, uint64_t outer_stride, uint32_t box_rows,
                     uint32_t box_inner = 64u, bool f32 = false, CUtensorMapSwizzle swz = CU_TENSOR_MAP_SWIZZLE_128B) {
  static std::unordered_map<MapKey, CUtensorMap, MapKeyHash> cache;
  static std::mutex mu;
  const MapKey key{{uint64_t(reinterpret_cast<uintptr_t>(base)), inner, outer, outer_stride,
                    (uint64_t(box_rows) << 32) | box_inner, uint64_t(f32), uint64_t(swz)}};
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end())
      return it->second;
  }
  CUtensorMap map{};
  const uint64_t es_bytes = f32 ? 4u : 2u;
  const uint64_t dims[2] = {inner, outer};
  const uint64_t strides[1] = {outer_stride * es_bytes};
  const uint32_t box[2] = {box_inner, box_rows};
  const uint32_t es[2] = {1, 1};
  // FLOAT_OOB_FILL_NONE: out-of-bounds elements are delivered as zeros (the K-tail padding).
  CUresult rc = encode_fn()(&map, f32 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
                            const_cast<void *>(base), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(rc == CUDA_SUCCESS, "gemm_sm100: tensor map rejected (", int(rc), ")");
  std::lock_guard<std::mutex> lock(mu);
  if (cache.size() >= 8192)
    cache.clear();
  cache.emplace(key, map);
  return map;
}

int sm_count(int device) {
  static int counts[64] = {0};
  if (!counts[device])
    cudaDeviceGetAttribute(&counts[device], cudaDevAttrMultiProcessorCount, device);
  return counts[device];
}

template <uint32_t BN, uint32_t CL, uint32_t KA = 1>
void launch(const Problem &p, const CUtensorMap &am, const CUtensorMap &bm, const CUtensorMap &cm, int grid,
            cudaStream_t stream) {
  constexpr uint32_t kPerStage = KA * (kBM * kAtomK * 2u + (BN / CL) * kAtomK * 2u);
  constexpr uint32_t kBudget = 196u * 1024u;
  constexpr uint32_t kStages = kBudget / kPerStage > 8u ? 8u : kBudget / kPerStage;
  // stages | barriers (in the first 1024 B after them) | 8 epilogue staging tiles | alignment slack
  constexpr uint32_t bytes = kStages * kPerStage + 1024 + kEpiWarps * kEpiBuf + 1024;
  static_assert(8 * (2 * kStages + 2 * kGens) + 16 <= 1024, "barrier block");
  static_assert(kStages >= 2, "pipeline depth");
  auto kernel = gemm_kernel<BN, kStages, CL, KA>;
  static bool attr_set[64] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  if (!attr_set[dev % 64]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
    attr_set[dev % 64] = true;
  }
  if constexpr (CL == 1) {
    kernel<<<grid, kThreads, bytes, stream>>>(p, am, bm, cm);
  } else {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, p, am, bm, cm));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_bn(int bn, int cl, int ka, const Problem &p, const CUtensorMap &am, const CUtensorMap &bm,
               const CUtensorMap &cm, int grid, cudaStream_t s) {
  if (cl == 1 && ka > 1 && bn <= 64) {
    if (bn == 32 && ka == 2) { launch<32, 1, 2>(p, am, bm, cm, grid, s); return; }
    if (bn == 32 && ka == 4) { launch<32, 1, 4>(p, am, bm, cm, grid, s); return; }
    if (bn == 64 && ka == 2) { launch<64, 1, 2>(p, am, bm, cm, grid, s); return; }
    if (bn == 64 && ka == 4) { launch<64, 1, 4>(p, am, bm, cm, grid, s); return; }
  }
  if (cl == 1 && ka > 1 && bn == 128 && ka == 2) { launch<128, 1, 2>(p, am, bm, cm, grid, s); return; }
  if (cl == 2) {
    switch (bn) {
    case 256: launch<256, 2>(p, am, bm, cm, grid, s); return;
    case 128: launch<128, 2>(p, am, bm, cm, grid, s); return;
    default: TORCH_CHECK(false, "gemm_sm100: 2-CTA tile width ", bn);
    }
  }
  switch (bn) {
  case 256: launch<256, 1>(p, am, bm, cm, grid, s); break;
  case 128: launch<128, 1>(p, am, bm, cm, grid, s); break;
  case 64: launch<64, 1>(p, am, bm, cm, grid, s); break;
  case 32: launch<32, 1>(p, am, bm, cm, grid, s); break;
  default: TORCH_CHECK(false, "gemm_sm100: unsupported tile width ", bn);
  }
}

//: Tile choice (ownership only; every choice gives the same bits). Returns (bn, cl, splits).
//: Cost model after IsoExec mm_sm100/general ops.plan, refit on B200 sweeps: waves x (width + 24);
//: a CTA pair is 15% cheaper per wave once it has >= 2 waves (halved B traffic), 5% dearer in a single
//: partial wave (pair rendezvous with nothing to amortize it).
//: S > 1 (segtree): a work item owns spc = S / splits segments in spc x BN TMEM columns (<= 512; one
//: accumulator generation when > 256, which loses the epilogue / mainloop overlap). splits > 1 shortens an
//: item's K to K / splits (more items for small-M launches) at the price of a workspace round trip and the
//: last CTA's fold. S = 1 is exactly the v1 model.
struct Plan {
  int bn, cl, splits;
};

Plan plan(int64_t M, int64_t N, int64_t K, int64_t S, int sms) {
  const bool short_k = (K + 63) / 64 <= 4;
  double best = 1e30;
  Plan bp{128, 1, 1};
  for (int64_t splits = 1; splits <= S; splits *= 2) {
    const int64_t spc = S / splits;
    for (int cl = 1; cl <= (short_k ? 1 : 2); ++cl) {
      const int64_t rows = 128 * cl;
      if (cl == 2 && M <= 128)
        continue;
      for (int w : {32, 64, 128, 256}) {
        if ((cl == 2 && w < 128) || (short_k && w > 128))
          continue;
        if (spc * w > 512)
          continue;
        const int64_t tiles = ((M + rows - 1) / rows) * ((N + w - 1) / w);
        const int64_t slots = sms / cl;
        if (splits > 1 && (tiles * splits > slots || M > rows))
          continue;   // splits only fill an otherwise idle first wave of a one-row-tile launch (measured:
                      // M = 512 with splits is 1.4x slower than without; more items than SMs is slower)
        const int64_t items = tiles * splits;
        const int64_t waves = (items + slots - 1) / slots;
        double cost = double(waves) * (w + 24) * (cl == 2 ? (waves >= 2 ? 0.85 : 1.05) : 1.0);
        if (S > 1) {
          // item length K / splits plus a fixed ~1536-K-element launch / fill / epilogue overhead; a split
          // adds the workspace round trip + last-CTA fold (fitted on B200, M <= 128: splits win on N <= 2048
          // at any K and on N = 4096 at K = 14336, lose on N = 4096 at K = 6144)
          cost *= (double(K) / splits + 1536.0) / (double(K) + 1536.0);
          if (splits > 1) cost *= 1.15;
          if (spc * w > 256 && waves >= 2) cost *= 1.01;   // single accumulator generation (measured ~free)
        }
        if (cost < best) {
          best = cost;
          bp = {w, cl, int(splits)};
        }
      }
    }
  }
  return bp;
}

//: One arrival counter per 128-row x BN output tile, per device; zero between launches (the last CTA of a
//: tile re-arms it). Launches that use it are stream-ordered (one GEMM at a time per device).
int *tile_counters(const at::Tensor &like, int64_t tiles) {
  static at::Tensor bufs[64];
  const int dev = like.get_device();
  if (!bufs[dev].defined() || bufs[dev].numel() < tiles)
    bufs[dev] = at::zeros({std::max<int64_t>(tiles, 1 << 16)}, like.options().dtype(at::kInt));
  return bufs[dev].data_ptr<int>();
}

//: a [M, K] bf16 row-major, b [N, K] bf16 row-major, out [M, N] (bf16 or fp32), row pitch out.stride(0).
//: bn / cl / grid / splits: 0 = automatic (heuristic); otherwise forced (testing tile independence).
//: S: segments (hetero_gemm_segtree_v1; 1 = hetero_gemm_chain_v1). Returns [bn, cl, grid, ka, splits].
std::vector<int64_t> gemm(const at::Tensor &a, const at::Tensor &b, at::Tensor out, int64_t bn, int64_t cl,
                          int64_t grid_override, int64_t group, int64_t ka, int64_t S, int64_t splits) {
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2, "gemm_sm100: 2-D operands");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16 &&
                  (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat),
              "gemm_sm100: bf16 operands, bf16 or fp32 out");
  const bool f32out = out.scalar_type() == at::kFloat;
  const c10::cuda::CUDAGuard guard(a.device());
  C10_CUDA_CHECK(c10::cuda::SetDevice(a.get_device(), /*force=*/true));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K && out.size(0) == M && out.size(1) == N, "gemm_sm100: shape mismatch");
  TORCH_CHECK(K > 0 && K % 8 == 0, "gemm_sm100: K % 8 == 0");
  TORCH_CHECK(S >= 1 && S <= 16 && (S & (S - 1)) == 0, "gemm_sm100: segments S power of two <= 16");
  TORCH_CHECK(S == 1 || K % (16 * S) == 0, "gemm_sm100: segments need K % (16 S) == 0");
  TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1 && out.stride(1) == 1, "gemm_sm100: unit inner stride");
  TORCH_CHECK(a.stride(0) % 8 == 0 && b.stride(0) % 8 == 0, "gemm_sm100: 16-byte row pitch");
  TORCH_CHECK(a.data_ptr() != nullptr && (reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0) &&
                  (reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 == 0),
              "gemm_sm100: 16-byte aligned operands");
  if (M == 0 || N == 0)
    return {0, 0, 0, 0, 0};
  const int sms = sm_count(a.device().index());
  if (bn <= 0 || cl <= 0 || splits <= 0) {
    const Plan pl = plan(M, N, K, S, sms);
    if (bn <= 0) bn = pl.bn;
    if (cl <= 0) cl = (bn >= 128 ? pl.cl : 1);
    if (splits <= 0) {
      splits = pl.splits;
      while ((S / splits) * bn > 512) splits *= 2;   // forced tile: the item's accumulators must fit TMEM
    }
  }
  TORCH_CHECK(cl == 1 || (cl == 2 && (bn == 128 || bn == 256)), "gemm_sm100: 2-CTA tile");
  TORCH_CHECK(splits >= 1 && S % splits == 0 && (splits & (splits - 1)) == 0, "gemm_sm100: splits must divide S");
  const int64_t spc = S / splits;
  TORCH_CHECK(spc * bn <= 512, "gemm_sm100: segments per item x tile width exceeds the 512 TMEM columns (spc=", spc,
              ", bn=", bn, ")");
  const uint32_t a_rows = (cl == 1 && M < int64_t(kBM)) ? uint32_t((M + 7) / 8 * 8) : kBM;
  const CUtensorMap am = make_map(a.data_ptr(), K, M, a.stride(0), a_rows);
  const CUtensorMap bm = make_map(b.data_ptr(), K, N, b.stride(0), uint32_t(bn / cl));
  Problem p{};
  p.M = uint32_t(M);
  p.N = uint32_t(N);
  p.seg_k = uint32_t(K / S);   // S = 1: K (any K % 8 == 0, high-end K16 tail zero-filled by the TMA)
  p.atoms = uint32_t((p.seg_k + kAtomK - 1) / kAtomK);
  p.k16 = uint32_t((p.seg_k + kUmmaK - 1) / kUmmaK);
  p.spc = uint32_t(spc);
  p.lspc = uint32_t(hetero_segtree::ilog2(int(spc)));
  p.splits = uint32_t(splits);
  p.lsplits = uint32_t(hetero_segtree::ilog2(int(splits)));
  const int64_t span = spc * bn;
  p.gens = span <= 256 ? 2u : 1u;
  uint32_t cols = 32;
  while (cols < uint32_t(p.gens * span)) cols *= 2;
  p.tmem_cols = cols;
  p.m_tiles = uint32_t((M + kBM * cl - 1) / (kBM * cl));
  p.n_tiles = uint32_t((N + bn - 1) / bn);
  p.ldc = uint64_t(out.stride(0));
  p.out = out.data_ptr();
  p.f32out = f32out ? 1u : 0u;
  p.a_rows = a_rows;
  p.group = uint32_t(group > 0 ? group : (p.m_tiles >= 32 ? 16 : 8));
  at::Tensor ws;
  if (splits > 1) {
    p.ldw = uint32_t(p.n_tiles * bn);
    p.ws_split = uint64_t(p.m_tiles) * kBM * cl * p.ldw;
    ws = at::empty({int64_t(splits * p.ws_split)}, a.options().dtype(at::kFloat));
    p.ws = ws.data_ptr<float>();
    p.counters = tile_counters(a, int64_t(p.m_tiles) * cl * p.n_tiles);
  }
  CUtensorMap cm{};
  if (f32out) {
    p.tma_store = (p.ldc % 4 == 0) ? 1u : 0u;
    if (p.tma_store)
      cm = make_map(out.data_ptr(), N, M, p.ldc, 32, 32, true, CU_TENSOR_MAP_SWIZZLE_128B);
  } else {
    p.tma_store = (p.ldc % 8 == 0) ? 1u : 0u;
    if (p.tma_store)
      cm = make_map(out.data_ptr(), N, M, p.ldc, 32, 32, false, CU_TENSOR_MAP_SWIZZLE_64B);
  }
  const int64_t items = int64_t(p.m_tiles) * p.n_tiles * splits;
  int grid = int(std::min<int64_t>(items * cl, grid_override > 0 ? grid_override : sms));
  grid -= grid % int(cl);
  if (ka <= 0) ka = (cl == 1 && bn <= 64 && K <= 8192) ? 2 : 1;   // measured: narrow decode tiles only
  launch_bn(int(bn), int(cl), int(ka), p, am, bm, cm, grid, stream);
  return {bn, cl, grid, ka, splits};
}

}  // namespace
}  // namespace hetero_gemm_sm100

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm", &hetero_gemm_sm100::gemm,
        "hetero_gemm_chain_v1 / segtree_v1 tcgen05 GEMM; returns [bn, cl, grid, ka, splits]", py::arg("a"),
        py::arg("b"), py::arg("out"), py::arg("bn") = 0, py::arg("cl") = 0, py::arg("grid") = 0, py::arg("group") = 0,
        py::arg("ka") = 0, py::arg("S") = 1, py::arg("splits") = 0);
  m.def("plan", [](int64_t M, int64_t N, int64_t K, int sms, int64_t S) {
    auto p = hetero_gemm_sm100::plan(M, N, K, S, sms);
    return std::vector<int64_t>{p.bn, p.cl, p.splits};
  }, py::arg("M"), py::arg("N"), py::arg("K"), py::arg("sms"), py::arg("S") = 1);
}
