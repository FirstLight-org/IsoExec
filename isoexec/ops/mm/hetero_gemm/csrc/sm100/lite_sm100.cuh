// SPDX-License-Identifier: Apache-2.0
//
// IsoExec-owned LIGHT tcgen05 launch of hetero_gemm_segtree_v1 on sm_100a: the program of plan_sm100.cuh (every
// statement that computes a value is the vendored kernel's: the UMMA issue loop, subtree32, the conversion), in a
// CTA small enough to share an SM with its neighbours, so programmatic dependent launch actually overlaps:
//
//   * 6 warps (192 threads): warp 0 streams A / B stages with TMA, warp 1 allocates TMEM and issues the UMMAs,
//     warps 2..5 are the epilogue (TMEM lane quarter = warp % 4). At most 128 registers per thread (24 K of the
//     SM's 64 K), so a neighbour CTA (the row combine: 640 threads x 64) is resident beside it;
//   * one output tile per CTA (no persistence): shared memory holds STAGES stages under a budget (BUDGET_KB, so two
//     CTAs of this kernel fit an SM at the small budget), one accumulator generation, at most 256 TMEM columns
//     (two CTAs fit the 512); the epilogue of one CTA overlaps the mainloop of the other;
//   * SPLIT > 1: the S segments of an output tile are spread over a cluster of SPLIT CTAs (spc = S / SPLIT
//     adjacent segments each, on SPLIT SMs at once): each CTA evaluates the subtree over its own spc segments
//     (subtree32, the vendored on-chip tree), parks the FP32 subtree root in its shared memory, and after a
//     cluster barrier CTA z evaluates the remaining levels (hetero_segtree::reduce<SPLIT> over the SPLIT roots in
//     index order, read through distributed shared memory) for rows [z * 128 / SPLIT, (z + 1) * 128 / SPLIT) of the
//     tile and rounds once. No workspace, no arrival counter, no global round trip.
//   * CL = 2: a CTA pair (cta_group::2, the vendored kernel's 2-SM UMMA, M = 256) per segment group: CTA r of the
//     pair holds AR rows of A (r * AR.. of the pair's 2 * AR-row tile; AR = 64: the short-A stage, rows AR..127 of
//     its UMMA half are never stored) and BN / 2 rows of B, so each SM receives half of the weight tile. The pair
//     is ranks (2 z, 2 z + 1) of the cluster (CL * SPLIT CTAs); the fold above runs over the SPLIT CTAs of one
//     pair rank. Every output is still one CTA's TMEM lane, accumulated by the same UMMA chain.
//
// NUMERICAL PROGRAM (unchanged, kernels/RECIPE.md §1, §1.1): per segment of K / S, one ascending chain of
// ceil(seg_k / 16) `tcgen05.mma.kind::f16` K16 steps into an FP32 TMEM accumulator, the first with the accumulate
// predicate clear; the S segment results of an output merged by hetero_segtree (on chip over an aligned run of spc
// segments, then over the SPLIT run roots in index order: the decomposition gemm/segtree.cuh proves exact); one RNE
// rounding (__floats2bfloat162_rn, column pairs) at the root or the raw FP32 root. Which CTA evaluates a node and
// where its operands wait is ownership only.
#pragma once

#include <cute/arch/cluster_sm90.hpp>

#include "plan_sm100.cuh"

namespace hetero_gemm_sm100_plan {
namespace lite {

constexpr uint32_t kWarps = 6;
constexpr uint32_t kThreads = 32 * kWarps;
constexpr uint32_t kEpi0 = 2;   // epilogue warps 2..5; TMEM lane quarter = warp % 4
constexpr uint32_t kMaxCols = 256;   // TMEM columns per CTA: two CTAs share the SM's 512

__device__ __forceinline__ uint32_t cluster_addr(uint32_t local, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local), "r"(rank));
  return r;
}
// (volatile, no memory clobber: ordered after the cluster barrier's asm, free to overlap each other)
__device__ __forceinline__ float4 ld_cluster_f4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(addr));
  return v;
}

template <uint32_t BN, uint32_t KA, uint32_t AR, uint32_t SPLIT, uint32_t BUDGET_KB, uint32_t CL = 1>
struct Geometry {
  static constexpr uint32_t kAtomA = AR * kAtomK * 2u;
  static constexpr uint32_t kAtomB = (BN / CL) * kAtomK * 2u;
  static constexpr uint32_t kPerStage = KA * (kAtomA + kAtomB);
  static constexpr uint32_t kFoldPitch = BN + 4u;   // floats per parked row (16-byte pad: conflict-free lanes)
  static constexpr uint32_t kFold = SPLIT > 1 ? kBM * kFoldPitch * 4u : 0u;
  static constexpr uint32_t kMaxStages = 16u;
  static constexpr uint32_t kBudget = BUDGET_KB * 1024u - 2048u;
  static constexpr uint32_t kFit = kBudget / kPerStage;
  static constexpr uint32_t kStages = kFit > kMaxStages ? kMaxStages : kFit;
  static constexpr uint32_t kRing0 = kStages * kPerStage > kFold ? kStages * kPerStage : kFold;
  // A short-A stage's UMMA (M = 128) reads 128 rows from each A atom: the last stage's last atom reads up to 16 KB
  // past its start (values of rows >= M only, never stored), which must stay inside the allocation.
  static constexpr uint32_t kReach = (kStages - 1) * kPerStage + (KA - 1) * kAtomA + kBM * kAtomK * 2u;
  static constexpr uint32_t kRing = ((kRing0 > kReach ? kRing0 : kReach) + 1023u) / 1024u * 1024u;
  static constexpr uint32_t kBytes = kRing + 1024u + 1024u;   // + barrier block + alignment slack
  static_assert(kStages >= 2, "pipeline depth");
  static_assert(kBytes <= 227u * 1024u, "shared memory per block");
  static_assert(kPerStage % 1024 == 0, "stage alignment");
  static_assert(8 * (2 * kStages + 1) + 16 <= 1024, "barrier block");
};

//: ``BN``: UMMA N (multiple of 16, <= 256). ``KA``: 64-wide K atoms per stage. ``AR``: A rows per stage (128, or
//: 64 / 32 for M <= AR; CL = 2: 128, 64 or 32, any M). ``SPLIT``: CTAs (or pairs) per output tile, each with p.spc
//: adjacent segments. ``CL``: 1, or 2 for the cta_group::2 pair.
//: Grid: x = tiles * SPLIT * CL (cluster x = CL * SPLIT; rank = CL * z + pair rank), tiles in grouped raster order.
template <uint32_t BN, uint32_t KA, uint32_t AR, uint32_t SPLIT, uint32_t BUDGET_KB, uint32_t CL = 1>
__global__ void __maxnreg__(128) lite_kernel(Problem p, const __grid_constant__ CUtensorMap am,
                                              const __grid_constant__ CUtensorMap bm,
                                              const __grid_constant__ CUtensorMap cm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  using G = Geometry<BN, KA, AR, SPLIT, BUDGET_KB, CL>;
  constexpr uint32_t STAGES = G::kStages;
  constexpr uint32_t kAtomA = G::kAtomA, kAtomB = G::kAtomB, kPerStage = G::kPerStage;
  constexpr uint32_t kSmemA = KA * kAtomA;
  constexpr uint32_t CLS = CL * SPLIT;                 // CTAs per cluster
  constexpr uint32_t kRowsCta = CL == 1 ? kBM : AR;    // output rows of a CTA's accumulator that are stored
  constexpr uint32_t kTileM = CL == 1 ? kBM : CL * AR; // output rows per tile
  static_assert(KA == 1 || KA == 2 || KA == 4, "atoms per stage");
  static_assert(BN % 16 == 0 && BN >= 16 && BN <= 256, "UMMA N");
  static_assert(AR == kBM || AR == 64 || AR == 32, "A rows per stage");
  static_assert(SPLIT == 1 || SPLIT == 2 || SPLIT == 4, "cluster split");
  static_assert(CL == 1 || CL == 2, "cta_group");
  static_assert((BN / CL) % 8 == 0, "B box rows: whole 8-row swizzle groups");
  using Allocator = cute::conditional_t<CL == 1, cute::TMEM::Allocator1Sm, cute::TMEM::Allocator2Sm>;

  extern __shared__ __align__(1024) uint8_t smem[];
  auto smem_a = [&](uint32_t s) { return smem + s * kPerStage; };
  auto smem_b = [&](uint32_t s) { return smem + s * kPerStage + kSmemA; };
  auto bar = reinterpret_cast<Barrier *>(smem + G::kRing);
  auto full = [&](uint32_t s) { return bar + s; };
  auto empty = [&](uint32_t s) { return bar + STAGES + s; };
  Barrier *acc_full = bar + 2 * STAGES;
  auto tmem_slot = reinterpret_cast<uint32_t *>(bar + 2 * STAGES + 1);

  const uint32_t warp = __shfl_sync(0xffffffffu, threadIdx.x / 32u, 0);
  const uint32_t lane = lane_id();
  const uint32_t crank = CLS > 1 ? blockIdx.x % CLS : 0u;   // = rank in the cluster (cluster x = CLS)
  const uint32_t prank = CL == 2 ? (crank & 1u) : 0u;        // rank in the cta_group::2 pair
  const uint32_t z = crank / CL;                             // segment group
  const bool leader = prank == 0;
  // tile -> (m0, n0): groups of `group` m tiles, m fastest inside a group
  uint32_t m0, n0;
  {
    const uint32_t tile = blockIdx.x / CLS;
    const uint32_t per_group = p.group * p.n_tiles;
    const uint32_t grp = tile / per_group;
    const uint32_t first_m = grp * p.group;
    const uint32_t gsz = min(p.group, p.m_tiles - first_m);
    const uint32_t r = tile - grp * per_group;
    const uint32_t nt = r / gsz;
    m0 = (first_m + (r - nt * gsz)) * kTileM;
    n0 = nt * BN;
  }
  const uint32_t row0 = m0 + prank * kRowsCta;   // output row of this CTA's accumulator lane 0

  if (warp == 0 && lane == 0) {
    cute::prefetch_tma_descriptor(&am);
    cute::prefetch_tma_descriptor(&bm);
    if (SPLIT == 1 && p.tma_store)
      cute::prefetch_tma_descriptor(&cm);
  }
  if (warp == 1 && lane == 0) {
    for (uint32_t i = 0; i < STAGES; ++i) {
      full(i)->init(CL);   // CL = 2: the leader's barrier takes both CTAs' arrivals and bytes
      empty(i)->init(1);
    }
    acc_full->init(1);
    cutlass::arch::fence_barrier_init();
  }
  if constexpr (CL == 2) {
    // the peer's barriers are initialised before any remote arrive; a cta_group::2 allocation is a pair protocol
    // defined only once both CTAs have started
    cute::cluster_arrive();
    cute::cluster_wait();
  }
  if (warp == 1) {
    __syncwarp();
    Allocator().allocate(int(p.tmem_cols), tmem_slot);
    Allocator().release_allocation_lock();
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  }
  __syncthreads();
  uint32_t tmem_base = 0;
  if (warp >= 1) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    tmem_base = ld_shared_u32(tmem_slot);
  }
  // Everything above touched only shared memory, TMEM and the kernel parameters.
  grid_dependency_wait();
  grid_dependents_launch();

  const uint32_t kstages = (p.atoms + KA - 1) / KA;   // pipeline stages per segment
  if (warp == 0) {
    if (cute::elect_one_sync()) {
      uint32_t slot = 0, phase = 0, issued = 0;
      const uint64_t hint = uint64_t(cute::TMA::CacheHintSm100::EVICT_NORMAL);
      const uint32_t am0 = CL == 2 ? row0 : m0, bn0 = n0 + prank * (BN / CL);
      for (uint32_t sg = 0; sg < p.spc; ++sg) {
        const uint32_t kbase = (z * p.spc + sg) * p.seg_k;   // this segment's first K element
        for (uint32_t ks = 0; ks < kstages; ++ks) {
          if (issued >= STAGES)
            empty(slot)->wait(phase ^ 1u);
          auto *fb = reinterpret_cast<uint64_t *>(full(slot));
          const uint32_t a_first = ks * KA;
          const uint32_t n_atoms = min(KA, p.atoms - a_first);
          for (uint32_t j = 0; j < n_atoms; ++j) {
            const int32_t k = int32_t(kbase + (a_first + j) * kAtomK);
            if constexpr (CL == 1) {
              cute::SM90_TMA_LOAD_2D::copy(&am, fb, hint, smem_a(slot) + j * kAtomA, k, int32_t(am0));
              cute::SM90_TMA_LOAD_2D::copy(&bm, fb, hint, smem_b(slot) + j * kAtomB, k, int32_t(bn0));
            } else {   // bytes complete on the leader's barrier (the peer bit of the address cleared)
              cute::SM100_TMA_2SM_LOAD_2D::copy(&am, fb, hint, smem_a(slot) + j * kAtomA, k, int32_t(am0));
              cute::SM100_TMA_2SM_LOAD_2D::copy(&bm, fb, hint, smem_b(slot) + j * kAtomB, k, int32_t(bn0));
            }
          }
          if (leader)
            full(slot)->arrive_and_expect_tx(n_atoms * (kAtomB + p.a_rows * kAtomK * 2u) * CL);
          else
            full(slot)->arrive(crank & ~1u);
          ++issued;
          if (++slot == STAGES) {
            slot = 0;
            phase ^= 1u;
          }
        }
      }
    }
  } else if (warp == 1) {
    if (!leader)
      goto mma_done;   // the pair's leader issues every UMMA
    {
    const uint64_t idesc = cute::UMMA::make_runtime_instr_desc(
        cute::UMMA::make_instr_desc<cutlass::bfloat16_t, cutlass::bfloat16_t, float, kBM * CL, BN,
                                    cute::UMMA::Major::K, cute::UMMA::Major::K>());
    const uint16_t pair_mask = uint16_t(3u << (crank & ~1u));
    auto commit = [&](Barrier *b) {
      if constexpr (CL == 1)
        cutlass::arch::umma_arrive(reinterpret_cast<uint64_t *>(b));
      else
        cutlass::arch::umma_arrive_multicast_2x1SM(reinterpret_cast<uint64_t *>(b), pair_mask);
    };
    const uint32_t idesc_hi = uint32_t(idesc >> 32);
    const uint64_t a0 = make_desc(smem_a(0));
    const uint64_t b0 = make_desc(smem_b(0));
    constexpr uint32_t kStep = 32u >> 4;   // one K16 step moves 32 B along the swizzled row
    uint32_t slot = 0, phase = 0;
    for (uint32_t sg = 0; sg < p.spc; ++sg) {
      const uint32_t acc = tmem_base + sg * BN;   // segment sg's own accumulator
      for (uint32_t ks = 0; ks < kstages; ++ks) {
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
    }
    commit(acc_full);
    }
  mma_done:;
  } else {
    // ------------------------------------------------------------------------------------------ epilogue
    // Every UMMA has completed once acc_full fires, so every stage has been consumed: the ring is free for the
    // epilogue's staging tiles (SPLIT = 1, 4 KB per warp) or the parked subtree roots (SPLIT > 1).
    const uint32_t quarter = warp & 3u;
    if (quarter * 32u >= kRowsCta)
      goto epi_done;   // CL = 2 short-A: lanes AR..127 of the UMMA half hold rows that are never stored
    acc_full->wait(0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    {
    const uint32_t lr = quarter * 32u + lane;   // accumulator row (TMEM lane) of this thread
    const uint32_t rbase = row0 + quarter * 32u;
    const uint32_t row = rbase + lane;
    const uint32_t tmem_row = tmem_base + ((quarter * 32u) << 16);
    uint8_t *const epi_buf = smem + (warp - kEpi0) * kEpiBuf;
    float *const park = reinterpret_cast<float *>(smem) + lr * G::kFoldPitch;
#pragma unroll 1
    for (uint32_t c = 0; c < BN; c += 32u) {
      const uint32_t lim = BN - c < 32u ? BN - c : 32u;
      uint32_t raw[32];
      if (p.spc == 1) {
        tmem_ld32(tmem_row + c, raw);
        cutlass::arch::fence_view_async_tmem_load();
      } else if (p.spc == 2) {
        subtree32<2>(tmem_row + c, BN, raw);
      } else {
        subtree32<4>(tmem_row + c, BN, raw);
      }
      if constexpr (SPLIT == 1) {
        emit_slice(p, &cm, epi_buf, lane, raw, n0 + c, rbase, row, lim);
      } else {
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j)
          if (4u * j < lim)
            *reinterpret_cast<uint4 *>(park + c + 4u * j) =
                make_uint4(raw[4 * j], raw[4 * j + 1], raw[4 * j + 2], raw[4 * j + 3]);
      }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    if (SPLIT == 1 && lane == 0)
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
  epi_done:;
  }

  __syncwarp();
  if constexpr (SPLIT > 1) {
    // The SPLIT subtree roots of every output of the tile are parked; CTA z evaluates the top levels for its share
    // of the rows (index order over the cluster ranks), then waits until every peer has read its park.
    cute::cluster_arrive();
    cute::cluster_wait();
    constexpr uint32_t kRows = kRowsCta / SPLIT;
    constexpr uint32_t kChunks = BN / 4u;
    const uint32_t valid = row0 >= p.M ? 0u : (p.M - row0 < kRowsCta ? p.M - row0 : kRowsCta);
    const uint32_t r_lo = z * kRows;
    const uint32_t r_hi = min(r_lo + kRows, valid);
    const uint32_t park0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    uint32_t peer[SPLIT];   // the parks of this pair rank's CTAs, in segment-group order
#pragma unroll
    for (uint32_t q = 0; q < SPLIT; ++q) peer[q] = cluster_addr(park0, q * CL + prank);
    const bool f32 = p.f32out != 0u;
    const bool vec = p.vec_store != 0u;
    // U chunks per thread per pass: every distributed-shared load of the pass is issued before the first reduce
    constexpr uint32_t U = SPLIT == 2 ? 4u : 2u;
    const uint32_t it_end = r_hi * kChunks;
#pragma unroll 1
    for (uint32_t it0 = r_lo * kChunks + threadIdx.x; it0 < it_end; it0 += U * kThreads) {
      float4 v[U][SPLIT];
#pragma unroll
      for (uint32_t u = 0; u < U; ++u) {
        const uint32_t it = it0 + u * kThreads;
        if (it < it_end) {
          const uint32_t r = it / kChunks, ch = it - r * kChunks;
          const uint32_t off = (r * G::kFoldPitch + 4u * ch) * 4u;
#pragma unroll
          for (uint32_t q = 0; q < SPLIT; ++q) v[u][q] = ld_cluster_f4(peer[q] + off);
        }
      }
#pragma unroll
      for (uint32_t u = 0; u < U; ++u) {
        const uint32_t it = it0 + u * kThreads;
        if (it >= it_end)
          continue;
        const uint32_t r = it / kChunks, ch = it - r * kChunks;
        const uint32_t col = n0 + 4u * ch;
        if (col >= p.N)
          continue;
        float x[SPLIT], y[SPLIT], uu[SPLIT], w[SPLIT];
#pragma unroll
        for (uint32_t q = 0; q < SPLIT; ++q) {
          x[q] = v[u][q].x;
          y[q] = v[u][q].y;
          uu[q] = v[u][q].z;
          w[q] = v[u][q].w;
        }
        const float o0 = hetero_segtree::reduce<SPLIT>(x), o1 = hetero_segtree::reduce<SPLIT>(y);
        const float o2 = hetero_segtree::reduce<SPLIT>(uu), o3 = hetero_segtree::reduce<SPLIT>(w);
        const uint64_t g = uint64_t(row0 + r) * p.ldc + col;
        const uint32_t end = min(4u, p.N - col);
        if (f32) {
          float *dst = static_cast<float *>(p.out) + g;
          if (vec && end == 4u) {
            *reinterpret_cast<float4 *>(dst) = make_float4(o0, o1, o2, o3);
          } else {
            const float o[4] = {o0, o1, o2, o3};
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i)
              if (i < end)
                dst[i] = o[i];
          }
        } else {
          const uint32_t w0 = bf16x2(__float_as_uint(o0), __float_as_uint(o1));
          const uint32_t w1 = bf16x2(__float_as_uint(o2), __float_as_uint(o3));
          __nv_bfloat16 *dst = static_cast<__nv_bfloat16 *>(p.out) + g;
          if (vec && end == 4u) {
            *reinterpret_cast<uint2 *>(dst) = make_uint2(w0, w1);
          } else {
            unsigned short *d16 = reinterpret_cast<unsigned short *>(dst);
            const uint32_t wv[2] = {w0, w1};
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i)
              if (i < end)
                d16[i] = (unsigned short)((i & 1u) ? (wv[i / 2] >> 16) : (wv[i / 2] & 0xffffu));
          }
        }
      }
    }
    cute::cluster_arrive();
    cute::cluster_wait();
  } else if constexpr (CL == 2) {
    // every TMEM access of both CTAs is ordered before the pair's dealloc
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    cute::cluster_arrive();
    cute::cluster_wait();
  } else {
    __syncthreads();
  }
  if (warp == 1) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    Allocator().free(tmem_base, p.tmem_cols);
  }
#else
  if (threadIdx.x == 0)
    __trap();
#endif
}

template <uint32_t BN, uint32_t KA, uint32_t AR, uint32_t SPLIT, uint32_t BUDGET_KB, uint32_t CL = 1>
void launch(const Problem &p, const CUtensorMap &am, const CUtensorMap &bm, const CUtensorMap &cm, int grid,
            cudaStream_t stream, bool pdl) {
  using G = Geometry<BN, KA, AR, SPLIT, BUDGET_KB, CL>;
  auto kernel = lite_kernel<BN, KA, AR, SPLIT, BUDGET_KB, CL>;
  constexpr uint32_t CLS = CL * SPLIT;
  static bool attr_set[64] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  if (!attr_set[dev % 64]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(G::kBytes)));
    if (CLS > 1)
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 0));
    attr_set[dev % 64] = true;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = G::kBytes;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  int n = 0;
  if (CLS > 1) {
    attr[n].id = cudaLaunchAttributeClusterDimension;
    attr[n].val.clusterDim.x = CLS;
    attr[n].val.clusterDim.y = 1;
    attr[n].val.clusterDim.z = 1;
    ++n;
  }
  if (pdl) {
    attr[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[n].val.programmaticStreamSerializationAllowed = 1;
    ++n;
  }
  cfg.attrs = attr;
  cfg.numAttrs = n;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, p, am, bm, cm));
}

struct Config {
  int bn, cl, ka, ar, split, budget;
  LaunchFn fn;
  int stages, smem;
};

#define HETERO_LITE_CFG(BN, CL, KA, AR, SPLIT, BUD)                                                        \
  ::hetero_gemm_sm100_plan::lite::Config {                                                                \
    BN, CL, KA, AR, SPLIT, BUD, &::hetero_gemm_sm100_plan::lite::launch<BN, KA, AR, SPLIT, BUD, CL>,      \
        int(::hetero_gemm_sm100_plan::lite::Geometry<BN, KA, AR, SPLIT, BUD, CL>::kStages),               \
        int(::hetero_gemm_sm100_plan::lite::Geometry<BN, KA, AR, SPLIT, BUD, CL>::kBytes)                 \
  }

}  // namespace lite
}  // namespace hetero_gemm_sm100_plan
