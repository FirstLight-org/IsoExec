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
//     (subtree32, the vendored on-chip tree) and CTA z evaluates the remaining levels (hetero_segtree::reduce<SPLIT>
//     over the SPLIT roots in index order) for rows [z * 128 / SPLIT, (z + 1) * 128 / SPLIT) of the tile and
//     rounds once. Each CTA writes the FP32 subtree roots of the rows a peer folds straight into that peer's shared
//     memory (st.async, the bytes completing on the peer's barrier) once the peer has announced its stage ring
//     free, and its own rows into its own ring; the fold then reads local shared memory only. No workspace, no
//     arrival counter, no global round trip, no cluster barrier after the prologue.
//   * CL = 2: a CTA pair (cta_group::2, the vendored kernel's 2-SM UMMA, M = 256) per segment group: CTA r of the
//     pair holds AR rows of A (r * AR.. of the pair's 2 * AR-row tile; AR = 64: the short-A stage, rows AR..127 of
//     its UMMA half are never stored) and BN / 2 rows of B, so each SM receives half of the weight tile. The pair
//     is ranks (2 z, 2 z + 1) of the cluster (CL * SPLIT CTAs); the fold above runs over the SPLIT CTAs of one
//     pair rank. Every output is still one CTA's TMEM lane, accumulated by the same UMMA chain.
//   * ring (SPLIT = 1, spc = 4, 4 x BN TMEM columns > 512 >= 3 x BN): segment sg accumulates in slot sg % 2; the
//     epilogue copies segment 0 into a node slot, adds segment 1 into it (the left subtree root s0 + s1) and frees
//     each slot as it goes, so the UMMAs of segments 2 and 3 overlap that work; the root is
//     add(node, add(s2, s3)) = hetero_segtree::reduce<4>, exactly subtree32<4>'s tree.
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
//: 32 consecutive TMEM columns of this warp's 32 lanes <- registers (completion: tmem_st_wait).
__device__ __forceinline__ void tmem_st32(uint32_t addr, const uint32_t (&v)[32]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, "
      "%15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};\n" ::"r"(addr),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]),
      "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]), "r"(v[16]), "r"(v[17]), "r"(v[18]),
      "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]), "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]),
      "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31]));
}
__device__ __forceinline__ void tmem_st_wait() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }

//: 16 bytes into a peer CTA's shared memory; the bytes complete on the peer's barrier `mbar` (both addresses
//: shared::cluster).
__device__ __forceinline__ void st_async_v4(uint32_t addr, uint32_t mbar, const uint32_t *v) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(addr),
               "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(mbar)
               : "memory");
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
  static_assert(8 * (2 * kStages + 7) + 16 <= 1024, "barrier block");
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
  // ring (S = 4 in one CTA, 3 x BN TMEM columns): slot 1's full barrier, the two slots' empty barriers (the
  // epilogue warps of both CTAs of a pair arrive on the leader's)
  Barrier *acc_full1 = bar + 2 * STAGES + 2;
  auto acc_empty = [&](uint32_t q) { return bar + 2 * STAGES + 3 + q; };
  const bool ring = p.ring != 0u;
  // SPLIT > 1: peers_free completes once every fold peer's ring is free (its last UMMA retired); rx_full once
  // every peer's share of this CTA's rows has landed in its ring
  Barrier *peers_free = bar + 2 * STAGES + 5;
  Barrier *rx_full = bar + 2 * STAGES + 6;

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
    acc_full1->init(1);
    acc_empty(0)->init(4 * CL);
    acc_empty(1)->init(4 * CL);
    if constexpr (SPLIT > 1) {
      peers_free->init(SPLIT - 1);
      rx_full->init(1);
    }
    cutlass::arch::fence_barrier_init();
  }
  // Barrier init, then the cluster rendezvous: every peer's barriers are initialised (fence_barrier_init) before
  // any remote arrive or 2-SM load, and a cta_group::2 allocation is a pair protocol defined only once both CTAs
  // have started. CL = 2: every thread waits for it here. CL = 1 (SPLIT > 1): the loads are local, and the first
  // remote operations are the producer's peers_free arrives after its last load and the epilogue's pushes; those
  // warps wait just before them (fold_rendezvous, whole warps: a single lane's unaligned wait hangs). The producer
  // then loads at once; the MMA warp allocates TMEM meanwhile and hands the base to the epilogue warps through
  // named barrier 1 (its first UMMA waits for data).
  if constexpr (CLS > 1)
    cute::cluster_arrive_relaxed();
  __syncthreads();
  if constexpr (CL == 2)
    cute::cluster_wait();
  auto fold_rendezvous = [] {   // every thread of the calling warp (.aligned)
    if constexpr (CL == 1 && SPLIT > 1)
      cute::cluster_wait();
  };
  uint32_t tmem_base = 0;
  if (warp == 1) {
    Allocator().allocate(int(p.tmem_cols), tmem_slot);
    Allocator().release_allocation_lock();
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile("bar.arrive 1, %0;" ::"n"(32 * (kWarps - 1)) : "memory");   // warp 1 + the epilogue warps
    __syncwarp();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    tmem_base = ld_shared_u32(tmem_slot);
  } else if (warp >= kEpi0) {
    asm volatile("bar.sync 1, %0;" ::"n"(32 * (kWarps - 1)) : "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    tmem_base = ld_shared_u32(tmem_slot);
    fold_rendezvous();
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
    __syncwarp();
    if constexpr (SPLIT > 1) {
      fold_rendezvous();
      if (lane == 0) {
        acc_full->wait(0);   // every UMMA of this CTA (pair) retired: its ring is free for the peers' shares
#pragma unroll
        for (uint32_t q = 0; q < SPLIT; ++q)
          if (q != z)
            peers_free->arrive(q * CL + prank);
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
      // segment sg's own accumulator; ring: slot sg % 2, reused once the epilogue has taken segment sg - 2 out
      const uint32_t q = ring ? (sg & 1u) : sg;
      if (ring && sg >= 2) {
        acc_empty(q)->wait(0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      }
      const uint32_t acc = tmem_base + q * BN;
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
      if (ring)
        commit((sg & 1u) ? acc_full1 : acc_full);
    }
    if (!ring)
      commit(acc_full);
    }
  mma_done:;
  } else {
    // ------------------------------------------------------------------------------------------ epilogue
    // Every UMMA has completed once acc_full fires, so every stage has been consumed: the ring is free for the
    // epilogue's staging tiles (SPLIT = 1, 4 KB per warp) or the parked subtree roots (SPLIT > 1).
    const uint32_t quarter = warp & 3u;
    const uint32_t leader_rank = crank & ~1u;
    auto release = [&](uint32_t q) {   // this warp no longer reads ring slot q
      __syncwarp();
      if (lane == 0) {
        if constexpr (CL == 1)
          acc_empty(q)->arrive();
        else
          acc_empty(q)->arrive(leader_rank);
      }
    };
    if (quarter * 32u >= kRowsCta) {
      if (ring) {
        release(0);
        release(1);
      }
      goto epi_done;   // CL = 2 short-A: lanes AR..127 of the UMMA half hold rows that are never stored
    }
    {
    const uint32_t lr = quarter * 32u + lane;   // accumulator row (TMEM lane) of this thread
    const uint32_t rbase = row0 + quarter * 32u;
    const uint32_t row = rbase + lane;
    const uint32_t tmem_row = tmem_base + ((quarter * 32u) << 16);
    const uint32_t node = tmem_row + 2u * BN;   // ring: the node (s0 + s1) of every output of the tile
    if (ring) {
      // segment 0 -> node; segment 1: node = add(node, s1), i.e. the left subtree root s0 + s1 of reduce<4>
#pragma unroll 1
      for (uint32_t h = 0; h < 2; ++h) {
        (h ? acc_full1 : acc_full)->wait(0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll 1
        for (uint32_t c = 0; c < BN; c += 32u) {
          uint32_t v[32];
          tmem_ld32(tmem_row + h * BN + c, v);
          if (h) {
            uint32_t n[32];
            tmem_ld32(node + c, n);
            cutlass::arch::fence_view_async_tmem_load();
#pragma unroll
            for (uint32_t i = 0; i < 32; ++i)
              v[i] = __float_as_uint(hetero_segtree::add(__uint_as_float(n[i]), __uint_as_float(v[i])));
          } else {
            cutlass::arch::fence_view_async_tmem_load();
          }
          tmem_st32(node + c, v);
        }
        tmem_st_wait();
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        release(h);
      }
      acc_full1->wait(1);
    }
    acc_full->wait(ring ? 1u : 0u);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    // SPLIT = 1: one staging buffer per (warp, 32-column slice) where they fit in the (consumed) ring, so no
    // slice waits for the previous slice's TMA store to finish reading its buffer
    constexpr uint32_t kSlices = (BN + 31u) / 32u;
    constexpr bool kFresh = 4u * kSlices * kEpiBuf <= G::kRing;
    uint8_t *const epi_buf = smem + (warp - kEpi0) * (kFresh ? kSlices * kEpiBuf : kEpiBuf);
    // SPLIT > 1: row lr is folded by peer q = lr / kRowsZ, into slot z (this CTA's segment group) of q's rows
    constexpr uint32_t kRowsZ = kRowsCta / SPLIT;
    const uint32_t valid = row0 >= p.M ? 0u : (p.M - row0 < kRowsCta ? p.M - row0 : kRowsCta);
    const uint32_t owner = lr / kRowsZ;
    const uint32_t slot_off = ((z * kRowsZ + (lr - owner * kRowsZ)) * G::kFoldPitch) * 4u;   // bytes
    float *const park = reinterpret_cast<float *>(smem + slot_off);
    uint32_t dst = 0, dst_bar = 0;
    if constexpr (SPLIT > 1) {
      if (owner != z && lr < valid) {
        dst = cluster_addr(static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + slot_off, owner * CL + prank);
        dst_bar = cluster_addr(static_cast<uint32_t>(__cvta_generic_to_shared(rx_full)), owner * CL + prank);
      }
    }
#pragma unroll 1
    for (uint32_t c = 0; c < BN; c += 32u) {
      const uint32_t lim = BN - c < 32u ? BN - c : 32u;
      uint32_t raw[32];
      if (ring) {
        // root = add(node, add(s2, s3)): reduce<4> over (s0, s1, s2, s3)
        uint32_t n[32], a[32], b[32];
        tmem_ld32(node + c, n);
        tmem_ld32(tmem_row + c, a);
        tmem_ld32(tmem_row + BN + c, b);
        cutlass::arch::fence_view_async_tmem_load();
#pragma unroll
        for (uint32_t i = 0; i < 32; ++i)
          raw[i] = __float_as_uint(hetero_segtree::add(
              __uint_as_float(n[i]), hetero_segtree::add(__uint_as_float(a[i]), __uint_as_float(b[i]))));
      } else if (p.spc == 1) {
        tmem_ld32(tmem_row + c, raw);
        cutlass::arch::fence_view_async_tmem_load();
      } else if (p.spc == 2) {
        subtree32<2>(tmem_row + c, BN, raw);
      } else {
        subtree32<4>(tmem_row + c, BN, raw);
      }
      if constexpr (SPLIT == 1) {
        emit_slice(p, &cm, kFresh ? epi_buf + (c / 32u) * kEpiBuf : epi_buf, lane, raw, n0 + c, rbase, row, lim,
                   !kFresh);
      } else if (lr < valid) {   // rows >= M are never folded
        if (owner == z) {
#pragma unroll
          for (uint32_t j = 0; j < 8; ++j)
            if (4u * j < lim)
              *reinterpret_cast<uint4 *>(park + c + 4u * j) =
                  make_uint4(raw[4 * j], raw[4 * j + 1], raw[4 * j + 2], raw[4 * j + 3]);
        } else {
          if (c == 0)
            peers_free->wait(0);   // the owner's ring is free (its UMMAs retired)
#pragma unroll
          for (uint32_t j = 0; j < 8; ++j)
            if (4u * j < lim)
              st_async_v4(dst + (c + 4u * j) * 4u, dst_bar, raw + 4 * j);
        }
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
    // Slot q of this CTA's rows holds peer q's subtree roots (q = z: written above by this CTA's epilogue): CTA z
    // evaluates the top levels for rows [z * 128 / SPLIT, ...) of its accumulator (index order over the ranks).
    constexpr uint32_t kRows = kRowsCta / SPLIT;
    constexpr uint32_t kChunks = BN / 4u;
    const uint32_t valid = row0 >= p.M ? 0u : (p.M - row0 < kRowsCta ? p.M - row0 : kRowsCta);
    const uint32_t r_lo = z * kRows;
    const uint32_t nz = valid > r_lo ? (valid - r_lo < kRows ? valid - r_lo : kRows) : 0u;
    if (threadIdx.x == 0)
      rx_full->arrive_and_expect_tx((SPLIT - 1) * nz * BN * 4u);
    __syncthreads();      // this CTA's own slot is written
    peers_free->wait(0);  // (every peer's remote arrive on this CTA has landed before it can exit)
    if (nz)
      rx_full->wait(0);
    const float *const rx = reinterpret_cast<const float *>(smem);
    const bool f32 = p.f32out != 0u;
    const bool vec = p.vec_store != 0u;
#pragma unroll 1
    for (uint32_t it = threadIdx.x; it < nz * kChunks; it += kThreads) {
      const uint32_t r = it / kChunks, ch = it - r * kChunks;
      const uint32_t col = n0 + 4u * ch;
      if (col >= p.N)
        continue;
      float x[SPLIT], y[SPLIT], uu[SPLIT], w[SPLIT];
#pragma unroll
      for (uint32_t q = 0; q < SPLIT; ++q) {
        const float4 v = *reinterpret_cast<const float4 *>(rx + (q * kRows + r) * G::kFoldPitch + 4u * ch);
        x[q] = v.x;
        y[q] = v.y;
        uu[q] = v.z;
        w[q] = v.w;
      }
      const float o0 = hetero_segtree::reduce<SPLIT>(x), o1 = hetero_segtree::reduce<SPLIT>(y);
      const float o2 = hetero_segtree::reduce<SPLIT>(uu), o3 = hetero_segtree::reduce<SPLIT>(w);
      const uint64_t g = uint64_t(row0 + r_lo + r) * p.ldc + col;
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
    if constexpr (CL == 2) {
      // every TMEM access of both CTAs of each pair is ordered before the pair's dealloc
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      cute::cluster_arrive();
      cute::cluster_wait();
    }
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
