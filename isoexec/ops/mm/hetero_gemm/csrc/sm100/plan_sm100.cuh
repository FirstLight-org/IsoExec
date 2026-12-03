// SPDX-License-Identifier: Apache-2.0
//
// IsoExec-owned launch plans of hetero_gemm_segtree_v1 on sm_100a (the Blackwell side of the heterogeneous class).
//
// Derived from the vendored tcgen05 kernel kernels/gemm/sm100/gemm_sm100.cu (upstream project-x 53bdbadc, blob
// 74cc87c4; itself derived from IsoExec mm_sm100/general/csrc/gen.cu and TileFoundry tcgen05_gemm.cu, MIT). That
// file stays byte-identical in kernels/ (the recipe both devices compare); this copy lives outside kernels/ like the
// Hopper side's owned plans (csrc/plan_sm90.cu) and changes OWNERSHIP only:
//
//   * tile width BN: any multiple of 16 in [16, 256] from the compiled set (the vendored kernel: 32, 64, 128, 256),
//     so a launch can fit its tiles to whole waves of the 148 SMs. The epilogue's last 32-column slice of a tile
//     may be 16 columns wide; it is stored by the direct path (never by a 32-wide TMA box that would cross into the
//     next tile's columns);
//   * programmatic dependent launch: the prologue (barrier init, TMEM allocation, descriptor prefetch) overlaps the
//     previous kernel's tail; every thread executes griddepcontrol.wait before its first global-memory access;
//   * short-A stages (AR = 64 / 32, M <= AR, cta_group::1): a stage holds only the A rows the TMA delivers, so a
//     short-M launch keeps more stages (bytes) in flight; the UMMA is still M = 128 (rows >= M are never stored);
//   * the epilogue's 32-value slice stays in registers (emit_slice: every index a compile-time constant; the
//     vendored epilogue's runtime-bounded copy loop spilled it to 320 B of stack per thread). The conversion is the
//     vendored one, __floats2bfloat162_rn on the same column pairs (2i, 2i+1);
//   * more (BN, CTA pairing, K atoms per stage, A rows per stage) instantiations, chosen by the caller
//     (plans_sm100.py), and no per-call heuristic on the host path.
//
// NUMERICAL PROGRAM (unchanged, kernels/RECIPE.md §1, §1.1 and ops/mm/hetero_recipe.py): per segment of K / S, one
// ascending chain of ceil(seg_k / 16) `tcgen05.mma.kind::f16` K16 steps into an FP32 TMEM accumulator, the first with
// the accumulate predicate clear; a K tail (S = 1 only) is zero-filled at the high end by the TMA; the S segment
// results of an output are merged by hetero_segtree::reduce (gemm/segtree.cuh, the one implementation of the tree:
// on chip over an aligned run of spc segments, then over the split roots in index order by the last CTA to arrive);
// one RNE rounding (__floats2bfloat162_rn) at the root or the raw FP32 root. Every statement that computes a value
// (the UMMA issue loop, subtree32, fold32) is the vendored kernel's, verbatim, and the conversion is its intrinsic on
// its operands. Tile width, CTA pairing, stage depth and height, grid, raster and launch overlap decide which CTA
// computes an output and where its operands wait, never how it is computed.
#pragma once

#include <cstdint>
#include <cstring>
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

#include <c10/cuda/CUDAException.h>

#include "segtree.cuh"

namespace hetero_gemm_sm100_plan {

using Barrier = cutlass::arch::ClusterTransactionBarrier;
constexpr uint32_t kBM = 128;     // UMMA M per CTA (cta_group::1), 256 per pair (cta_group::2)
constexpr uint32_t kAtomK = 64;   // K per atom: one 128-byte swizzle row of bf16
constexpr uint32_t kUmmaK = 16;
constexpr uint32_t kEpiWarp0 = 4;
constexpr uint32_t kEpiWarps = 8;
constexpr uint32_t kThreads = 32 * (kEpiWarp0 + kEpiWarps);
constexpr uint32_t kGens = 2;     // accumulator pipeline depth (TMEM 512 columns)
constexpr uint32_t kEpiBuf = 4096;  // per epilogue warp: one 32-row x 32-column staging tile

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
  uint32_t tmem_cols;  // allocated TMEM columns (power of two >= gens * spc * BN + 16)
  uint32_t ldw;        // workspace row pitch (floats): n_tiles * BN
  uint64_t ws_split;   // workspace floats per split: m_tiles * 128 * CL * ldw
  float *ws;           // splits > 1: [splits][m_tiles*128*CL][ldw] FP32 subtree roots
  int *counters;       // splits > 1: one arrival counter per 128-row x BN output tile, zero between launches
  uint32_t m_tiles, n_tiles;
  uint64_t ldc;        // output row pitch (elements)
  void *out;           // bf16 or fp32 [M, ldc]
  uint32_t tma_store;  // 1: whole 32-column slices leave through 32x32 TMA stores (``cm``)
  uint32_t vec_store;  // 1: the direct path may use 16-byte vector stores (aligned base and pitch)
  uint32_t f32out;     // 1: raw FP32 accumulator out
  uint32_t a_rows;     // rows the A TMA box delivers (M < 128 with cta_group::1: M rounded up to 8)
  uint32_t group;      // tile raster: groups of `group` m tiles, m fastest inside a group (L2 reuse)
  uint32_t ring;       // light launch, S = 4 in one CTA: two segment slots + a node slot in TMEM (3 x BN columns)
};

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
//: (Verbatim from the vendored kernel.)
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
//: all SPL loads of a 64/SPL-column slice in flight at once. (Verbatim from the vendored kernel.)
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

//: Programmatic dependent launch: wait for the previous grid's memory (no-op without the launch attribute).
__device__ __forceinline__ void grid_dependency_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void grid_dependents_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

//: One rounding of a column pair: the recipe's conversion (__floats2bfloat162_rn, cvt.rn.bf16x2.f32) as a 32-bit word.
__device__ __forceinline__ uint32_t bf16x2(uint32_t lo, uint32_t hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(__uint_as_float(lo), __uint_as_float(hi));
  return *reinterpret_cast<uint32_t *>(&v);
}

//: One 32-row x `lim`-column slice (lane = row; lim = 32, or 16 for the last slice of a BN % 32 == 16 tile) of FP32
//: values -> output: one RNE rounding per element (bf16, the vendored kernel's pairwise __floats2bfloat162_rn) or the
//: raw value. Every index into `raw` is a compile-time constant, so the slice never leaves registers (the vendored
//: epilogue's runtime-bounded copy loop put it on the stack: 320 B of local memory per thread). A whole slice may
//: leave through one TMA store; the rest are direct stores of the columns that exist.
__device__ __forceinline__ void emit_slice(const Problem &p, const CUtensorMap *cm, uint8_t *buf, uint32_t lane,
                                           uint32_t (&raw)[32], uint32_t col, uint32_t rbase, uint32_t row,
                                           uint32_t lim, bool reuse = true) {
  if (p.tma_store && lim == 32u) {
    // Stage this warp's 32 x 32 sub-tile in shared memory (lane = row, swizzled to the map's pattern) and let one
    // TMA store write it; the map clips rows past M and columns past N. reuse: the buffer may still be read by
    // this warp's previous store (false: a buffer of its own).
    if (reuse && lane == 0)
      cute::tma_store_wait<0>();   // the previous store has finished reading the buffer
    __syncwarp();
    if (!p.f32out) {
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j)
        *reinterpret_cast<uint4 *>(buf + lane * 64u + ((j ^ ((lane >> 1) & 3u)) << 4)) =
            make_uint4(bf16x2(raw[8 * j], raw[8 * j + 1]), bf16x2(raw[8 * j + 2], raw[8 * j + 3]),
                       bf16x2(raw[8 * j + 4], raw[8 * j + 5]), bf16x2(raw[8 * j + 6], raw[8 * j + 7]));
    } else {
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j)
        *reinterpret_cast<uint4 *>(buf + lane * 128u + ((j ^ (lane & 7u)) << 4)) =
            make_uint4(raw[4 * j], raw[4 * j + 1], raw[4 * j + 2], raw[4 * j + 3]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) {
      cute::SM90_TMA_STORE_2D::copy(cm, buf, int32_t(col), int32_t(rbase));
      cute::tma_store_arrive();
    }
    return;
  }
  if (row >= p.M || col >= p.N)
    return;
  const uint32_t end = min(lim, p.N - col);   // columns of this slice that exist
  if (!p.f32out) {
    uint32_t w[16];
#pragma unroll
    for (uint32_t i = 0; i < 16; ++i) w[i] = bf16x2(raw[2 * i], raw[2 * i + 1]);
    __nv_bfloat16 *dst = static_cast<__nv_bfloat16 *>(p.out) + uint64_t(row) * p.ldc + col;
    if (p.vec_store && end == lim) {
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j)
        if (8u * j < lim)
          reinterpret_cast<uint4 *>(dst)[j] = make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
    } else {
      unsigned short *d16 = reinterpret_cast<unsigned short *>(dst);
#pragma unroll
      for (uint32_t i = 0; i < 32; ++i)
        if (i < end)
          d16[i] = (unsigned short)((i & 1u) ? (w[i / 2] >> 16) : (w[i / 2] & 0xffffu));
    }
  } else {
    float *dst = static_cast<float *>(p.out) + uint64_t(row) * p.ldc + col;
    if (p.vec_store && end == lim) {
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j)
        if (4u * j < lim)
          reinterpret_cast<uint4 *>(dst)[j] = make_uint4(raw[4 * j], raw[4 * j + 1], raw[4 * j + 2], raw[4 * j + 3]);
    } else {
#pragma unroll
      for (uint32_t i = 0; i < 32; ++i)
        if (i < end)
          dst[i] = __uint_as_float(raw[i]);
    }
  }
}

//: ``BN``: UMMA N (multiple of 16, <= 256). ``KA``: 64-wide K atoms per pipeline stage (1, 2, 4). ``AR``: A rows a
//: stage holds (128; or 64 / 32 for a short-M launch, M <= AR, cta_group::1). Persistent; items are (m tile, n tile,
//: z) in grouped raster order.
template <uint32_t BN, uint32_t STAGES, uint32_t CL, uint32_t KA, uint32_t AR>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel(Problem p, const __grid_constant__ CUtensorMap am,
                                                          const __grid_constant__ CUtensorMap bm,
                                                          const __grid_constant__ CUtensorMap cm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  // CL = 2: a CTA pair (cta_group::2) takes a 256-row item; CTA r owns rows r*128.. of A and of the
  // accumulator and loads half of the B tile; the leader issues every UMMA (M = 256).
  constexpr uint32_t LBN = BN / CL;
  // One A atom: AR rows x 128 B. AR < 128 (short M, a_rows <= AR): the UMMA is still M = 128 and reads rows
  // AR..127 of its A operand from whatever follows the atom in shared memory; those accumulator rows are >= M,
  // never stored, and no row < M reads them (a row's dot products read only its own A row). The stage then holds
  // only the bytes the TMA delivers, so a short-M launch keeps more stages (bytes) in flight.
  constexpr uint32_t kAtomA = AR * kAtomK * 2u;
  constexpr uint32_t kAtomB = LBN * kAtomK * 2u;
  constexpr uint32_t kSmemA = KA * kAtomA;
  constexpr uint32_t kSmemB = KA * kAtomB;
  constexpr uint32_t kPerStage = kSmemA + kSmemB;
  static_assert(KA == 1 || KA == 2 || KA == 4, "atoms per stage");
  static_assert(CL == 1 || CL == 2, "cluster");
  static_assert(BN % 16 == 0 && BN >= 16 && BN <= 256, "UMMA N");
  static_assert(LBN % 8 == 0, "B box rows: whole 8-row swizzle groups");
  static_assert(kPerStage % 1024 == 0, "stage alignment");
  static_assert(AR == kBM || (CL == 1 && (AR == 64 || AR == 32)), "short-A stages: cta_group::1, 64 or 32 rows");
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
    for (uint32_t i = lane; i < 2 * STAGES + 2 * kGens; i += 32) {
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
  // a pair protocol that is defined only once both CTAs have started).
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
  // Everything above touched only shared memory, TMEM and the kernel parameters. From here on the previous grid's
  // writes (A, the output buffer's last reader) must be complete and visible.
  grid_dependency_wait();
  grid_dependents_launch();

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
    // One 32-row x `lim`-column sub-tile (lane = row; lim = 32, or 16 for the last slice of a BN % 32 == 16 tile)
    // of FP32 values -> output: one RNE rounding (bf16) or raw. Whole slices may leave through a TMA store.
    uint8_t *const epi_buf = epi_smem + (warp - kEpiWarp0) * kEpiBuf;
    auto emit = [&](uint32_t (&raw)[32], uint32_t col, uint32_t rbase, uint32_t row, uint32_t lim) {
      emit_slice(p, &cm, epi_buf, lane, raw, col, rbase, row, lim);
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
        const uint32_t lim = BN - c < 32u ? BN - c : 32u;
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
          emit(raw, col, rbase, row, lim);
        } else if (row < p.M) {
          // subtree root z -> workspace (padded: every row / column of the tile exists, no bounds checks)
          float *w = p.ws + z * p.ws_split + uint64_t(row) * p.ldw + col;
#pragma unroll
          for (uint32_t j = 0; j < 8; ++j)
            if (4u * j < lim)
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
            const uint32_t lim = BN - c < 32u ? BN - c : 32u;
            const uint32_t col = n0 + c;
            // rows >= M: clipped; a 16-column last slice reads 16 columns past the tile (padded workspace,
            // values never stored)
            const float *w = p.ws + uint64_t(row < p.M ? row : p.M - 1) * p.ldw + col;
            uint32_t raw[32];
            switch (p.splits) {
            case 2: fold32<2>(w, p.ws_split, raw); break;
            case 4: fold32<4>(w, p.ws_split, raw); break;
            case 8: fold32<8>(w, p.ws_split, raw); break;
            default: fold32<16>(w, p.ws_split, raw); break;
            }
            emit(raw, col, rbase, row, lim);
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

//: Shared memory of one launch configuration: stages | barriers | 8 epilogue staging tiles | alignment slack.
template <uint32_t BN, uint32_t CL, uint32_t KA, uint32_t AR = kBM>
struct Geometry {
  static constexpr uint32_t kPerStage = KA * (AR * kAtomK * 2u + (BN / CL) * kAtomK * 2u);
  // the vendored depth cap (8) for full-height stages; short-A stages are small and take more of them
  static constexpr uint32_t kMaxStages = AR == kBM ? 8u : 24u;
  // 227 KB per block on sm_100 less barriers, the epilogue staging tiles and alignment slack (the vendored kernel's
  // 196 KB stage budget is the same stage count for its 32/64/128/256-wide tiles and overflows for some others)
  static constexpr uint32_t kBudget = 192u * 1024u;
  static constexpr uint32_t kStages = kBudget / kPerStage > kMaxStages ? kMaxStages : kBudget / kPerStage;
  static constexpr uint32_t kBytes = kStages * kPerStage + 1024 + kEpiWarps * kEpiBuf + 1024;
  static_assert(kBytes + 1024 <= 227u * 1024u, "shared memory per block");
  static_assert(8 * (2 * kStages + 2 * kGens) + 16 <= 1024, "barrier block");
  static_assert(kStages >= 2, "pipeline depth");
};

//: One launch of configuration (BN, CL, KA); ``pdl``: programmatic stream serialization (overlap the prologue with
//: the previous kernel of the stream).
template <uint32_t BN, uint32_t CL, uint32_t KA, uint32_t AR = kBM>
void launch(const Problem &p, const CUtensorMap &am, const CUtensorMap &bm, const CUtensorMap &cm, int grid,
            cudaStream_t stream, bool pdl) {
  using G = Geometry<BN, CL, KA, AR>;
  auto kernel = gemm_kernel<BN, G::kStages, CL, KA, AR>;
  static bool attr_set[64] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  if (!attr_set[dev % 64]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(G::kBytes)));
    attr_set[dev % 64] = true;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = G::kBytes;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  int n = 0;
  if (CL == 2) {
    attr[n].id = cudaLaunchAttributeClusterDimension;
    attr[n].val.clusterDim.x = 2;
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

using LaunchFn = void (*)(const Problem &, const CUtensorMap &, const CUtensorMap &, const CUtensorMap &, int,
                          cudaStream_t, bool);

//: One compiled configuration: (BN, CL, KA, AR) and its launcher.
struct Config {
  int bn, cl, ka, ar;
  LaunchFn fn;
};

}  // namespace hetero_gemm_sm100_plan
