// SPDX-License-Identifier: Apache-2.0
// tcgen05 chain primitives of the heterogeneous GDN class's Blackwell execution (sm_100a; execution only).
// Included by tile.cuh under GDN_CHAINS_TCGEN05 and by the fact extension (ops/gdn/hetero_gdn/tc_facts).
//
// A CHAIN is the recipe's K16 chain on ONE fp32 accumulator D[64 x N] (N = 16, 32, 64, 128) that lives in tensor
// memory: D = seed; for each step s ascending: D += A_s[64 x 16] B_s[16 x N]. The class's rule (kernels/RECIPE.md):
// the seed is STORED into tensor memory (tcgen05.st; literal +0 or the computed seed) and EVERY step runs with
// the accumulate predicate SET. No chain of the class uses the accumulate-off ("fresh") first step; `tc_mma`
// takes the predicate only so that the fact extension can measure fresh against seeded(+0).
//
// Operands are read from shared memory through descriptors over the tile layouts of the Hopper execution
// (core_sm90/tile.cuh): a [ROWS][64] bf16 tile with a 1024-byte aligned base whose row r keeps 16-byte chunk c at
// chunk position c ^ (r & 7) is the hardware's 128-byte-swizzle layout.
//
// ASSUMPTIONS a Blackwell device must confirm before anything built on this header is trusted. tc_facts/run.py
// measures A1-A4 and one chain of A5 on a B200; the kernels' many chains per CTA (A5 with the carried phase) are
// held by the Blackwell battery (gdn_sm100_90/tests). The first B200 run of the protocol as first written hung
// (see tc_commit and tc_cta_begin):
//   A1  M = 64 accumulator rows: row r is tensor-memory lane 32 (r / 16) + r % 16, i.e. warp q of the issuing
//       warpgroup owns rows 16 q .. 16 q + 15 in its lanes 0 .. 15 (`tc_lane_of_row`); column n is column n.
//   A2  the three descriptor forms below are read by tcgen05.mma as wgmma reads their Hopper counterparts.
//   A3  one accumulating tcgen05.mma step is one mma.sync.m16n8k16 step on the same accumulator, per element.
//   A4  tcgen05.st / tcgen05.ld in the 16x256b shape move the mma.sync accumulator fragment (`tc_st_frag`).
//   A5  the chain protocol (`TcChain`): seed stores of four warps -> one issuing thread -> loads of four warps,
//       ordered by the fences, a named barrier of the warpgroup and the issuing thread's commit barrier (one
//       per warpgroup, initialised once per CTA, its phase parity carried from chain to chain).
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#include <cute/arch/mma_sm100_desc.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/numeric_types.h>

namespace gdn_tc {

constexpr int TC_M = 64;   // accumulator rows of one chain (one warpgroup: 4 warps x 16 rows)

// A1. Tensor-memory lane (0 .. 127) of accumulator row r (0 .. 63) for an M = 64 tcgen05.mma.
constexpr int tc_lane_of_row(int r) { return 32 * (r >> 4) + (r & 15); }

__device__ __forceinline__ uint32_t tc_smem_u32(const void *p) { return uint32_t(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ uint64_t tc_desc(uint32_t start, uint32_t leading_bytes, uint32_t stride_bytes) {
  cute::UMMA::SmemDescriptor d;
  d.desc_ = 0;
  d.version_ = 1;
  d.lbo_mode_ = 0;
  d.layout_type_ = static_cast<uint8_t>(cute::UMMA::LayoutType::SWIZZLE_128B);
  d.start_address_ = static_cast<uint16_t>(start >> 4);
  d.base_offset_ = 0;
  d.stride_byte_offset_ = static_cast<uint16_t>(stride_bytes >> 4);
  d.leading_byte_offset_ = static_cast<uint16_t>(leading_bytes >> 4);
  return d.desc_;
}
// K-major operand (X[row][k] rows of 64 k in one swizzled half): + 32 bytes per k16 step; 8-row groups are
// 1024 bytes apart. Hopper: desc_kmajor.
__device__ __forceinline__ uint64_t tc_desc_kmajor(const void *half, int k0) {
  return tc_desc(tc_smem_u32(half) + 2 * k0, 0, 1024);
}
// MN-major B (B[k][n] stored as [k][n] rows) in two 64-column halves ROWS * 128 bytes apart: + 16 rows (2 KiB)
// per k16 step. Hopper: desc_mnmajor.
__device__ __forceinline__ uint64_t tc_desc_mnmajor(const void *base, int rows, int k0) {
  return tc_desc(tc_smem_u32(base) + k0 * 128, uint32_t(rows) * 128, 1024);
}
// MN-major A (A[m][k] stored as [k][m] rows, m = the 64 columns of one half). Hopper: desc_mnmajor_a.
__device__ __forceinline__ uint64_t tc_desc_mnmajor_a(const void *half, int k0) {
  return tc_desc(tc_smem_u32(half) + k0 * 128, 64 * 128 * 2, 1024);
}

// The instruction descriptor's high word for D[64 x N] += A B with bf16 operands and an fp32 accumulator.
template <int N, bool A_MN, bool B_MN>
__device__ __forceinline__ uint32_t tc_idesc() {
  const uint64_t d = cute::UMMA::make_runtime_instr_desc(
      cute::UMMA::make_instr_desc<cutlass::bfloat16_t, cutlass::bfloat16_t, float, TC_M, N,
                                  A_MN ? cute::UMMA::Major::MN : cute::UMMA::Major::K,
                                  B_MN ? cute::UMMA::Major::MN : cute::UMMA::Major::K>());
  return uint32_t(d >> 32);
}

// One K16 step, issued by ONE thread. `accumulate` is always true in the class's kernels.
__device__ __forceinline__ void tc_mma(uint32_t taddr, uint64_t adesc, uint64_t bdesc, uint32_t idesc_hi, bool accumulate) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(taddr),
               "l"(adesc), "l"(bdesc), "r"(idesc_hi), "r"(uint32_t(accumulate)) : "memory");
}
// The issuing thread announces every step it has issued so far on `barrier` (one arrival, once they complete).
// Issued by that ONE thread alone: cutlass::arch::umma_arrive wraps the same instruction in elect_one_sync(), a
// full-warp elect.sync that a single active lane never completes (every chain hung on a B200).
__device__ __forceinline__ void tc_commit(cutlass::arch::ClusterTransactionBarrier *barrier) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(tc_smem_u32(barrier))
               : "memory");
}

// A warp reads / writes the 32 tensor-memory lanes of its quarter (warp index mod 4), 16 columns a call.
__device__ __forceinline__ uint32_t tc_quarter(uint32_t taddr) { return taddr + ((((threadIdx.x >> 5) & 3) * 32) << 16); }
__device__ __forceinline__ void tc_st16(uint32_t taddr, const float (&v)[16]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::
                   "r"(tc_quarter(taddr)), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]),
               "f"(v[7]), "f"(v[8]), "f"(v[9]), "f"(v[10]), "f"(v[11]), "f"(v[12]), "f"(v[13]), "f"(v[14]), "f"(v[15])
               : "memory");
}
__device__ __forceinline__ void tc_ld16(uint32_t taddr, float (&v)[16]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},[%16];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
                 "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
               : "r"(tc_quarter(taddr)) : "memory");
}
__device__ __forceinline__ void tc_wait_st() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void tc_wait_ld() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_before_sync() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_after_sync() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }

// A4. Fragment transfers. The 16x256b shape moves the m16n8 accumulator fragment of the warp's sixteen lanes:
// thread lane = 4 g + t holds, for n8 tile nt, d[4 nt + {0, 1}] = (row g, columns 8 nt + 2 t + {0, 1}) and
// d[4 nt + {2, 3}] = (row g + 8, the same columns) -- the register layout of the mma.sync and wgmma accumulators
// (core_sm90/tile.cuh), so a chain's registers go to and from tensor memory with one instruction. NR = N / 2.
template <int NR>
__device__ __forceinline__ void tc_st_frag(uint32_t taddr, const float (&d)[NR]) {
  static_assert(NR == 8 || NR == 16 || NR == 32 || NR == 64, "N is 16, 32, 64 or 128");
  const uint32_t a = tc_quarter(taddr);
  if constexpr (NR == 8)
    asm volatile("tcgen05.st.sync.aligned.16x256b.x2.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(a),
                 "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]), "f"(d[4]), "f"(d[5]), "f"(d[6]), "f"(d[7]) : "memory");
  if constexpr (NR == 16)
    asm volatile("tcgen05.st.sync.aligned.16x256b.x4.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(a),
                 "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]), "f"(d[4]), "f"(d[5]), "f"(d[6]), "f"(d[7]), "f"(d[8]), "f"(d[9]), "f"(d[10]), "f"(d[11]), "f"(d[12]), "f"(d[13]), "f"(d[14]), "f"(d[15]) : "memory");
  if constexpr (NR == 32)
    asm volatile("tcgen05.st.sync.aligned.16x256b.x8.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(a),
                 "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]), "f"(d[4]), "f"(d[5]), "f"(d[6]), "f"(d[7]), "f"(d[8]), "f"(d[9]), "f"(d[10]), "f"(d[11]), "f"(d[12]), "f"(d[13]), "f"(d[14]), "f"(d[15]), "f"(d[16]), "f"(d[17]), "f"(d[18]), "f"(d[19]), "f"(d[20]), "f"(d[21]), "f"(d[22]), "f"(d[23]), "f"(d[24]), "f"(d[25]), "f"(d[26]), "f"(d[27]), "f"(d[28]), "f"(d[29]), "f"(d[30]), "f"(d[31]) : "memory");
  if constexpr (NR == 64)
    asm volatile("tcgen05.st.sync.aligned.16x256b.x16.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64};" ::"r"(a),
                 "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]), "f"(d[4]), "f"(d[5]), "f"(d[6]), "f"(d[7]), "f"(d[8]), "f"(d[9]), "f"(d[10]), "f"(d[11]), "f"(d[12]), "f"(d[13]), "f"(d[14]), "f"(d[15]), "f"(d[16]), "f"(d[17]), "f"(d[18]), "f"(d[19]), "f"(d[20]), "f"(d[21]), "f"(d[22]), "f"(d[23]), "f"(d[24]), "f"(d[25]), "f"(d[26]), "f"(d[27]), "f"(d[28]), "f"(d[29]), "f"(d[30]), "f"(d[31]), "f"(d[32]), "f"(d[33]), "f"(d[34]), "f"(d[35]), "f"(d[36]), "f"(d[37]), "f"(d[38]), "f"(d[39]), "f"(d[40]), "f"(d[41]), "f"(d[42]), "f"(d[43]), "f"(d[44]), "f"(d[45]), "f"(d[46]), "f"(d[47]), "f"(d[48]), "f"(d[49]), "f"(d[50]), "f"(d[51]), "f"(d[52]), "f"(d[53]), "f"(d[54]), "f"(d[55]), "f"(d[56]), "f"(d[57]), "f"(d[58]), "f"(d[59]), "f"(d[60]), "f"(d[61]), "f"(d[62]), "f"(d[63]) : "memory");
}
template <int NR>
__device__ __forceinline__ void tc_ld_frag(uint32_t taddr, float (&d)[NR]) {
  static_assert(NR == 8 || NR == 16 || NR == 32 || NR == 64, "N is 16, 32, 64 or 128");
  const uint32_t a = tc_quarter(taddr);
  if constexpr (NR == 8)
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x2.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
                 : "r"(a) : "memory");
  if constexpr (NR == 16)
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x4.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},[%16];"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
                 : "r"(a) : "memory");
  if constexpr (NR == 32)
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},[%32];"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
                 : "r"(a) : "memory");
  if constexpr (NR == 64)
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},[%64];"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
                 : "r"(a) : "memory");
}

// ------------------------------------------------------------------------------------------ the chain protocol
// A warpgroup's chain: every thread stores its seed fragment, ONE thread (the warpgroup's thread 0) issues the
// K16 steps, every thread loads the result fragment. A warpgroup shares its CTA with other warps, so its threads
// meet at a named barrier of their own (8 + warpgroup, 128 threads), not at a CTA-wide one. Each warpgroup has
// ONE completion barrier (expected arrivals 1), initialised once at kernel entry (`tc_cta_begin`); only its
// issuing thread commits to it and waits on it, and that thread carries the parity of the next phase
// (`TcCta::phase`): chain k of a warpgroup completes the barrier's phase k, and its wait is for parity k & 1.
// Every `tc_issued` is therefore followed by the same warpgroup's `tc_finish` before its next chain starts --
// a chain is skipped whole or not at all (fused.cu's zero-start chunk skips both) -- so at most one phase is
// ever pending and the parity cannot alias an older one.
//
//   tc_seed(c, col, d) ...   every thread: the seed(s) of the chain's accumulator(s) -> tensor memory
//   tc_seeded(c)             every thread: the stores are complete and visible to the issuing thread
//   if (c.issuer) tc_step(c, col, adesc, bdesc, idesc) ...   the steps, in the recipe's order
//   tc_issued(c)             the issuing thread commits; work that does not touch the accumulator may follow
//   tc_finish(c)             every thread: the steps are complete
//   tc_result(c, col, d) ... every thread: the accumulator(s) -> registers
using TcBarrier = cutlass::arch::ClusterTransactionBarrier;
struct TcCta {            // per CTA, static shared memory
  uint64_t done[2];       // one completion barrier (a TcBarrier's storage) per warpgroup
  uint32_t base;          // the CTA's tensor-memory allocation
  uint32_t phase[2];      // per warpgroup: the parity its next chain's completion waits for (its issuer's only)
};
static_assert(sizeof(TcBarrier) == sizeof(uint64_t), "a barrier is one 64-bit word of shared memory");
__device__ __forceinline__ TcCta &tc_cta() {
  __shared__ TcCta cta;
  return cta;
}
// Kernel entry (every thread of the CTA, before any chain): `cols` tensor-memory columns, a power of two >= 32,
// and both warpgroups' completion barriers, initialised here ONCE (re-initialising the barrier before every chain
// left an issuing thread waiting forever in kernels with several chains per CTA on a B200). Warpgroup g's chains
// use columns [128 g, 128 g + 128).
__device__ __forceinline__ void tc_cta_begin(int cols) {
  if ((threadIdx.x >> 5) == 0) {
    cute::TMEM::Allocator1Sm().allocate(cols, &tc_cta().base);
    cute::TMEM::Allocator1Sm().release_allocation_lock();
    tc_fence_before_sync();
  }
  if (threadIdx.x == 0) {
    reinterpret_cast<TcBarrier *>(&tc_cta().done[0])->init(1);
    reinterpret_cast<TcBarrier *>(&tc_cta().done[1])->init(1);
    tc_cta().phase[0] = 0;
    tc_cta().phase[1] = 0;
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  tc_fence_after_sync();
}
// Kernel exit (every thread of the CTA, after its last chain).
__device__ __forceinline__ void tc_cta_end(int cols) {
  tc_fence_before_sync();
  __syncthreads();
  if ((threadIdx.x >> 5) == 0) {
    tc_fence_after_sync();
    uint32_t base;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(base) : "l"(__cvta_generic_to_shared(&tc_cta().base)));
    cute::TMEM::Allocator1Sm().free(base, cols);
  }
}

struct TcChain {
  uint32_t taddr;    // lane 0, the warpgroup's first column
  TcBarrier *done;
  int wg;
  bool issuer;       // the warpgroup's thread 0
};
__device__ __forceinline__ TcChain tc_chain() {
  uint32_t base;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(base) : "l"(__cvta_generic_to_shared(&tc_cta().base)));
  const int wg = threadIdx.x >> 7;
  return TcChain{base + 128u * uint32_t(wg), reinterpret_cast<TcBarrier *>(&tc_cta().done[wg]), wg, (threadIdx.x & 127) == 0};
}
__device__ __forceinline__ void tc_wg_sync(int wg) { asm volatile("bar.sync %0, 128;" ::"r"(8 + wg) : "memory"); }

template <int NR>
__device__ __forceinline__ void tc_seed(const TcChain &c, int col, const float (&d)[NR]) { tc_st_frag(c.taddr + col, d); }
__device__ __forceinline__ void tc_seeded(const TcChain &c) {
  tc_wait_st();
  tc_fence_before_sync();
  tc_wg_sync(c.wg);
  if (c.issuer) tc_fence_after_sync();
}
__device__ __forceinline__ void tc_step(const TcChain &c, int col, uint64_t adesc, uint64_t bdesc, uint32_t idesc_hi) {
  tc_mma(c.taddr + col, adesc, bdesc, idesc_hi, true);   // the class's rule: every step accumulates
}
__device__ __forceinline__ void tc_issued(const TcChain &c) {
  if (c.issuer) tc_commit(c.done);
}
__device__ __forceinline__ void tc_finish(const TcChain &c) {
  if (c.issuer) {
    const uint32_t parity = tc_cta().phase[c.wg];
    c.done->wait(parity);
    tc_cta().phase[c.wg] = parity ^ 1u;
    tc_fence_before_sync();
  }
  tc_wg_sync(c.wg);
  tc_fence_after_sync();
}
template <int NR>
__device__ __forceinline__ void tc_result(const TcChain &c, int col, float (&d)[NR]) {
  tc_ld_frag(c.taddr + col, d);
  tc_wait_ld();
}

}  // namespace gdn_tc
