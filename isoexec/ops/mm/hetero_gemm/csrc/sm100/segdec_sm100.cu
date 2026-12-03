// IsoExec-owned sm_100a decode GEMM with segment-fused CTAs (the row-parallel node at small M). Derived from the
// vendored decode kernel (kernels/gemm/decode/decode_gemm.cu, via csrc/sm100/decode_sm100.cu: + PDL); what
// changes is where each segment's chain runs, never what it computes:
//
//   SG > 1 (segment-fused): ONE CTA owns all S = SG segments of its output tile. SG groups of BN / (8 J) consumer
//   warps run the S chains side by side (group s: K range [s*K/S, (s+1)*K/S), the same mma.sync updates from +0 in
//   ascending K as below); every stage carries one sub-stage per segment. At the end the groups write their raw
//   FP32 segment results to shared memory and the first group evaluates hetero_segtree::reduce<S> over them in
//   index order -- the tree of fold_frag below, on the same operands -- then rounds once (or writes raw FP32).
//   No workspace, no arrival counter, no second CTA: the grid is the S = 1 grid.
//   SG = 1: the vendored program and launch (grid.z = S, workspace + last-CTA fold for S > 1), explicit tiles.
//
// hetero_gemm_chain_v1 (kernels/RECIPE.md §1) decode path: mma.sync m16n8k16, ONE source for sm_90a and
// sm_100a (the same program on both arches).
//
//   C[M,N] = A[M,K] · B[N,K]^T, BF16 K-major operands, FP32 accumulator per output, small M (decode).
//
// NUMERICAL PROGRAM: identical to gemm/reference (the oracle): every output's accumulator receives ceil(K/16)
// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` updates in ascending K, the first reading C = +0;
// each fragment register holds exactly the elements the PTX fragment layout prescribes (A[m][16s + 2t, +1],
// [.. + 8 ..], B[n][...]) -- ldmatrix only changes how they are fetched, not which elements; the high end of
// the last K16 slice is zero (TMA out-of-bounds fill; K % 8 == 0); one RNE rounding (cvt.rn.bf16x2.f32) or the
// raw FP32 accumulator. No split-K. Tile shape, warps and pipeline are ownership only.
//
// Execution: a producer warp streams 128-wide K stages of A [BM rows] and B [BN rows] with TMA (two 64-element,
// 128-byte-swizzled atoms per operand per stage) into an mbarrier full/empty ring; BN / (8 J) consumer warps
// each own J n8 column blocks x MT m16 row blocks (MT*J independent accumulator chains) and fetch fragments
// with ldmatrix from the swizzled stage. Narrow BN puts many CTAs on the weight stream.
//
// hetero_gemm_segtree_v1 (RECIPE.md §1.1), S > 1: grid.z = S and CTA z owns segment z, i.e. K range
// [z*K/S, (z+1)*K/S): the same chain from +0 over that range (TMA coordinates offset by z*K/S; K % (16 S) == 0
// so no step is padded). The raw FP32 segment result goes to a workspace [S, M, N]; then one integer
// atomicAdd per output tile counts arrivals (it never carries data) and the LAST CTA to arrive reads the S
// results in index order and evaluates the balanced tree (hetero_segtree::reduce, gemm/segtree.cuh), then
// rounds once. Which CTA folds is scheduling only: the tree and its operand order are fixed.
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cute/arch/copy_sm90_tma.hpp>
#include <cutlass/arch/barrier.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <torch/extension.h>

#include "segtree.cuh"

#ifndef DECODE_SMEM_KB
#define DECODE_SMEM_KB 110
#endif
#ifndef DECODE_MAX_STAGES
#define DECODE_MAX_STAGES 16
#endif

namespace hetero_gemm_segdec {
namespace {

using Barrier = cutlass::arch::ClusterTransactionBarrier;
constexpr int kAtom = 64;                 // K elements per swizzle atom (128 bytes per row)
//: 64-wide atoms per stage: 4 (256-wide stages, one barrier round trip per 16 K16 steps) while two such stages
//: fit in ~200 KB of shared memory, else 2, else 1.
//: Segment-fused (SG > 1): atoms per sub-stage such that four whole stages (SG sub-stages each) fit the decode
//: shared-memory budget -- the same bytes in flight as the SG = 1 ring, in more, shorter stages.
template <int MT, int BN, int SG = 1>
constexpr int atoms_per_stage() {
  constexpr int row_bytes = SG * (16 * MT + BN) * 128;
  if constexpr (SG > 1)
    return 4 * 4 * row_bytes <= DECODE_SMEM_KB * 1024 - 2048 ? 4 : (4 * 2 * row_bytes <= DECODE_SMEM_KB * 1024 - 2048 ? 2 : 1);
  return 2 * 4 * row_bytes <= 200 * 1024 ? 4 : (2 * 2 * row_bytes <= 200 * 1024 ? 2 : 1);
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t &r0, uint32_t &r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}

//: A fragment of one m16 x k16 block at 16-byte chunk c. HALF (M <= 8, MT == 1): rows 8-15 are rows >= M, whose
//: shared-memory bits are +0 (TMA zero fill / zeroed rows) -- the registers a1, a3 are set to those same +0 bits
//: and only rows 0-7 are fetched (ldmatrix.x2: lanes 0-7 chunk c, lanes 8-15 chunk c+1).
template <bool HALF>
__device__ __forceinline__ void load_a(uint32_t base, int lane, int c, uint32_t (&a)[4]) {
  if constexpr (HALF) {
    const int r = lane & 7, dc = (lane >> 3) & 1;
    ldsm_x2(base + uint32_t(r * 128 + (((c + dc) ^ r) << 4)), a[0], a[2]);
    a[1] = 0u;
    a[3] = 0u;
  } else {
    const int r = lane & 15, dc = lane >> 4;
    ldsm_x4(base + uint32_t(r * 128 + (((c + dc) ^ (r & 7)) << 4)), a[0], a[1], a[2], a[3]);
  }
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

//: Byte offset of (row, 16-byte chunk) in a 128B-swizzled atom (rows of 128 B, 8-row / 1024 B pattern).
__device__ __forceinline__ uint32_t swz(int row, int chunk) { return uint32_t(row * 128 + ((chunk ^ (row & 7)) << 4)); }

struct Params {
  int M, N, K;
  int a_box_rows;   // rows the A TMA box delivers (<= BM); smem rows past it stay zero
  int64_t ldc;
  int S;            // segments (= gridDim.z); 1: hetero_gemm_chain_v1, direct epilogue
  int seg_k;        // K / S (K for S = 1)
  float *ws;        // S > 1: [S, gridDim.y * BM, gridDim.x * BN] FP32 segment results (padded: no bounds)
  int *counters;    // S > 1: one arrival counter per (blockIdx.x, blockIdx.y), zero between launches
  int box;          // 1: one 3-D TMA box per operand and segment per stage (whole boxes of BM rows; OOB -> zero)
};

//: Last-arriving CTA: for every output this thread owns in the mma fragment layout (rows < M), read the S
//: segment results from the workspace through L2 (ld.global.cg -- other CTAs wrote them) and evaluate the
//: tree (hetero_segtree::reduce), one RNE rounding or raw FP32. G (i, j) fragment blocks per pass keep all
//: 2 G S loads of a pass in flight at once (4 G S <= 64 registers).
template <int S, int MT, int J, bool F32OUT>
__device__ __forceinline__ void fold_frag(const Params &p, void *__restrict__ C, const float *__restrict__ ws,
                                          int ldw, int64_t zstride, int m0, int ncol0, int g, int t4) {
  constexpr int G = S >= 16 ? 1 : 16 / S;
#pragma unroll
  for (int ij0 = 0; ij0 < MT * J; ij0 += G) {
    float2 v[G][2][S];
#pragma unroll
    for (int u = 0; u < G; ++u)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int ij = ij0 + u, i = ij / J, j = ij % J;
        const int r = m0 + i * 16 + g + h * 8, c = ncol0 + j * 8 + 2 * t4;
        if (ij < MT * J && r < p.M) {
#pragma unroll
          for (int z = 0; z < S; ++z)
            v[u][h][z] = __ldcg(reinterpret_cast<const float2 *>(ws + z * zstride + int64_t(r) * ldw + c));
        }
      }
#pragma unroll
    for (int u = 0; u < G; ++u)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int ij = ij0 + u, i = ij / J, j = ij % J;
        const int r = m0 + i * 16 + g + h * 8, c = ncol0 + j * 8 + 2 * t4;
        if (ij >= MT * J || r >= p.M) continue;
        float lo[S], hi[S];
#pragma unroll
        for (int z = 0; z < S; ++z) {
          lo[z] = v[u][h][z].x;
          hi[z] = v[u][h][z].y;
        }
        const float v0 = hetero_segtree::reduce<S>(lo), v1 = hetero_segtree::reduce<S>(hi);
        if constexpr (F32OUT) {
          float *o = static_cast<float *>(C) + int64_t(r) * p.ldc + c;
          if (c + 1 < p.N && (p.ldc % 2 == 0)) {
            *reinterpret_cast<float2 *>(o) = make_float2(v0, v1);
          } else {
            if (c < p.N) o[0] = v0;
            if (c + 1 < p.N) o[1] = v1;
          }
        } else {
          const uint32_t pk = pack_bf16x2_rn(v0, v1);
          uint16_t *o = static_cast<uint16_t *>(C) + int64_t(r) * p.ldc + c;
          if (c + 1 < p.N && (p.ldc % 2 == 0)) {
            *reinterpret_cast<uint32_t *>(o) = pk;
          } else {
            if (c < p.N) o[0] = uint16_t(pk & 0xffffu);
            if (c + 1 < p.N) o[1] = uint16_t(pk >> 16);
          }
        }
      }
  }
}

template <int MT, int BN, int J, int SG, int STAGES, bool F32OUT, bool HALF>
__global__ void __launch_bounds__(32 * (SG * BN / (8 * J) + 1))
    decode_kernel(Params p, void *__restrict__ C, const __grid_constant__ CUtensorMap am,
                  const __grid_constant__ CUtensorMap bm) {
  constexpr int BM = 16 * MT;
  constexpr int kAtomsPerStage = atoms_per_stage<MT, BN, SG>();
  constexpr int kStageK = kAtom * kAtomsPerStage;
  constexpr int WPS = BN / (8 * J);                    // consumer warps per segment group
  constexpr int WARPS = SG * WPS;                      // consumer warps; warp WARPS is the producer
  constexpr uint32_t kAtomA = BM * 128, kAtomB = BN * 128;
  constexpr uint32_t kSub = kAtomsPerStage * (kAtomA + kAtomB);   // one segment's sub-stage
  constexpr uint32_t kStage = SG * kSub;
  static_assert(SG == 1 || SG * BM * BN * 4 <= STAGES * kStage, "segment results fit the stage ring");
  static_assert(BN % (8 * J) == 0 && WARPS >= 1, "warps split N");
  static_assert(!HALF || MT == 1, "half A fragments: one m16 block");
  static_assert(kAtomA % 1024 == 0 && kAtomB % 1024 == 0, "swizzle atoms are 1024-byte aligned");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t *smem = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  Barrier *full = reinterpret_cast<Barrier *>(smem + STAGES * kStage);
  Barrier *empty = full + STAGES;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int kbase = SG > 1 ? 0 : int(blockIdx.z) * p.seg_k;   // SG = 1: this CTA's segment (0 for S = 1)
  const int ksteps = (p.seg_k + 15) / 16;              // ceil(seg_k/16) updates, never more
  const int atoms = (p.seg_k + kAtom - 1) / kAtom;
  const int kt_count = (atoms + kAtomsPerStage - 1) / kAtomsPerStage;

  // A rows the TMA box does not cover are zero in every stage (never written afterwards).
  if (p.a_box_rows < BM) {
    for (int s = 0; s < STAGES; ++s)
      for (int sg = 0; sg < SG; ++sg)
        for (int at = 0; at < kAtomsPerStage; ++at)
          for (int i = threadIdx.x; i < (BM - p.a_box_rows) * 8; i += blockDim.x)
            reinterpret_cast<uint4 *>(smem + s * kStage + sg * kSub + at * kAtomA + p.a_box_rows * 128)[i] =
                make_uint4(0, 0, 0, 0);
  }
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) {
      full[s].init(1);
      empty[s].init(WARPS);
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  // PDL: everything above touched shared memory only; the previous grid's writes are visible from here on
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  if (warp == WARPS) {
    // ------------------------------------------------------------------------------- producer
    if (lane == 0) {
      cute::prefetch_tma_descriptor(&am);
      cute::prefetch_tma_descriptor(&bm);
      for (int kt = 0; kt < kt_count; ++kt) {
        const int slot = kt % STAGES;
        if (kt >= STAGES) empty[slot].wait(((kt / STAGES) - 1) & 1);
        uint8_t *st = smem + slot * kStage;
        auto *fb = reinterpret_cast<uint64_t *>(&full[slot]);
        if (p.box) {   // the stage's atoms of each operand in one box (atoms past the segment: never consumed)
          full[slot].arrive_and_expect_tx(uint32_t(SG * kAtomsPerStage) * uint32_t(kAtomA + kAtomB));
          for (int sg = 0; sg < SG; ++sg) {
            const int at0 = (kbase + sg * p.seg_k) / kAtom + kt * kAtomsPerStage;
            cute::SM90_TMA_LOAD_3D::copy(&am, fb, uint64_t(cute::TMA::CacheHintSm90::EVICT_LAST), st + sg * kSub, 0,
                                         m0, at0);
            cute::SM90_TMA_LOAD_3D::copy(&bm, fb, uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST),
                                         st + sg * kSub + kAtomsPerStage * kAtomA, 0, n0, at0);
          }
          continue;
        }
        const int na = min(kAtomsPerStage, atoms - kt * kAtomsPerStage);   // atoms wholly past K: not fetched
        full[slot].arrive_and_expect_tx(uint32_t(SG * na) * uint32_t(p.a_box_rows * 128 + kAtomB));
        for (int sg = 0; sg < SG; ++sg)   // SG > 1: segment sg's atoms at K offset sg * K / S
          for (int at = 0; at < na; ++at) {
            const int k = kbase + sg * p.seg_k + (kt * kAtomsPerStage + at) * kAtom;
            cute::SM90_TMA_LOAD_2D::copy(&am, fb, uint64_t(cute::TMA::CacheHintSm90::EVICT_LAST),
                                         st + sg * kSub + at * kAtomA, k, m0);
            cute::SM90_TMA_LOAD_2D::copy(&bm, fb, uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST),
                                         st + sg * kSub + kAtomsPerStage * kAtomA + at * kAtomB, k, n0);
          }
      }
    }
    return;
  }

  // --------------------------------------------------------------------------------- consumers
  float acc[MT][J][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;   // +0 seed of the first K16 step (as the reference)

  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int seg = warp / WPS, wl = warp % WPS;   // segment group, warp within it (SG = 1: 0, warp)
  // ldmatrix row providers: A x4 = (rows 0-7 | 8-15) x (chunk c | c+1); B x4 = rows 0-7 x chunks c..c+3
  const int b_row = lane & 7, b_dc = lane >> 3;

  for (int kt = 0; kt < kt_count; ++kt) {
    const int slot = kt % STAGES;
    full[slot].wait((kt / STAGES) & 1);
    const uint32_t sA = smem_base + slot * kStage + seg * kSub;
    const uint32_t sB = sA + kAtomsPerStage * kAtomA + wl * (8 * J) * 128;
    const int nsteps = min(kStageK / 16, ksteps - kt * (kStageK / 16));
    if (nsteps == kStageK / 16) {
      // Groups of G steps (G even, ~96 fragment registers): every ldmatrix of the group is issued before the
      // group's first MMA, so the shared-memory latency is paid once per group, not once per step. (Measured:
      // explicit double-buffered pipelining across groups is slower on B200.)
      constexpr int PER_STEP = MT * 4 + J * 2;
      constexpr int G0 = 96 / PER_STEP;
      constexpr int G1 = G0 >= 16 ? 16 : G0 >= 8 ? 8 : G0 >= 4 ? 4 : 2;
      constexpr int G = G1 > kStageK / 16 ? kStageK / 16 : G1;
#pragma unroll
      for (int s0 = 0; s0 < kStageK / 16; s0 += G) {
        uint32_t af[G][MT][4], bf[G / 2][J][4];
#pragma unroll
        for (int u = 0; u < G; ++u) {
          const int s = s0 + u, at = s / 4, c = (s % 4) * 2;
#pragma unroll
          for (int i = 0; i < MT; ++i)
            load_a<HALF>(sA + at * kAtomA + i * 16 * 128, lane, c, af[u][i]);
          if (u % 2 == 0) {
#pragma unroll
            for (int j = 0; j < J; ++j)   // chunks c .. c+3: steps s and s+1
              ldsm_x4(sB + at * kAtomB + swz(j * 8 + b_row, c + b_dc), bf[u / 2][j][0], bf[u / 2][j][1],
                      bf[u / 2][j][2], bf[u / 2][j][3]);
          }
        }
#pragma unroll
        for (int u = 0; u < G; ++u)
#pragma unroll
          for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < J; ++j)
              mma16816(acc[i][j], af[u][i], bf[u / 2][j][2 * (u % 2)], bf[u / 2][j][2 * (u % 2) + 1]);
      }
    } else {
      // last stage: only the K16 steps < ceil(K/16) (atoms past K were never fetched; reads stay in fetched atoms)
      for (int s = 0; s < nsteps; ++s) {
        const int at = s / 4, c0 = (s % 4) * 2;
        uint32_t af[MT][4], bf[J][4];
#pragma unroll
        for (int i = 0; i < MT; ++i)
          load_a<HALF>(sA + at * kAtomA + i * 16 * 128, lane, c0, af[i]);
#pragma unroll
        for (int j = 0; j < J; ++j)   // chunks c0, c0+1 used; lanes 16-31 fetch other chunks of the same atom
          ldsm_x4(sB + at * kAtomB + swz(j * 8 + b_row, (c0 + b_dc) & 7), bf[j][0], bf[j][1], bf[j][2], bf[j][3]);
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
          for (int j = 0; j < J; ++j) mma16816(acc[i][j], af[i], bf[j][0], bf[j][1]);
      }
    }
    __syncwarp();
    if (lane == 0) empty[slot].arrive();
  }

  const int g = lane >> 2, t4 = lane & 3;
  if constexpr (SG > 1) {
    // ---- segment-fused: raw FP32 segment results -> shared memory [SG][BM][BN] (the stage ring: every stage
    // has been consumed and no TMA is in flight), then group 0 evaluates the tree in segment index order.
    float *res = reinterpret_cast<float *>(smem);
    asm volatile("bar.sync 1, %0;" ::"r"(WARPS * 32) : "memory");
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < J; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          res[(seg * BM + i * 16 + g + (e >> 1) * 8) * BN + wl * 8 * J + j * 8 + 2 * t4 + (e & 1)] = acc[i][j][e];
    asm volatile("bar.sync 1, %0;" ::"r"(WARPS * 32) : "memory");
    if (seg != 0) return;
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < J; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          float v[SG];
#pragma unroll
          for (int s = 0; s < SG; ++s)
            v[s] = res[(s * BM + i * 16 + g + (e >> 1) * 8) * BN + wl * 8 * J + j * 8 + 2 * t4 + (e & 1)];
          acc[i][j][e] = hetero_segtree::reduce<SG>(v);
        }
  }
  if (SG == 1 && p.S > 1) {
    // ---- segment result -> workspace, arrival count, last CTA evaluates the tree
    const int ldw = int(gridDim.x) * BN;
    const int64_t zstride = int64_t(gridDim.y) * BM * ldw;
    const int ncol0 = n0 + warp * 8 * J;
    float *wz = p.ws + int64_t(blockIdx.z) * zstride;
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < J; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = m0 + i * 16 + g + h * 8;
          if (r >= p.M) continue;
          __stcg(reinterpret_cast<float2 *>(wz + int64_t(r) * ldw + ncol0 + j * 8 + 2 * t4),
                 make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]));
        }
    __threadfence();
    __shared__ int s_last;
    asm volatile("bar.sync 1, %0;" ::"r"(WARPS * 32) : "memory");
    if (threadIdx.x == 0) {
      int *cnt = p.counters + blockIdx.y * gridDim.x + blockIdx.x;
      const int prev = atomicAdd(cnt, 1);
      s_last = prev == p.S - 1;
      if (s_last) *cnt = 0;   // every CTA of this tile has arrived: re-arm for the next launch
    }
    asm volatile("bar.sync 1, %0;" ::"r"(WARPS * 32) : "memory");
    if (!s_last) return;
    __threadfence();
    switch (p.S) {
    case 2: fold_frag<2, MT, J, F32OUT>(p, C, p.ws, ldw, zstride, m0, ncol0, g, t4); break;
    case 4: fold_frag<4, MT, J, F32OUT>(p, C, p.ws, ldw, zstride, m0, ncol0, g, t4); break;
    case 8: fold_frag<8, MT, J, F32OUT>(p, C, p.ws, ldw, zstride, m0, ncol0, g, t4); break;
    case 16: fold_frag<16, MT, J, F32OUT>(p, C, p.ws, ldw, zstride, m0, ncol0, g, t4); break;
    default: fold_frag<32, MT, J, F32OUT>(p, C, p.ws, ldw, zstride, m0, ncol0, g, t4); break;
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = m0 + i * 16 + g + h * 8;
        const int c = n0 + warp * 8 * J + j * 8 + 2 * t4;
        if (r >= p.M) continue;
        const float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
        if constexpr (F32OUT) {
          float *o = static_cast<float *>(C) + int64_t(r) * p.ldc + c;
          if (c + 1 < p.N && (p.ldc % 2 == 0)) {
            *reinterpret_cast<float2 *>(o) = make_float2(v0, v1);
          } else {
            if (c < p.N) o[0] = v0;
            if (c + 1 < p.N) o[1] = v1;
          }
        } else {
          const uint32_t pk = pack_bf16x2_rn(v0, v1);
          uint16_t *o = static_cast<uint16_t *>(C) + int64_t(r) * p.ldc + c;
          if (c + 1 < p.N && (p.ldc % 2 == 0)) {
            *reinterpret_cast<uint32_t *>(o) = pk;
          } else {
            if (c < p.N) o[0] = uint16_t(pk & 0xffffu);
            if (c + 1 < p.N) o[1] = uint16_t(pk >> 16);
          }
        }
      }
}

// ------------------------------------------------------------------------------------------- host ---

PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void *ptr = nullptr;
    cudaDriverEntryPointQueryResult status{};
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &status) == cudaSuccess &&
                    ptr,
                "decode: cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}

struct MapKey {
  uint64_t v[5];
  bool operator==(const MapKey &o) const { return std::memcmp(v, o.v, sizeof v) == 0; }
};
struct MapHash {
  size_t operator()(const MapKey &k) const {
    uint64_t h = 1469598103934665603ull;
    for (uint64_t x : k.v) h = (h ^ x) * 1099511628211ull;
    return size_t(h);
  }
};

//: bf16 [outer, inner] with row pitch `pitch` elements; box {64, rows}, 128B swizzle, OOB -> zero. Host-cached.
//: atoms > 0: the 3-D view [inner / 64][outer][64] (inner % 64 == 0), box {64, rows, atoms}: `atoms` consecutive
//: 64-wide atoms in one copy, landing exactly as `atoms` 2-D boxes would.
CUtensorMap make_map(const void *base, uint64_t inner, uint64_t outer, uint64_t pitch, uint32_t rows,
                     uint32_t atoms = 0) {
  static std::unordered_map<MapKey, CUtensorMap, MapHash> cache;
  static std::mutex mu;
  const MapKey key{{uint64_t(reinterpret_cast<uintptr_t>(base)), inner, outer, pitch, uint64_t(rows) | (uint64_t(atoms) << 32)}};
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
  }
  CUtensorMap map{};
  const uint64_t dims[3] = {atoms ? uint64_t(kAtom) : inner, outer, inner / kAtom};
  const uint64_t strides[2] = {pitch * 2, uint64_t(kAtom) * 2};
  const uint32_t box[3] = {uint32_t(kAtom), rows, atoms};
  const uint32_t es[3] = {1, 1, 1};
  CUresult rc = encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, atoms ? 3 : 2, const_cast<void *>(base), dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(rc == CUDA_SUCCESS, "decode: tensor map rejected (", int(rc), ")");
  std::lock_guard<std::mutex> lock(mu);
  if (cache.size() >= 8192) cache.clear();
  cache.emplace(key, map);
  return map;
}

template <int MT, int BN, int J, int SG = 1>
constexpr int stages_for() {
  constexpr int bytes = SG * atoms_per_stage<MT, BN, SG>() * (16 * MT + BN) * 128;
  constexpr int s = (DECODE_SMEM_KB * 1024 - 2048) / bytes;
  return s < 2 ? 2 : (s > DECODE_MAX_STAGES ? DECODE_MAX_STAGES : s);
}

//: One arrival counter per output tile, per device; zero between launches (the last CTA re-arms it).
//: Launches that use it must be stream-ordered (one GEMM at a time per device), as every launch here is.
int *tile_counters(const at::Tensor &like, int64_t tiles) {
  static at::Tensor bufs[64];
  const int dev = like.get_device();
  if (!bufs[dev].defined() || bufs[dev].numel() < tiles)
    bufs[dev] = at::zeros({std::max<int64_t>(tiles, 1 << 16)}, like.options().dtype(at::kInt));
  return bufs[dev].data_ptr<int>();
}

template <int MT, int BN, int J, int SG>
void launch_t(const at::Tensor &a, const at::Tensor &b, at::Tensor &out, int nseg, bool box, cudaStream_t st) {
  constexpr int S = stages_for<MT, BN, J, SG>();
  constexpr int WARPS = SG * (BN / (8 * J));
  constexpr int smem = S * SG * atoms_per_stage<MT, BN, SG>() * (16 * MT + BN) * 128 + 2 * S * 8 + 1024;
  Params p{};
  p.M = int(a.size(0));
  p.K = int(a.size(1));
  p.N = int(b.size(0));
  p.ldc = out.stride(0);
  p.S = nseg;
  p.seg_k = p.K / nseg;
  p.box = box && p.seg_k % kAtom == 0;   // (elsewhere: per-atom boxes; the same bytes land either way)
  p.a_box_rows = (p.M >= 16 * MT || p.box) ? 16 * MT : (p.M + 7) / 8 * 8;
  const uint32_t atoms = p.box ? uint32_t(atoms_per_stage<MT, BN, SG>()) : 0u;
  const CUtensorMap am = make_map(a.data_ptr(), p.K, p.M, a.stride(0), uint32_t(p.a_box_rows), atoms);
  const CUtensorMap bm = make_map(b.data_ptr(), p.K, p.N, b.stride(0), uint32_t(BN), atoms);
  dim3 grid((p.N + BN - 1) / BN, (p.M + 16 * MT - 1) / (16 * MT), unsigned(SG > 1 ? 1 : nseg));
  at::Tensor ws;
  if (SG == 1 && nseg > 1) {
    ws = at::empty({nseg, int64_t(grid.y) * 16 * MT, int64_t(grid.x) * BN}, a.options().dtype(at::kFloat));
    p.ws = ws.data_ptr<float>();
    p.counters = tile_counters(a, int64_t(grid.x) * grid.y);
  }
  auto run = [&](auto kernel) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(32 * (WARPS + 1));
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, p, out.data_ptr(), am, bm));
  };
  const bool half = MT == 1 && p.M <= 8;
  if constexpr (MT == 1) {
    if (half) {
      if (out.scalar_type() == at::kFloat) run(decode_kernel<MT, BN, J, SG, S, true, true>);
      else run(decode_kernel<MT, BN, J, SG, S, false, true>);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }
  if (out.scalar_type() == at::kFloat)
    run(decode_kernel<MT, BN, J, SG, S, true, false>);
  else
    run(decode_kernel<MT, BN, J, SG, S, false, false>);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Tile table: BN (columns per CTA) and J (n8 chains per warp); consumer warps = BN / (8 J).
#define HETERO_DECODE_TILES(X) X(8, 1) X(16, 1) X(16, 2) X(32, 1) X(32, 2) X(64, 2) X(64, 4) X(128, 4)

template <int MT, int SG>
bool launch_mt(int bn, int j, const at::Tensor &a, const at::Tensor &b, at::Tensor &out, int S, bool box,
               cudaStream_t st) {
#define X(BN_, J_)                                     \
  if (bn == BN_ && j == J_) {                          \
    launch_t<MT, BN_, J_, SG>(a, b, out, S, box, st);  \
    return true;                                       \
  }
  HETERO_DECODE_TILES(X)
#undef X
  return false;
}

//: Segment-fused instantiations: S in {2, 4} with one or two m16 row blocks (the decode Ms the row node meets).
template <int MT>
bool launch_fused(int bn, int j, const at::Tensor &a, const at::Tensor &b, at::Tensor &out, int S, bool box,
                  cudaStream_t st) {
  if constexpr (MT <= 2) {
    if (S == 2) return launch_mt<MT, 2>(bn, j, a, b, out, S, box, st);
    if (S == 4) return launch_mt<MT, 4>(bn, j, a, b, out, S, box, st);
  }
  return false;
}

int sm_count(int device) {
  static int counts[64] = {0};
  if (!counts[device]) cudaDeviceGetAttribute(&counts[device], cudaDevAttrMultiProcessorCount, device);
  return counts[device];
}

//: (mt, bn, j) for a shape. Ownership only: the bits never depend on it. Fitted on B200 (decode table of
//: M in {1..128} x the Llama/Qwen projections): wide N wants 64-column CTAs, narrow N 16-column ones.
//: S (segments) multiplies the CTAs: grid = ceil(N / BN) x row blocks x S. Refit on B200 (decode tile sweep
//: of M in {1, 8, 16, 32} x S in {1, 2, 4} x N in {1024 .. 14336}): narrow N wants narrow tiles while
//: (N / BN) x S stays within ~2 CTAs per SM.
std::vector<int64_t> plan(int64_t M, int64_t N, int64_t K, int64_t sms, int64_t S) {
  (void)sms;
  int64_t mt = (M + 15) / 16;
  mt = mt <= 1 ? 1 : mt <= 2 ? 2 : mt <= 4 ? 4 : 8;
  if (N >= 12288 || (mt >= 2 && N >= 6144 && K < 8192)) return {mt, 64, 2};
  if (mt == 2 && (N / 8) * S <= 256) return {mt, 8, 1};
  if (M > 8 && (N / 32) * S <= 128) return {mt, 16, 2};
  return {mt, 32, 2};
}

//: a [M, K], b [N, K] bf16 (unit inner stride, 16-byte aligned rows), out [M, N] bf16 / fp32 (unit inner
//: stride). mt / bn / j <= 0: heuristic. box: one TMA box per operand per stage (K % (64 S) == 0; else per-atom
//: boxes). Returns the (mt, bn, j) used.
std::vector<int64_t> gemm(const at::Tensor &a, const at::Tensor &b, at::Tensor out, int64_t mt, int64_t bn,
                          int64_t j, int64_t S, int64_t fused, int64_t box) {
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2, "decode: 2-D");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16, "decode: bf16 in");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat, "decode: bf16/fp32 out");
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K && out.size(0) == M && out.size(1) == N, "decode: shapes");
  TORCH_CHECK(K > 0 && K % 8 == 0, "decode: K % 8 == 0");
  TORCH_CHECK(S == 1 || S == 2 || S == 4 || S == 8 || S == 16 || S == 32, "decode: S power of two <= 32");
  TORCH_CHECK(S == 1 || K % (16 * S) == 0, "decode: K % (16 S) == 0 for S > 1");
  TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1 && out.stride(1) == 1, "decode: unit inner stride");
  TORCH_CHECK(a.stride(0) % 8 == 0 && b.stride(0) % 8 == 0 && (reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0) &&
                  (reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 == 0),
              "decode: 16-byte aligned operand rows");
  if (M == 0 || N == 0) return {0, 0, 0, 0};
  const c10::cuda::CUDAGuard guard(a.device());
  C10_CUDA_CHECK(c10::cuda::SetDevice(a.get_device(), /*force=*/true));   // driver context for the tensor map
  auto st = at::cuda::getCurrentCUDAStream();
  if (mt <= 0 || bn <= 0 || j <= 0) {
    auto pl = plan(M, N, K, sm_count(a.device().index()), S);
    if (mt <= 0) mt = pl[0];
    if (bn <= 0) { bn = pl[1]; j = pl[2]; }
    if (j <= 0) j = 1;
  }
  bool ok = false;
  const bool fuse = fused && S > 1;
  if (fuse) {
    switch (mt) {
    case 1: ok = launch_fused<1>(int(bn), int(j), a, b, out, int(S), box != 0, st); break;
    case 2: ok = launch_fused<2>(int(bn), int(j), a, b, out, int(S), box != 0, st); break;
    default: break;
    }
  } else {
    switch (mt) {
    case 1: ok = launch_mt<1, 1>(int(bn), int(j), a, b, out, int(S), box != 0, st); break;
    case 2: ok = launch_mt<2, 1>(int(bn), int(j), a, b, out, int(S), box != 0, st); break;
    case 4: ok = launch_mt<4, 1>(int(bn), int(j), a, b, out, int(S), box != 0, st); break;
    case 8: ok = launch_mt<8, 1>(int(bn), int(j), a, b, out, int(S), box != 0, st); break;
    default: break;
    }
  }
  TORCH_CHECK(ok, "decode: no tile mt=", mt, " bn=", bn, " j=", j, fuse ? " (segment-fused)" : "");
  return {mt, bn, j, fuse ? S : 1};
}

}  // namespace
}  // namespace hetero_gemm_segdec

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm", &hetero_gemm_segdec::gemm, "hetero_gemm_chain_v1 / segtree_v1 segment-fused mma.sync decode GEMM; returns (mt, bn, j, sg)",
        py::arg("a"), py::arg("b"), py::arg("out"), py::arg("mt") = 0, py::arg("bn") = 0, py::arg("j") = 0,
        py::arg("S") = 1, py::arg("fused") = 1, py::arg("box") = 0);
  m.def("plan", &hetero_gemm_segdec::plan, py::arg("M"), py::arg("N"), py::arg("K"), py::arg("sms"),
        py::arg("S") = 1);
}
