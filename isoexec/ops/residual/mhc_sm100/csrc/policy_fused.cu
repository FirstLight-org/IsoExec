// SPDX-License-Identifier: Apache-2.0
// The declared BF16 mHC split in two launches: segment projection (P) and tail (T).
//
// NUMERICAL PROGRAM (unchanged from segtree.partials + policy_sumsq + policy_tail_kernel; these kernels only move
// ownership, launches and staging):
//   projection  G contiguous segments of 4H/G terms (segment s of the flattened row [4, H]). Each FP32 root
//               P[s][row][col] is ONE ascending chain of tcgen05.mma kind::f16 K16 steps, the first step
//               non-accumulating (enable_input_d = 0), FP32 accumulator in tensor memory. The G roots are folded
//               by the balanced adjacent-pair tree (``tree_sum``) in the tail.
//   sumsq       one segment of 4H terms on 32 lanes: lane l owns the 8-column chunks k*32 + l (k ascending),
//               fp32 from +0, acc = add_rn(acc, mul_rn(v, v)) element by element, then the xor butterfly 16..1.
//   tail        rstd, sigmoids, Sinkhorn, ordered four-stream collapse and the fused block RMSNorm: the same
//               expressions as policy_tail_kernel (shared helpers in tail.cuh).
//
// P: one CTA per (row block, segment, 8-output column tile). The 8 weight rows of the tile are the UMMA A operand
// (M = 64 with a zero stride between 8-row groups, so rows 8..63 repeat rows 0..7 and are never read back); the
// row block's tokens are B (N = 8..64, rows beyond the call are TMA zero fill). Tile sizes, the swap of operands and
// the CTA count are ownership only: every output element is its own K16 chain. One warp issues TMA, one issues
// UMMA, the TMA warp reads the accumulator back.
// T: one CTA per row. Before the programmatic-dependency wait it stages the row (written before P started) and runs
// the sum of squares; after the wait it reads P's roots. P signals its dependents only after its own wait, so every
// kernel before P has completed when T starts.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda.h>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/mma_sm100_desc.hpp>
#include <cutlass/numeric_types.h>

#include <cstdlib>

#include "tail.cuh"

namespace mhc_fused {

using namespace mhc;

constexpr int KB = 64;          // K elements per stage: one 128-byte swizzle row of bf16
constexpr int WROWS = 8;        // projection outputs per P CTA
constexpr int COL_TILES = 24 / WROWS;
constexpr int P_THREADS = 64;   // warp 0: TMA + accumulator read-back; warp 1: TMEM + UMMA

__device__ __forceinline__ void griddep_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void griddep_launch() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void mbar_init(uint64_t *bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t *bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
// Spin on test_wait (no suspension): these waits sit on the projection's critical path, where a suspended
// try_wait was measured to add up to ~0.8 us per pipeline stage.
__device__ __forceinline__ void mbar_wait(uint64_t *bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=:\n\t"
      "mbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra.uni WAIT_%=;\n\t}" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void tma_2d(const CUtensorMap *map, uint64_t *bar, void *dst, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          smem_u32(dst)),
      "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar))
      : "memory");
}
// Warp-wide (converged): one elected lane arms ``bar`` with ``bytes`` and issues the two 3-D tile loads
// (box = NBL whole 64-term blocks of the weight's 8 rows, and of the row block's tokens).
__device__ __forceinline__ void tma_pair_3d(const CUtensorMap *wmap, const CUtensorMap *xmap, uint64_t *bar,
                                            uint32_t bytes, void *wdst, void *xdst, int kblk, int w_row, int r0,
                                            bool arm, bool load_w, bool load_x) {
  asm volatile(
      "{\n\t.reg .pred lead, pa, pw, px;\n\telect.sync _|lead, -1;\n\t"
      "setp.ne.and.b32 pa, %9, 0, lead;\n\tsetp.ne.and.b32 pw, %10, 0, lead;\n\tsetp.ne.and.b32 px, %11, 0, lead;\n\t"
      "@pa mbarrier.arrive.expect_tx.shared::cta.b64 _, [%2], %3;\n\t"
      "@pw cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%4], [%0, {%12, %7, %6}], [%2];\n\t"
      "@px cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%5], [%1, {%12, %8, %6}], [%2];\n\t}"
      ::"l"(wmap), "l"(xmap), "r"(smem_u32(bar)), "r"(bytes), "r"(smem_u32(wdst)), "r"(smem_u32(xdst)), "r"(kblk),
        "r"(w_row), "r"(r0), "r"(int(arm)), "r"(int(load_w)), "r"(int(load_x)), "r"(0)
      : "memory");
}
__device__ __forceinline__ void tma_prefetch(const CUtensorMap *map) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(map) : "memory");
}
// K-major, 128-byte swizzle shared descriptor (SM100 version 1). ``sbo16``: byte stride between 8-row groups / 16.
__device__ __forceinline__ uint64_t kmajor_desc(const void *base, uint32_t sbo16) {
  cute::UMMA::SmemDescriptor d;
  d.desc_ = 0;
  d.version_ = 1;
  d.lbo_mode_ = 0;
  d.layout_type_ = static_cast<uint8_t>(cute::UMMA::LayoutType::SWIZZLE_128B);
  d.start_address_ = static_cast<uint16_t>(smem_u32(base) >> 4);
  d.base_offset_ = 0;
  d.stride_byte_offset_ = static_cast<uint16_t>(sbo16);
  d.leading_byte_offset_ = 0;
  return d.desc_;
}
// Issued by a whole converged warp (one elected lane issues): the descriptors stay warp-uniform. A single-thread
// issue loop measured ~2.6x the per-step time on B200.
__device__ __forceinline__ void umma_f16(uint32_t tmem_d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p, lead;\n\tsetp.ne.b32 p, %4, 0;\n\telect.sync _|lead, -1;\n\t"
      "@lead tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(tmem_d),
      "l"(a), "l"(b), "r"(idesc), "r"(acc)
      : "memory");
}
// Single-thread forms (inside an elected branch).
__device__ __forceinline__ void umma_one(uint32_t tmem_d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(tmem_d),
      "l"(a), "l"(b), "r"(idesc), "r"(acc)
      : "memory");
}
__device__ __forceinline__ void umma_commit_one(uint64_t *bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(smem_u32(bar))
               : "memory");
}
// Warp-wide: one elected lane commits the warp's issued tcgen05 work to ``bar``.
__device__ __forceinline__ void umma_commit(uint64_t *bar) {
  asm volatile(
      "{\n\t.reg .pred lead;\n\telect.sync _|lead, -1;\n\t"
      "@lead tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}" ::"r"(smem_u32(bar))
      : "memory");
}

template <int RB>
struct TmemLoad;
template <>
struct TmemLoad<8> {
  static __device__ __forceinline__ void run(uint32_t a, uint32_t (&v)[8]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
                 : "r"(a));
  }
};
template <>
struct TmemLoad<16> {
  static __device__ __forceinline__ void run(uint32_t a, uint32_t (&v)[16]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]),
          "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
        : "r"(a));
  }
};
template <>
struct TmemLoad<32> {
  static __device__ __forceinline__ void run(uint32_t a, uint32_t (&v)[32]) {
    uint32_t *lo = v, *hi = v + 16;
    TmemLoad<16>::run(a, *reinterpret_cast<uint32_t(*)[16]>(lo));
    TmemLoad<16>::run(a + 16, *reinterpret_cast<uint32_t(*)[16]>(hi));
  }
};
template <>
struct TmemLoad<64> {
  static __device__ __forceinline__ void run(uint32_t a, uint32_t (&v)[64]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) TmemLoad<16>::run(a + 16 * i, *reinterpret_cast<uint32_t(*)[16]>(v + 16 * i));
  }
};

struct ProjMaps {
  CUtensorMap x;   // (64 terms, rows, 4H / 64 blocks) bf16, box (64, RB, NBL), 128-byte swizzle; rows past the call: 0
  CUtensorMap w;   // (64 terms, 24, 4H / 64 blocks) bf16, box (64, 8, NBL), 128-byte swizzle
};
//: 64-term blocks per TMA box (one pipeline stage)
constexpr int NBL = 8;

// grid (row blocks, G segments, 3 column tiles); 64 threads; dynamic shared memory: stages x NBL x (1 KB weight +
// RB*128 x). A stage holds NBL consecutive 64-term blocks; block kb of the segment is stage kb / NBL, slot kb % NBL.
template <int RB>
__global__ void __launch_bounds__(P_THREADS, 1)
    proj_kernel(const __grid_constant__ ProjMaps maps, float *__restrict__ roots, int rows, int seg_k, int stages,
                int prefetch_weight) {
  extern __shared__ __align__(1024) uint8_t raw[];
  uint8_t *base = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~uintptr_t(1023));
  constexpr int XB = RB * 128;              // bytes of one 64-term block of the row block's tokens
  constexpr int WS = NBL * 1024, XS = NBL * XB;
  uint8_t *wring = base;                    // stages x NBL x 1024
  uint8_t *xring = base + stages * WS;      // stages x NBL x XB
  uint64_t *full = reinterpret_cast<uint64_t *>(xring + stages * XS);
  uint64_t *empty = full + stages;
  uint64_t *done = empty + stages;
  uint32_t *tmem_slot = reinterpret_cast<uint32_t *>(done + 1);

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rb = blockIdx.x, seg = blockIdx.y, ct = blockIdx.z;
  const int r0 = rb * RB, w_row = ct * WROWS;
  const int ns = seg_k / (KB * NBL), kblk0 = seg * (seg_k / KB);
  constexpr uint32_t TCOLS = RB < 32 ? 32 : RB;
  constexpr uint32_t STAGE_TX = WS + XS;

  if (threadIdx.x == 0) {
    tma_prefetch(&maps.x);
    tma_prefetch(&maps.w);
    for (int i = 0; i < stages; ++i) {
      mbar_init(&full[i], 1);
      mbar_init(&empty[i], 1);
    }
    mbar_init(done, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (warp == 1) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(tmem_slot)),
                 "r"(TCOLS)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const uint32_t tmem = *tmem_slot;

  const int pre = prefetch_weight ? (ns < stages ? ns : stages) : 0;
  if (warp == 0) {
    // The weight boxes of the first ring pass may load before the predecessor finishes (immutable weight only).
    for (int i = 0; i < pre; ++i)
      tma_pair_3d(&maps.w, &maps.x, &full[i], STAGE_TX, wring + i * WS, xring + i * XS, kblk0 + i * NBL, w_row, r0,
                  true, true, false);
  }
  griddep_wait();
  griddep_launch();
  if (warp == 0) {
    for (int i = 0; i < ns; ++i) {
      const int st = i % stages;
      const bool fresh = i >= pre;
      if (fresh && i >= stages) mbar_wait(&empty[st], ((i / stages) - 1) & 1);
      tma_pair_3d(&maps.w, &maps.x, &full[st], STAGE_TX, wring + st * WS, xring + st * XS, kblk0 + i * NBL, w_row,
                  r0, fresh, fresh, true);
    }
    // read back: D row m (weight row m % 8) lives in TMEM lane m for m < 16; lanes 0..7 hold the tile's 8 outputs
    mbar_wait(done, 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    uint32_t v[RB];
    TmemLoad<RB>::run(tmem, v);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    if (lane < WROWS) {
      const int col = w_row + lane;
#pragma unroll
      for (int n = 0; n < RB; ++n)
        if (r0 + n < rows) roots[(int64_t(seg) * rows + r0 + n) * 32 + col] = __uint_as_float(v[n]);
    }
  } else {
    // warp 1, converged: the chain of K16 steps, one elected issuer
    const uint32_t idesc = static_cast<uint32_t>(
        cute::UMMA::make_runtime_instr_desc<cutlass::bfloat16_t, cutlass::bfloat16_t, float, 64, RB,
                                            cute::UMMA::Major::K, cute::UMMA::Major::K>() >>
        32);
    const uint64_t a0 = kmajor_desc(wring, 0), b0 = kmajor_desc(xring, 1024 >> 4);
    if (cute::elect_one_sync()) {
      for (int i = 0; i < ns; ++i) {
        const int st = i % stages;
        mbar_wait(&full[st], (i / stages) & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const uint64_t as = a0 + uint64_t((st * WS) >> 4), bs = b0 + uint64_t((st * XS) >> 4);
#pragma unroll
        for (int q = 0; q < NBL; ++q)
#pragma unroll
          for (int kk = 0; kk < KB / 16; ++kk)   // +32 bytes (2 x 16) per K16 step inside the swizzle row
            umma_one(tmem, as + uint64_t(q * 64 + 2 * kk), bs + uint64_t(q * (XB >> 4) + 2 * kk), idesc,
                     (i | q | kk) ? 1u : 0u);
        // A commit stalls the issuer until the queued steps drain: only for a stage the producer will reuse.
        if (i + stages < ns) umma_commit_one(&empty[st]);
      }
      umma_commit_one(done);
    }
    __syncwarp();
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (warp == 1) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "r"(TCOLS) : "memory");
  }
}

template <int G, int HV, bool NORM>
__global__ void __launch_bounds__(160) tail_kernel(const __nv_bfloat16 *__restrict__ x, const float *__restrict__ roots,
                                                   const float *__restrict__ scale, const float *__restrict__ base,
                                                   float *__restrict__ pre, float *__restrict__ post,
                                                   float *__restrict__ comb, __nv_bfloat16 *__restrict__ out,
                                                   float *__restrict__ proj, float *__restrict__ rstd, int rows,
                                                   float rms_eps, float eps, int iters,
                                                   const __nv_bfloat16 *__restrict__ norm_weight,
                                                   float *__restrict__ mix_out) {
  constexpr int H = HV * 1024, K = 4 * H, VIS = K / 256, HQ = H / 8;
  extern __shared__ __align__(16) uint4 xs[];   // K / 8 chunks of 8 bf16
  __shared__ float pre_row[4];
  __shared__ float norm_partial[128];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint4 *xr = reinterpret_cast<const uint4 *>(x + int64_t(row) * K);
  uint4 xv[4][HV];
  uint4 wv[NORM ? HV : 1];
  if (warp < 4) {
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
      for (int k = 0; k < HV; ++k) xv[s][k] = xr[s * HQ + k * 128 + tid];
    if constexpr (NORM) {
#pragma unroll
      for (int k = 0; k < HV; ++k) wv[k] = reinterpret_cast<const uint4 *>(norm_weight)[k * 128 + tid];
    }
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
      for (int k = 0; k < HV; ++k) xs[s * HQ + k * 128 + tid] = xv[s][k];
  }
  __syncthreads();
  if (warp == 4) {
    float sum = 0.f;
#pragma unroll 8
    for (int k = 0; k < VIS; ++k) {
      const uint4 q = xs[k * 32 + lane];
      const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float a = bf_lo(words[j]), b = bf_hi(words[j]);
        sum = __fadd_rn(sum, __fmul_rn(a, a));
        sum = __fadd_rn(sum, __fmul_rn(b, b));
      }
    }
#pragma unroll
    for (int stride = 16; stride; stride >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(FULL, sum, stride));
    const float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, float(K)), rms_eps)));
    griddep_wait();
    griddep_launch();
    float r[G];
#pragma unroll
    for (int g = 0; g < G; ++g) r[g] = lane < 24 ? roots[(int64_t(g) * rows + row) * 32 + lane] : 0.f;
    const float root = tree_sum(r, G);
    const float mix_lane = __fmul_rn(root, inv);
    if (lane < 8) {
      const float s = sigmoid_rn(__fadd_rn(__fmul_rn(mix_lane, scale[lane < 4 ? 0 : 1]), base[lane]));
      if (lane < 4) pre[row * 4 + lane] = pre_row[lane] = __fadd_rn(s, eps);
      else post[row * 4 + lane - 4] = __fmul_rn(2.f, s);
    }
    if (proj && lane < 24) proj[row * 24 + lane] = root;
    if (rstd && lane == 0) rstd[row] = inv;
    asm volatile("bar.arrive 1, 160;" ::: "memory");
    if (mix_out) {   // Sinkhorn deferred to sinkhorn_kernel (off the path to the block input)
      if (lane >= 8 && lane < 24) mix_out[row * 16 + lane - 8] = mix_lane;
      return;
    }
    float unused, coeff;
    tail_forward(lane, mix_lane, scale, base, eps, iters, unused, coeff);
    if (lane >= 16) comb[row * 16 + lane - 16] = coeff;
    return;
  }
  griddep_wait();
  asm volatile("bar.sync 1, 160;" ::: "memory");
  float p[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) p[s] = pre_row[s];
  float values[NORM ? HV * 8 : 1];
  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < HV; ++k) {
    const int q = k * 128 + tid;
    float o[8];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t w[4] = {xv[s][k].x, xv[s][k].y, xv[s][k].z, xv[s][k].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float a = __fmul_rn(p[s], bf_lo(w[j])), b = __fmul_rn(p[s], bf_hi(w[j]));
        o[2 * j] = s == 0 ? a : __fadd_rn(o[2 * j], a);
        o[2 * j + 1] = s == 0 ? b : __fadd_rn(o[2 * j + 1], b);
      }
    }
    if constexpr (NORM) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float value = __bfloat162float(__float2bfloat16_rn(o[j]));
        values[k * 8 + j] = value;
        sum = __fadd_rn(sum, __fmul_rn(value, value));
      }
    } else {
      reinterpret_cast<uint4 *>(out + int64_t(row) * H)[q] =
          make_uint4(pack_f2_bf16(o[0], o[1]), pack_f2_bf16(o[2], o[3]), pack_f2_bf16(o[4], o[5]),
                     pack_f2_bf16(o[6], o[7]));
    }
  }
  if constexpr (NORM) {
    norm_partial[tid] = sum;
    asm volatile("bar.sync 2, 128;" ::: "memory");
    const float a = __fadd_rn(norm_partial[lane], norm_partial[64 + lane]);
    const float b = __fadd_rn(norm_partial[32 + lane], norm_partial[96 + lane]);
    sum = __fadd_rn(a, b);
#pragma unroll
    for (int stride = 16; stride; stride >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(FULL, sum, stride));
    const float rs = __frsqrt_rn(__fadd_rn(__fdiv_rn(sum, float(H)), rms_eps));
#pragma unroll
    for (int k = 0; k < HV; ++k) {
      const int q = k * 128 + tid;
      const uint32_t w[4] = {wv[k].x, wv[k].y, wv[k].z, wv[k].w};
      uint32_t pairs[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float lo = __bfloat162float(__float2bfloat16_rn(__fmul_rn(values[8 * k + 2 * j], rs)));
        const float hi = __bfloat162float(__float2bfloat16_rn(__fmul_rn(values[8 * k + 2 * j + 1], rs)));
        pairs[j] = pack_f2_bf16(__fmul_rn(lo, bf_lo(w[j])), __fmul_rn(hi, bf_hi(w[j])));
      }
      reinterpret_cast<uint4 *>(out + int64_t(row) * H)[q] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
    }
  }
}

// The comb Sinkhorn of tail_kernel from its 16 published mixes (lanes 8..23), one warp per row: tail_forward on the
// same lane values (lanes 0..7 feed only pre/post, which are not written here).
__global__ void __launch_bounds__(128) sinkhorn_kernel(const float *__restrict__ mix, const float *__restrict__ scale,
                                                       const float *__restrict__ base, float *__restrict__ comb,
                                                       int rows, float eps, int iters) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float mix_lane = (lane >= 8 && lane < 24) ? mix[row * 16 + lane - 8] : 0.f;
  float unused, coeff;
  tail_forward(lane, mix_lane, scale, base, eps, iters, unused, coeff);
  if (lane >= 16) comb[row * 16 + lane - 16] = coeff;
}

}  // namespace mhc_fused

namespace mhc_host {

using namespace mhc_fused;

static bool pdl_enabled() {
  const char *e = std::getenv("ISOEXEC_SMALL_PDL");
  return !(e && e[0] == '0');
}

template <typename Kernel, typename... Args>
static void launch_pdl(Kernel kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl_enabled() ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

// (64 terms, outer rows, K / 64 blocks) view of a row-major bf16 [outer, K] matrix; box (64, box_rows, NBL).
static CUtensorMap bf16_blocks_map(const void *ptr, uint64_t K, uint64_t outer, uint32_t box_rows) {
  CUtensorMap m;
  const cuuint64_t dims[3] = {64, outer, K / 64};
  const cuuint64_t strides[2] = {K * 2, 128};
  const cuuint32_t box[3] = {64, box_rows, uint32_t(NBL)};
  const cuuint32_t estr[3] = {1, 1, 1};
  const CUresult r = cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void *>(ptr), dims,
                                            strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", int(r));
  return m;
}

static int proj_rows_per_cta(int64_t rows, int64_t forced) {
  if (forced) return int(forced);
  if (rows <= 8) return 8;
  if (rows <= 16 * 148) return 16;
  return 64;
}

// Segment roots [G, rows, 32] (columns 0..23 written) of x [rows, 4, H] by fn [24, 4H], G contiguous segments.
at::Tensor policy_proj_cuda(const at::Tensor &x, const at::Tensor &fn, int64_t groups, int64_t row_block,
                            bool prefetch_weight) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 3 && x.size(1) == 4 && x.scalar_type() == at::kBFloat16,
              "expected contiguous CUDA BF16 [rows,4,H]");
  const int64_t rows = x.size(0), H = x.size(2), K = 4 * H;
  TORCH_CHECK(fn.is_cuda() && fn.is_contiguous() && fn.scalar_type() == at::kBFloat16 && fn.dim() == 2 &&
                  fn.size(0) == 24 && fn.size(1) == K && fn.device() == x.device(),
              "expected contiguous BF16 fn [24, 4H] on the stream device");
  TORCH_CHECK(groups == 1 || groups == 2 || groups == 4, "unsupported projection segment count");
  TORCH_CHECK(K % (groups * KB) == 0, "segments must be whole 64-term blocks");
  const c10::cuda::CUDAGuard guard(x.device());
  auto roots = at::empty({groups, rows, 32}, x.options().dtype(at::kFloat));
  if (!rows) return roots;
  const int rb = proj_rows_per_cta(rows, row_block);
  TORCH_CHECK(rb == 8 || rb == 16 || rb == 32 || rb == 64, "row block must be 8, 16, 32 or 64");
  const int seg_k = int(K / groups);
  TORCH_CHECK(seg_k % (KB * NBL) == 0, "segments must be whole TMA boxes of ", KB * NBL, " terms");
  const int ns = seg_k / (KB * NBL);
  const int stage_bytes = NBL * (1024 + rb * 128);
  const int budget = 200 * 1024;
  const int stages = std::max(1, std::min(ns, budget / stage_bytes));
  const size_t smem = 1024 + size_t(stages) * stage_bytes + (2 * stages + 1) * 8 + 16;
  ProjMaps maps;
  maps.x = bf16_blocks_map(x.data_ptr(), uint64_t(K), uint64_t(rows), uint32_t(rb));
  maps.w = bf16_blocks_map(fn.data_ptr(), uint64_t(K), 24, WROWS);
  const dim3 grid(unsigned((rows + rb - 1) / rb), unsigned(groups), COL_TILES);
  auto st = at::cuda::getCurrentCUDAStream().stream();
  auto go = [&](auto kernel) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    launch_pdl(kernel, grid, dim3(P_THREADS), smem, st, maps, roots.data_ptr<float>(), int(rows), seg_k, stages,
               int(prefetch_weight));
  };
  switch (rb) {
    case 8: go(proj_kernel<8>); break;
    case 16: go(proj_kernel<16>); break;
    case 32: go(proj_kernel<32>); break;
    default: go(proj_kernel<64>); break;
  }
  return roots;
}

// (pre, post, comb, out, proj, rstd) from x and the segment roots; out is the collapsed row, normalized when
// ``norm_weight`` is given.
// ``defer_sinkhorn``: the third result is the [rows, 16] FP32 comb mixes for ``policy_sinkhorn`` instead of comb.
std::vector<at::Tensor> policy_fused_tail_cuda(const at::Tensor &x, const at::Tensor &roots, const at::Tensor &scale,
                                               const at::Tensor &base, double rms_eps, double eps, int64_t iters,
                                               const c10::optional<at::Tensor> &norm_weight, bool stats,
                                               bool defer_sinkhorn) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 3 && x.size(1) == 4 && x.scalar_type() == at::kBFloat16,
              "expected contiguous CUDA BF16 [rows,4,H]");
  const int64_t rows = x.size(0), H = x.size(2);
  TORCH_CHECK(H == 4096 || H == 5120, "fused mHC tail serves H 4096 / 5120");
  TORCH_CHECK(roots.is_contiguous() && roots.scalar_type() == at::kFloat && roots.dim() == 3 && roots.size(1) == rows &&
                  roots.size(2) == 32 && roots.device() == x.device(),
              "expected FP32 segment roots [G, rows, 32]");
  const int64_t G = roots.size(0);
  TORCH_CHECK(G == 1 || G == 2 || G == 4, "unsupported projection segment count");
  TORCH_CHECK(scale.is_contiguous() && base.is_contiguous() && scale.scalar_type() == at::kFloat &&
                  base.scalar_type() == at::kFloat && scale.numel() == 3 && base.numel() == 24 &&
                  scale.device() == x.device() && base.device() == x.device(),
              "expected FP32 scale[3], base[24] on the stream device");
  TORCH_CHECK(iters >= 1, "Sinkhorn needs at least one iteration");
  const bool norm = norm_weight.has_value() && norm_weight->defined();
  if (norm)
    TORCH_CHECK(norm_weight->is_contiguous() && norm_weight->device() == x.device() &&
                    norm_weight->scalar_type() == at::kBFloat16 && norm_weight->numel() == H,
                "invalid BF16 block norm weight");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto f32 = roots.options();
  at::Tensor pre = at::empty({rows, 4}, f32), post = at::empty_like(pre);
  at::Tensor comb = defer_sinkhorn ? at::empty({rows, 16}, f32) : at::empty({rows, 4, 4}, f32);
  at::Tensor out = at::empty({rows, H}, x.options());
  at::Tensor proj = at::empty({stats ? rows : 0, 24}, f32), rstd = at::empty({stats ? rows : 0}, f32);
  if (!rows) return {pre, post, comb, out, proj, rstd};
  const size_t smem = size_t(8 * H);
  auto st = at::cuda::getCurrentCUDAStream().stream();
  auto go = [&](auto kernel) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    launch_pdl(kernel, dim3(unsigned(rows)), dim3(160), smem, st,
               reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()), roots.data_ptr<float>(),
               scale.data_ptr<float>(), base.data_ptr<float>(), pre.data_ptr<float>(), post.data_ptr<float>(),
               comb.data_ptr<float>(), reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
               stats ? proj.data_ptr<float>() : nullptr, stats ? rstd.data_ptr<float>() : nullptr, int(rows),
               float(rms_eps), float(eps), int(iters),
               norm ? reinterpret_cast<const __nv_bfloat16 *>(norm_weight->data_ptr()) : nullptr,
               defer_sinkhorn ? comb.data_ptr<float>() : nullptr);
  };
  auto by_norm = [&](auto g, auto hv) {
    constexpr int GG = decltype(g)::value, HH = decltype(hv)::value;
    if (norm) go(tail_kernel<GG, HH, true>);
    else go(tail_kernel<GG, HH, false>);
  };
  auto by_h = [&](auto g) {
    if (H == 4096) by_norm(g, std::integral_constant<int, 4>{});
    else by_norm(g, std::integral_constant<int, 5>{});
  };
  if (G == 4) by_h(std::integral_constant<int, 4>{});
  else if (G == 2) by_h(std::integral_constant<int, 2>{});
  else by_h(std::integral_constant<int, 1>{});
  return {pre, post, comb, out, proj, rstd};
}

at::Tensor policy_sinkhorn_cuda(const at::Tensor &mix, const at::Tensor &scale, const at::Tensor &base, double eps,
                                int64_t iters) {
  TORCH_CHECK(mix.is_cuda() && mix.is_contiguous() && mix.scalar_type() == at::kFloat && mix.dim() == 2 &&
                  mix.size(1) == 16, "expected FP32 comb mixes [rows, 16]");
  TORCH_CHECK(scale.is_contiguous() && base.is_contiguous() && scale.numel() == 3 && base.numel() == 24 &&
                  scale.scalar_type() == at::kFloat && base.scalar_type() == at::kFloat, "expected FP32 scale, base");
  const c10::cuda::CUDAGuard guard(mix.device());
  const int64_t rows = mix.size(0);
  auto comb = at::empty({rows, 4, 4}, mix.options());
  if (rows)
    sinkhorn_kernel<<<unsigned((rows + 3) / 4), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        mix.data_ptr<float>(), scale.data_ptr<float>(), base.data_ptr<float>(), comb.data_ptr<float>(), int(rows),
        float(eps), int(iters));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return comb;
}

}  // namespace mhc_host
