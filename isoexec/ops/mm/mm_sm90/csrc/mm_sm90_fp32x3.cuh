// FP32 mm on sm90 tensor cores: the MoE router's route_score_fp32 (ops/moe/spec.ROUTER_DTYPE = "fp32").
//
// The program, for every output element C[m, n] = sum_k A[m, k] * W[n, k] (K a multiple of 1024):
//
//   split   every FP32 operand x is cut EXACTLY into three bf16 parts: h = rz(x), m = rz(x - h), l = rz(x - h - m)
//           (cvt.rz.bf16x2.f32, an exact sub.rn.f32 of the widened part, again, again). h + m + l == x for every
//           finite x with |x| >= 2^-110 (24 significand bits = 8 + 8 + 8; rz keeps the residual's sign and never
//           overflows); below that, bits under 2^-133 of the last part are dropped. NaN stays NaN; +-Inf gives NaN.
//   block   one K16 block is the 9 partial products of the parts, 9 wgmma K16 steps (bf16 operands, exact
//           products, FP32 accumulator) on one accumulator, in the order X3_ORDER (least significant first).
//   lanes   the K axis is cut in 64-term units; unit u belongs to lane u % 8 (8 interleaved lanes,
//           schedule_policy.lanes(8)). A lane is one chain of blocks over its units, ascending; its first step is
//           issued with scale-d = 0 (no incoming accumulator).
//   fold    the 8 lane results are folded by the adjacent add.rn.f32 tree ((0+1)+(2+3))+((4+5)+(6+7)).
//
// One segment over all of K (schedule_policy rule 3, no registered cost: G = 1); the lanes are the reducer's
// (alloy reducer x3_wgmma_bf16_lanes8, isoexec_schedule/gemm_sm90/region.py). Nothing a launch chooses enters
// the arithmetic of an element: the tile (RW, BN), the lane warpgroups (LW) and the lane CTAs (LC) only decide
// WHO computes which lane of which output, never which terms a lane takes or in which order.
//
// BF16 A (AB = true). The router's A operand is the BF16 hidden state: its FP32 value IS the BF16 value, so its
// split is h = the value, m = l = +0 (NaN when the value is not finite). The AB kernels load A as BF16 (one SW128
// box of 64 columns instead of two of 32 FP32 columns: no FP32 copy of A is ever made), widen each pair exactly
// (cvt.f32.bf16), run the same split3 and issue 4 of the 9 steps of a block, in the same order (X3_ORDER_AB):
//   F(2,2)                 A's l part: +0 for every finite element, NaN otherwise. Kept so that a lane starts with
//                          the same fresh step as the 9-step program and a non-finite A poisons its row as there.
//   F(0,2) F(0,1) F(0,0)   A's h part (the value) against W's l, m, h.
// The 5 steps left out, F(2,1) F(1,2) F(2,0) F(1,1) F(1,0), have an all-(+0) A operand on finite data (NaN rows are
// NaN already after F(2,2)). That such a step returns its accumulator is a property of the wgmma K16 step, measured
// rather than derived (it also never returns -0, so no zero changes sign): the BF16-A kernel is checked bit for
// bit against the FP32-A kernel on a.float() at every configuration and M bucket, on random data, on rows and
// weights of signed zeros in every combination, and on inf / NaN (tests/test_fp32_tiles_gpu.py). The lanes, the
// units and the fold are unchanged, so the reduction schedule is the same.
//
// Execution. A CTA owns BM = 64 RW rows x BN columns and the lanes [z LPC, (z + 1) LPC) of them (LPC = 8 / LC,
// z = blockIdx.z). In its producer warpgroup one thread issues the TMA loads of the A tile (two SW128 boxes of
// 32 FP32 columns) and of the FP32 W tile up to STAGES stages ahead, and three warps split the W tile into three
// SW128 bf16 planes in shared memory and publish the stage on an mbarrier. Consumer warpgroup (rw, lw) splits its A fragments in registers and runs
// the wgmma steps of the units whose local lane is lw mod LW. A CTA folds its lanes (in registers when one
// warpgroup holds them all, else through shared memory) into the subtree of its lane range; with LC > 1 the LC
// subtrees are published to a workspace and the CTA that arrives last (an acq_rel ticket) folds them.
#pragma once

#include <cuda.h>
#include <cudaTypedefs.h>

#include <cstdint>

#include "mm_sm90_fp32x3_wgmma.cuh"

namespace isoexec_mm_sm90_fp32x3 {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// (x0, x1) -> the packed bf16 pairs of their h, m, l parts (x0 in the low half: the wgmma 16-bit fragment order).
__device__ __forceinline__ void split3(float x0, float x1, uint32_t& h, uint32_t& m, uint32_t& l) {
  asm("{ .reg .b16 a, b; .reg .f32 u, v, r0, r1;\n\t"
      "cvt.rz.bf16x2.f32 %0, %4, %3;\n\t"
      "mov.b32 {a, b}, %0;\n\t"
      "cvt.f32.bf16 u, a;\n\t"
      "cvt.f32.bf16 v, b;\n\t"
      "sub.rn.f32 r0, %3, u;\n\t"
      "sub.rn.f32 r1, %4, v;\n\t"
      "cvt.rz.bf16x2.f32 %1, r1, r0;\n\t"
      "mov.b32 {a, b}, %1;\n\t"
      "cvt.f32.bf16 u, a;\n\t"
      "cvt.f32.bf16 v, b;\n\t"
      "sub.rn.f32 r0, r0, u;\n\t"
      "sub.rn.f32 r1, r1, v;\n\t"
      "cvt.rz.bf16x2.f32 %2, r1, r0; }"
      : "=r"(h), "=r"(m), "=r"(l)
      : "f"(x0), "f"(x1));
}

// The packed bf16 pair p (element 0 in the low half) -> its two FP32 values, exactly.
__device__ __forceinline__ void widen2(uint32_t p, float& x0, float& x1) {
  asm("{ .reg .b16 a, b;\n\t"
      "mov.b32 {a, b}, %2;\n\t"
      "cvt.f32.bf16 %0, a;\n\t"
      "cvt.f32.bf16 %1, b; }"
      : "=f"(x0), "=f"(x1)
      : "r"(p));
}

// K-major SW128 shared operand: 128-byte rows, 8-row (1024-byte) atoms.
__device__ __forceinline__ uint64_t desc128(uint32_t saddr) {
  return uint64_t((saddr & 0x3FFFF) >> 4) | (uint64_t(1) << 16) | (uint64_t(64) << 32) | (uint64_t(1) << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
template <int R>
__device__ __forceinline__ void reg_fence(float (&d)[R]) {
#pragma unroll
  for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, int parity) {
  asm volatile(
      "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
      "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, int x, int y, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
      "l"(m), "r"(x), "r"(y), "r"(bar)
      : "memory");
}
__device__ __forceinline__ void consumers_sync(int n) { asm volatile("bar.sync 1, %0;" ::"r"(n) : "memory"); }

// The 9 steps of one K16 block, (A part, W part), 0 = h, 1 = m, 2 = l: least significant first.
#define ISOEXEC_X3_ORDER(F) F(2, 2) F(2, 1) F(1, 2) F(2, 0) F(1, 1) F(0, 2) F(1, 0) F(0, 1) F(0, 0)
// A BF16 A (m = l = +0 on finite data): the same order without the steps whose A part is m, and without the l
// steps after the first (see "BF16 A" above).
#define ISOEXEC_X3_ORDER_AB(F) F(2, 2) F(0, 2) F(0, 1) F(0, 0)

template <int N>
__device__ __forceinline__ float tree(const float* v) {
  if constexpr (N == 1)
    return v[0];
  else
    return __fadd_rn(tree<N / 2>(v), tree<N / 2>(v + N / 2));
}

constexpr int kLanes = 8;  // interleaved lanes of the reducer
constexpr int kUnit = 64;  // terms of one lane unit = one pipeline stage (4 K16 blocks)

template <int RW, int LW, int LC, int BN, int STAGES, bool AB = false>
struct Cfg {
  static constexpr int LPC = kLanes / LC;  // lanes of one CTA
  static constexpr int LT = LPC / LW;      // lanes of one consumer thread
  static constexpr int BM = 64 * RW;
  static constexpr int NC = 128 * RW * LW;  // consumer threads
  static constexpr int NT = NC + 128;       // + the producer warpgroup
  static constexpr int A_BYTES = AB ? BM * 128 : BM * 256;  // one SW128 box [BM][64] bf16 : two [BM][32] fp32
  static constexpr int PLANE = BN * 128;    // [BN][64] bf16, SW128
  static constexpr int B_BYTES = 3 * PLANE;
  static constexpr int W_BYTES = BN * 256;  // the fp32 W tile [BN][64]
  static constexpr int STAGE = (A_BYTES + B_BYTES + W_BYTES + 1023) / 1024 * 1024;
  static constexpr int FOLD = LW > 1 ? LPC * BM * BN * 4 : 0;
  static constexpr int BUF = STAGES * STAGE > FOLD ? STAGES * STAGE : FOLD;
  static constexpr int SMEM = BUF + 3 * STAGES * 8 + 16 + 1024;
  static_assert(LPC * LC == kLanes && LT * LW == LPC && LT >= 1, "lanes");
  static_assert(BN % 8 == 0 && BN <= 256 && STAGES >= 2 && SMEM <= 232448, "tile");
  // With LW > 1 lane warpgroups, unit j is consumed by warpgroup j % LW from stage j % STAGES. A warpgroup must
  // never wait on a stage more than one phase ahead (mbarrier parity aliases phase r + 2 with phase r): so every
  // stage belongs to ONE warpgroup, which consumes its phases in order: LW divides STAGES.
  static_assert(LW == 1 || STAGES % LW == 0, "stages per lane warpgroup");
};

template <int RW, int LW, int LC, int BN, int STAGES, bool AB = false>
__global__ void __launch_bounds__(128 * RW * LW + 128)
    router_x3_kernel(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmW,
                     float* __restrict__ C, int64_t ldc, float* __restrict__ ws, int* __restrict__ tickets, int M,
                     int N, int K) {
  using G = Cfg<RW, LW, LC, BN, STAGES, AB>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem =
      reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const uint32_t sbase = smem_u32(smem);
  const uint32_t full0 = sbase + G::BUF, empty0 = full0 + STAGES * 8, wfull0 = empty0 + STAGES * 8;
  int* last_flag = reinterpret_cast<int*>(smem + G::BUF + 3 * STAGES * 8);
  const int tid = threadIdx.x;
  const int m0 = blockIdx.y * G::BM, n0 = blockIdx.x * BN, z = blockIdx.z;
  const int NJ = (K / (kUnit * kLanes)) * G::LPC;  // stages (units) of this CTA
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full0 + 8 * s, 1 + 96);  // the A transaction + the 96 W splitters
      mbar_init(empty0 + 8 * s, 128 * RW);
      mbar_init(wfull0 + 8 * s, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (tid >= G::NC) {  // ------------------------------------------------- producer warpgroup
    // warp 0, lane 0: the TMA issuer, up to STAGES stages ahead; warps 1-3: the W splitters, one stage at a time.
    const int p = tid - G::NC;
    if (p < 32) {
      if (p == 0) {
        for (int j = 0; j < NJ; ++j) {
          const int s = j % STAGES, round = j / STAGES;
          const uint32_t sa = sbase + s * G::STAGE, sw = sa + G::A_BYTES + G::B_BYTES;
          if (round > 0) mbar_wait(empty0 + 8 * s, (round - 1) & 1);
          const int k0 = ((j / G::LPC) * kLanes + z * G::LPC + j % G::LPC) * kUnit;
          mbar_expect(wfull0 + 8 * s, G::W_BYTES);
          tma2(sw, &tmW, k0, n0, wfull0 + 8 * s);
          mbar_expect(full0 + 8 * s, G::A_BYTES);
          tma2(sa, &tmA, k0, m0, full0 + 8 * s);
          if constexpr (!AB) tma2(sa + G::BM * 128, &tmA, k0 + 32, m0, full0 + 8 * s);
        }
      }
      return;
    }
    const int q = p - 32;  // 0..95
    for (int j = 0; j < NJ; ++j) {
      const int s = j % STAGES, round = j / STAGES;
      mbar_wait(wfull0 + 8 * s, round & 1);
      const unsigned char* stg = smem + s * G::STAGE + G::A_BYTES + G::B_BYTES;
      unsigned char* planes = smem + s * G::STAGE + G::A_BYTES;
      for (int e = q; e < BN * 8; e += 96) {  // 8 consecutive k of W row n
        const int n = e >> 3, ch = e & 7;
        const float4 x0 = *reinterpret_cast<const float4*>(stg + n * 256 + ch * 32);
        const float4 x1 = *reinterpret_cast<const float4*>(stg + n * 256 + ch * 32 + 16);
        uint4 h, m, l;
        split3(x0.x, x0.y, h.x, m.x, l.x);
        split3(x0.z, x0.w, h.y, m.y, l.y);
        split3(x1.x, x1.y, h.z, m.z, l.z);
        split3(x1.z, x1.w, h.w, m.w, l.w);
        const int off = n * 128 + ((ch ^ (n & 7)) << 4);
        *reinterpret_cast<uint4*>(planes + off) = h;
        *reinterpret_cast<uint4*>(planes + G::PLANE + off) = m;
        *reinterpret_cast<uint4*>(planes + 2 * G::PLANE + off) = l;
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(full0 + 8 * s);
    }
    return;
  }

  // ------------------------------------------------------------------------ consumer warpgroups
  const int wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  const int rw = wg % RW, lw = wg / RW;
  const int g = lane >> 2, c = lane & 3;
  const int row0 = rw * 64 + warp * 16 + g;

  float acc[G::LT][BN / 2];
#pragma unroll
  for (int t = 0; t < G::LT; ++t)
#pragma unroll
    for (int i = 0; i < BN / 2; ++i) acc[t][i] = 0.f;

  // A fragments of one K16 block (3 parts x 4 registers), double-buffered across blocks: block kk is split while
  // block kk - 1 runs; one wgmma group per block, and a buffer is rewritten only after the group that read it (two
  // groups back) has completed (wait_group 1).
  uint32_t fr[2][3][4];
  int prev = -1;  // LW == 1: the stage of the previous unit, released once its last group has completed
  for (int j0 = 0; j0 < NJ; j0 += 2 * G::LPC) {  // NJ is a multiple of 2 LPC (K % 1024 == 0)
#pragma unroll
    for (int u = 0; u < 2 * G::LPC; ++u) {
      if (u % LW != lw) continue;
      const int j = j0 + u;
      const int t = (u % G::LPC) / LW;  // accumulator of local lane u % LPC
      const int s = j % STAGES;
      mbar_wait(full0 + 8 * s, (j / STAGES) & 1);
      const unsigned char* sa = smem + s * G::STAGE;
      const uint32_t sb = sbase + s * G::STAGE + G::A_BYTES;
      const int first = (j0 == 0 && u < G::LPC) ? 0 : 1;  // the lane's first unit
      float(&d)[BN / 2] = acc[t];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int fb = kk & 1;
        wg_wait<1>();  // the group that read fr[fb] has completed
        if constexpr (LW == 1) {
          if (kk == 1 && prev >= 0) {  // every group of the previous unit has completed: release its stage
#pragma unroll
            for (int q = 0; q < G::LT; ++q) reg_fence(acc[q]);
            mbar_arrive(empty0 + 8 * prev);
            prev = -1;
          }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {  // wgmma A fragment: rows g, g + 8; columns 2c, 2c + 1 (+ 8)
          const int r = row0 + 8 * (i & 1);
          const int col = kk * 16 + 2 * c + 8 * (i >> 1);
          float2 x;
          if constexpr (AB) {  // 8 bf16 columns per 16-byte chunk; col is even: the pair is inside one chunk
            widen2(*reinterpret_cast<const uint32_t*>(sa + r * 128 + (((col >> 3) ^ (r & 7)) << 4) + (col & 7) * 2),
                   x.x, x.y);
          } else {
            const int ch = col >> 2;
            x = *reinterpret_cast<const float2*>(sa + (ch >> 3) * G::BM * 128 + r * 128 +
                                                 (((ch & 7) ^ (r & 7)) << 4) + (col & 3) * 4);
          }
          split3(x.x, x.y, fr[fb][0][i], fr[fb][1][i], fr[fb][2][i]);
        }
        wg_fence();
#define ISOEXEC_X3_STEP(PA, PB)                                                     \
  isoexec_x3_wgmma::Mma<BN>::run(d, fr[fb][PA], desc128(sb + (PB) * G::PLANE + kk * 32), \
                                 (first | kk | (PA != 2) | (PB != 2)) ? 1 : 0);
        if constexpr (AB) {
          ISOEXEC_X3_ORDER_AB(ISOEXEC_X3_STEP)
        } else {
          ISOEXEC_X3_ORDER(ISOEXEC_X3_STEP)
        }
#undef ISOEXEC_X3_STEP
        wg_commit();
      }
      if constexpr (LW == 1) {
        prev = s;
      } else {  // the next unit of this warpgroup may reuse this stage (LW divides STAGES): release it now
        wg_wait<0>();
#pragma unroll
        for (int q = 0; q < G::LT; ++q) reg_fence(acc[q]);
        mbar_arrive(empty0 + 8 * s);
      }
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < G::LT; ++q) reg_fence(acc[q]);
  if (LW == 1 && prev >= 0) mbar_arrive(empty0 + 8 * prev);

  // ------------------------------------------------------------------------ fold
  auto emit = [&](int r, int col, float v) {  // tile-local (r, col): the subtree of this CTA's lanes
    if (m0 + r >= M) return;
    if constexpr (LC == 1)
      C[size_t(m0 + r) * ldc + n0 + col] = v;
    else
      ws[(size_t(z) * M + m0 + r) * N + n0 + col] = v;
  };
  if constexpr (LW == 1) {  // local lane t = accumulator t
#pragma unroll
    for (int i = 0; i < BN / 2; ++i) {
      float v[G::LT];
#pragma unroll
      for (int q = 0; q < G::LT; ++q) v[q] = acc[q][i];
      emit(rw * 64 + warp * 16 + g + 8 * ((i >> 1) & 1), 8 * (i >> 2) + 2 * c + (i & 1), tree<G::LT>(v));
    }
  } else {  // local lane q * LW + lw = accumulator q of warpgroup lw
    consumers_sync(G::NC);
    float* fold = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int q = 0; q < G::LT; ++q) {
      const int lc = q * LW + lw;
#pragma unroll
      for (int i = 0; i < BN / 2; ++i)
        fold[(lc * G::BM + rw * 64 + warp * 16 + g + 8 * ((i >> 1) & 1)) * BN + 8 * (i >> 2) + 2 * c + (i & 1)] =
            acc[q][i];
    }
    consumers_sync(G::NC);
    for (int e = tid; e < G::BM * BN; e += G::NC) {
      const int r = e / BN, col = e % BN;
      float v[G::LPC];
#pragma unroll
      for (int q = 0; q < G::LPC; ++q) v[q] = fold[(q * G::BM + r) * BN + col];
      emit(r, col, tree<G::LPC>(v));
    }
  }
  if constexpr (LC > 1) {  // the CTA that arrives last folds the LC subtrees, lowest lanes first
    consumers_sync(G::NC);
    if (tid == 0) {
      int* tk = tickets + blockIdx.y * gridDim.x + blockIdx.x;
      int prior;
      asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(prior) : "l"(tk) : "memory");
      const int last = prior == LC - 1;
      if (last) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(tk) : "memory");
      *last_flag = last;
    }
    consumers_sync(G::NC);
    if (*last_flag) {
      for (int e = tid; e < G::BM * BN; e += G::NC) {
        const int r = e / BN, col = e % BN;
        if (m0 + r >= M) continue;
        float v[LC];
#pragma unroll
        for (int q = 0; q < LC; ++q) v[q] = __ldcg(ws + (size_t(q) * M + m0 + r) * N + n0 + col);
        C[size_t(m0 + r) * ldc + n0 + col] = tree<LC>(v);
      }
    }
  }
}

}  // namespace isoexec_mm_sm90_fp32x3
