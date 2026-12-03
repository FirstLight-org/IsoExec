// SPDX-License-Identifier: Apache-2.0
// Fact extension of the heterogeneous GDN class: one K16 chain D[64 x N] = seed + sum_s A_s[64 x 16] B_s[16 x N]
// evaluated (a) by mma.sync.m16n8k16 from explicit fragments (any sm_80+ device) and (b) by the tcgen05 chain
// protocol of tc.cuh, exactly as the Blackwell kernels run it (sm_100a only), on operands the host supplies as plain arrays. No recipe arithmetic.
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifndef GDN_TC_FACTS_TCGEN05
#define GDN_TC_FACTS_TCGEN05 0
#endif
#if GDN_TC_FACTS_TCGEN05
#include "tc.cuh"
#endif

namespace {

constexpr int M = 64;

// ------------------------------------------------------------------------------------------- mma.sync chain
// Warp q evaluates rows 16 q .. 16 q + 15, one n8 tile at a time, from fragments packed element by element in
// the layout the PTX specification gives for m16n8k16 (g = lane / 4, t = lane % 4):
//   A reg i: rows g (i even) / g + 8 (i odd), k = 2 t + {0, 1} (+ 8 for i >= 2)
//   B reg i: k = 2 t + {0, 1} (+ 8 for i = 1), column g
//   C/D i  : row g (i < 2) / g + 8, column 2 t + (i & 1)
__device__ __forceinline__ uint32_t pack(uint16_t lo, uint16_t hi) { return uint32_t(lo) | (uint32_t(hi) << 16); }

__global__ void mma_chain_kernel(const uint16_t *A, const uint16_t *B, const float *seed, float *out, int n, int steps) {
  const int lane = threadIdx.x & 31, r0 = 16 * (threadIdx.x >> 5), g = lane >> 2, t = lane & 3;
  const uint16_t *a = A + int64_t(blockIdx.x) * steps * M * 16;
  const uint16_t *b = B + int64_t(blockIdx.x) * steps * 16 * n;
  const float *sd = seed + int64_t(blockIdx.x) * M * n;
  float *o = out + int64_t(blockIdx.x) * M * n;
  const int ra = r0 + g, rb = r0 + g + 8;
  for (int n0 = 0; n0 < n; n0 += 8) {
    const int c = n0 + 2 * t;
    float d0 = sd[ra * n + c], d1 = sd[ra * n + c + 1], d2 = sd[rb * n + c], d3 = sd[rb * n + c + 1];
    for (int s = 0; s < steps; ++s) {
      const uint16_t *as = a + s * M * 16, *bs = b + s * 16 * n;
      const uint32_t a0 = pack(as[ra * 16 + 2 * t], as[ra * 16 + 2 * t + 1]);
      const uint32_t a1 = pack(as[rb * 16 + 2 * t], as[rb * 16 + 2 * t + 1]);
      const uint32_t a2 = pack(as[ra * 16 + 2 * t + 8], as[ra * 16 + 2 * t + 9]);
      const uint32_t a3 = pack(as[rb * 16 + 2 * t + 8], as[rb * 16 + 2 * t + 9]);
      const uint32_t b0 = pack(bs[(2 * t) * n + n0 + g], bs[(2 * t + 1) * n + n0 + g]);
      const uint32_t b1 = pack(bs[(2 * t + 8) * n + n0 + g], bs[(2 * t + 9) * n + n0 + g]);
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                   "{%0,%1,%2,%3};"
                   : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    o[ra * n + c] = d0, o[ra * n + c + 1] = d1, o[rb * n + c] = d2, o[rb * n + c + 1] = d3;
  }
}

// -------------------------------------------------------------------------------------------- tcgen05 chain
#if GDN_TC_FACTS_TCGEN05
using namespace gdn_tc;

enum Form { KK = 0, KMN = 1, MNK = 2 };   // (A, B) majors: K/K, K/MN (u, w chains), MN/K (boundary state)
constexpr uint32_t SENTINEL = 0x7fc0dead;  // stored in every lane the chain does not own (and everywhere when fresh)
constexpr int TMEM_COLS = 512;                                  // the whole SM: chains at column 0, 128 or 384
constexpr int SMEM_A = 64 * 64 * 2, SMEM_B = 128 * 64 * 2;   // bytes
constexpr int SMEM_BYTES = SMEM_A + SMEM_B;

// Element (row, col) of a [ROWS][64] bf16 tile in the 128-byte-swizzle layout of core_sm90/tile.cuh (Tile<64>).
__device__ __forceinline__ uint16_t &tile64(uint16_t *base, int row, int col) {
  return base[(row * 8 + ((col >> 3) ^ (row & 7))) * 8 + (col & 7)];
}

// out: the chain's result [64][N] as the fragment loads return it (the layout the kernels use); raw: the image
// [128 lanes][N] of the chain's tensor-memory columns read lane by lane, so the host sees the lane map.
template <int N>
__global__ void tc_chain_kernel(const uint16_t *A, const uint16_t *B, const float *seed, uint32_t *out, uint32_t *raw, int steps,
                                int form, int fresh, int col0) {
  constexpr int NR = N / 2;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint16_t *sa = reinterpret_cast<uint16_t *>(smem);
  uint16_t *sb = reinterpret_cast<uint16_t *>(smem + SMEM_A);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const uint16_t *a = A + int64_t(blockIdx.x) * steps * M * 16;
  const uint16_t *b = B + int64_t(blockIdx.x) * steps * 16 * N;
  const float *sd = seed + int64_t(blockIdx.x) * M * N;
  uint32_t *o = out + int64_t(blockIdx.x) * M * N;
  uint32_t *rw = raw + int64_t(blockIdx.x) * 128 * N;

  // Operand tiles. A: [m][k] rows (K-major) or [k][m] rows (MN-major). B: [n][k] rows (K-major) or [k][n] rows in
  // two 64-column halves of 64 rows each (MN-major).
  for (int i = tid; i < (SMEM_A + SMEM_B) / 2; i += blockDim.x) sa[i] = 0;
  __syncthreads();
  for (int i = tid; i < steps * M * 16; i += blockDim.x) {
    const int s = i / (M * 16), m = (i / 16) % M, k = i % 16;
    if (form == MNK)
      tile64(sa, 16 * s + k, m) = a[i];
    else
      tile64(sa, m, 16 * s + k) = a[i];
  }
  for (int i = tid; i < steps * 16 * N; i += blockDim.x) {
    const int s = i / (16 * N), k = (i / N) % 16, c = i % N;
    if (form == KMN)
      tile64(sb + (c >> 6) * 64 * 64, 16 * s + k, c & 63) = b[i];
    else
      tile64(sb, c, 16 * s + k) = b[i];
  }
  __syncthreads();
  tc_cta_begin(TMEM_COLS);
  const TcChain c = tc_chain();   // one warpgroup: the protocol exactly as the kernels run it, at column col0

  // SENTINEL in all 128 lanes of the chain's columns, then (unless fresh) the seed fragment over the owned rows.
  for (int c0 = 0; c0 < N; c0 += 16) {
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = __uint_as_float(SENTINEL);
    tc_st16(c.taddr + col0 + c0, v);
  }
  tc_wait_st();
  float d[NR];
#pragma unroll
  for (int nt = 0; nt < N / 8; ++nt) {
    const int col = 8 * nt + 2 * t, ra = 16 * warp + g, rb = ra + 8;
    d[4 * nt] = sd[ra * N + col], d[4 * nt + 1] = sd[ra * N + col + 1];
    d[4 * nt + 2] = sd[rb * N + col], d[4 * nt + 3] = sd[rb * N + col + 1];
  }
  if (!fresh) tc_seed(c, col0, d);
  if (steps > 0) {
    tc_seeded(c);
    if (c.issuer) {
      const uint32_t idesc = form == KK ? tc_idesc<N, false, false>() : form == KMN ? tc_idesc<N, false, true>() : tc_idesc<N, true, false>();
      for (int s = 0; s < steps; ++s) {
        const uint64_t ad = form == MNK ? tc_desc_mnmajor_a(sa, 16 * s) : tc_desc_kmajor(sa, 16 * s);
        const uint64_t bd = form == KMN ? tc_desc_mnmajor(sb, 64, 16 * s) : tc_desc_kmajor(sb, 16 * s);
        if (fresh && s == 0)
          tc_mma(c.taddr + col0, ad, bd, idesc, false);   // report mode only: the accumulate-off first step
        else
          tc_step(c, col0, ad, bd, idesc);
      }
    }
    tc_issued(c);
    tc_finish(c);
  } else {   // no step: the store / load round trip alone
    tc_wait_st();
    tc_fence_before_sync();
    tc_wg_sync(c.wg);
    tc_fence_after_sync();
  }
  tc_result(c, col0, d);
#pragma unroll
  for (int nt = 0; nt < N / 8; ++nt) {
    const int col = 8 * nt + 2 * t, ra = 16 * warp + g, rb = ra + 8;
    o[ra * N + col] = __float_as_uint(d[4 * nt]), o[ra * N + col + 1] = __float_as_uint(d[4 * nt + 1]);
    o[rb * N + col] = __float_as_uint(d[4 * nt + 2]), o[rb * N + col + 1] = __float_as_uint(d[4 * nt + 3]);
  }
  for (int c0 = 0; c0 < N; c0 += 16) {
    float v[16];
    tc_ld16(c.taddr + col0 + c0, v);
    tc_wait_ld();
#pragma unroll
    for (int j = 0; j < 16; ++j) rw[(32 * warp + lane) * N + c0 + j] = __float_as_uint(v[j]);
  }
  tc_cta_end(TMEM_COLS);
}
#endif  // GDN_TC_FACTS_TCGEN05

void check(const at::Tensor &A, const at::Tensor &B, const at::Tensor &seed, int64_t n, int64_t steps) {
  TORCH_CHECK(n == 16 || n == 32 || n == 64 || n == 128, "n is 16, 32, 64 or 128");
  TORCH_CHECK(steps >= 0 && steps <= 4, "0 .. 4 K16 steps");
  TORCH_CHECK(A.is_cuda() && A.is_contiguous() && A.scalar_type() == at::kBFloat16 && A.dim() == 4 && A.size(1) == steps &&
                  A.size(2) == M && A.size(3) == 16, "A is contiguous bf16 [cases][steps][64][16]");
  TORCH_CHECK(B.is_cuda() && B.is_contiguous() && B.scalar_type() == at::kBFloat16 && B.dim() == 4 && B.size(0) == A.size(0) &&
                  B.size(1) == steps && B.size(2) == 16 && B.size(3) == n, "B is contiguous bf16 [cases][steps][16][n]");
  TORCH_CHECK(seed.is_cuda() && seed.is_contiguous() && seed.scalar_type() == at::kFloat && seed.dim() == 3 &&
                  seed.size(0) == A.size(0) && seed.size(1) == M && seed.size(2) == n, "seed is contiguous fp32 [cases][64][n]");
}

at::Tensor mma_chain(const at::Tensor &A, const at::Tensor &B, const at::Tensor &seed, int64_t n, int64_t steps) {
  check(A, B, seed, n, steps);
  const c10::cuda::CUDAGuard guard(A.device());
  at::Tensor out = at::empty_like(seed);
  if (A.size(0) > 0)
    mma_chain_kernel<<<unsigned(A.size(0)), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint16_t *>(A.data_ptr()), reinterpret_cast<const uint16_t *>(B.data_ptr()),
        seed.data_ptr<float>(), out.data_ptr<float>(), int(n), int(steps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

bool has_tcgen05() { return GDN_TC_FACTS_TCGEN05 != 0; }

// (result [cases][64][n] through the fragment loads, raw tensor-memory image [cases][128 lanes][n]), int32 bits.
// `fresh` runs the first step with the accumulate predicate clear and stores no seed (measured for the report).
std::tuple<at::Tensor, at::Tensor> tc_run(const at::Tensor &A, const at::Tensor &B, const at::Tensor &seed, int64_t n,
                                            int64_t steps, int64_t form, bool fresh, int64_t col0) {
#if GDN_TC_FACTS_TCGEN05
  check(A, B, seed, n, steps);
  TORCH_CHECK(form >= 0 && form <= 2, "form is 0 (K/K), 1 (K/MN) or 2 (MN/K)");
  TORCH_CHECK(!(fresh && steps == 0), "a fresh chain has at least one step");
  TORCH_CHECK(col0 >= 0 && col0 % 32 == 0 && col0 + n <= TMEM_COLS, "the chain's columns lie inside the allocation");
  const c10::cuda::CUDAGuard guard(A.device());
  at::Tensor out = at::empty({A.size(0), M, n}, seed.options().dtype(at::kInt));
  at::Tensor raw = at::empty({A.size(0), 128, n}, seed.options().dtype(at::kInt));
  if (A.size(0) > 0) {
#define GDN_TC_LAUNCH(N)                                                                                              \
  case N:                                                                                                             \
    tc_chain_kernel<N><<<unsigned(A.size(0)), 128, SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(                    \
        reinterpret_cast<const uint16_t *>(A.data_ptr()), reinterpret_cast<const uint16_t *>(B.data_ptr()),            \
        seed.data_ptr<float>(), reinterpret_cast<uint32_t *>(out.data_ptr()), reinterpret_cast<uint32_t *>(raw.data_ptr()), \
        int(steps), int(form), int(fresh), int(col0));                                                                 \
    break;
    switch (n) {
      GDN_TC_LAUNCH(16)
      GDN_TC_LAUNCH(32)
      GDN_TC_LAUNCH(64)
      GDN_TC_LAUNCH(128)
    }
#undef GDN_TC_LAUNCH
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, raw};
#else
  TORCH_CHECK(false, "this build has no tcgen05 (compiled for a device before sm_100a)");
#endif
}

// ------------------------------------------------------------------------------------ packed RN narrowing
// core_sm100 narrows accumulator pairs with one cvt.rn.bf16x2.f32 where the recipe states two rn()
// (__float2bfloat16_rn): thread t takes the words [t * per, (t + 1) * per) as the high operand and their
// complements as the low one, so every fp32 bit pattern meets both halves; out[t] counts the halves that
// differ from the scalar narrowing (no atomics: the host sums the counts).
__global__ void packed_rn_kernel(int *out, int per) {
  const uint64_t t = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
  int bad = 0;
  for (int k = 0; k < per; ++k) {
    const uint32_t ux = uint32_t(t * per + k), uy = ~ux;
    const float x = __uint_as_float(ux), y = __uint_as_float(uy);
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(x), "f"(y));   // high half rn(x), low half rn(y)
    bad += (r >> 16) != uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(x)));
    bad += (r & 0xffffu) != uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(y)));
  }
  out[t] = bad;
}

int64_t packed_rn(int64_t device) {
  const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  constexpr int THREADS = 256, PER = 4096;
  constexpr int64_t WORKERS = (int64_t(1) << 32) / PER;
  at::Tensor out = at::empty({WORKERS}, at::TensorOptions().device(at::kCUDA, device).dtype(at::kInt));
  packed_rn_kernel<<<unsigned(WORKERS / THREADS), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(out.data_ptr<int>(), PER);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out.sum().item<int64_t>();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mma_chain", &mma_chain);
  m.def("tc_chain", &tc_run);
  m.def("has_tcgen05", &has_tcgen05);
  m.def("packed_rn", &packed_rn);
}
