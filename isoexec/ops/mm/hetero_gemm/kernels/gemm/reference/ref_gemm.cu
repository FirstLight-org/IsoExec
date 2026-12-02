// hetero_gemm_chain_v1 reference (RECIPE.md §1): the cross-architecture oracle.
//
//   C[M,N] = A[M,K] · B[N,K]^T, A and B BF16 K-major, one FP32 accumulator per output element.
//
// Each output's accumulator is updated by ceil(K/16) `mma.sync.aligned.m16n8k16` BF16 steps in
// ascending K; the first step reads C = +0 (the zero-seeded form A2-B proved equal to wgmma /
// tcgen05 with the accumulate flag clear); the last step's K16 slice is zero-padded at the high
// end when K % 16 != 0. One RNE rounding to BF16 (cvt.rn.bf16x2.f32) or the raw FP32 accumulator.
// No split of K of any kind, so a row's bits never depend on M, N or the tile.
//
// hetero_gemm_segtree_v1 (RECIPE.md §1.1), explicit S > 1: grid.z = S; CTA z runs the same chain over
// K range [z*K/S, (z+1)*K/S) from +0 and writes the raw FP32 segment result to a workspace [S, M, N];
// a second kernel evaluates the balanced adjacent-pair tree over z in LEVEL ORDER
// (hetero_segtree::reduce, gemm/segtree.cuh) and rounds once. S = 1 is the unchanged single-chain kernel.
//
// Deliberately simple: 64x64 CTA tile, 4 warps of 32x32, operands staged through shared memory
// with explicit zero fill for every out-of-range element. Runs on sm_80+ (built for sm_90a and
// sm_100a by kernels/gemm/api.py).
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "../segtree.cuh"

namespace {

constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

//: OUT 0: bf16 C; 1: fp32 C; 2: fp32 segment result to C + blockIdx.z * M * N (segment z = blockIdx.z).
//: The chain covers K range [kbase, kbase + seg_k) with kbase = blockIdx.z * seg_k (seg_k = K for S = 1).
template <int OUT>
__global__ __launch_bounds__(128) void ref_gemm_kernel(const uint16_t *__restrict__ A, const uint16_t *__restrict__ B,
                                                       void *__restrict__ C, int M, int N, int K, int seg_k) {
  constexpr bool F32OUT = OUT != 0;
  __shared__ __align__(16) uint16_t As[BM][BK + PAD];
  __shared__ __align__(16) uint16_t Bs[BN][BK + PAD];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;

  float acc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;   // +0 seed of the first K16 step

  const int kbase = blockIdx.z * seg_k;
  const int ksteps = (seg_k + 15) / 16;   // ceil(seg_k/16) updates, never more
  for (int kb = 0; kb < seg_k; kb += BK) {
    // stage A[m0:m0+64, kbase+kb:+32] and B[n0:n0+64, ...]; zero outside [0,M)x[kbase,kbase+seg_k) / [0,N)x...
    for (int i = tid; i < BM * BK; i += 128) {
      const int r = i / BK, c = i % BK;
      const int gm = m0 + r, gk = kb + c;
      As[r][c] = (gm < M && gk < seg_k) ? A[size_t(gm) * K + kbase + gk] : uint16_t(0);
      const int gn = n0 + r;
      Bs[r][c] = (gn < N && gk < seg_k) ? B[size_t(gn) * K + kbase + gk] : uint16_t(0);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      if ((kb + kk) / 16 < ksteps) {   // the K16 step exists (block-uniform)
        uint32_t af[2][4], bfr[4][2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = wm + i * 16 + g;
          af[i][0] = *reinterpret_cast<const uint32_t *>(&As[r][kk + 2 * t4]);
          af[i][1] = *reinterpret_cast<const uint32_t *>(&As[r + 8][kk + 2 * t4]);
          af[i][2] = *reinterpret_cast<const uint32_t *>(&As[r][kk + 8 + 2 * t4]);
          af[i][3] = *reinterpret_cast<const uint32_t *>(&As[r + 8][kk + 8 + 2 * t4]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int n = wn + j * 8 + g;
          bfr[j][0] = *reinterpret_cast<const uint32_t *>(&Bs[n][kk + 2 * t4]);
          bfr[j][1] = *reinterpret_cast<const uint32_t *>(&Bs[n][kk + 8 + 2 * t4]);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int j = 0; j < 4; ++j) mma16816(acc[i][j], af[i], bfr[j]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = m0 + wm + i * 16 + g + h * 8;
        const int c = n0 + wn + j * 8 + 2 * t4;
        if (r >= M) continue;
        const float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
        if constexpr (F32OUT) {
          float *o = static_cast<float *>(C) + size_t(blockIdx.z) * M * N + size_t(r) * N + c;
          if (c < N) o[0] = v0;
          if (c + 1 < N) o[1] = v1;
        } else {
          const uint32_t p = pack_bf16x2_rn(v0, v1);
          uint16_t *o = static_cast<uint16_t *>(C) + size_t(r) * N + c;
          if (c < N) o[0] = uint16_t(p & 0xffffu);
          if (c + 1 < N) o[1] = uint16_t(p >> 16);
        }
      }
}

//: Level-order tree over the S segment results ws[z][i] (z ascending), then bf16 RNE or raw fp32.
template <int S, bool F32OUT>
__global__ __launch_bounds__(256) void ref_combine_kernel(const float *__restrict__ ws, void *__restrict__ C,
                                                          int64_t MN) {
  const int64_t i = int64_t(blockIdx.x) * 256 + threadIdx.x;
  if (i >= MN) return;
  float v[S];
#pragma unroll
  for (int z = 0; z < S; ++z) v[z] = ws[z * MN + i];
  const float r = hetero_segtree::reduce<S>(v);
  if constexpr (F32OUT) {
    static_cast<float *>(C)[i] = r;
  } else {
    static_cast<uint16_t *>(C)[i] = uint16_t(pack_bf16x2_rn(r, 0.0f) & 0xffffu);
  }
}

template <int S>
void combine(const at::Tensor &ws, at::Tensor &out, cudaStream_t stream) {
  const int64_t MN = out.numel();
  const int blocks = int((MN + 255) / 256);
  if (out.scalar_type() == at::kFloat)
    ref_combine_kernel<S, true><<<blocks, 256, 0, stream>>>(ws.data_ptr<float>(), out.data_ptr(), MN);
  else
    ref_combine_kernel<S, false><<<blocks, 256, 0, stream>>>(ws.data_ptr<float>(), out.data_ptr(), MN);
}

void gemm(const at::Tensor &a, const at::Tensor &b, at::Tensor out, int64_t S) {
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2, "ref_gemm: 2-D");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16, "ref_gemm: bf16 in");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && out.is_contiguous(), "ref_gemm: contiguous");
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K && out.size(0) == M && out.size(1) == N, "ref_gemm: shapes");
  TORCH_CHECK(K > 0 && K % 8 == 0, "ref_gemm: K % 8 == 0");
  TORCH_CHECK(S == 1 || S == 2 || S == 4 || S == 8 || S == 16 || S == 32, "ref_gemm: S power of two <= 32");
  TORCH_CHECK(S == 1 || K % (16 * S) == 0, "ref_gemm: K % (16 S) == 0 for S > 1");
  TORCH_CHECK(out.scalar_type() == at::kFloat || out.scalar_type() == at::kBFloat16, "ref_gemm: bf16 or fp32 out");
  const c10::cuda::CUDAGuard guard(a.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  if (M == 0 || N == 0) return;
  const auto *A = reinterpret_cast<const uint16_t *>(a.data_ptr());
  const auto *B = reinterpret_cast<const uint16_t *>(b.data_ptr());
  if (S == 1) {
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    if (out.scalar_type() == at::kFloat)
      ref_gemm_kernel<1><<<grid, 128, 0, stream>>>(A, B, out.data_ptr(), int(M), int(N), int(K), int(K));
    else
      ref_gemm_kernel<0><<<grid, 128, 0, stream>>>(A, B, out.data_ptr(), int(M), int(N), int(K), int(K));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  at::Tensor ws = at::empty({S, M, N}, a.options().dtype(at::kFloat));
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, unsigned(S));
  ref_gemm_kernel<2><<<grid, 128, 0, stream>>>(A, B, ws.data_ptr(), int(M), int(N), int(K), int(K / S));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  switch (S) {
  case 2: combine<2>(ws, out, stream); break;
  case 4: combine<4>(ws, out, stream); break;
  case 8: combine<8>(ws, out, stream); break;
  case 16: combine<16>(ws, out, stream); break;
  default: combine<32>(ws, out, stream); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { 
  m.def("gemm", &gemm, "hetero_gemm_chain_v1 / segtree_v1 reference (mma.sync K16 chains + level-order tree)",
        py::arg("a"), py::arg("b"), py::arg("out"), py::arg("S") = 1);
}
