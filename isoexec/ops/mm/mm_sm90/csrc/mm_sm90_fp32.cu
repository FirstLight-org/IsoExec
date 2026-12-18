// FP32 mm on sm90 with FP32 operands: the MoE router's route_score_fp32 (ops/moe/spec.ROUTER_DTYPE = "fp32",
// "never quantized"; runtimes/precision.pin_fp32_ieee pins the IEEE FP32 matmul policy on engine and trainer).
//
// The program, for every output element C[m, n] = sum_k A[m, k] * W[n, k]:
//   acc = +0.0f; for k = 0, 1, ..., K-1 (ascending): acc = fma.rn.f32(A[m, k], W[n, k], acc); C[m, n] = acc.
// One fused multiply-add per term (product exact, one RN rounding per step), FP32 operands as given (no TF32
// truncation, no bf16 split), no K split, no reduction across threads, written once. It is the reducer
// `fma32.f32` of alloy.primitives over the whole K axis (one segment, schedule_policy rule 3 with no
// registered cost: G = 1).
//
// The tile configuration (BM, BN, BK, TM, TN) and the grid decide only which thread owns which outputs and
// how operands are staged through shared memory; no element's arithmetic reads them. A K tail shorter than
// BK runs the same chain with a runtime trip count (never a padded zero term: fma(0, 0, -0) is +0).
// Built with the shared sm90 profile (--fmad=false --ftz=false); the chain uses __fmaf_rn explicitly.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>

namespace isoexec_mm_sm90_fp32 {

// Operand rows are staged by cp.async into shared memory as s[row][k] (row pitch BK + 4 floats: 16-byte
// aligned chunks, consecutive rows on different banks), STAGES K blocks in flight. Thread (ty, tx) owns rows
// ty + i * TY of A and tx + j * TX of W (i < TM, j < TN) and reads them four K positions at a time.
template <int BM, int BN, int BK, int TM, int TN, int STAGES, int LOOK>
struct Cfg {
  static constexpr int TX = BN / TN;
  static constexpr int TY = BM / TM;
  static constexpr int NT = TX * TY;
  static constexpr int LD = BK + 4;
  static constexpr int STAGE_FLOATS = (BM + BN) * LD;
  static constexpr int SMEM = STAGES * STAGE_FLOATS * 4;
  static constexpr int CH = BK / 4;                    // float4 chunks of one K block
  static constexpr int L = LOOK < CH ? LOOK : CH;       // chunks held in registers ahead of the FMAs
  static_assert(BM % TM == 0 && BN % TN == 0 && BK % 4 == 0 && STAGES >= 2 && LOOK >= 1, "tile");
  static_assert(NT >= 32 && NT <= 1024 && NT % 32 == 0, "threads");
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 16 bytes, `bytes` (0..16) of them read from global, the rest zero-filled.
__device__ __forceinline__ void cp16(float* dst, const float* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(bytes));
}

// 4 bytes, `bytes` (0 or 4) of them read from global.
__device__ __forceinline__ void cp4(float* dst, const float* src, int bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(bytes));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// Issue the copies of one K block [k0, k0 + BK) of `ROWS` operand rows starting at row0 into s[row][k].
// Rows past nrows and K positions past K are zero-filled (and never multiplied: compute stops at kmax).
template <int ROWS, int BK, int LD, int NT, bool VEC>
__device__ __forceinline__ void issue(float* s, const float* __restrict__ g, int64_t ld, int row0, int nrows,
                                      int k0, int K, int tid) {
  if constexpr (VEC) {
    constexpr int CH = ROWS * BK / 4, PER = (CH + NT - 1) / NT;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      const int v = tid + i * NT;
      if (CH % NT != 0 && v >= CH) break;
      const int row = v / (BK / 4), kq = (v % (BK / 4)) * 4;
      const int k = k0 + kq;
      const bool live = row0 + row < nrows && k < K;
      const int bytes = live ? 4 * min(4, K - k) : 0;
      const float* src = live ? g + static_cast<int64_t>(row0 + row) * ld + k : g;
      cp16(s + row * LD + kq, src, bytes);
    }
  } else {
    constexpr int CH = ROWS * BK, PER = (CH + NT - 1) / NT;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      const int v = tid + i * NT;
      if (CH % NT != 0 && v >= CH) break;
      const int row = v / BK, kq = v % BK;
      const int k = k0 + kq;
      const bool live = row0 + row < nrows && k < K;
      const float* src = live ? g + static_cast<int64_t>(row0 + row) * ld + k : g;
      cp4(s + row * LD + kq, src, live ? 4 : 0);
    }
  }
}

template <int BM, int BN, int BK, int TM, int TN, int STAGES, int LOOK, bool VEC>
__global__ void __launch_bounds__(Cfg<BM, BN, BK, TM, TN, STAGES, LOOK>::NT)
router_fp32_kernel(const float* __restrict__ A, const float* __restrict__ W, float* __restrict__ C, int M, int N,
                   int K, int64_t lda, int64_t ldw, int64_t ldc) {
  using G = Cfg<BM, BN, BK, TM, TN, STAGES, LOOK>;
  constexpr int NT = G::NT, TX = G::TX, TY = G::TY, LD = G::LD, CH = G::CH, L = G::L;
  extern __shared__ __align__(16) float smem[];

  const int tid = threadIdx.x;
  const int tx = tid % TX, ty = tid / TX;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int KT = (K + BK - 1) / BK;

  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;  // +0: the chain's seed

  auto stage_a = [&](int st) { return smem + st * G::STAGE_FLOATS; };
  auto stage_b = [&](int st) { return smem + st * G::STAGE_FLOATS + BM * LD; };

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < KT) {
      issue<BM, BK, LD, NT, VEC>(stage_a(st), A, lda, m0, M, st * BK, K, tid);
      issue<BN, BK, LD, NT, VEC>(stage_b(st), W, ldw, n0, N, st * BK, K, tid);
    }
    cp_commit();
  }

  for (int kt = 0; kt < KT; ++kt) {
    cp_wait<STAGES - 2>();
    __syncthreads();  // block kt is visible to every thread; every thread is done with block kt - 1
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) {
        const int st = nk % STAGES;
        issue<BM, BK, LD, NT, VEC>(stage_a(st), A, lda, m0, M, nk * BK, K, tid);
        issue<BN, BK, LD, NT, VEC>(stage_b(st), W, ldw, n0, N, nk * BK, K, tid);
      }
      cp_commit();
    }
    const float* sa = stage_a(kt % STAGES);
    const float* sb = stage_b(kt % STAGES);
    const int kmax = min(BK, K - kt * BK);
    if (kmax == BK) {
      // Chunk c (K positions 4c .. 4c+3 of this block) is read from shared memory L chunks before its FMAs.
      float4 ra[L][TM], rb[L][TN];
      auto fetch = [&](int slot, int c) {
#pragma unroll
        for (int i = 0; i < TM; ++i) ra[slot][i] = *reinterpret_cast<const float4*>(sa + (ty + i * TY) * LD + 4 * c);
#pragma unroll
        for (int j = 0; j < TN; ++j) rb[slot][j] = *reinterpret_cast<const float4*>(sb + (tx + j * TX) * LD + 4 * c);
      };
#pragma unroll
      for (int c = 0; c < L; ++c) fetch(c, c);
#pragma unroll
      for (int c = 0; c < CH; ++c) {
        const int slot = c % L;
        // K position 4c for every owned output, then 4c + 1, 4c + 2, 4c + 3: each output's chain stays in
        // ascending K; the TM x TN independent chains interleave.
#define ISOEXEC_FP32_STEP(F)                                                     \
  _Pragma("unroll") for (int i = 0; i < TM; ++i)                                 \
  _Pragma("unroll") for (int j = 0; j < TN; ++j)                                 \
      acc[i][j] = __fmaf_rn(ra[slot][i].F, rb[slot][j].F, acc[i][j]);
        ISOEXEC_FP32_STEP(x)
        ISOEXEC_FP32_STEP(y)
        ISOEXEC_FP32_STEP(z)
        ISOEXEC_FP32_STEP(w)
#undef ISOEXEC_FP32_STEP
        if (c + L < CH) fetch(slot, c + L);
      }
    } else {
      for (int k = 0; k < kmax; ++k) {  // the K tail: the same chain, its true trip count
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
          for (int j = 0; j < TN; ++j)
            acc[i][j] = __fmaf_rn(sa[(ty + i * TY) * LD + k], sb[(tx + j * TX) * LD + k], acc[i][j]);
      }
    }
  }
  cp_wait<0>();

#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int m = m0 + ty + i * TY;
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int n = n0 + tx + j * TX;
      if (n < N) C[static_cast<int64_t>(m) * ldc + n] = acc[i][j];
    }
  }
}

// The compiled configurations (speed only). X(BM, BN, BK, TM, TN, STAGES, LOOK)
#define ISOEXEC_MM_SM90_FP32_CONFIGS(X) \
  X(8, 16, 128, 1, 1, 4, 4)             \
  X(16, 16, 128, 1, 1, 4, 4)            \
  X(8, 32, 128, 1, 2, 4, 4)             \
  X(16, 32, 128, 1, 2, 4, 3)            \
  X(16, 32, 128, 2, 2, 4, 3)            \
  X(16, 64, 64, 2, 4, 4, 2)             \
  X(16, 64, 128, 1, 4, 4, 2)            \
  X(32, 64, 64, 2, 4, 4, 2)             \
  X(32, 128, 64, 2, 8, 3, 1)            \
  X(32, 32, 64, 2, 2, 4, 3)             \
  X(32, 32, 64, 2, 4, 4, 2)             \
  X(32, 64, 32, 2, 4, 4, 2)             \
  X(32, 64, 32, 4, 4, 4, 2)             \
  X(64, 64, 32, 4, 4, 4, 2)             \
  X(64, 64, 32, 8, 4, 3, 1)             \
  X(128, 64, 32, 8, 4, 3, 1)            \
  X(64, 128, 32, 8, 8, 3, 1)            \
  X(128, 128, 32, 8, 8, 3, 1)           \
  X(128, 128, 16, 8, 8, 4, 1)           \
  X(128, 256, 16, 8, 8, 3, 1)

struct Info {
  int bm, bn, bk, tm, tn, stages, look;
};

#define ISOEXEC_FP32_INFO(BM, BN, BK, TM, TN, ST, LK) Info{BM, BN, BK, TM, TN, ST, LK},
static const Info kInfo[] = {ISOEXEC_MM_SM90_FP32_CONFIGS(ISOEXEC_FP32_INFO)};
static constexpr int kNum = sizeof(kInfo) / sizeof(kInfo[0]);

template <int BM, int BN, int BK, int TM, int TN, int ST, int LK>
static void launch(bool vec, const float* a, const float* w, float* c, int M, int N, int K, int64_t lda,
                   int64_t ldw, int64_t ldc, cudaStream_t s) {
  using G = Cfg<BM, BN, BK, TM, TN, ST, LK>;
  static const bool attr = [] {
    cudaFuncSetAttribute(router_fp32_kernel<BM, BN, BK, TM, TN, ST, LK, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, G::SMEM);
    cudaFuncSetAttribute(router_fp32_kernel<BM, BN, BK, TM, TN, ST, LK, false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, G::SMEM);
    return true;
  }();
  (void)attr;
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM), block(G::NT);
  if (vec)
    router_fp32_kernel<BM, BN, BK, TM, TN, ST, LK, true><<<grid, block, G::SMEM, s>>>(a, w, c, M, N, K, lda, ldw, ldc);
  else
    router_fp32_kernel<BM, BN, BK, TM, TN, ST, LK, false><<<grid, block, G::SMEM, s>>>(a, w, c, M, N, K, lda, ldw, ldc);
}

using LaunchFn = void (*)(bool, const float*, const float*, float*, int, int, int, int64_t, int64_t, int64_t,
                          cudaStream_t);
#define ISOEXEC_FP32_FN(BM, BN, BK, TM, TN, ST, LK) &launch<BM, BN, BK, TM, TN, ST, LK>,
static const LaunchFn kFn[] = {ISOEXEC_MM_SM90_FP32_CONFIGS(ISOEXEC_FP32_FN)};

// out[M, N] = a[M, K] @ w[N, K]^T. a and w: fp32, unit stride along K. `cfg` indexes the table.
void run(torch::Tensor a, torch::Tensor w, torch::Tensor out, int64_t cfg) {
  TORCH_CHECK(cfg >= 0 && cfg < kNum, "fp32 router config out of range");
  TORCH_CHECK(a.scalar_type() == torch::kFloat32 && w.scalar_type() == torch::kFloat32 &&
                  out.scalar_type() == torch::kFloat32,
              "fp32 operands and output");
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2 && out.dim() == 2 && a.size(1) == w.size(1) &&
                  out.size(0) == a.size(0) && out.size(1) == w.size(0),
              "a[M, K], w[N, K], out[M, N]");
  TORCH_CHECK(a.stride(1) == 1 && w.stride(1) == 1 && out.stride(1) == 1, "unit inner strides");
  const int M = a.size(0), N = w.size(0), K = a.size(1);
  if (M == 0 || N == 0) return;
  TORCH_CHECK(K > 0, "K > 0");
  const bool vec = (K % 4 == 0) && (a.stride(0) % 4 == 0) && (w.stride(0) % 4 == 0) &&
                   (reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0) &&
                   (reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0);
  const at::cuda::CUDAGuard guard(a.device());
  kFn[cfg](vec, a.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(), M, N, K, a.stride(0), w.stride(0),
           out.stride(0), at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

pybind11::list configs() {
  pybind11::list l;
  for (int i = 0; i < kNum; ++i) l.append(pybind11::make_tuple(kInfo[i].bm, kInfo[i].bn, kInfo[i].bk, kInfo[i].tm, kInfo[i].tn, kInfo[i].stages, kInfo[i].look));
  return l;
}

}  // namespace isoexec_mm_sm90_fp32

// ============================================================================ the tensor-core router (x3)
#include "mm_sm90_fp32x3.cuh"

namespace isoexec_mm_sm90_fp32x3 {

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q) == cudaSuccess && p,
                "cuTensorMapEncodeTiled is unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }();
  return fn;
}

// ld: the row pitch in elements; bf16: the elements are BF16 (2 bytes), else FP32.
static CUtensorMap map2(const void* p, int rows, int K, int64_t ld, int box_k, int box_rows, CUtensorMapSwizzle sw,
                        bool bf16 = false) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cuuint64_t(K), cuuint64_t(rows)}, str[1] = {cuuint64_t(ld) * (bf16 ? 2 : 4)};
  cuuint32_t box[2] = {cuuint32_t(box_k), cuuint32_t(box_rows)}, es[2] = {1, 1};
  const CUresult r = encode_fn()(&m, bf16 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2,
                                 const_cast<void*>(p), dims, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", int(r));
  return m;
}

// AB: a is BF16 (the kernel widens it exactly and leaves out the steps whose A part is +0: the bits of the FP32-A
// kernel on a.float(), see mm_sm90_fp32x3.cuh "BF16 A").
template <int RW, int LW, int LC, int BN, int ST, bool AB>
static void launch(const void* a, int64_t lda, const float* w, int64_t ldw, float* c, int64_t ldc, float* ws, int* tk,
                   int M, int N, int K, cudaStream_t s) {
  using G = Cfg<RW, LW, LC, BN, ST, AB>;
  const CUtensorMap ta = map2(a, M, K, lda, AB ? 64 : 32, G::BM, CU_TENSOR_MAP_SWIZZLE_128B, AB);
  const CUtensorMap tw = map2(w, N, K, ldw, 64, BN, CU_TENSOR_MAP_SWIZZLE_NONE);
  static const bool attr = [] {
    cudaFuncSetAttribute(router_x3_kernel<RW, LW, LC, BN, ST, AB>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         G::SMEM);
    return true;
  }();
  (void)attr;
  dim3 grid(N / BN, (M + G::BM - 1) / G::BM, LC);
  router_x3_kernel<RW, LW, LC, BN, ST, AB><<<grid, G::NT, G::SMEM, s>>>(ta, tw, c, ldc, ws, tk, M, N, K);
}

// (RW, LW, LC, BN, STAGES): row warpgroups, lane warpgroups, lane CTAs, tile columns, pipeline stages.
#define ISOEXEC_MM_SM90_X3_CONFIGS(X) \
  X(1, 1, 8, 8, 4)                    \
  X(1, 1, 8, 16, 4)                   \
  X(1, 1, 8, 32, 4)                   \
  X(1, 2, 4, 8, 4)                    \
  X(1, 2, 4, 16, 4)                   \
  X(1, 1, 4, 16, 4)                   \
  X(1, 1, 4, 32, 4)                   \
  X(1, 2, 4, 32, 4)                   \
  X(1, 4, 2, 16, 4)                   \
  X(1, 2, 2, 32, 4)                   \
  X(1, 4, 1, 64, 4)                   \
  X(1, 2, 1, 64, 4)                   \
  X(1, 4, 2, 32, 4)                   \
  X(1, 2, 2, 64, 4)                   \
  X(1, 4, 1, 32, 4)                   \
  X(1, 1, 2, 64, 3)                   \
  X(1, 1, 8, 64, 3)                   \
  X(1, 4, 2, 64, 4)                   \
  X(1, 2, 2, 128, 2)                  \
  X(1, 1, 4, 128, 2)                  \
  X(2, 1, 2, 64, 3)                   \
  X(2, 1, 4, 64, 3)                   \
  X(2, 2, 2, 64, 2)

#define ISOEXEC_X3_INFO(RW, LW, LC, BN, ST) {RW, LW, LC, BN, ST},
static const int kInfo[][5] = {ISOEXEC_MM_SM90_X3_CONFIGS(ISOEXEC_X3_INFO)};
static constexpr int kNum = sizeof(kInfo) / sizeof(kInfo[0]);
using LaunchFn = void (*)(const void*, int64_t, const float*, int64_t, float*, int64_t, float*, int*, int, int, int,
                          cudaStream_t);
#define ISOEXEC_X3_FN(RW, LW, LC, BN, ST) &launch<RW, LW, LC, BN, ST, false>,
#define ISOEXEC_X3_FN_AB(RW, LW, LC, BN, ST) &launch<RW, LW, LC, BN, ST, true>,
static const LaunchFn kFn[] = {ISOEXEC_MM_SM90_X3_CONFIGS(ISOEXEC_X3_FN)};
static const LaunchFn kFnAB[] = {ISOEXEC_MM_SM90_X3_CONFIGS(ISOEXEC_X3_FN_AB)};

// out[M, N] = a[M, K] @ w[N, K]^T by the x3 program; a is FP32, or BF16 (its exact FP32 values, loaded as BF16).
// ws: >= LC * M * N fp32 (unused at LC = 1); tickets: >= the launch's output tiles of int32, zero on entry and left
// zero.
void run(torch::Tensor a, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor tickets, int64_t cfg) {
  TORCH_CHECK(cfg >= 0 && cfg < kNum, "x3 router config out of range");
  const bool ab = a.scalar_type() == torch::kBFloat16;
  TORCH_CHECK((ab || a.scalar_type() == torch::kFloat32) && w.scalar_type() == torch::kFloat32 &&
                  out.scalar_type() == torch::kFloat32 && ws.scalar_type() == torch::kFloat32 &&
                  tickets.scalar_type() == torch::kInt32,
              "fp32 (or bf16 a) operands, fp32 output and workspace; int32 tickets");
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2 && out.dim() == 2 && a.size(1) == w.size(1) &&
                  out.size(0) == a.size(0) && out.size(1) == w.size(0),
              "a[M, K], w[N, K], out[M, N]");
  const int M = a.size(0), N = w.size(0), K = a.size(1);
  const int lc = kInfo[cfg][2], bn = kInfo[cfg][3], bm = 64 * kInfo[cfg][0];
  TORCH_CHECK(K % 1024 == 0 && K > 0 && N % bn == 0, "x3 router: K % 1024 == 0 and N % BN == 0");
  TORCH_CHECK(a.stride(1) == 1 && w.stride(1) == 1 && out.stride(1) == 1 && a.stride(0) % (ab ? 8 : 4) == 0 &&
                  w.stride(0) % 4 == 0 && reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "x3 router: unit inner strides, 16-byte aligned rows");
  if (M == 0) return;
  const int64_t tiles = int64_t(N / bn) * ((M + bm - 1) / bm);
  TORCH_CHECK(lc == 1 || (ws.numel() >= int64_t(lc) * M * N && tickets.numel() >= tiles), "x3 router workspace");
  const at::cuda::CUDAGuard guard(a.device());
  (ab ? kFnAB : kFn)[cfg](a.data_ptr(), a.stride(0), w.data_ptr<float>(), w.stride(0), out.data_ptr<float>(),
                          out.stride(0), ws.data_ptr<float>(), tickets.data_ptr<int>(), M, N, K,
                          at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

pybind11::list configs() {
  pybind11::list l;
  for (int i = 0; i < kNum; ++i)
    l.append(pybind11::make_tuple(kInfo[i][0], kInfo[i][1], kInfo[i][2], kInfo[i][3], kInfo[i][4]));
  return l;
}

}  // namespace isoexec_mm_sm90_fp32x3

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &isoexec_mm_sm90_fp32::run, "fp32 mm, one ascending fma.rn.f32 chain per output");
  m.def("configs", &isoexec_mm_sm90_fp32::configs, "(BM, BN, BK, TM, TN) per config index");
  m.def("run_x3", &isoexec_mm_sm90_fp32x3::run, "fp32 mm on tensor cores: exact 3-way bf16 split, 8 lanes, tree");
  m.def("configs_x3", &isoexec_mm_sm90_fp32x3::configs, "(RW, LW, LC, BN, STAGES) per x3 config index");
}
