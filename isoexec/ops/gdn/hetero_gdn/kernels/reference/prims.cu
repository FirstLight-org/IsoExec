// SPDX-License-Identifier: Apache-2.0
// Primitives of the LITERAL reference of the heterogeneous class's GDN recipes (hetero_gdn/reference.py).
//
// The reference states the recipe as a Python program over these primitives, one output element at a time.
// Nothing here is a kernel of the fast path and nothing here chooses an order: each primitive is one scalar
// operation with an explicit rounding (round-to-nearest, no FTZ, no contraction), or one tensor-core chain
// for ONE output element:
//
//   dot      acc = seed;  for s in 0 .. nsteps-1:  acc = K16(acc, a[16 s .. 16 s + 15], b[16 s .. 16 s + 15])
//            K16 is one mma.sync.aligned.m16n8k16 (bf16 x bf16 -> fp32 accumulate) whose A operand holds the
//            sixteen `a` elements in row 0, whose B operand holds the sixteen `b` elements in column 0, whose
//            accumulator holds `acc` at (0, 0), and where every other element of A, B and C is +0; the result
//            is the accumulator's element (0, 0). Elements at or past `nvalid` of both vectors are read as +0.
//   ew_*     elementwise fp32 scalar operations (IEEE add / sub / mul / fma / div, rsqrt_rn; libdevice expf and
//            log1pf; the fast divide __fdividef the convolution's SiLU uses), and the fp32 -> bf16 narrowing.
//
//   sweep    one scalar function of the recipes on ALL 2^32 fp32 bit patterns (or all 2^32 patterns paired
//            with a second operand derived from the pattern), reduced to 4096 order-independent 64-bit sums:
//            the fingerprint the other device's host compares (hetero_gdn/battery.py::scalar_sweeps).
//
// One thread per element (one warp per element for `dot`). Slow on purpose.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>

namespace gdn_hetero_ref {
namespace {

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Fragment layouts of m16n8k16 (g = lane / 4, t = lane % 4):
//   a[0] = A[g][2t..2t+1], a[1] = A[g+8][2t..], a[2] = A[g][2t+8..], a[3] = A[g+8][2t+8..]
//   b[0] = B[2t..2t+1][g], b[1] = B[2t+8..2t+9][g]
//   d[0] = D[g][2t], d[1] = D[g][2t+1], d[2] = D[g+8][2t], d[3] = D[g+8][2t+1]
// Row 0 of A, column 0 of B and D[0][0] all live in the lanes with g == 0; D[0][0] is lane 0's d[0].
__global__ void dot_kernel(const uint16_t *__restrict__ A, const uint16_t *__restrict__ B, int64_t K,
                           const int *__restrict__ ia, const int *__restrict__ ib,
                           const float *__restrict__ seed, const int *__restrict__ nsteps,
                           const int *__restrict__ nvalid, float *__restrict__ out, int64_t P) {
  const int64_t p = int64_t(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
  if (p >= P) return;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint16_t *a = A + int64_t(ia[p]) * K, *b = B + int64_t(ib[p]) * K;
  const int steps = nsteps[p], valid = nvalid[p];
  float d[4] = {(lane == 0 && seed != nullptr) ? seed[p] : 0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < steps; ++s) {
    uint32_t fa[4] = {0u, 0u, 0u, 0u}, fb[2] = {0u, 0u};
    if (g == 0) {
      const int k0 = 16 * s + 2 * t;
      uint16_t e[4][2];   // [0] = a low half, [1] = a high half, [2] = b low half, [3] = b high half
      #pragma unroll
      for (int half = 0; half < 2; ++half)
        #pragma unroll
        for (int x = 0; x < 2; ++x) {
          const int k = k0 + 8 * half + x;
          e[half][x] = k < valid ? a[k] : uint16_t(0);
          e[2 + half][x] = k < valid ? b[k] : uint16_t(0);
        }
      fa[0] = uint32_t(e[0][0]) | (uint32_t(e[0][1]) << 16);
      fa[2] = uint32_t(e[1][0]) | (uint32_t(e[1][1]) << 16);
      fb[0] = uint32_t(e[2][0]) | (uint32_t(e[2][1]) << 16);
      fb[1] = uint32_t(e[3][0]) | (uint32_t(e[3][1]) << 16);
    }
    mma16816(d, fa, fb);
  }
  if (lane == 0) out[p] = d[0];
}

enum Op : int { ADD, SUB, MUL, FMA, DIV, FDIVIDEF, RSQRT, EXP, LOG1P };

template <int OP>
__global__ void ew_kernel(const float *__restrict__ x, const float *__restrict__ y, const float *__restrict__ z,
                          float *__restrict__ out, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float r;
  if constexpr (OP == ADD) r = __fadd_rn(x[i], y[i]);
  else if constexpr (OP == SUB) r = __fsub_rn(x[i], y[i]);
  else if constexpr (OP == MUL) r = __fmul_rn(x[i], y[i]);
  else if constexpr (OP == FMA) r = __fmaf_rn(x[i], y[i], z[i]);
  else if constexpr (OP == DIV) r = __fdiv_rn(x[i], y[i]);
  else if constexpr (OP == FDIVIDEF) r = __fdividef(x[i], y[i]);
  else if constexpr (OP == RSQRT) r = __frsqrt_rn(x[i]);
  else if constexpr (OP == EXP) r = expf(x[i]);
  else r = log1pf(x[i]);
  out[i] = r;
}

__global__ void rn_kernel(const float *__restrict__ x, uint16_t *__restrict__ out, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __bfloat16_as_ushort(__float2bfloat16_rn(x[i]));
}

// ---------------------------------------------------------------------------------------- exhaustive sweeps
enum Fn : int { F_EXP, F_LOG1P, F_RSQRT, F_SOFTPLUS, F_SIGMOID, F_SILU, F_RCP, F_FDIVIDEF_PAIR, F_COUNT };

__device__ __forceinline__ uint64_t mix64(uint64_t z) {   // splitmix64's finalizer
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// The second operand of the pair sweep: a pattern derived from the first by an integer hash.
__device__ __forceinline__ uint32_t pair_of(uint32_t i) { return uint32_t(mix64(0xD1B54A32D192ED03ull ^ i) >> 32); }

template <int FN>
__device__ __forceinline__ float fn_eval(uint32_t i) {
  const float x = __uint_as_float(i);
  if constexpr (FN == F_EXP) return expf(x);
  else if constexpr (FN == F_LOG1P) return log1pf(x);
  else if constexpr (FN == F_RSQRT) return __frsqrt_rn(x);
  else if constexpr (FN == F_SOFTPLUS) return x <= 20.0f ? log1pf(expf(x)) : x;           // recipe.cuh::gate
  else if constexpr (FN == F_SIGMOID) return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));    // recipe.cuh::gate
  else if constexpr (FN == F_SILU) return __fdividef(x, __fadd_rn(1.f, expf(-x)));          // conv/common.cuh::silu
  else if constexpr (FN == F_RCP) return __fdividef(1.0f, x);
  else return __fdividef(x, __uint_as_float(pair_of(i)));
}

// Thread t of block b covers patterns [(b * 256 + t) << 12, +4096); block sum b = patterns [b << 20, +2^20).
// Every NaN result is hashed as its exact bit pattern: payloads are part of the comparison.
template <int FN>
__global__ void sweep_kernel(uint64_t *__restrict__ sums) {
  const uint32_t base = (uint32_t(blockIdx.x) * 256u + threadIdx.x) << 12;
  uint64_t s = 0;
  for (uint32_t r = 0; r < 4096u; ++r) {
    const uint32_t i = base + r;
    s += mix64((uint64_t(i) << 32) | __float_as_uint(fn_eval<FN>(i)));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
  __shared__ uint64_t part[8];
  if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t tot = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += part[w];
    sums[blockIdx.x] = tot;
  }
}

template <int FN>
void launch_sweep(at::Tensor &sums) {
  sweep_kernel<FN><<<4096, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<uint64_t *>(sums.data_ptr<int64_t>()));
  C10_CUDA_CHECK(cudaGetLastError());
}

void check_f32(const at::Tensor &t, const char *name, int64_t n) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous() && t.numel() == n,
              "gdn_hetero_ref: ", name, " must be a contiguous CUDA fp32 tensor of ", n, " elements");
}

template <int OP>
void launch_ew(const at::Tensor &x, const at::Tensor *y, const at::Tensor *z, at::Tensor &out) {
  const int64_t n = x.numel();
  if (n == 0) return;
  ew_kernel<OP><<<unsigned((n + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(), y ? y->data_ptr<float>() : nullptr, z ? z->data_ptr<float>() : nullptr,
      out.data_ptr<float>(), n);
  C10_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

at::Tensor dot(at::Tensor A, at::Tensor B, at::Tensor ia, at::Tensor ib, c10::optional<at::Tensor> seed,
               at::Tensor nsteps, at::Tensor nvalid) {
  TORCH_CHECK(A.is_cuda() && A.scalar_type() == at::kBFloat16 && A.dim() == 2 && A.is_contiguous(),
              "gdn_hetero_ref.dot: A must be a contiguous CUDA bf16 [RA, K]");
  TORCH_CHECK(B.is_cuda() && B.scalar_type() == at::kBFloat16 && B.dim() == 2 && B.is_contiguous() &&
              B.size(1) == A.size(1), "gdn_hetero_ref.dot: B must be a contiguous CUDA bf16 [RB, K]");
  const int64_t K = A.size(1), P = ia.numel();
  TORCH_CHECK(K % 16 == 0, "gdn_hetero_ref.dot: K must be whole k16 steps");
  for (const at::Tensor *t : {&ia, &ib, &nsteps, &nvalid})
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kInt && t->is_contiguous() && t->numel() == P,
                "gdn_hetero_ref.dot: ia / ib / nsteps / nvalid must be contiguous CUDA int32 [P]");
  if (seed.has_value()) check_f32(*seed, "seed", P);
  at::Tensor out = at::empty({P}, A.options().dtype(at::kFloat));
  if (P == 0) return out;
  TORCH_CHECK(ia.min().item<int>() >= 0 && ia.max().item<int>() < A.size(0) && ib.min().item<int>() >= 0 &&
              ib.max().item<int>() < B.size(0), "gdn_hetero_ref.dot: a row index is out of range");
  TORCH_CHECK(nsteps.min().item<int>() >= 0 && nsteps.max().item<int>() * 16 <= K && nvalid.min().item<int>() >= 0,
              "gdn_hetero_ref.dot: nsteps / nvalid out of range");
  constexpr int WARPS = 4;
  dot_kernel<<<unsigned((P + WARPS - 1) / WARPS), 32 * WARPS, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint16_t *>(A.data_ptr<at::BFloat16>()),
      reinterpret_cast<const uint16_t *>(B.data_ptr<at::BFloat16>()), K, ia.data_ptr<int>(), ib.data_ptr<int>(),
      seed.has_value() ? seed->data_ptr<float>() : nullptr, nsteps.data_ptr<int>(), nvalid.data_ptr<int>(),
      out.data_ptr<float>(), P);
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

at::Tensor ew(const std::string &op, at::Tensor x, c10::optional<at::Tensor> y, c10::optional<at::Tensor> z) {
  const int64_t n = x.numel();
  check_f32(x, "x", n);
  const bool binary = op == "add" || op == "sub" || op == "mul" || op == "div" || op == "fdividef" || op == "fma";
  TORCH_CHECK(binary == y.has_value() && (op == "fma") == z.has_value(), "gdn_hetero_ref.ew: wrong arity for ", op);
  if (y.has_value()) check_f32(*y, "y", n);
  if (z.has_value()) check_f32(*z, "z", n);
  at::Tensor out = at::empty_like(x);
  const at::Tensor *yp = y.has_value() ? &*y : nullptr, *zp = z.has_value() ? &*z : nullptr;
  if (op == "add") launch_ew<ADD>(x, yp, zp, out);
  else if (op == "sub") launch_ew<SUB>(x, yp, zp, out);
  else if (op == "mul") launch_ew<MUL>(x, yp, zp, out);
  else if (op == "fma") launch_ew<FMA>(x, yp, zp, out);
  else if (op == "div") launch_ew<DIV>(x, yp, zp, out);
  else if (op == "fdividef") launch_ew<FDIVIDEF>(x, yp, zp, out);
  else if (op == "rsqrt") launch_ew<RSQRT>(x, yp, zp, out);
  else if (op == "exp") launch_ew<EXP>(x, yp, zp, out);
  else if (op == "log1p") launch_ew<LOG1P>(x, yp, zp, out);
  else TORCH_CHECK(false, "gdn_hetero_ref.ew: unknown op ", op);
  return out;
}

at::Tensor rn(at::Tensor x) {
  const int64_t n = x.numel();
  check_f32(x, "x", n);
  at::Tensor out = at::empty_like(x, x.options().dtype(at::kBFloat16));
  if (n == 0) return out;
  rn_kernel<<<unsigned((n + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(), reinterpret_cast<uint16_t *>(out.data_ptr<at::BFloat16>()), n);
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

// 4096 sums (int64 bit patterns of the unsigned sums), one per 2^20 consecutive bit patterns.
at::Tensor sweep(const std::string &fn, at::Tensor like) {
  TORCH_CHECK(like.is_cuda(), "gdn_hetero_ref.sweep: pass any CUDA tensor to name the device");
  at::Tensor sums = at::empty({4096}, like.options().dtype(at::kLong));
  if (fn == "exp") launch_sweep<F_EXP>(sums);
  else if (fn == "log1p") launch_sweep<F_LOG1P>(sums);
  else if (fn == "rsqrt") launch_sweep<F_RSQRT>(sums);
  else if (fn == "softplus") launch_sweep<F_SOFTPLUS>(sums);
  else if (fn == "sigmoid") launch_sweep<F_SIGMOID>(sums);
  else if (fn == "silu") launch_sweep<F_SILU>(sums);
  else if (fn == "rcp") launch_sweep<F_RCP>(sums);
  else if (fn == "fdividef_pair") launch_sweep<F_FDIVIDEF_PAIR>(sums);
  else TORCH_CHECK(false, "gdn_hetero_ref.sweep: unknown function ", fn);
  return sums;
}

}  // namespace gdn_hetero_ref

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py = pybind11;
  m.def("dot", &gdn_hetero_ref::dot, py::arg("A"), py::arg("B"), py::arg("ia"), py::arg("ib"), py::arg("seed"),
        py::arg("nsteps"), py::arg("nvalid"));
  m.def("ew", &gdn_hetero_ref::ew, py::arg("op"), py::arg("x"), py::arg("y") = c10::optional<at::Tensor>(),
        py::arg("z") = c10::optional<at::Tensor>());
  m.def("rn", &gdn_hetero_ref::rn);
  m.def("sweep", &gdn_hetero_ref::sweep);
}
