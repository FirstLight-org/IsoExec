// SPDX-License-Identifier: Apache-2.0
// attention.gate of the heterogeneous op class (sigmoid output gate), ONE source for sm_90a and sm_100a.
// Per element, bf16 operands widened exactly, fp32, round-to-nearest-even:
//   sg  = div.rn(1, add.rn(1, expf(-g)))        libdevice expf of the pinned toolkit
//   out = rn_bf16( mul.rn(x, sg) )
// Every rounding point is an explicit intrinsic (the build also passes --fmad=false --ftz=false). No
// architecture intrinsic, no approximate divide. Grid / block shape is execution and never enters the
// arithmetic: an element's value depends on (x, g) alone.
// Backward (trainer; not part of the twin recipe):
//   dx = rn_bf16( mul.rn(dy, sg) )
//   dg = rn_bf16( mul.rn(mul.rn(dy, x), mul.rn(sg, sub.rn(1, sg))) )
//
// Launch (execution only). The Blackwell build (sm_100a: __CUDA_ARCH_LIST__ names the build's single -gencode
// family in the host and the device pass) launches the forward kernels as programmatic dependents: a CTA may
// become resident while the stream's previous kernel still runs, and its first instruction waits for that
// kernel's completion and the visibility of its writes (griddepcontrol.wait), then lets the next kernel launch.
// The sm_90a build compiles none of it.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ >= 1000
#define GATE_PDL 1
#include <c10/cuda/CUDAException.h>
#else
#define GATE_PDL 0
#endif

namespace hetero_gate {
namespace {

#if GATE_PDL
__device__ __forceinline__ void pdl_begin() {  // the previous grid's writes are visible from here on
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
#endif

template <class... Params, class... Args>
void launch_fwd(void (*kernel)(Params...), dim3 blocks, int threads, cudaStream_t stream, Args... args) {
#if GATE_PDL
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = blocks;
  cfg.blockDim = dim3(threads);
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
#else
  kernel<<<blocks, threads, 0, stream>>>(args...);
#endif
}

__device__ __forceinline__ float lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

__device__ __forceinline__ float sigmoid_rn(float g) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)));
}

__device__ __forceinline__ uint32_t pack_rn(float a, float b) {
  __nv_bfloat162 r = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t *>(&r);
}

__device__ __forceinline__ uint32_t gate_pair(uint32_t xw, uint32_t gw) {
  return pack_rn(__fmul_rn(lo(xw), sigmoid_rn(lo(gw))), __fmul_rn(hi(xw), sigmoid_rn(hi(gw))));
}

// rows x cols8 groups of 8 bf16; row r's group c of an operand is at r * ld8 + c. Output contiguous.
__global__ void gate_rows_vec8(const uint4 *__restrict__ x8, const uint4 *__restrict__ g8, uint4 *__restrict__ o8,
                               int64_t rows, int64_t cols8, int64_t ldx8, int64_t ldg8) {
#if GATE_PDL
  pdl_begin();
#endif
  const int64_t n8 = rows * cols8;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += stride) {
    const int64_t r = i / cols8, c = i - r * cols8;
    const uint4 x = __ldg(x8 + r * ldx8 + c), g = __ldg(g8 + r * ldg8 + c);
    uint4 o;
    o.x = gate_pair(x.x, g.x);
    o.y = gate_pair(x.y, g.y);
    o.z = gate_pair(x.z, g.z);
    o.w = gate_pair(x.w, g.w);
    o8[i] = o;
  }
}

__global__ void gate_scalar(const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ g,
                            __nv_bfloat16 *__restrict__ out, int64_t n) {
#if GATE_PDL
  pdl_begin();
#endif
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
    out[i] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(x[i]), sigmoid_rn(__bfloat162float(g[i]))));
}

// The same per-element program on a 2-D grid (launch plan rows_2d): row = blockIdx.y, so no 64-bit division,
// and EPT = 2, 4 or 8 elements per thread (one 4-, 8- or 16-byte load of each operand). Few elements per thread
// keep a small call's latency short: each element's divide is its own branch region, so a thread's elements run
// one after another. Output contiguous [rows, cols].
template <int EPT>
__global__ void gate_rows_2d(const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ g,
                             __nv_bfloat16 *__restrict__ out, int64_t cols, int64_t ldx, int64_t ldg) {
#if GATE_PDL
  pdl_begin();
#endif
  const int64_t row = blockIdx.y, c = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * EPT;
  if (c >= cols)
    return;
  const __nv_bfloat16 *xr = x + row * ldx + c, *gr = g + row * ldg + c;
  __nv_bfloat16 *orow = out + row * cols + c;
  if constexpr (EPT == 8) {
    const uint4 a = __ldg(reinterpret_cast<const uint4 *>(xr)), b = __ldg(reinterpret_cast<const uint4 *>(gr));
    *reinterpret_cast<uint4 *>(orow) =
        make_uint4(gate_pair(a.x, b.x), gate_pair(a.y, b.y), gate_pair(a.z, b.z), gate_pair(a.w, b.w));
  } else if constexpr (EPT == 4) {
    const uint2 a = __ldg(reinterpret_cast<const uint2 *>(xr)), b = __ldg(reinterpret_cast<const uint2 *>(gr));
    *reinterpret_cast<uint2 *>(orow) = make_uint2(gate_pair(a.x, b.x), gate_pair(a.y, b.y));
  } else {
    *reinterpret_cast<uint32_t *>(orow) = gate_pair(__ldg(reinterpret_cast<const uint32_t *>(xr)),
                                                   __ldg(reinterpret_cast<const uint32_t *>(gr)));
  }
}

__device__ __forceinline__ void bwd_one(float dy, float x, float g, float &dx, float &dg) {
  const float sg = sigmoid_rn(g);
  dx = __fmul_rn(dy, sg);
  dg = __fmul_rn(__fmul_rn(dy, x), __fmul_rn(sg, __fsub_rn(1.0f, sg)));
}

__device__ __forceinline__ void bwd_pair(uint32_t dyw, uint32_t xw, uint32_t gw, uint32_t &dxw, uint32_t &dgw) {
  float a0, b0, a1, b1;
  bwd_one(lo(dyw), lo(xw), lo(gw), a0, b0);
  bwd_one(hi(dyw), hi(xw), hi(gw), a1, b1);
  dxw = pack_rn(a0, a1);
  dgw = pack_rn(b0, b1);
}

__global__ void gate_bwd_rows_vec8(const uint4 *__restrict__ dy8, const uint4 *__restrict__ x8,
                                   const uint4 *__restrict__ g8, uint4 *__restrict__ dx8, uint4 *__restrict__ dg8,
                                   int64_t rows, int64_t cols8, int64_t ldy8, int64_t ldx8, int64_t ldg8) {
  const int64_t n8 = rows * cols8;
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += stride) {
    const int64_t r = i / cols8, c = i - r * cols8;
    const uint4 d = __ldg(dy8 + r * ldy8 + c), x = __ldg(x8 + r * ldx8 + c), g = __ldg(g8 + r * ldg8 + c);
    uint4 ox, og;
    bwd_pair(d.x, x.x, g.x, ox.x, og.x);
    bwd_pair(d.y, x.y, g.y, ox.y, og.y);
    bwd_pair(d.z, x.z, g.z, ox.z, og.z);
    bwd_pair(d.w, x.w, g.w, ox.w, og.w);
    dx8[i] = ox;
    dg8[i] = og;
  }
}

__global__ void gate_bwd_scalar(const __nv_bfloat16 *__restrict__ dy, const __nv_bfloat16 *__restrict__ x,
                                const __nv_bfloat16 *__restrict__ g, __nv_bfloat16 *__restrict__ dx,
                                __nv_bfloat16 *__restrict__ dg, int64_t n) {
  const int64_t stride = int64_t(blockDim.x) * gridDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    float a, b;
    bwd_one(__bfloat162float(dy[i]), __bfloat162float(x[i]), __bfloat162float(g[i]), a, b);
    dx[i] = __float2bfloat16_rn(a);
    dg[i] = __float2bfloat16_rn(b);
  }
}

constexpr int kThreads = 256;
constexpr int64_t kMaxBlocks = 2048;  // execution only: the grid-stride loop covers the rest

bool aligned16(const void *p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

int blocks_for(int64_t n) {
  const int64_t b = (n + kThreads - 1) / kThreads;
  return int(b < kMaxBlocks ? b : kMaxBlocks);
}

// EXECUTION PLAN rows_2d (gate_rows_2d): rows <= 65535 (grid y); 2 elements per thread up to kRows2dEpt2Max
// elements in all, 4 up to kRows2dEpt4Max, 8 above. Measured on Blackwell only, so the Blackwell build alone takes
// it (`blackwell` is the build's GATE_PDL); the sm_90a build keeps the 1-D kernel.
// The EPT tiers keep the grid to one wave of a 148-SM B200 (148 x 2048 threads, 606k elements at EPT 2,
// 1.21M at EPT 4): more elements per thread only once fewer would need a second wave.
constexpr int64_t kRows2dEpt2Max = int64_t(9) << 16, kRows2dEpt4Max = int64_t(9) << 17;
bool rows_2d(int64_t rows, bool blackwell) { return blackwell && rows <= 65535; }

} // namespace

// false: the operands are not 16-byte vectorisable (the caller compacts and uses the scalar launch).
bool launch_gate_rows(const __nv_bfloat16 *x, const __nv_bfloat16 *g, __nv_bfloat16 *out, int64_t rows,
                      int64_t cols, int64_t ldx, int64_t ldg, cudaStream_t stream) {
  if (cols % 8 != 0 || ldx % 8 != 0 || ldg % 8 != 0 || !aligned16(x) || !aligned16(g) || !aligned16(out))
    return false;
  if (rows <= 0 || cols <= 0)
    return true;
  if (rows_2d(rows, GATE_PDL)) {
    const int64_t n = rows * cols;
    const int ept = n <= kRows2dEpt2Max ? 2 : n <= kRows2dEpt4Max ? 4 : 8;
    const dim3 grid(static_cast<unsigned>((cols / ept + kThreads - 1) / kThreads), static_cast<unsigned>(rows));
    if (ept == 2)
      launch_fwd(gate_rows_2d<2>, grid, kThreads, stream, x, g, out, cols, ldx, ldg);
    else if (ept == 4)
      launch_fwd(gate_rows_2d<4>, grid, kThreads, stream, x, g, out, cols, ldx, ldg);
    else
      launch_fwd(gate_rows_2d<8>, grid, kThreads, stream, x, g, out, cols, ldx, ldg);
    return true;
  }
  launch_fwd(gate_rows_vec8, blocks_for(rows * (cols / 8)), kThreads, stream, reinterpret_cast<const uint4 *>(x),
             reinterpret_cast<const uint4 *>(g), reinterpret_cast<uint4 *>(out), rows, cols / 8, ldx / 8, ldg / 8);
  return true;
}

void launch_gate(const __nv_bfloat16 *x, const __nv_bfloat16 *g, __nv_bfloat16 *out, int64_t n,
                 cudaStream_t stream) {
  if (n > 0)
    launch_fwd(gate_scalar, blocks_for(n), kThreads, stream, x, g, out, n);
}

bool launch_gate_bwd_rows(const __nv_bfloat16 *dy, const __nv_bfloat16 *x, const __nv_bfloat16 *g,
                          __nv_bfloat16 *dx, __nv_bfloat16 *dg, int64_t rows, int64_t cols, int64_t ldy,
                          int64_t ldx, int64_t ldg, cudaStream_t stream) {
  if (cols % 8 != 0 || ldy % 8 != 0 || ldx % 8 != 0 || ldg % 8 != 0 || !aligned16(dy) || !aligned16(x) ||
      !aligned16(g) || !aligned16(dx) || !aligned16(dg))
    return false;
  if (rows <= 0 || cols <= 0)
    return true;
  gate_bwd_rows_vec8<<<blocks_for(rows * (cols / 8)), kThreads, 0, stream>>>(
      reinterpret_cast<const uint4 *>(dy), reinterpret_cast<const uint4 *>(x), reinterpret_cast<const uint4 *>(g),
      reinterpret_cast<uint4 *>(dx), reinterpret_cast<uint4 *>(dg), rows, cols / 8, ldy / 8, ldx / 8, ldg / 8);
  return true;
}

void launch_gate_bwd(const __nv_bfloat16 *dy, const __nv_bfloat16 *x, const __nv_bfloat16 *g, __nv_bfloat16 *dx,
                     __nv_bfloat16 *dg, int64_t n, cudaStream_t stream) {
  if (n > 0)
    gate_bwd_scalar<<<blocks_for(n), kThreads, 0, stream>>>(dy, x, g, dx, dg, n);
}

} // namespace hetero_gate
