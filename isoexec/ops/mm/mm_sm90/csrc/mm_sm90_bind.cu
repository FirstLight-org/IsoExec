// Torch binding of the sm90 segment-tree GEMM: the configuration table, one launch entry point, and
// the combine kernel that evaluates the remaining tree levels of a split execution.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>

#include "mm_sm90_config.cuh"
#include "mm_sm90_table.cuh"

ISOEXEC_MM_SM90_ALL(ISOEXEC_MM_SM90_DECLARE)
ISOEXEC_MM_SM90_PUSH_ALL(ISOEXEC_MM_SM90_PUSH_DECLARE)

namespace isoexec_mm_sm90 {

struct Entry {
  ConfigInfo info;
  RunFn run;
  int (*stages)();
};

#define ISOEXEC_MM_SM90_ENTRY(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST) \
  Entry{ConfigInfo{#name, BM, BN, 64, CM, CN, ISOEXEC_MM_SM90_SN_##S, F32, LV, 0, SW}, &run_##name, &stages_##name},

static const Entry kTable[] = {ISOEXEC_MM_SM90_ALL(ISOEXEC_MM_SM90_ENTRY)};
static constexpr int kNumConfigs = sizeof(kTable) / sizeof(kTable[0]);

struct PushEntry {
  const char* name;
  RunFn run;
};
#define ISOEXEC_MM_SM90_PUSH_ENTRY(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST) PushEntry{#name, &run_push_##name},
static const PushEntry kPushTable[] = {ISOEXEC_MM_SM90_PUSH_ALL(ISOEXEC_MM_SM90_PUSH_ENTRY)};
static constexpr int kNumPush = sizeof(kPushTable) / sizeof(kPushTable[0]);

// ISOEXEC_MM_SM90_PDL (default on): launch with programmatic stream serialization, so the GEMM's prologue
// overlaps its predecessor's tail and a PDL-aware successor (the pik owner reduction) can be scheduled before
// the GEMM retires. Schedule only: every kernel schedule calls griddepcontrol.wait before its first global
// access (CUTLASS_ENABLE_GDC_FOR_SM90), so no operand is read or written early.
static bool pdl_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("ISOEXEC_MM_SM90_PDL");
    if (e == nullptr || *e == '\0') return true;
    const std::string v(e);
    return !(v == "0" || v == "false" || v == "no" || v == "off");
  }();
  return on;
}

static int device_sm_count() {
  int dev = 0, n = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  return n;
}

// ------------------------------------------------------------------------------------------ combine
// out[e] = tree over s of p[s][e]: the balanced adjacent-pair tree (pik.plan.combine_order), every add
// fp32, left operand the lower segment index; bf16 inputs widened exactly; one optional bf16 round.
template <int S, typename TIn, typename TOut>
__global__ void combine_kernel(const TIn* __restrict__ p, TOut* __restrict__ out, int64_t n, int64_t plane) {
  int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= n) return;
  float v[S];
#pragma unroll
  for (int s = 0; s < S; ++s) {
    if constexpr (std::is_same_v<TIn, float>) {
      v[s] = p[s * plane + e];
    } else {
      v[s] = __bfloat162float(p[s * plane + e]);
    }
  }
#pragma unroll
  for (int stride = 1; stride < S; stride *= 2) {
#pragma unroll
    for (int i = 0; i < S; i += 2 * stride) v[i] = __fadd_rn(v[i], v[i + stride]);
  }
  if constexpr (std::is_same_v<TOut, float>) {
    out[e] = v[0];
  } else {
    out[e] = __float2bfloat16_rn(v[0]);
  }
}

template <typename TIn, typename TOut>
static void launch_combine(const void* p, void* out, int S, int64_t n, int64_t plane, cudaStream_t st) {
  int threads = 256;
  int64_t blocks = (n + threads - 1) / threads;
  auto P = static_cast<const TIn*>(p);
  auto O = static_cast<TOut*>(out);
  switch (S) {
    case 1: combine_kernel<1><<<blocks, threads, 0, st>>>(P, O, n, plane); break;
    case 2: combine_kernel<2><<<blocks, threads, 0, st>>>(P, O, n, plane); break;
    case 4: combine_kernel<4><<<blocks, threads, 0, st>>>(P, O, n, plane); break;
    case 8: combine_kernel<8><<<blocks, threads, 0, st>>>(P, O, n, plane); break;
    default: TORCH_CHECK(false, "combine: S must be 1, 2, 4 or 8, not ", S);
  }
}

// Combine with the push epilogue: the rank-local top tree levels of a pair / split plan (the same adds as
// combine_kernel), then the node element routed exactly as the GEMM push epilogue routes it (mm_sm90_push.cuh):
// own rows to `out`, other rows to the owner's wire slot, after griddepcontrol.wait.
template <int S>
__global__ void combine_push_kernel(const float* __restrict__ p, float* __restrict__ out, int64_t M, int64_t N,
                                    int64_t plane, const __grid_constant__ PushArgs pa) {
  push_pdl_wait();
  // No early griddepcontrol.launch_dependents: an early trigger let the dependent (K2, or the next persistent
  // GEMM) occupy SMs while this grid still had blocks to place -- measured +8-18 us at TP2 M280. The dependent
  // launches when this grid exits.
  const unsigned long long call = __ldcg(pa.ctl);
  const int64_t base = int64_t(call % 3ull) * pa.gen1 + int64_t(pa.rank) * pa.slot;
  const int W = 1 << pa.log2_world;
  const int64_t n = M * N;
  for (int64_t e2 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2; e2 < n;
       e2 += int64_t(gridDim.x) * blockDim.x * 2) {
    float r[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float v[S];
#pragma unroll
      for (int s = 0; s < S; ++s) v[s] = p[s * plane + e2 + h];
#pragma unroll
      for (int stride = 1; stride < S; stride *= 2) {
#pragma unroll
        for (int i = 0; i < S; i += 2 * stride) v[i] = __fadd_rn(v[i], v[i + stride]);
      }
      r[h] = v[0];
    }
    const int64_t row = e2 / N, col = e2 % N;  // N % 2 == 0: a pair never straddles a row
    const int owner = int(row & (W - 1));
    const uint32_t u0 = push_desentinel(__float_as_uint(r[0])), u1 = push_desentinel(__float_as_uint(r[1]));
    if (pa.own_slot) {
      if (pa.oneshot || owner == pa.rank)
        push_st2(pa.recv[pa.rank] + base + (((pa.oneshot ? row : row >> pa.log2_world) * N + col) << 2), u0, u1);
    } else if (pa.oneshot || owner == pa.rank) {
      out[e2] = r[0];
      out[e2 + 1] = r[1];
    }
    if (pa.oneshot) {
      for (int p = 0; p < W; ++p)
        if (p != pa.rank) push_st2(pa.recv[p] + base + ((row * N + col) << 2), u0, u1);
    } else if (owner != pa.rank) {
      push_st2(pa.recv[owner] + base + (((row >> pa.log2_world) * N + col) << 2), u0, u1);
    }
  }
}

}  // namespace isoexec_mm_sm90

using namespace isoexec_mm_sm90;

static int64_t num_configs() { return kNumConfigs; }

static py::dict config_info(int64_t i) {
  TORCH_CHECK(i >= 0 && i < kNumConfigs, "config index out of range");
  auto const& e = kTable[i];
  py::dict d;
  d["name"] = e.info.name;
  d["block_m"] = e.info.block_m;
  d["block_n"] = e.info.block_n;
  d["block_k"] = e.info.block_k;
  d["cluster_m"] = e.info.cluster_m;
  d["cluster_n"] = e.info.cluster_n;
  d["schedule"] = e.info.schedule;
  d["out_fp32"] = e.info.out_fp32;
  d["levels"] = e.info.levels;
  d["swap"] = e.info.swap;
  d["stages"] = e.stages();
  return d;
}

// d is written in place. a: [M, >= L*kseg] bf16 with unit inner stride; w: [N, >= L*kseg] bf16 likewise;
// batch l reads columns [l*kseg_off, ...) where kseg_off = a_batch / b_batch elements.
static void run(int64_t cid, torch::Tensor const& a, torch::Tensor const& w, torch::Tensor& d, int64_t M,
                int64_t N, int64_t kseg, int64_t L, int64_t ldd, int64_t a_batch, int64_t b_batch, int64_t d_batch,
                int64_t seg_k_tiles, bool round_leaf, int64_t sm_count, int64_t swizzle, int64_t raster,
                int64_t a_rows) {
  TORCH_CHECK(cid >= 0 && cid < kNumConfigs, "config index out of range");
  TORCH_CHECK(a_rows == 0 || (a_rows >= M && a.size(0) >= a_rows), "a_rows: the token allocation's rows");
  auto const& e = kTable[cid];
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16, "bf16 operands only");
  TORCH_CHECK(d.scalar_type() == (e.info.out_fp32 ? at::kFloat : at::kBFloat16), "output dtype does not match ",
              e.info.name);
  TORCH_CHECK(a.stride(1) == 1 && w.stride(1) == 1, "unit inner stride required");
  const at::cuda::CUDAGuard guard(a.device());
  LaunchArgs la{a.data_ptr(), w.data_ptr(), d.data_ptr(), static_cast<int>(M), static_cast<int>(N),
                static_cast<int>(kseg), static_cast<int>(L), a.stride(0), w.stride(0), ldd, a_batch, b_batch,
                d_batch, static_cast<int>(seg_k_tiles), round_leaf ? 1 : 0,
                static_cast<int>(sm_count > 0 ? sm_count : device_sm_count()), static_cast<int>(swizzle),
                static_cast<int>(raster), at::cuda::getCurrentCUDAStream().stream(), pdl_enabled() ? 1 : 0};
  la.a_rows = static_cast<int>(a_rows);
  int rc = e.run(la);
  TORCH_CHECK(rc == 0, "mm_sm90 config ", e.info.name, " refused the launch (code ", rc, ") for M=", M, " N=", N,
              " kseg=", kseg, " L=", L);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void combine(torch::Tensor const& p, torch::Tensor& out, int64_t S, int64_t n, int64_t plane) {
  const at::cuda::CUDAGuard guard(p.device());
  auto st = at::cuda::getCurrentCUDAStream().stream();
  bool in_bf16 = p.scalar_type() == at::kBFloat16;
  bool out_bf16 = out.scalar_type() == at::kBFloat16;
  TORCH_CHECK(in_bf16 || p.scalar_type() == at::kFloat, "combine: fp32 or bf16 partials");
  TORCH_CHECK(out_bf16 || out.scalar_type() == at::kFloat, "combine: fp32 or bf16 out");
  if (n == 0) return;
  if (in_bf16 && out_bf16) launch_combine<__nv_bfloat16, __nv_bfloat16>(p.data_ptr(), out.data_ptr(), S, n, plane, st);
  else if (in_bf16) launch_combine<__nv_bfloat16, float>(p.data_ptr(), out.data_ptr(), S, n, plane, st);
  else if (out_bf16) launch_combine<float, __nv_bfloat16>(p.data_ptr(), out.data_ptr(), S, n, plane, st);
  else launch_combine<float, float>(p.data_ptr(), out.data_ptr(), S, n, plane, st);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static PushArgs make_push(std::vector<int64_t> const& recv, torch::Tensor const& ctl, int64_t gen1, int64_t slot,
                          int64_t rank, int64_t oneshot) {
  const int64_t W = int64_t(recv.size());
  TORCH_CHECK(W >= 2 && W <= kPushMaxWorld && (W & (W - 1)) == 0, "push: world must be a power of two in [2, 16]");
  TORCH_CHECK(rank >= 0 && rank < W, "push: rank");
  TORCH_CHECK(ctl.is_cuda() && ctl.element_size() == 8 && ctl.numel() >= 1, "push: ctl");
  PushArgs pa;
  std::memset(&pa, 0, sizeof(pa));
  for (int64_t r = 0; r < W; ++r) {
    TORCH_CHECK(recv[r] % 16 == 0, "push: receive areas must be 16-byte aligned");
    pa.recv[r] = reinterpret_cast<char*>(recv[r]);
  }
  pa.ctl = reinterpret_cast<const unsigned long long*>(ctl.data_ptr());
  pa.gen1 = gen1;
  pa.slot = slot;
  pa.rank = int(rank);
  int lw = 0;
  while ((1 << lw) < W) ++lw;
  pa.log2_world = lw;
  pa.oneshot = (oneshot & 1) ? 1 : 0;  // `oneshot` carries flags: bit 0 one-shot, bit 1 own rows to the own slot
  pa.own_slot = (oneshot & 2) ? 1 : 0;
  return pa;
}

static int64_t num_push() { return kNumPush; }
static std::string push_name(int64_t i) {
  TORCH_CHECK(i >= 0 && i < kNumPush, "push index out of range");
  return kPushTable[i].name;
}

// The onchip node plan of config `cid` (an index into the push table) with the push epilogue: own rows of the
// [M, N] fp32 node into d, other rows to their owners' wire slots (generation from ctl).
static void run_push(int64_t pid, torch::Tensor const& a, torch::Tensor const& w, torch::Tensor& d, int64_t M,
                     int64_t N, int64_t kseg, int64_t seg_k_tiles, int64_t sm_count, std::vector<int64_t> recv,
                     torch::Tensor const& ctl, int64_t gen1, int64_t slot, int64_t rank, int64_t oneshot) {
  TORCH_CHECK(pid >= 0 && pid < kNumPush, "push index out of range");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16, "bf16 operands only");
  TORCH_CHECK(d.scalar_type() == at::kFloat && d.is_contiguous() && d.numel() == M * N, "push: d is fp32 [M, N]");
  TORCH_CHECK(a.stride(1) == 1 && w.stride(1) == 1, "unit inner stride required");
  const at::cuda::CUDAGuard guard(a.device());
  const PushArgs pa = make_push(recv, ctl, gen1, slot, rank, oneshot);
  LaunchArgs la{a.data_ptr(), w.data_ptr(), d.data_ptr(), static_cast<int>(M), static_cast<int>(N),
                static_cast<int>(kseg), 1, a.stride(0), w.stride(0), N, kseg, kseg, M * N,
                static_cast<int>(seg_k_tiles), 0, static_cast<int>(sm_count > 0 ? sm_count : device_sm_count()), 1, 0,
                at::cuda::getCurrentCUDAStream().stream(), pdl_enabled() ? 1 : 0, &pa};
  const int rc = kPushTable[pid].run(la);
  TORCH_CHECK(rc == 0, "mm_sm90 push config ", kPushTable[pid].name, " refused the launch (code ", rc, ") for M=", M,
              " N=", N, " kseg=", kseg);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void combine_push(torch::Tensor const& p, torch::Tensor& out, int64_t S, int64_t M, int64_t N,
                         std::vector<int64_t> recv, torch::Tensor const& ctl, int64_t gen1, int64_t slot,
                         int64_t rank, int64_t oneshot) {
  TORCH_CHECK(p.scalar_type() == at::kFloat && out.scalar_type() == at::kFloat, "combine_push: fp32 in and out");
  TORCH_CHECK(out.is_contiguous() && out.numel() == M * N && N % 2 == 0, "combine_push: out fp32 [M, N], N even");
  const at::cuda::CUDAGuard guard(p.device());
  const PushArgs pa = make_push(recv, ctl, gen1, slot, rank, oneshot);
  auto st = at::cuda::getCurrentCUDAStream().stream();
  if (M * N == 0) return;
  const int threads = 256;
  const int64_t blocks = (M * N / 2 + threads - 1) / threads;
  auto P = static_cast<const float*>(p.data_ptr());
  auto O = static_cast<float*>(out.data_ptr());
  // PDL launch (as the GEMMs): its prologue overlaps the producing GEMM's tail; griddepcontrol.wait in the kernel
  // orders every access after that GEMM's completion.
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(static_cast<unsigned>(blocks));
  lc.blockDim = dim3(static_cast<unsigned>(threads));
  lc.dynamicSmemBytes = 0;
  lc.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl_enabled() ? 1 : 0;
  lc.attrs = attr;
  lc.numAttrs = 1;
  cudaError_t e;
  switch (S) {
    case 1: e = cudaLaunchKernelEx(&lc, combine_push_kernel<1>, P, O, M, N, M * N, pa); break;
    case 2: e = cudaLaunchKernelEx(&lc, combine_push_kernel<2>, P, O, M, N, M * N, pa); break;
    case 4: e = cudaLaunchKernelEx(&lc, combine_push_kernel<4>, P, O, M, N, M * N, pa); break;
    case 8: e = cudaLaunchKernelEx(&lc, combine_push_kernel<8>, P, O, M, N, M * N, pa); break;
    default: TORCH_CHECK(false, "combine_push: S must be 1, 2, 4 or 8, not ", S);
  }
  TORCH_CHECK(e == cudaSuccess, "combine_push launch: ", cudaGetErrorString(e));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("num_push", &num_push);
  m.def("push_name", &push_name);
  m.def("run_push", &run_push);
  m.def("combine_push", &combine_push);
  m.def("num_configs", &num_configs);
  m.def("config_info", &config_info);
  m.def("run", &run, py::arg("cid"), py::arg("a"), py::arg("w"), py::arg("d"), py::arg("M"), py::arg("N"),
        py::arg("kseg"), py::arg("L"), py::arg("ldd"), py::arg("a_batch"), py::arg("b_batch"), py::arg("d_batch"),
        py::arg("seg_k_tiles"), py::arg("round_leaf"), py::arg("sm_count"), py::arg("swizzle") = 1,
        py::arg("raster") = 0, py::arg("a_rows") = 0);
  m.def("combine", &combine);
  m.def("sm_count", &device_sm_count);
}
