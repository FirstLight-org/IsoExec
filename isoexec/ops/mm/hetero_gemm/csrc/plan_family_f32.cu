// IsoExec-owned FP32-node builds of two tiles of the vendored SM90 family kernel (csrc/mm_sm90, SOURCES.json
// there). The family's table carries its pingpong 128x128 tiles with a bf16 root only; a row-parallel rank of the
// heterogeneous class emits an FP32 node. The vendored Gemm<> template is used unchanged -- ElementD = float is
// the only difference from the family's pp_128x128 / pp_128x128_c2 -- so the program is the same single ascending
// FP32 K16 chain, stored unrounded. Ownership only (plans.py kind f<id>); the plan battery compares every one
// with the literal reference and the B200 oracle runs through them.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <string>

#include "mm_sm90/mm_sm90_config.cuh"

namespace {
using namespace isoexec_mm_sm90;
using KPP = cutlass::gemm::KernelTmaWarpSpecializedPingpong;
using EPP = cutlass::epilogue::TmaWarpSpecialized;
using Tile0 = Gemm<128, 128, 2, 1, KPP, EPP, float, 0>;  // pp_128x128_c2, FP32 node
using Tile1 = Gemm<128, 128, 1, 1, KPP, EPP, float, 0>;  // pp_128x128, FP32 node
constexpr int kTiles = 2;
const char* const kNames[kTiles] = {"pp_128x128_c2_f32", "pp_128x128_f32"};
}  // namespace

static int64_t num_tiles() { return kTiles; }

static std::string tile_name(int64_t id) {
  TORCH_CHECK(id >= 0 && id < kTiles, "tile index out of range");
  return kNames[id];
}

// d [M, N] fp32 is written in place: one chain over the whole K (batch count 1, one segment, no leaf rounding),
// launched as the vendored binding launches the family's S = 1 chain (PDL on, the device's SM count).
static void run(int64_t id, torch::Tensor const& a, torch::Tensor const& w, torch::Tensor& d, int64_t M, int64_t N,
                int64_t K, int64_t swizzle, int64_t raster) {
  TORCH_CHECK(id >= 0 && id < kTiles, "tile index out of range");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16, "bf16 operands only");
  TORCH_CHECK(d.scalar_type() == at::kFloat, "FP32 node output only");
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2 && d.dim() == 2 && a.size(0) == M && w.size(0) == N && a.size(1) >= K &&
                  w.size(1) >= K && d.size(0) == M && d.size(1) == N,
              "shape mismatch");
  TORCH_CHECK(a.stride(1) == 1 && w.stride(1) == 1 && d.is_contiguous(), "unit inner stride, contiguous output");
  const at::cuda::CUDAGuard guard(a.device());
  int dev = 0, sms = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  LaunchArgs la{a.data_ptr(), w.data_ptr(), d.data_ptr(), static_cast<int>(M), static_cast<int>(N),
                static_cast<int>(K), 1, a.stride(0), w.stride(0), N, K, K, M * N, 0, 0, sms,
                static_cast<int>(swizzle), static_cast<int>(raster), at::cuda::getCurrentCUDAStream().stream(), 1};
  int rc = id == 0 ? Tile0::run(la) : Tile1::run(la);
  TORCH_CHECK(rc == 0, "family FP32 tile ", kNames[id], " refused the launch (code ", rc, ") for M=", M, " N=", N,
              " K=", K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("num_tiles", &num_tiles);
  m.def("tile_name", &tile_name);
  m.def("run", &run);
}
