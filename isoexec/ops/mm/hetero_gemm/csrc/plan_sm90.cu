// IsoExec-owned launch plans for hetero_gemm_segtree_v1 on sm90 (Hopper side of the heterogeneous class).
//
// Ownership only. Upstream's binding (kernels/gemm/sm90/binding.cu) holds at most two tree levels per launch, so
// an 8-segment tree (a row-parallel weight at d_max = 8 on one rank) is run as 2-8 K splits into an FP32
// workspace [splits][M][N] plus a combine launch -- at prefill M that workspace round trip is the cost. The
// plans here instantiate the SAME vendored template with three parked levels: one persistent launch evaluates
// the S <= 8 chains and their tree on chip and writes the root (bf16: the one rounding; fp32: raw).
// Nothing numerical is stated in this file: segment length, level count and operands are passed to the vendored
// mainloop exactly as upstream's binding passes them.
#include <cstdint>
#include <string>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
HETERO_SM90_DECLARE(20)
HETERO_SM90_DECLARE(21)
HETERO_SM90_DECLARE(22)
HETERO_SM90_DECLARE(23)

namespace {

struct Plan {
  int id;
  const char *name;
  int acc;   // FP32 accumulators per consumer thread (sizes the park slot, as upstream's table does)
  cutlass::Status (*bf16)(const RunArgs &);
  cutlass::Status (*f32)(const RunArgs &);
  size_t (*ws_bf16)(const RunArgs &);
  size_t (*ws_f32)(const RunArgs &);
  int (*grid)(const RunArgs &);
};
#define PLAN(I, NAME, ACC) {I, NAME, ACC, run_cfg##I##_bf16, run_cfg##I##_f32, ws_cfg##I##_bf16, ws_cfg##I##_f32, grid_cfg##I}
const Plan kPlans[] = {
    PLAN(20, "coop 128x256x64 c1x2 park3", 128),
    PLAN(21, "coop 128x128x64 c1x2 park3", 64),
    PLAN(22, "pingpong 64x128x64 c1x1 park3", 64),
    PLAN(23, "pingpong 64x64x64 c1x1 park3", 32),
};
#undef PLAN
constexpr int kNumPlans = int(sizeof(kPlans) / sizeof(kPlans[0]));
constexpr int kMaxLevels = 3;
constexpr int kBlockK16 = 4;   // K16 steps per pipeline stage (BK = 64) in every plan

int sm_count(int device) {
  static int counts[64] = {0};
  if (!counts[device]) cudaDeviceGetAttribute(&counts[device], cudaDevAttrMultiProcessorCount, device);
  return counts[device];
}

int ilog2(int64_t n) { return n <= 1 ? 0 : 1 + ilog2(n >> 1); }

const Plan *find(int64_t id) {
  for (int i = 0; i < kNumPlans; ++i)
    if (kPlans[i].id == id) return &kPlans[i];
  return nullptr;
}

//: Why plan `id` cannot run S segments of this K in one launch; "" if it can.
std::string cannot(int64_t id, int64_t K, int64_t S) {
  if (!find(id)) return "unknown plan";
  if (S < 2 || S > (1 << kMaxLevels) || (S & (S - 1))) return "S must be 2, 4 or 8";
  if (K % (16 * S)) return "K % (16 S) != 0";
  if ((K / S / 16) % kBlockK16) return "parked segments need K/S % 64 == 0";
  return "";
}

//: a [M,K] bf16, b [N,K] bf16, out [M,N] bf16 (root rounded once) or fp32 (raw root); S segments, one launch.
void run(const at::Tensor &a, const at::Tensor &b, at::Tensor out, int64_t id, int64_t S, int64_t swizzle,
         int64_t raster) {
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2, "hetero plan: 2-D");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16, "hetero plan: bf16 operands");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat, "hetero plan: bf16/fp32 out");
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K && out.size(0) == M && out.size(1) == N, "hetero plan: shapes");
  TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1 && out.stride(1) == 1, "hetero plan: unit inner stride");
  TORCH_CHECK(a.stride(0) % 8 == 0 && b.stride(0) % 8 == 0, "hetero plan: 16-byte operand row pitch");
  const bool f32 = out.scalar_type() == at::kFloat;
  TORCH_CHECK(out.stride(0) % (f32 ? 4 : 8) == 0, "hetero plan: 16-byte output row pitch");
  const std::string why = cannot(id, K, S);
  TORCH_CHECK(why.empty(), "hetero plan ", id, ": ", why);
  if (M == 0 || N == 0) return;
  const Plan &p = *find(id);
  const c10::cuda::CUDAGuard guard(a.device());
  RunArgs r{};
  r.a = a.data_ptr();
  r.b = b.data_ptr();
  r.d = out.data_ptr();
  r.M = int(M);
  r.N = int(N);
  r.K = int(K);
  r.lda = a.stride(0);
  r.ldb = b.stride(0);
  r.ldd = out.stride(0);
  r.sm_count = sm_count(a.device().index());
  r.swizzle = swizzle > 0 ? int(swizzle) : 1;
  r.raster = int(raster);
  r.stream = at::cuda::getCurrentCUDAStream();
  r.seg_k16 = int(K / S / 16);
  r.lspc = ilog2(S);
  // one slot per persistent CTA, reused by every tile it runs (upstream's sizing)
  r.park_slots = p.grid(r);
  at::Tensor park = at::empty({int64_t(r.park_slots) * r.lspc * 2 * cutlass::NumThreadsPerWarpGroup * p.acc},
                              a.options().dtype(at::kFloat));
  r.park = park.data_ptr<float>();
  const size_t ws = f32 ? p.ws_f32(r) : p.ws_bf16(r);
  at::Tensor wst;
  if (ws) {
    wst = at::empty({int64_t(ws)}, a.options().dtype(at::kByte));
    r.workspace = wst.data_ptr();
  }
  const cutlass::Status st = f32 ? p.f32(r) : p.bf16(r);
  TORCH_CHECK(st == cutlass::Status::kSuccess, "hetero plan ", p.name, " failed: ", cutlass::cutlassGetStatusString(st));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<int64_t> plan_ids() {
  std::vector<int64_t> ids;
  for (int i = 0; i < kNumPlans; ++i) ids.push_back(kPlans[i].id);
  return ids;
}

std::string plan_name(int64_t id) {
  const Plan *p = find(id);
  TORCH_CHECK(p, "plan id");
  return p->name;
}

}  // namespace
}  // namespace hetero_gemm_sm90

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &hetero_gemm_sm90::run, "one-launch hetero_gemm_segtree_v1 (S = 2, 4, 8) on an owned launch plan",
        py::arg("a"), py::arg("b"), py::arg("out"), py::arg("plan"), py::arg("S"), py::arg("swizzle") = 1,
        py::arg("raster") = 0);
  m.def("cannot", &hetero_gemm_sm90::cannot);
  m.def("plan_ids", &hetero_gemm_sm90::plan_ids);
  m.def("plan_name", &hetero_gemm_sm90::plan_name);
}
