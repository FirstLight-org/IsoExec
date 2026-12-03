// IsoExec-owned launch plans of hetero_gemm_segtree_v1 on sm_100a: host side (tensor maps, workspace, dispatch).
// The kernel and what it may and may not change are stated in plan_sm100.cuh. The caller names the launch
// (tile width, CTA pairing, K atoms per stage, raster group, split count, grid); nothing here is a heuristic.
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "plan_sm100_cfg.cuh"

namespace hetero_gemm_sm100_plan {
namespace {

PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void *ptr = nullptr;
    cudaDriverEntryPointQueryResult status{};
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &status) ==
                        cudaSuccess && ptr,
                "hetero sm100 plan: cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}

//: rank-2 map: dims {inner, outer}, element stride {outer}, box {box_inner, box_rows}. Host cache of encoded maps
//: (a map is a pure function of its arguments). Bounded; cleared when full.
struct MapKey {
  uint64_t v[7];
  bool operator==(const MapKey &o) const { return std::memcmp(v, o.v, sizeof v) == 0; }
};
struct MapKeyHash {
  size_t operator()(const MapKey &k) const {
    uint64_t h = 1469598103934665603ull;
    for (uint64_t x : k.v) h = (h ^ x) * 1099511628211ull;
    return size_t(h);
  }
};

CUtensorMap make_map(const void *base, uint64_t inner, uint64_t outer, uint64_t outer_stride, uint32_t box_rows,
                     uint32_t box_inner = 64u, bool f32 = false, CUtensorMapSwizzle swz = CU_TENSOR_MAP_SWIZZLE_128B) {
  static std::unordered_map<MapKey, CUtensorMap, MapKeyHash> cache;
  static std::mutex mu;
  const MapKey key{{uint64_t(reinterpret_cast<uintptr_t>(base)), inner, outer, outer_stride,
                    (uint64_t(box_rows) << 32) | box_inner, uint64_t(f32), uint64_t(swz)}};
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end())
      return it->second;
  }
  CUtensorMap map{};
  const uint64_t es_bytes = f32 ? 4u : 2u;
  const uint64_t dims[2] = {inner, outer};
  const uint64_t strides[1] = {outer_stride * es_bytes};
  const uint32_t box[2] = {box_inner, box_rows};
  const uint32_t es[2] = {1, 1};
  // FLOAT_OOB_FILL_NONE: out-of-bounds elements are delivered as zeros (the K-tail padding).
  CUresult rc = encode_fn()(&map, f32 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
                            const_cast<void *>(base), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(rc == CUDA_SUCCESS, "hetero sm100 plan: tensor map rejected (", int(rc), ")");
  std::lock_guard<std::mutex> lock(mu);
  if (cache.size() >= 8192)
    cache.clear();
  cache.emplace(key, map);
  return map;
}

int sm_count(int device) {
  static int counts[64] = {0};
  if (!counts[device])
    cudaDeviceGetAttribute(&counts[device], cudaDevAttrMultiProcessorCount, device);
  return counts[device];
}

//: One arrival counter per 128-row x BN output tile, per device; zero between launches (the last CTA of a tile
//: re-arms it). Launches that use it are stream-ordered (one GEMM at a time per device).
int *tile_counters(const at::Tensor &like, int64_t tiles) {
  static at::Tensor bufs[64];
  const int dev = like.get_device();
  if (!bufs[dev].defined() || bufs[dev].numel() < tiles)
    bufs[dev] = at::zeros({std::max<int64_t>(tiles, 1 << 16)}, like.options().dtype(at::kInt));
  return bufs[dev].data_ptr<int>();
}

struct Table {
  std::vector<Config> all;
  Table() {
    for (auto get : {&configs_c1, &configs_c1k, &configs_c2, &configs_c1s}) {
      int n = 0;
      const Config *c = get(n);
      all.insert(all.end(), c, c + n);
    }
  }
  const Config *find(int bn, int cl, int ka, int ar) const {
    for (const auto &c : all)
      if (c.bn == bn && c.cl == cl && c.ka == ka && c.ar == ar)
        return &c;
    return nullptr;
  }
};

const Table &table() {
  static Table t;
  return t;
}

//: Why (bn, cl, ka, S, splits) cannot run; "" if it can (shape-independent part of the launch contract).
std::string cannot(int64_t bn, int64_t cl, int64_t ka, int64_t S, int64_t splits, int64_t ar) {
  if (!table().find(int(bn), int(cl), int(ka), int(ar)))
    return "configuration not compiled";
  if (S < 1 || S > 16 || (S & (S - 1)))
    return "S must be a power of two <= 16";
  if (splits < 1 || S % splits || (splits & (splits - 1)))
    return "splits must be a power of two dividing S";
  const int64_t spc = S / splits;
  if (spc * bn + (bn % 32 ? 16 : 0) > 512)
    return "segments per item x tile width exceed the 512 TMEM columns";
  return "";
}

//: a [M, K] bf16 (row pitch a.stride(0)), b [N, K] bf16, out [M, N] bf16 or fp32 (row pitch out.stride(0)).
//: S segments (hetero_gemm_segtree_v1; 1 = hetero_gemm_chain_v1); a work item owns S / splits adjacent segments.
//: grid 0: min(items x CL, SMs). Returns {grid, stages-independent items}.
std::vector<int64_t> run(const at::Tensor &a, const at::Tensor &b, at::Tensor &out, int64_t bn, int64_t cl,
                         int64_t ka, int64_t group, int64_t S, int64_t splits, int64_t grid_override, bool pdl,
                         int64_t ar) {
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  if (M == 0 || N == 0)
    return {0, 0};
  const Config *cfg = table().find(int(bn), int(cl), int(ka), int(ar));
  TORCH_CHECK(cfg, "hetero sm100 plan: configuration bn=", bn, " cl=", cl, " ka=", ka, " ar=", ar, " is not compiled");
  TORCH_CHECK(ar == int64_t(kBM) || M <= ar, "hetero sm100 plan: short-A stages (ar=", ar, ") need M <= ar");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2 && b.size(1) == K && out.size(0) == M &&
                  out.size(1) == N,
              "hetero sm100 plan: shapes");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16 &&
                  (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat),
              "hetero sm100 plan: bf16 operands, bf16 or fp32 out");
  TORCH_CHECK(K > 0 && K % 8 == 0, "hetero sm100 plan: K % 8 == 0");
  TORCH_CHECK(S >= 1 && S <= 16 && (S & (S - 1)) == 0, "hetero sm100 plan: S power of two <= 16");
  TORCH_CHECK(S == 1 || K % (16 * S) == 0, "hetero sm100 plan: segments need K % (16 S) == 0");
  TORCH_CHECK(splits >= 1 && S % splits == 0 && (splits & (splits - 1)) == 0, "hetero sm100 plan: splits | S");
  const int64_t spc = S / splits;
  TORCH_CHECK(spc * bn + (bn % 32 ? 16 : 0) <= 512, "hetero sm100 plan: spc x tile width exceeds TMEM");
  TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1 && out.stride(1) == 1, "hetero sm100 plan: unit inner stride");
  TORCH_CHECK(a.stride(0) % 8 == 0 && b.stride(0) % 8 == 0, "hetero sm100 plan: 16-byte row pitch");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0) &&
                  (reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 == 0),
              "hetero sm100 plan: 16-byte aligned operands");
  const bool f32out = out.scalar_type() == at::kFloat;
  const int dev = a.get_device();
  const c10::cuda::CUDAGuard guard(a.device());
  auto stream = at::cuda::getCurrentCUDAStream(dev);
  const uint32_t a_rows = (cl == 1 && M < int64_t(kBM)) ? uint32_t((M + 7) / 8 * 8) : kBM;
  const CUtensorMap am = make_map(a.data_ptr(), K, M, a.stride(0), a_rows);
  const CUtensorMap bm = make_map(b.data_ptr(), K, N, b.stride(0), uint32_t(bn / cl));
  Problem p{};
  p.M = uint32_t(M);
  p.N = uint32_t(N);
  p.seg_k = uint32_t(K / S);   // S = 1: K (any K % 8 == 0, high-end K16 tail zero-filled by the TMA)
  p.atoms = uint32_t((p.seg_k + kAtomK - 1) / kAtomK);
  p.k16 = uint32_t((p.seg_k + kUmmaK - 1) / kUmmaK);
  p.spc = uint32_t(spc);
  p.lspc = uint32_t(hetero_segtree::ilog2(int(spc)));
  p.splits = uint32_t(splits);
  p.lsplits = uint32_t(hetero_segtree::ilog2(int(splits)));
  const int64_t span = spc * bn, over = bn % 32 ? 16 : 0;
  p.gens = (span <= 256 && 2 * span + over <= 512) ? 2u : 1u;
  uint32_t cols = 32;
  while (cols < uint32_t(p.gens * span + over)) cols *= 2;
  p.tmem_cols = cols;
  p.m_tiles = uint32_t((M + kBM * cl - 1) / (kBM * cl));
  p.n_tiles = uint32_t((N + bn - 1) / bn);
  p.ldc = uint64_t(out.stride(0));
  p.out = out.data_ptr();
  p.f32out = f32out ? 1u : 0u;
  p.a_rows = a_rows;
  p.group = uint32_t(group > 0 ? group : (p.m_tiles >= 32 ? 16 : 8));
  at::Tensor ws;
  if (splits > 1) {
    p.ldw = uint32_t(p.n_tiles * bn);
    p.ws_split = uint64_t(p.m_tiles) * kBM * cl * p.ldw;
    ws = at::empty({int64_t(splits * p.ws_split) + 32}, a.options().dtype(at::kFloat));   // +32: last-slice over-read
    p.ws = ws.data_ptr<float>();
    p.counters = tile_counters(a, int64_t(p.m_tiles) * cl * p.n_tiles);
  }
  const uint64_t es = f32out ? 4u : 2u;
  p.vec_store = ((reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0 && (p.ldc * es) % 16 == 0) ? 1u : 0u;
  CUtensorMap cmap{};
  if (f32out) {
    p.tma_store = (p.ldc % 4 == 0) ? 1u : 0u;
    if (p.tma_store)
      cmap = make_map(out.data_ptr(), N, M, p.ldc, 32, 32, true, CU_TENSOR_MAP_SWIZZLE_128B);
  } else {
    p.tma_store = (p.ldc % 8 == 0) ? 1u : 0u;
    if (p.tma_store)
      cmap = make_map(out.data_ptr(), N, M, p.ldc, 32, 32, false, CU_TENSOR_MAP_SWIZZLE_64B);
  }
  const int64_t items = int64_t(p.m_tiles) * p.n_tiles * splits;
  int grid = int(std::min<int64_t>(items * cl, grid_override > 0 ? grid_override : sm_count(dev)));
  grid -= grid % int(cl);
  TORCH_CHECK(grid >= int(cl), "hetero sm100 plan: empty grid");
  cfg->fn(p, am, bm, cmap, grid, stream.stream(), pdl);
  return {grid, items};
}

std::vector<std::vector<int64_t>> configs() {
  std::vector<std::vector<int64_t>> out;
  for (const auto &c : table().all) out.push_back({c.bn, c.cl, c.ka, c.ar});
  return out;
}

}  // namespace
}  // namespace hetero_gemm_sm100_plan

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace h = hetero_gemm_sm100_plan;
  m.def("run", &h::run, "owned sm_100a launch plan of hetero_gemm_segtree_v1; returns [grid, items]", py::arg("a"),
        py::arg("b"), py::arg("out"), py::arg("bn"), py::arg("cl"), py::arg("ka"), py::arg("group"), py::arg("S"),
        py::arg("splits"), py::arg("grid") = 0, py::arg("pdl") = true, py::arg("ar") = 128);
  m.def("cannot", &h::cannot, py::arg("bn"), py::arg("cl"), py::arg("ka"), py::arg("S"), py::arg("splits"),
        py::arg("ar") = 128);
  m.def("configs", &h::configs);
  m.def("sm_count", [](int dev) { return h::sm_count(dev); });
}
