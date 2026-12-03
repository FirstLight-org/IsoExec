// SPDX-License-Identifier: Apache-2.0
//
// Host side of the light tcgen05 launch (lite_sm100.cuh): the compiled (BN, CL, KA, AR, SPLIT, BUDGET) table, checks,
// tensor maps and the launch. Ownership only: every configuration runs the recipe's program.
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

#include "lite_sm100.cuh"

namespace hetero_gemm_sm100_plan {
namespace lite {
namespace {

PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void *ptr = nullptr;
    cudaDriverEntryPointQueryResult status{};
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &status) ==
                        cudaSuccess && ptr,
                "hetero sm100 lite: cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}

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
  TORCH_CHECK(rc == CUDA_SUCCESS, "hetero sm100 lite: tensor map rejected (", int(rc), ")");
  std::lock_guard<std::mutex> lock(mu);
  if (cache.size() >= 8192)
    cache.clear();
  cache.emplace(key, map);
  return map;
}

// (BN, CL, KA, AR, SPLIT, BUDGET_KB). BUDGET 110: two CTAs of this kernel share an SM; 200: one, beside a neighbour of
// <= ~20 KB (the row combine). CL = 2: cta_group::2 pairs (each SM receives half of the weight tile).
const std::vector<Config> &table() {
  static const std::vector<Config> t = {
      // one CTA per (tile, segment group), two per SM
      HETERO_LITE_CFG(64, 1, 1, 128, 1, 110),  HETERO_LITE_CFG(96, 1, 1, 128, 1, 110),
      HETERO_LITE_CFG(128, 1, 1, 128, 1, 110), HETERO_LITE_CFG(144, 1, 1, 128, 1, 110),
      HETERO_LITE_CFG(160, 1, 1, 128, 1, 110), HETERO_LITE_CFG(192, 1, 1, 128, 1, 110),
      HETERO_LITE_CFG(256, 1, 1, 128, 1, 110), HETERO_LITE_CFG(64, 1, 1, 64, 1, 110),
      HETERO_LITE_CFG(128, 1, 1, 64, 1, 110),
      HETERO_LITE_CFG(64, 1, 1, 128, 2, 110),  HETERO_LITE_CFG(128, 1, 1, 128, 2, 110),
      HETERO_LITE_CFG(64, 1, 1, 64, 2, 110),   HETERO_LITE_CFG(128, 1, 1, 64, 2, 110),
      HETERO_LITE_CFG(64, 1, 1, 128, 4, 110),  HETERO_LITE_CFG(128, 1, 1, 128, 4, 110),
      HETERO_LITE_CFG(64, 1, 1, 64, 4, 110),   HETERO_LITE_CFG(128, 1, 1, 64, 4, 110),
      // one CTA per SM, deep pipeline
      HETERO_LITE_CFG(48, 1, 1, 128, 1, 200),  HETERO_LITE_CFG(64, 1, 1, 128, 1, 200),
      HETERO_LITE_CFG(80, 1, 1, 128, 1, 200),  HETERO_LITE_CFG(96, 1, 1, 128, 1, 200),
      HETERO_LITE_CFG(128, 1, 1, 128, 1, 200), HETERO_LITE_CFG(144, 1, 1, 128, 1, 200),
      HETERO_LITE_CFG(160, 1, 1, 128, 1, 200), HETERO_LITE_CFG(256, 1, 1, 128, 1, 200),
      HETERO_LITE_CFG(48, 1, 1, 64, 1, 200),   HETERO_LITE_CFG(80, 1, 1, 64, 1, 200),
      HETERO_LITE_CFG(80, 1, 1, 128, 2, 200),  HETERO_LITE_CFG(144, 1, 1, 128, 2, 200),
      HETERO_LITE_CFG(80, 1, 1, 64, 2, 200),
      // cta_group::2 pairs
      HETERO_LITE_CFG(48, 2, 1, 64, 1, 200),   HETERO_LITE_CFG(80, 2, 1, 64, 1, 200),
      HETERO_LITE_CFG(96, 2, 1, 64, 1, 200),   HETERO_LITE_CFG(128, 2, 1, 64, 1, 200),
      HETERO_LITE_CFG(160, 2, 1, 64, 1, 200),  HETERO_LITE_CFG(128, 2, 1, 64, 2, 200),
      HETERO_LITE_CFG(160, 2, 1, 64, 2, 200),  HETERO_LITE_CFG(160, 2, 1, 64, 4, 200),
      HETERO_LITE_CFG(80, 2, 1, 128, 1, 200),  HETERO_LITE_CFG(128, 2, 1, 128, 1, 200),
      HETERO_LITE_CFG(160, 2, 1, 128, 1, 200), HETERO_LITE_CFG(192, 2, 1, 128, 1, 200),
      HETERO_LITE_CFG(128, 2, 1, 128, 2, 200), HETERO_LITE_CFG(160, 2, 1, 128, 2, 200),
      HETERO_LITE_CFG(80, 2, 1, 32, 1, 200),   HETERO_LITE_CFG(96, 2, 1, 32, 1, 200),
      HETERO_LITE_CFG(160, 2, 1, 32, 1, 200),  HETERO_LITE_CFG(160, 2, 1, 32, 2, 200),
      HETERO_LITE_CFG(128, 2, 1, 32, 2, 200),
      // narrow pair tiles for S = 1 columns of N <= 4352 (one K chain per output: more pairs, deep stages)
      HETERO_LITE_CFG(32, 2, 1, 64, 1, 200),   HETERO_LITE_CFG(64, 2, 1, 64, 1, 200),
      HETERO_LITE_CFG(32, 2, 1, 128, 1, 200),  HETERO_LITE_CFG(64, 2, 1, 128, 1, 200),
      HETERO_LITE_CFG(64, 2, 1, 32, 1, 200),
  };
  return t;
}

const Config *find(int bn, int cl, int ka, int ar, int split, int budget) {
  for (const auto &c : table())
    if (c.bn == bn && c.cl == cl && c.ka == ka && c.ar == ar && c.split == split && c.budget == budget)
      return &c;
  return nullptr;
}

uint32_t tmem_cols_for(int64_t spc, int64_t bn) {
  const int64_t need = spc * bn + (bn % 32 ? 16 : 0);
  uint32_t cols = 32;
  while (cols < uint32_t(need)) cols *= 2;
  return cols;
}

//: S = 4 in one CTA whose four accumulators exceed the TMEM columns: the ring (3 x BN columns, one CTA per SM).
bool uses_ring(int64_t spc, int64_t bn, int64_t budget) {
  return spc == 4 && budget > 110 && tmem_cols_for(4, bn) > 512u && tmem_cols_for(3, bn) <= 512u;
}

std::string cannot(int64_t bn, int64_t cl, int64_t ka, int64_t ar, int64_t split, int64_t budget, int64_t S,
                   int64_t M) {
  if (!find(int(bn), int(cl), int(ka), int(ar), int(split), int(budget)))
    return "configuration not compiled";
  if (S < 1 || S > 16 || (S & (S - 1)))
    return "S must be a power of two <= 16";
  if (S % split)
    return "the cluster split must divide S";
  const int64_t spc = S / split;
  if (spc > 4)
    return "at most 4 segments per CTA";
  // two CTAs of a small-budget configuration share an SM's 512 columns; four segments of a wide tile take the
  // ring (two segment slots and a node slot)
  if (tmem_cols_for(spc, bn) > (budget <= 110 ? kMaxCols : 512u) &&
      !(uses_ring(spc, bn, budget) && split == 1))
    return "segments per CTA x tile width exceed the TMEM columns of the configuration";
  if (cl == 1 && ar < int64_t(kBM) && M > ar)
    return "short-A stages of one CTA need M <= ar";
  return "";
}

std::vector<int64_t> run(const at::Tensor &a, const at::Tensor &b, at::Tensor &out, int64_t bn, int64_t cl,
                         int64_t ka, int64_t ar, int64_t split, int64_t budget, int64_t group, int64_t S, bool pdl) {
  const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  if (M == 0 || N == 0)
    return {0, 0};
  const std::string why = cannot(bn, cl, ka, ar, split, budget, S, M);
  TORCH_CHECK(why.empty(), "hetero sm100 lite: ", why, " (bn=", bn, " cl=", cl, " ka=", ka, " ar=", ar,
              " split=", split, " budget=", budget, " S=", S, " M=", M, ")");
  const Config *cfg = find(int(bn), int(cl), int(ka), int(ar), int(split), int(budget));
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2 && b.size(1) == K && out.size(0) == M &&
                  out.size(1) == N,
              "hetero sm100 lite: shapes");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16 &&
                  (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat),
              "hetero sm100 lite: bf16 operands, bf16 or fp32 out");
  TORCH_CHECK(K > 0 && K % 8 == 0, "hetero sm100 lite: K % 8 == 0");
  TORCH_CHECK(S == 1 || K % (16 * S) == 0, "hetero sm100 lite: segments need K % (16 S) == 0");
  TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1 && out.stride(1) == 1, "hetero sm100 lite: unit inner stride");
  TORCH_CHECK(a.stride(0) % 8 == 0 && b.stride(0) % 8 == 0, "hetero sm100 lite: 16-byte row pitch");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0) &&
                  (reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 == 0),
              "hetero sm100 lite: 16-byte aligned operands");
  const bool f32out = out.scalar_type() == at::kFloat;
  const int dev = a.get_device();
  const c10::cuda::CUDAGuard guard(a.device());
  auto stream = at::cuda::getCurrentCUDAStream(dev);
  // A box: one CTA, M < 128: M rounded up to 8 rows; a pair: AR rows per CTA (whole box; rows >= M arrive as zeros)
  const uint32_t a_rows = cl == 2 ? uint32_t(ar) : (M < int64_t(kBM) ? uint32_t((M + 7) / 8 * 8) : kBM);
  const uint32_t tile_m = cl == 2 ? uint32_t(2 * ar) : kBM;
  const CUtensorMap am = make_map(a.data_ptr(), K, M, a.stride(0), a_rows);
  const CUtensorMap bm = make_map(b.data_ptr(), K, N, b.stride(0), uint32_t(bn / cl));
  const int64_t spc = S / split;
  Problem p{};
  p.M = uint32_t(M);
  p.N = uint32_t(N);
  p.seg_k = uint32_t(K / S);   // S = 1: K (any K % 8 == 0, high-end K16 tail zero-filled by the TMA)
  p.atoms = uint32_t((p.seg_k + kAtomK - 1) / kAtomK);
  p.k16 = uint32_t((p.seg_k + kUmmaK - 1) / kUmmaK);
  p.spc = uint32_t(spc);
  p.lspc = uint32_t(hetero_segtree::ilog2(int(spc)));
  p.splits = uint32_t(split);
  p.lsplits = uint32_t(hetero_segtree::ilog2(int(split)));
  p.gens = 1;
  p.ring = (split == 1 && uses_ring(spc, bn, budget)) ? 1u : 0u;
  p.tmem_cols = tmem_cols_for(p.ring ? 3 : spc, bn);
  p.m_tiles = uint32_t((M + tile_m - 1) / tile_m);
  p.n_tiles = uint32_t((N + bn - 1) / bn);
  p.ldc = uint64_t(out.stride(0));
  p.out = out.data_ptr();
  p.f32out = f32out ? 1u : 0u;
  p.a_rows = a_rows;
  p.group = uint32_t(group > 0 ? group : (p.m_tiles >= 32 ? 16 : 8));
  const uint64_t es = f32out ? 4u : 2u;
  p.vec_store = ((reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0 && (p.ldc * es) % 16 == 0) ? 1u : 0u;
  CUtensorMap cmap{};
  if (split == 1) {
    if (f32out) {
      p.tma_store = (p.ldc % 4 == 0) ? 1u : 0u;
      if (p.tma_store)
        cmap = make_map(out.data_ptr(), N, M, p.ldc, 32, 32, true, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
      p.tma_store = (p.ldc % 8 == 0) ? 1u : 0u;
      if (p.tma_store)
        cmap = make_map(out.data_ptr(), N, M, p.ldc, 32, 32, false, CU_TENSOR_MAP_SWIZZLE_64B);
    }
  }
  const int64_t tiles = int64_t(p.m_tiles) * p.n_tiles;
  const int grid = int(tiles * split * cl);
  cfg->fn(p, am, bm, cmap, grid, stream.stream(), pdl);
  return {grid, int64_t(cfg->stages), int64_t(cfg->smem)};
}

std::vector<std::vector<int64_t>> configs() {
  std::vector<std::vector<int64_t>> out;
  for (const auto &c : table()) out.push_back({c.bn, c.cl, c.ka, c.ar, c.split, c.budget, c.stages, c.smem});
  return out;
}

}  // namespace
}  // namespace lite
}  // namespace hetero_gemm_sm100_plan

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace h = hetero_gemm_sm100_plan::lite;
  m.def("run", &h::run, "light tcgen05 launch of hetero_gemm_segtree_v1; returns [grid, stages, smem bytes]",
        py::arg("a"), py::arg("b"), py::arg("out"), py::arg("bn"), py::arg("cl"), py::arg("ka"), py::arg("ar"),
        py::arg("split"), py::arg("budget"), py::arg("group"), py::arg("S"), py::arg("pdl") = true);
  m.def("cannot", &h::cannot, py::arg("bn"), py::arg("cl"), py::arg("ka"), py::arg("ar"), py::arg("split"),
        py::arg("budget"), py::arg("S"), py::arg("M"));
  m.def("configs", &h::configs);
}
