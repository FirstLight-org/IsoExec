// Torch binding of the sm90 segment-tree GEMM: the configuration table, one launch entry point, and
// the combine kernel that evaluates the remaining tree levels of a split execution.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <cstdlib>
#include <string>

#include "mm_sm90_config.cuh"
#include "mm_sm90_table.cuh"
#include "mm_sm90_rp_overlap.cuh"

ISOEXEC_MM_SM90_ALL(ISOEXEC_MM_SM90_DECLARE)
ISOEXEC_MM_SM90_CHUNK(ISOEXEC_MM_SM90_CHUNK_DECLARE)

namespace isoexec_mm_sm90 {

struct Entry {
  ConfigInfo info;
  RunFn run;
  int (*stages)();
};

#define ISOEXEC_MM_SM90_ENTRY(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST, SX) \
  Entry{ConfigInfo{#name, BM, BN, 64, CM, CN, ISOEXEC_MM_SM90_SN_##S, F32, LV, 0, SW, SX}, &run_##name, &stages_##name},

static const Entry kTable[] = {ISOEXEC_MM_SM90_ALL(ISOEXEC_MM_SM90_ENTRY)};
static constexpr int kNumConfigs = sizeof(kTable) / sizeof(kTable[0]);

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
  d["stash"] = e.info.stash;
  d["stages"] = e.stages();
  return d;
}

// d is written in place. a: [M, >= L*kseg] bf16 with unit inner stride; w: [N, >= L*kseg] bf16 likewise;
// batch l reads columns [l*kseg_off, ...) where kseg_off = a_batch / b_batch elements.
static void run(int64_t cid, torch::Tensor const& a, torch::Tensor const& w, torch::Tensor& d, int64_t M,
                int64_t N, int64_t kseg, int64_t L, int64_t ldd, int64_t a_batch, int64_t b_batch, int64_t d_batch,
                int64_t seg_k_tiles, bool round_leaf, int64_t sm_count, int64_t swizzle, int64_t raster,
                c10::optional<torch::Tensor> const& stash) {
  TORCH_CHECK(cid >= 0 && cid < kNumConfigs, "config index out of range");
  auto const& e = kTable[cid];
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16, "bf16 operands only");
  TORCH_CHECK(d.scalar_type() == (e.info.out_fp32 ? at::kFloat : at::kBFloat16), "output dtype does not match ",
              e.info.name);
  TORCH_CHECK(a.stride(1) == 1 && w.stride(1) == 1, "unit inner stride required");
  const at::cuda::CUDAGuard guard(a.device());
  const int ctas = static_cast<int>(sm_count > 0 ? sm_count : device_sm_count());
  float* stash_ptr = nullptr;
  int stash_ctas = 0;
  if (e.info.stash > 0) {
    // One slot of `stash` tree levels per CTA, each a block_m x block_n fp32 tile (the CTA's accumulator).
    const int64_t per_cta = static_cast<int64_t>(e.info.stash) * e.info.block_m * e.info.block_n;
    TORCH_CHECK(stash.has_value() && stash->scalar_type() == at::kFloat && stash->is_contiguous() &&
                    stash->device() == a.device(), e.info.name, " needs an fp32 stash on the operands' device");
    TORCH_CHECK(stash->numel() >= per_cta * ctas, e.info.name, " needs a stash of ", per_cta * ctas, " floats");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(stash->data_ptr()) % 16 == 0, "stash must be 16-byte aligned");
    stash_ptr = stash->data_ptr<float>();
    stash_ctas = static_cast<int>(stash->numel() / per_cta);
  }
  LaunchArgs la{a.data_ptr(), w.data_ptr(), d.data_ptr(), static_cast<int>(M), static_cast<int>(N),
                static_cast<int>(kseg), static_cast<int>(L), a.stride(0), w.stride(0), ldd, a_batch, b_batch,
                d_batch, static_cast<int>(seg_k_tiles), round_leaf ? 1 : 0,
                ctas, static_cast<int>(swizzle), static_cast<int>(raster), at::cuda::getCurrentCUDAStream().stream(),
                stash_ptr, stash_ctas, pdl_enabled() ? 1 : 0};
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

// Row-parallel region at large M (mm_sm90_rp_overlap.cuh): GEMM of chunk i+1 overlapped with the copy-engine
// reduce-scatter / owner fold / all-gather of chunk i. Pointers to the symmetric areas come from the caller
// (torch symm_mem); the GEMM per chunk is the same launch leaf_node makes for those rows (same config, same bits).
static void rp_overlap(int64_t cid, torch::Tensor const& x, torch::Tensor const& w, torch::Tensor& S, torch::Tensor& out,
                       int64_t K, int64_t seg_k_tiles, bool round_leaf, int64_t sm_count, int64_t swizzle,
                       int64_t raster, c10::optional<torch::Tensor> const& stash, std::vector<int64_t> bounds,
                       int64_t rows_c, int64_t blk,
                       int64_t W, int64_t me, int64_t NS, int64_t R_own, std::vector<int64_t> R_peer, int64_t T_own,
                       std::vector<int64_t> T_peer, std::vector<int64_t> flags, torch::Tensor& ctr, int64_t comm,
                       int64_t rs, int64_t ag, int64_t fold_blocks) {
  TORCH_CHECK(cid >= 0 && cid < kNumConfigs, "config index out of range");
  auto const& e = kTable[cid];
  TORCH_CHECK(e.info.out_fp32, "rp_overlap: the producer writes the fp32 rank node");
  TORCH_CHECK(W == 2 || W == 4 || W == 8, "rp_overlap: W in {2, 4, 8}");
  TORCH_CHECK((int64_t)R_peer.size() == W && (int64_t)T_peer.size() == W && (int64_t)flags.size() == W, "rp_overlap: W peers");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 && x.stride(1) == 1 && w.stride(1) == 1,
              "bf16 operands with unit inner stride");
  TORCH_CHECK(S.scalar_type() == at::kFloat && S.is_contiguous() && S.numel() >= NS * rows_c * w.size(0), "rp_overlap: S");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.size(0) == x.size(0) && out.size(1) == w.size(0),
              "rp_overlap: out");
  TORCH_CHECK(ctr.scalar_type() == at::kInt && ctr.numel() >= 2, "rp_overlap: ctr");
  TORCH_CHECK(rows_c % W == 0 && blk * W == rows_c, "rp_overlap: rows_c = W * blk");
  TORCH_CHECK(w.size(0) % 4 == 0, "rp_overlap: N % 4");
  TORCH_CHECK(bounds.size() >= 2 && bounds.front() == 0 && bounds.back() == x.size(0), "rp_overlap: bounds cover M");
  for (size_t c = 0; c + 1 < bounds.size(); ++c)
    TORCH_CHECK(bounds[c + 1] > bounds[c] && bounds[c + 1] - bounds[c] <= rows_c, "rp_overlap: chunk of 1..rows_c rows");
  const at::cuda::CUDAGuard guard(x.device());
  const int64_t N = w.size(0);
  const int ctas = static_cast<int>(sm_count > 0 ? sm_count : device_sm_count());
  float* stash_ptr = nullptr;
  int stash_ctas = 0;
  if (e.info.stash > 0) {
    const int64_t per_cta = static_cast<int64_t>(e.info.stash) * e.info.block_m * e.info.block_n;
    TORCH_CHECK(stash.has_value() && stash->numel() >= per_cta * ctas, "rp_overlap: stash");
    stash_ptr = stash->data_ptr<float>();
    stash_ctas = static_cast<int>(stash->numel() / per_cta);
  }
  RpOverlap o;
  o.W = W; o.me = me; o.NS = NS; o.fold_blocks = static_cast<int>(fold_blocks); o.rows_c = rows_c; o.blk = blk; o.N = N;
  o.S = S.data_ptr<float>();
  o.R_own = reinterpret_cast<float*>(R_own);
  o.T_own = reinterpret_cast<__nv_bfloat16*>(T_own);
  for (int p = 0; p < W; ++p) {
    o.R_peer.push_back(reinterpret_cast<float*>(R_peer[p]));
    o.T_peer.push_back(reinterpret_cast<__nv_bfloat16*>(T_peer[p]));
    o.flags.push_back(reinterpret_cast<unsigned*>(flags[p]));
  }
  o.ctr = reinterpret_cast<unsigned*>(ctr.data_ptr());
  o.main = at::cuda::getCurrentCUDAStream().stream();
  o.comm = reinterpret_cast<cudaStream_t>(comm);
  o.rs = reinterpret_cast<cudaStream_t>(rs);
  o.ag = reinterpret_cast<cudaStream_t>(ag);
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  int rc_all = 0;
  rp_overlap_run(o, bounds, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), [&](int, int64_t r0, int64_t rows, float* dst) {
    LaunchArgs la{xp + r0 * x.stride(0), w.data_ptr(), dst, static_cast<int>(rows), static_cast<int>(N),
                  static_cast<int>(K), 1, x.stride(0), w.stride(0), N, K, K, rows * N,
                  static_cast<int>(seg_k_tiles), round_leaf ? 1 : 0, ctas, static_cast<int>(swizzle),
                  static_cast<int>(raster), o.main, stash_ptr, stash_ctas, pdl_enabled() ? 1 : 0};
    rc_all |= e.run(la);
  });
  TORCH_CHECK(rc_all == 0, "mm_sm90 config ", e.info.name, " refused a chunk launch");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Fused large-M row-parallel site (mm_sm90_chunk.cuh): K1 = the node GEMM with the chunk epilogue on gemm_ctas SMs,
// K2 = rp_chunk_comm on R CTAs, launched as K1's programmatic dependent on the same stream.
struct ChunkEntry {
  const char* name;
  RunFn run;
};
#define ISOEXEC_MM_SM90_CHUNK_ENTRY(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST, SX) ChunkEntry{#name, &run_chunk_##name},
static const ChunkEntry kChunkTable[] = {ISOEXEC_MM_SM90_CHUNK(ISOEXEC_MM_SM90_CHUNK_ENTRY)};

static std::vector<std::string> chunk_configs() {
  std::vector<std::string> v;
  for (auto const& e : kChunkTable) v.push_back(e.name);
  return v;
}

static void rp_chunk(int64_t cid, torch::Tensor const& x, torch::Tensor const& w, torch::Tensor& node, torch::Tensor& out,
                     int64_t seg_k_tiles, int64_t swizzle, int64_t raster, int64_t gemm_ctas, int64_t R, int64_t threads,
                     int64_t CR, int64_t W, int64_t me, std::vector<int64_t> recv, std::vector<int64_t> T,
                     std::vector<int64_t> pflag, std::vector<int64_t> gflag, torch::Tensor& cnt, torch::Tensor& ctl,
                     int64_t lag_fold, int64_t lag_gather, int64_t gather, int64_t mode, int64_t role_ctas,
                     int64_t natural, int64_t recv_half) {
  TORCH_CHECK(cid >= 0 && cid < kNumConfigs, "config index out of range");
  auto const& e = kTable[cid];
  RunFn run_chunk = nullptr;
  for (auto const& c : kChunkTable)
    if (std::string(c.name) == e.info.name) run_chunk = c.run;
  TORCH_CHECK(run_chunk != nullptr, "rp_chunk: ", e.info.name, " has no chunk-epilogue build");
  TORCH_CHECK(W == 2 || W == 4 || W == 8, "rp_chunk: W in {2, 4, 8}");
  TORCH_CHECK((int64_t)recv.size() == W && (int64_t)T.size() == W && (int64_t)pflag.size() == W &&
                  (int64_t)gflag.size() == W, "rp_chunk: W peers");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 && x.stride(1) == 1 &&
                  w.stride(1) == 1 && x.is_contiguous(), "rp_chunk: bf16 operands, contiguous x");
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(node.scalar_type() == at::kFloat && node.is_contiguous() && node.numel() >= M * N, "rp_chunk: node");
  TORCH_CHECK(gather == 0 || gather == 1, "rp_chunk: gather is 1 (all-reduce) or 0 (reduce-scatter)");
  TORCH_CHECK(gather == 1 || M % W == 0, "rp_chunk: reduce-scatter needs M % W == 0");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.size(0) == (gather ? M : M / W) &&
                  out.size(1) == N, "rp_chunk: out [M, N] (all-reduce) or [M / W, N] (reduce-scatter)");
  TORCH_CHECK(N % 8 == 0 && CR % e.info.block_m == 0 && CR > 0, "rp_chunk: N % 8, CR % BM");
  const int64_t n_chunks = (M + CR - 1) / CR;
  TORCH_CHECK(cnt.scalar_type() == at::kInt && cnt.numel() >= n_chunks, "rp_chunk: cnt");
  TORCH_CHECK(ctl.scalar_type() == at::kInt && ctl.numel() >= 2, "rp_chunk: ctl");
  TORCH_CHECK(R >= 1 && gemm_ctas >= 1, "rp_chunk: CTAs");
  const at::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  ChunkArgs ca;
  ca.node = node.data_ptr<float>();
  ca.ldd = N;
  ca.cnt = reinterpret_cast<unsigned*>(cnt.data_ptr());
  ca.chunk_rows = static_cast<int>(CR);
  LaunchArgs la{x.data_ptr(), w.data_ptr(), node.data_ptr(), static_cast<int>(M), static_cast<int>(N),
                static_cast<int>(K), 1, x.stride(0), w.stride(0), N, K, K, M * N,
                static_cast<int>(seg_k_tiles), 0, static_cast<int>(gemm_ctas), static_cast<int>(swizzle),
                static_cast<int>(raster), stream, nullptr, 0, /*pdl=*/0};
  la.chunk = &ca;
  la.early_trigger = 1;
  TORCH_CHECK(mode >= 0 && mode <= 3, "rp_chunk: mode 0 fused, 1 GEMM only, 2 comm only, 3 serial");
  if (mode != 2) {
    int rc = run_chunk(la);
    TORCH_CHECK(rc == 0, "rp_chunk: ", e.info.name, " refused the launch (code ", rc, ")");
  }
  if (mode == 1) return;  // GEMM only (phase timing)
  ChunkComm a{};
  a.node = node.data_ptr<float>();
  a.cnt = ca.cnt;
  for (int p = 0; p < W; ++p) {
    a.recv[p] = reinterpret_cast<float*>(recv[p]);
    a.T[p] = reinterpret_cast<__nv_bfloat16*>(T[p]);
    a.pflag[p] = reinterpret_cast<unsigned*>(pflag[p]);
    a.gflag[p] = reinterpret_cast<unsigned*>(gflag[p]);
  }
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.ctl = reinterpret_cast<unsigned*>(ctl.data_ptr());
  a.M = M;
  a.N = N;
  a.CR = static_cast<int>(CR);
  a.me = static_cast<int>(me);
  a.n_chunks = static_cast<int>(n_chunks);
  a.tiles_n = static_cast<int>((N + e.info.block_n - 1) / e.info.block_n);
  a.BM = e.info.block_m;
  a.lag_fold = static_cast<int>(lag_fold);
  a.lag_gather = static_cast<int>(lag_gather);
  a.gather = static_cast<int>(gather);
  // natural = 1 (reduce-scatter only): K1 ran over x in its own row order, so owner o's pieces are node rows
  // [o M / W + q CR, ...); 0: x was permuted into piece order (rp_chunk.py's _piece_order)
  TORCH_CHECK(natural == 0 || (natural == 1 && gather == 0), "rp_chunk: natural is a reduce-scatter layout");
  a.natural = static_cast<int>(natural);
  // recv_half (reduce-scatter): recv holds two halves of recv_half floats, call epoch e uses half e & 1 (the
  // cross-call reuse order, mm_sm90_chunk.cuh); 16-byte aligned, the same on every rank
  TORCH_CHECK(gather == 1 ? recv_half == 0 : (recv_half > 0 && recv_half % 4 == 0),
              "rp_chunk: recv_half > 0 (a multiple of 4) for the reduce-scatter, 0 for the all-reduce");
  a.recv_half = recv_half;
  // role_ctas > 0: the grid is the roles (push, fold, and gather for an all-reduce) of role_ctas CTAs each; 0: every
  // CTA runs all phases
  TORCH_CHECK(role_ctas == 0 || (gather ? 3 : 2) * role_ctas == R, "rp_chunk: R = (2 + gather) * role_ctas");
  a.n_push = static_cast<int>(role_ctas);
  a.n_fold = static_cast<int>(role_ctas);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(static_cast<unsigned>(R));
  cfg.blockDim = dim3(static_cast<unsigned>(threads));
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  // mode 0: K2 is K1's programmatic dependent (overlapped); 3: K2 after K1 completes (serial, each on the SMs it
  // asks for: the small-M form, where the GEMM cannot spare comm SMs); 2: K2 alone (timing)
  attr[0].val.programmaticStreamSerializationAllowed = mode == 0 ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t err = cudaSuccess;
  switch (W) {
    case 2: err = cudaLaunchKernelEx(&cfg, rp_chunk_comm<2>, a); break;
    case 4: err = cudaLaunchKernelEx(&cfg, rp_chunk_comm<4>, a); break;
    case 8: err = cudaLaunchKernelEx(&cfg, rp_chunk_comm<8>, a); break;
    default: break;
  }
  TORCH_CHECK(err == cudaSuccess, "rp_chunk: comm launch failed: ", cudaGetErrorString(err));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rp_chunk", &rp_chunk);
  m.def("chunk_configs", &chunk_configs);
  m.def("rp_overlap", &rp_overlap);
  m.def("num_configs", &num_configs);
  m.def("config_info", &config_info);
  m.def("run", &run, py::arg("cid"), py::arg("a"), py::arg("w"), py::arg("d"), py::arg("M"), py::arg("N"),
        py::arg("kseg"), py::arg("L"), py::arg("ldd"), py::arg("a_batch"), py::arg("b_batch"), py::arg("d_batch"),
        py::arg("seg_k_tiles"), py::arg("round_leaf"), py::arg("sm_count"), py::arg("swizzle") = 1,
        py::arg("raster") = 0,
        py::arg("stash") = py::none());
  m.def("combine", &combine);
  m.def("sm_count", &device_sm_count);
}
