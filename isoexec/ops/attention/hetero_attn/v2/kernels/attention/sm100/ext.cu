// B200 (sm_100a) kernel of recipes `hetero_attn_v1` and `hetero_attn_segtree_v1` (kernels/RECIPE.md
// §2, §2.6) — torch extension.
//
//   hetero_attn_fwd(q, k, v, out, lse, causal: bool, scale_log2_bits: int, variant: int) -> None
//   hetero_attn_fwd_seg(q, k, v, out, lse, causal, scale_log2_bits, variant, seg_keys: int) -> None
//     seg_keys = SEG (0 = infinity = hetero_attn_fwd). Segments fold in-CTA (kOptSeg, SegFold in
//     hetero_attn_sm100.cuh) through an L2-resident backing workspace indexed by %smid.
//
// q [B,Sq,Hq,128], k/v [B,Sk,Hkv,128] BF16 (last dim contiguous, 16 B aligned strides),
// out [B,Sq,Hq,128] BF16 contiguous, lse [B,Hq,Sq] FP32 contiguous. variant 0 = A (mufu), 1 = B
// (emu25). Hq / Hkv in {1, 2, 4, 8, 16}. Kernel: hetero_attn_sm100.cuh (FA4-derived, BSD-3, see
// LICENSE.FA4 / AUTHORS.FA4).
//
// IsoExec (modified copy, see ../../../SOURCES.json): the variable-length entry
//   hetero_attn_fwd_varlen(q, k, v, out, lse, cu_seqlens_q, seq_k, block_table | None, causal,
//                          scale_log2_bits, variant, seg_keys, max_seqlen_q, max_seqlen_k) -> None
// q / out [T, Hq, D] packed, lse [T, Hq]; K/V either the paged cache [blocks, page, Hkv, D] with its
// block table (page % 128 == 0), read in place by TMA, or packed [Tk, Hkv, D]. Lengths, borders and
// tile addresses are read on the device (common/hetero_varlen.cuh); the host reads no length and
// performs no synchronization, so the call can be recorded in a CUDA graph. Any Hq / Hkv: a ratio
// outside {1, 2, 4, 8, 16} runs as several launches over disjoint query-head groups. Section
// "IsoExec variable-length entry" below (varlen_entry.inc). D = 128: hetero_attn_sm100_vl.cuh,
// copies of the grid kernel and of the persistent causal kernel in which only addressing changes
// (production schedules A / B, with or without kOptSeg; hetero_attn_sm100.cuh is untouched).
// D = 256 (64-key tile): hetero_attn_sm100_d256.cuh. NONE OF THIS HAS RUN ON A DEVICE YET.
//
// With -DHETERO_SM100_EXPERIMENTS the module also exposes hetero_attn_fwd_exp(..., emu_mask, opt)
// for pricing recipe deviations (G = 4 only). Those configurations are NOT the recipe.
// -DHETERO_EXP_LEAN (with EXPERIMENTS) builds only the round-3/4/5 schedule lists and G in {4, 8};
// adding -DHETERO_EXP_R5 builds only the round-5 lists (and the production entry) for G = 4.
// Production schedules: kScheduleA / kScheduleB (hetero_attn_sm100.cuh); variant A non-causal
// calls with Sk <= 4096 and Sq >= 256 / G run the persistent kernel (g_persist_auto); R8: variant A
// causal calls under the persist_causal rule run the persistent kernel with the cluster-launch-
// control schedule (g_persist_causal).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cudaTypedefs.h>
#include <algorithm>
#include <cstring>
#include <mutex>
#include <vector>
#include "hetero_attn_sm100.cuh"
#include "hetero_attn_sm100_d256.cuh"

namespace {

using namespace hetero_sm100;
unsigned long long* g_prof = nullptr;  // experiments: kOptProfile counter buffer
unsigned long long* g_cta_trace = nullptr;  // diagnostic: Params::cta_trace (set_cta_trace)
int g_pair_no_multicast = 0;  // kv-pair diagnostic (see Params::no_multicast)

PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  static std::once_flag once;
  std::call_once(once, [] {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    auto st = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000,
                                               cudaEnableDefault, &q);
    TORCH_CHECK(st == cudaSuccess && q == cudaDriverEntryPointSuccess && p,
                "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  });
  return fn;
}

/** 5-D map (feature 64, chunk 2, head, token, batch) over a [B, S, H, 128] BF16 tensor. */
CUtensorMap make_map(const at::Tensor& t, int head_box, int token_box) {
  TORCH_CHECK(t.stride(3) == 1, "last dim must be contiguous");
  const int64_t B = t.size(0), S = t.size(1), H = t.size(2);
  for (int d = 0; d < 3; ++d)
    TORCH_CHECK((t.stride(d) * 2) % 16 == 0, "strides must be 16 B aligned");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "16 B aligned base");
  CUtensorMap map;
  cuuint64_t dims[5] = {64, 2, cuuint64_t(H), cuuint64_t(S), cuuint64_t(B)};
  cuuint64_t strides[4] = {128, cuuint64_t(t.stride(2) * 2), cuuint64_t(t.stride(1) * 2),
                           cuuint64_t(t.stride(0) * 2)};
  cuuint32_t box[5] = {64, 1, cuuint32_t(head_box), cuuint32_t(token_box), 1};
  cuuint32_t steps[5] = {1, 1, 1, 1, 1};
  CUresult r = encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 5, t.data_ptr(), dims, strides,
                           box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", int(r));
  return map;
}

/** kOptSeg launch arguments (Params::seg_*); zero / null for v1. */
struct SegArgs {
  int tiles = 0, depth = 0;
  float4* ws = nullptr;
};

template <int G, uint64_t EMU, bool CAUSAL, uint64_t OPT>
void launch(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& out,
            at::Tensor& lse, float scale_log2, const SegArgs& sa = SegArgs()) {
  auto kernel = hetero_attn_sm100_kernel<G, EMU, CAUSAL, OPT>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        int(sizeof(Shared))));
    configured = true;
  }
  Params p;
  p.B = q.size(0); p.Sq = q.size(1); p.Hq = q.size(2);
  p.Sk = k.size(1); p.Hkv = k.size(2);
  constexpr int cta_tokens = 256 / G;
  p.m_blocks = (p.Sq + cta_tokens - 1) / cta_tokens;
  p.scale_log2 = scale_log2;
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.lse = lse.data_ptr<float>();
  p.prof = g_prof;
  p.no_multicast = g_pair_no_multicast;
  p.cta_trace = g_cta_trace;
  p.seg_tiles = sa.tiles;
  p.seg_depth = sa.depth;
  p.seg_ws = sa.ws;
  TORCH_CHECK(((OPT & kOptSeg) != 0) == (sa.ws != nullptr), "kOptSeg needs its workspace");
  constexpr bool two = (OPT & kOpt2Cta) != 0;
  // kOpt2Cta: each CTA loads 64 keys of a K tile (token box 64).
  const CUtensorMap mq = make_map(q, G, 128 / G), mk = make_map(k, 1, two ? 64 : 128),
                    mv = make_map(v, 1, 128);
  constexpr bool pair = (OPT & (kOptPair | kOpt2Cta)) != 0;
  // Pair / 2-CTA mode: clusters of 2 CTAs over adjacent query blocks (an odd count leaves one CTA
  // empty).
  const int64_t blocks = pair ? 2 * int64_t((p.m_blocks + 1) / 2) : int64_t(p.m_blocks);
  const int64_t grid = blocks * p.B * p.Hkv;
  TORCH_CHECK(grid < (1ll << 31), "grid too large");
  if (grid == 0) return;
  if constexpr (pair) {
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(unsigned(grid));
    config.blockDim = dim3(threads_of<OPT>());
    config.dynamicSmemBytes = sizeof(Shared);
    config.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeClusterDimension;
    attribute[0].val.clusterDim.x = 2;
    attribute[0].val.clusterDim.y = 1;
    attribute[0].val.clusterDim.z = 1;
    config.attrs = attribute;
    config.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, mq, mk, mv, p));
  } else {
    kernel<<<dim3(unsigned(grid)), dim3(threads_of<OPT>()), sizeof(Shared),
             at::cuda::getCurrentCUDAStream()>>>(mq, mk, mv, p);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

/** Persistent launch: grid = min(#SMs, #items), items strided over CTAs; causal: grid = #items,
 *  running CTAs steal the unlaunched ones (cluster launch control). */
template <int G, uint64_t EMU, uint64_t OPT, bool CAUSAL = false>
void launch_persistent(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                       at::Tensor& out, at::Tensor& lse, float scale_log2,
                       const SegArgs& sa = SegArgs()) {
  // Non-causal: the R7 persistent kernel (unchanged); causal: the R8 CLC kernel.
  auto kernel = [] {
    if constexpr (CAUSAL) return hetero_attn_sm100_persistent_kernel<G, EMU, OPT, true>;
    else return hetero_attn_sm100_persistent_kernel_nc<G, EMU, OPT>;
  }();
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        kPersistSmem));
    configured = true;
  }
  Params p;
  p.B = q.size(0); p.Sq = q.size(1); p.Hq = q.size(2);
  p.Sk = k.size(1); p.Hkv = k.size(2);
  constexpr int cta_tokens = 256 / G;
  p.m_blocks = (p.Sq + cta_tokens - 1) / cta_tokens;
  p.scale_log2 = scale_log2;
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.lse = lse.data_ptr<float>();
  p.prof = nullptr;
  p.no_multicast = 0;
  p.cta_trace = nullptr;  // the trace stamps are grid-kernel only
  p.seg_tiles = sa.tiles;
  p.seg_depth = sa.depth;
  p.seg_ws = sa.ws;
  TORCH_CHECK(((OPT & kOptSeg) != 0) == (sa.ws != nullptr), "kOptSeg needs its workspace");
  const CUtensorMap mq = make_map(q, G, 128 / G), mk = make_map(k, 1, 128), mv = make_map(v, 1, 128);
  const int64_t items = int64_t(p.m_blocks) * p.B * p.Hkv;
  TORCH_CHECK(items < (1ll << 31), "grid too large");
  if (items == 0) return;
  int sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, q.get_device()));
  // Causal: one CTA per item, the running CTAs steal the rest (cluster launch control).
  const unsigned grid = unsigned(CAUSAL ? items : std::min<int64_t>(items, sms));
  kernel<<<dim3(grid), dim3(threads_of<OPT>()), kPersistSmem, at::cuda::getCurrentCUDAStream()>>>(
      mq, mk, mv, p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <uint64_t EMU, uint64_t OPT, bool CAUSAL = false>
void dispatch_persistent(int G, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                         at::Tensor& out, at::Tensor& lse, float s, const SegArgs& sa = SegArgs()) {
  switch (G) {
#ifndef HETERO_EXP_LEAN
    case 1: return launch_persistent<1, EMU, OPT, CAUSAL>(q, k, v, out, lse, s, sa);
    case 2: return launch_persistent<2, EMU, OPT, CAUSAL>(q, k, v, out, lse, s, sa);
    case 16: return launch_persistent<16, EMU, OPT, CAUSAL>(q, k, v, out, lse, s, sa);
#endif
    case 4: return launch_persistent<4, EMU, OPT, CAUSAL>(q, k, v, out, lse, s, sa);
#ifndef HETERO_EXP_R5
    case 8: return launch_persistent<8, EMU, OPT, CAUSAL>(q, k, v, out, lse, s, sa);
#endif
    default: TORCH_CHECK(false, "Hq/Hkv must be 1, 2, 4, 8 or 16, got ", G);
  }
}

void check_inputs(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                  const at::Tensor& out, const at::Tensor& lse) {
  for (auto* t : {&q, &k, &v, &out}) {
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kBFloat16 && t->dim() == 4 &&
                t->size(3) == 128, "q/k/v/out must be CUDA BF16 [B,S,H,128]");
  }
  TORCH_CHECK(k.sizes() == v.sizes() && q.size(0) == k.size(0), "shape mismatch");
  TORCH_CHECK(out.sizes() == q.sizes() && out.is_contiguous(), "out must be contiguous like q");
  TORCH_CHECK(lse.is_cuda() && lse.scalar_type() == at::kFloat && lse.is_contiguous() &&
              lse.dim() == 3 && lse.size(0) == q.size(0) && lse.size(1) == q.size(2) &&
              lse.size(2) == q.size(1), "lse must be FP32 [B,Hq,Sq] contiguous");
  TORCH_CHECK(q.size(2) % k.size(2) == 0, "Hq % Hkv");
  TORCH_CHECK(k.size(1) >= 1, "Sk >= 1");
}

float bits_to_float(int64_t bits) {
  const uint32_t u = uint32_t(bits);
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

template <uint64_t EMU, bool CAUSAL, uint64_t OPT>
void dispatch_g(int G, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                at::Tensor& out, at::Tensor& lse, float s, const SegArgs& sa = SegArgs()) {
  switch (G) {
#ifndef HETERO_EXP_LEAN  // experiment-only fast build: G in {4, 8}
    case 1: return launch<1, EMU, CAUSAL, OPT>(q, k, v, out, lse, s, sa);
    case 2: return launch<2, EMU, CAUSAL, OPT>(q, k, v, out, lse, s, sa);
    case 16: return launch<16, EMU, CAUSAL, OPT>(q, k, v, out, lse, s, sa);
#endif
    case 4: return launch<4, EMU, CAUSAL, OPT>(q, k, v, out, lse, s, sa);
#ifndef HETERO_EXP_R5  // round-5 experiment build: G = 4 only
    case 8: return launch<8, EMU, CAUSAL, OPT>(q, k, v, out, lse, s, sa);
#endif
    default: TORCH_CHECK(false, "Hq/Hkv must be 1, 2, 4, 8 or 16, got ", G);
  }
}

// Schedule switch (ownership only, numerically identical): 0 = production (one CTA per query
// block), 1 = kOptPair (2-CTA clusters sharing K/V tiles by TMA multicast). Default 0.
int g_kv_pair = 0;
// Schedule switch: non-causal calls use cta_group::2 UMMA pairs (kOpt2Cta). Causal calls are
// unaffected. Ownership only, numerically identical.
int g_two_cta = 0;
// Schedule switch: non-causal calls use the persistent kernel (hetero_attn_sm100_persistent_kernel).
// Causal calls are unaffected. Ownership/scheduling only, numerically identical.
int g_persist = 0;
// Production schedule rule (default on; ownership/scheduling only): variant A, non-causal calls
// with short keys (Sk <= 4096, <= 32 KV tiles per work item) and at least one full CTA of query
// rows (Sq >= 256 / G) run the persistent kernel, which overlaps a work item's prologue with the
// previous item's tail. Measured (B200 full load, Hq32/Hkv8, vs the grid kernel): b16 s1k -15%,
// b8 s2k -7%, b4 s4k -2%, b64 q128 k4k -3%; long keys (b1 s8k/16k) +1%, and single-token decode
// (Sq < 256 / G, one half-empty wave per item) +40%, hence the bounds. Explicit switches win.
int g_persist_auto = 1;
constexpr int64_t kPersistAutoMaxSk = 4096;
// Production schedule rule (R8, default on; ownership/scheduling only): variant A causal calls with
// at least one full CTA of query rows (Sq >= 256 / G) and Sk <= kPersistCausalMaxSk run the
// persistent kernel with the cluster-launch-control schedule (one CTA per item, running CTAs steal
// the unlaunched ones in LPT order), which hides each item's prologue (Q/K first loads, TMEM/barrier
// setup, CTA launch gap) behind the previous item. 0 = off, 1 = the rule, 2 = every causal A call.
int g_persist_causal = 1;
constexpr int64_t kPersistCausalMaxSk = 8192;
bool persist_causal(bool causal, int64_t variant, int G, const at::Tensor& q, const at::Tensor& k) {
  if (!causal || variant != 0 || g_persist_causal == 0) return false;
  if (g_persist_causal == 2) return true;
  return q.size(1) >= 256 / G && k.size(1) <= kPersistCausalMaxSk;
}
#ifdef HETERO_EMU_SWEEP
// Exp-mask sweep build only (R9, with -DHETERO_EMU_MASK): 1 = the variant-1 slot runs the variant-A
// schedule and routes (kScheduleA, persistent / CLC rules) with the kEmuVariantB column set instead
// of kScheduleB's routes. Ownership/scheduling only; the column set is unchanged.
int g_sweep_sched_a = 0;
#endif
// Schedule switch: FA4's four roles (kOptCorr: softmax / correction / producer warpgroups, 512
// threads). Composes with every switch above. Ownership only, numerically identical.
int g_corr = 0;  // 0 off, 1 kOptCorr, 2 kOptCorr | kOptCorrHybrid

/** X: extra schedule bits (0 or kOptCorr) on top of the production schedules. EMU_A: the column
 *  set of the variant-0 (kScheduleA) routes; kEmuNone except in the exp-mask sweep build. */
template <uint64_t X, uint64_t EMU_A = kEmuNone>
void dispatch_schedules(int G, bool causal, int64_t variant, const at::Tensor& q,
                        const at::Tensor& k, const at::Tensor& v, at::Tensor& out, at::Tensor& lse,
                        float s) {
  constexpr uint64_t kPairOpt = kScheduleOpt | kOptPair | X;
  const bool persist_auto = g_persist_auto && !g_two_cta && !g_kv_pair && variant == 0 &&
                            k.size(1) <= kPersistAutoMaxSk && q.size(1) >= 256 / G;
  if constexpr (X == 0) {
    if (persist_causal(causal, variant, G, q, k) && !g_two_cta && !g_kv_pair) {
      dispatch_persistent<EMU_A, kScheduleA, true>(G, q, k, v, out, lse, s);
      return;
    }
  }
  if ((g_persist || persist_auto) && !causal) {
    if (variant == 0) dispatch_persistent<EMU_A, kScheduleA | X>(G, q, k, v, out, lse, s);
    else dispatch_persistent<kEmuVariantB, kScheduleB | X>(G, q, k, v, out, lse, s);
    return;
  }
  if constexpr (EMU_A != kEmuNone) {  // sweep path (variant 0 only): no experiment switches
    if (causal) dispatch_g<EMU_A, true, kScheduleA | X>(G, q, k, v, out, lse, s);
    else dispatch_g<EMU_A, false, kScheduleA | X>(G, q, k, v, out, lse, s);
  } else {
  if (g_two_cta && !causal) {
    if (variant == 0) dispatch_g<EMU_A, false, kScheduleA | kOpt2Cta | X>(G, q, k, v, out, lse, s);
    else dispatch_g<kEmuVariantB, false, kScheduleB | kOpt2Cta | X>(G, q, k, v, out, lse, s);
    return;
  }
  if (g_kv_pair) {
    if (variant == 0) {
      if (causal) dispatch_g<EMU_A, true, kPairOpt>(G, q, k, v, out, lse, s);
      else dispatch_g<EMU_A, false, kPairOpt>(G, q, k, v, out, lse, s);
    } else {
      if (causal) dispatch_g<kEmuVariantB, true, kPairOpt>(G, q, k, v, out, lse, s);
      else dispatch_g<kEmuVariantB, false, kPairOpt>(G, q, k, v, out, lse, s);
    }
    return;
  }
  if (variant == 0) {
    if (causal) dispatch_g<EMU_A, true, kScheduleA | X>(G, q, k, v, out, lse, s);
    else dispatch_g<EMU_A, false, kScheduleA | X>(G, q, k, v, out, lse, s);
  } else {
    if (causal) dispatch_g<kEmuVariantB, true, kScheduleB | X>(G, q, k, v, out, lse, s);
    else dispatch_g<kEmuVariantB, false, kScheduleB | X>(G, q, k, v, out, lse, s);
  }
  }
}

void hetero_attn_fwd(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor out, at::Tensor lse,
                     bool causal, int64_t scale_log2_bits, int64_t variant) {
  check_inputs(q, k, v, out, lse);
  const at::cuda::CUDAGuard guard(q.device());
  const int G = int(q.size(2) / k.size(2));
  const float s = bits_to_float(scale_log2_bits);
  if (q.numel() == 0) return;
  TORCH_CHECK(variant == 0 || variant == 1, "variant must be 0 (mufu) or 1 (emu25)");
#ifdef HETERO_EMU_SWEEP
  if (variant == 1 && g_sweep_sched_a)
    return dispatch_schedules<0, kEmuVariantB>(G, causal, 0, q, k, v, out, lse, s);
#endif
#ifndef HETERO_EXP_R5  // round-5 experiment build: four-role modes only through hetero_attn_fwd_exp
  if (g_corr == 1) dispatch_schedules<kOptCorr>(G, causal, variant, q, k, v, out, lse, s);
  else if (g_corr == 2)
    dispatch_schedules<kOptCorr | kOptCorrHybrid>(G, causal, variant, q, k, v, out, lse, s);
  else
#endif
  dispatch_schedules<0>(G, causal, variant, q, k, v, out, lse, s);
}

// ---------------------------------------------------------------- hetero_attn_segtree_v1 (§2.6)
__global__ void nsmid_kernel(int* out) {
  uint32_t r;
  asm volatile("mov.u32 %0,%%nsmid;" : "=r"(r));
  *out = int(r);
}

/** Backing slots of the in-CTA fold: [%nsmid][wave 2][depth][64 KiB]; grown, never shrunk. Slots
 *  are %smid-private (one CTA per SM), so one buffer per device serves every stream. */
float4* seg_workspace(int device, int depth) {
  static std::mutex mu;
  static std::vector<at::Tensor> ws(64);
  static std::vector<int> nsmid(64, 0);
  std::lock_guard<std::mutex> lock(mu);
  TORCH_CHECK(device >= 0 && device < 64, "device index");
  if (nsmid[device] == 0) {
    auto t = at::empty({1}, at::TensorOptions().dtype(at::kInt).device(at::kCUDA, device));
    nsmid_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(t.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    nsmid[device] = t.item<int>();
    TORCH_CHECK(nsmid[device] > 0, "%nsmid");
  }
  const int64_t need = int64_t(nsmid[device]) * 2 * depth * kSegSlotQuads * 4;  // floats
  if (!ws[device].defined() || ws[device].numel() < need) {
    // Any launch still using the old buffer is ordered before its release on this stream.
    ws[device] = at::empty({need}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, device));
  }
  return reinterpret_cast<float4*>(ws[device].data_ptr<float>());
}

/** Production schedules with kOptSeg: the grid kernel (both variants, causal and not), or for the
 *  persistent rule's calls (variant A, non-causal, Sk <= 4096, Sq >= 256 / G) the persistent kernel.
 *  The experiment switches (kv-pair, 2-CTA, four roles) are v1-only and ignored here. */
template <uint64_t EMU_A = kEmuNone>
void dispatch_seg(int G, bool causal, int64_t variant, const at::Tensor& q, const at::Tensor& k,
                  const at::Tensor& v, at::Tensor& out, at::Tensor& lse, float s,
                  const SegArgs& sa) {
  const bool persist = (g_persist || g_persist_auto) && variant == 0 && !causal &&
                       k.size(1) <= kPersistAutoMaxSk && q.size(1) >= 256 / G;
  if (persist) return dispatch_persistent<EMU_A, kScheduleA | kOptSeg>(G, q, k, v, out, lse, s, sa);
  if (persist_causal(causal, variant, G, q, k))
    return dispatch_persistent<EMU_A, kScheduleA | kOptSeg, true>(G, q, k, v, out, lse, s, sa);
  if (variant == 0) {
    if (causal) dispatch_g<EMU_A, true, kScheduleA | kOptSeg>(G, q, k, v, out, lse, s, sa);
    else dispatch_g<EMU_A, false, kScheduleA | kOptSeg>(G, q, k, v, out, lse, s, sa);
  } else {
    if (causal) dispatch_g<kEmuVariantB, true, kScheduleB | kOptSeg>(G, q, k, v, out, lse, s, sa);
    else dispatch_g<kEmuVariantB, false, kScheduleB | kOptSeg>(G, q, k, v, out, lse, s, sa);
  }
}

void hetero_attn_fwd_seg(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor out, at::Tensor lse,
                         bool causal, int64_t scale_log2_bits, int64_t variant, int64_t seg_keys) {
  TORCH_CHECK(seg_keys >= 0 && seg_keys % 128 == 0,
              "seg_keys must be 0 or a positive multiple of 128, got ", seg_keys);
  // §2.6.4: a call whose longest row (B_r <= Sk) fits one segment IS v1.
  if (seg_keys == 0 || k.size(1) <= seg_keys)
    return hetero_attn_fwd(q, k, v, out, lse, causal, scale_log2_bits, variant);
  check_inputs(q, k, v, out, lse);
  const at::cuda::CUDAGuard guard(q.device());
  const int G = int(q.size(2) / k.size(2));
  const float s = bits_to_float(scale_log2_bits);
  if (q.numel() == 0) return;
  TORCH_CHECK(variant == 0 || variant == 1, "variant must be 0 (mufu) or 1 (emu25)");
  TORCH_CHECK(seg_keys / 128 < (1 << 30), "seg_keys too large");
  const int64_t n_max = (k.size(1) + seg_keys - 1) / seg_keys;  // segments of the longest row
  TORCH_CHECK(n_max < (int64_t(1) << kSegMaxDepth), "too many segments per row: ", n_max);
  int depth = 0;  // floor(log2(n_max)) + 1 pending nodes at most
  while ((int64_t(1) << depth) <= n_max) ++depth;
  SegArgs sa;
  sa.tiles = int(seg_keys / 128);
  sa.depth = depth;
  sa.ws = seg_workspace(q.get_device(), depth);
#ifdef HETERO_EMU_SWEEP
  if (variant == 1 && g_sweep_sched_a) return dispatch_seg<kEmuVariantB>(G, causal, 0, q, k, v, out, lse, s, sa);
#endif
  dispatch_seg(G, causal, variant, q, k, v, out, lse, s, sa);
}

#ifdef HETERO_SM100_EXPERIMENTS
#include "experiments.inc"
#endif

#include "varlen_entry.inc"

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hetero_attn_fwd", &hetero_attn_fwd,
        "hetero_attn_v1 forward (sm_100a): q, k, v, out, lse, causal, scale_log2_bits, variant");
  m.def("hetero_attn_fwd_seg", &hetero_attn_fwd_seg,
        "hetero_attn_segtree_v1 forward (sm_100a): q, k, v, out, lse, causal, scale_log2_bits, "
        "variant, seg_keys (0 = infinity = v1)");
  m.def("set_kv_pair", [](bool on) { g_kv_pair = on ? 1 : 0; },
        "schedule switch: 2-CTA clusters sharing K/V tiles by TMA multicast (default off)");
  m.def("get_kv_pair", []() { return g_kv_pair != 0; });
  m.def("set_two_cta", [](bool on) { g_two_cta = on ? 1 : 0; },
        "schedule switch: non-causal calls run cta_group::2 UMMA CTA pairs (default off)");
  m.def("get_two_cta", []() { return g_two_cta != 0; });
  m.def("set_corr", [](int mode) { TORCH_CHECK(mode >= 0 && mode <= 2, "corr mode 0-2"); g_corr = mode; },
        "schedule switch: four roles. 0 off, 1 FA4 handoff (the correction owns every O-ready\n"
        "arrival, rescale and the epilogue), 2 hybrid (softmax keeps the no-rescale arrival)");
  m.def("get_corr", []() { return g_corr; });
  m.def("set_persistent", [](bool on) { g_persist = on ? 1 : 0; },
        "schedule switch: non-causal calls run the persistent kernel (default off)");
  m.def("get_persistent", []() { return g_persist != 0; });
  m.def("set_persistent_auto", [](bool on) { g_persist_auto = on ? 1 : 0; },
        "production rule: variant A non-causal, Sk <= 4096, Sq >= 256/G -> persistent kernel "
        "(default on)");
  m.def("set_persist_causal", [](int mode) {
          TORCH_CHECK(mode >= 0 && mode <= 2, "persist_causal mode 0-2"); g_persist_causal = mode; },
        "production rule (R8): variant A causal -> persistent CLC kernel. 0 off, 1 rule (default: "
        "Sq >= 256/G and Sk <= kPersistCausalMaxSk), 2 every causal variant A call");
  m.def("get_persist_causal", []() { return g_persist_causal; });
  m.def("get_persistent_auto", []() { return g_persist_auto != 0; });
#ifdef HETERO_EMU_SWEEP
  m.def("set_sweep_sched_a", [](bool on) { g_sweep_sched_a = on ? 1 : 0; },
        "exp-mask sweep build: variant 1 runs the variant-A schedule/routes with its column set");
#endif
  m.def("set_cta_trace", [](at::Tensor t) {
          g_cta_trace = t.defined() && t.numel() ? reinterpret_cast<unsigned long long*>(t.data_ptr()) : nullptr;
        }, "diagnostic: int64 buffer [items][16] of %globaltimer stamps per work item (Params::cta_trace; empty tensor = off)");
  m.def("set_kv_pair_no_multicast", [](int on) { g_pair_no_multicast = on; },
        "diagnostic: kv-pair clusters + release protocol, but each CTA loads its own K/V");
  m.def("hetero_attn_fwd_varlen", &hetero_attn_fwd_varlen,
        "variable-length forward (sm_100a): q [T,Hq,D], k, v (paged [blocks,page,Hkv,D] + block_table, or\n"
        "packed [Tk,Hkv,D] + None), out [T,Hq,D], lse [T,Hq], cu_seqlens_q, seq_k, block_table, causal,\n"
        "scale_log2_bits, variant, seg_keys, max_seqlen_q, max_seqlen_k. Lengths are read on the device.");
  m.def("set_varlen_max_group", [](int g) {
          TORCH_CHECK(g == 1 || g == 2 || g == 4 || g == 8 || g == 16, "max group must be 1, 2, 4, 8 or 16");
          g_vl_max_group = g; },
        "ownership switch (tests): largest query-head group one launch of the variable-length entry packs\n"
        "(default 16). 1 = every query head its own launch. Bits must not change.");
  m.def("get_varlen_max_group", []() { return g_vl_max_group; });
  m.def("set_varlen_persist_causal", [](int mode) {
          TORCH_CHECK(mode >= 0 && mode <= 2, "varlen persist_causal mode 0-2"); g_vl_persist_causal = mode; },
        "ownership switch: head-dim-128 variant A causal variable-length launches run the persistent\n"
        "cluster-launch-control kernel. 0 off (default), 1 the dense rule on the host bounds\n"
        "(max_seqlen_q >= 256/G and max_seqlen_k <= 8192), 2 every such launch. Bits must not change.");
  m.def("get_varlen_persist_causal", []() { return g_vl_persist_causal; });
  m.def("set_varlen_zero_v_tail", [](bool on) { g_vl_zero_v_tail = on ? 1 : 0; },
        "variable-length entry: zero the V rows at or past a sequence's keys in shared memory\n"
        "(default on = RECIPE 2.1 literally). Off: only the sign of an all-zero P V sum may differ.");
  m.def("get_varlen_zero_v_tail", []() { return g_vl_zero_v_tail != 0; });
  m.def("set_varlen_compact", [](int mode) {
          TORCH_CHECK(mode >= 0 && mode <= 2, "varlen compact mode 0-2"); g_vl_compact = mode; },
        "ownership switch: grid index space of a variable-length launch. 0 rectangle\n"
        "(ceil(max_seqlen_q/ct) x nseq x Hkv), 2 compact ((T/ct + nseq) x Hkv), 1 (default) the\n"
        "smaller of the two, from the host bounds. Bits must not change.");
  m.def("get_varlen_compact", []() { return g_vl_compact; });
#ifdef HETERO_SM100_EXPERIMENTS
  m.def("hetero_attn_fwd_exp", &hetero_attn_fwd_exp, "experiment configurations (NOT the recipe)");
  m.def("hetero_attn_fwd_prof", &hetero_attn_fwd_prof, "experiment + clock64 counters");
#endif
}
