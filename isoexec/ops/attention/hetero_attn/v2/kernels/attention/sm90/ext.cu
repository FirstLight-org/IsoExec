// hetero_attn_v1 forward for H100 (sm_90a): FA3-derived (fa3/, BSD-3), numerics in hetero_sm90_softmax.cuh, RECIPE.md §2.
//   hetero_attn_fwd(q, k, v, out, lse, causal, scale_log2_bits, variant) -> None
//   q [B,Sq,Hq,128], k/v [B,Sk,Hkv,128] bf16 (head dim contiguous), out like q, lse [B,Hq,Sq] fp32.
//   variant 0 = mufu (A), 1 = emu25 (B). scale_log2_bits = uint32 bits of fp32 scale_log2.
// hetero_attn_segtree_v1 (RECIPE §2.6; same signature as attention/reference and attention/decode):
//   hetero_attn_fwd_seg(q, k, v, out, lse, causal, scale_log2_bits, variant, seg_keys)   seg_keys 0 = infinity
//   SEG = 0, or every row within one segment (Sk <= SEG), runs the v1 kernel (§2.6.4: those are v1's bits);
//   otherwise the Seg instantiations (segment reset + in-CTA fold, hetero_sm90_segfold.cuh) with a per-CTA
//   L2 workspace of SegFold::nslots(ceil(Sk / SEG)) x 68 KiB.
// PackGQA (R9; ownership only, same bits):
//   hetero_attn_fwd_pack(q, k, v, out, lse, causal, scale_log2_bits, variant, seg_keys, pack)
//   pack = 1: tiles of 128 packed (token, q head) rows of one kv head (needs pack_supported(Hq, Hkv): G = Hq/Hkv a
//   power of two <= 128); pack = 0: the unpacked kernel (= hetero_attn_fwd_seg). api.py picks per shape.
//
// Build: the instantiations live in inst_*.cu. When built with -DHETERO_SM90_SEPARATE_INST (build_info.py
// lists them as extra sources, compiled in parallel) they are linked; otherwise this file includes them
// (single-source build, e.g. api.load() with only ext.cu -- slower, same code).
//
// Debug knobs (environment): HETERO_SM90_NO_CLUSTER=1  never use the 2-CTA cluster (non-causal)
//                            HETERO_SM90_NUM_SM=<n>     persistent grid size override
#if !defined(HETERO_SM90_SEPARATE_INST)
// Single-source build: torch's -D__CUDA_NO_*__ flags are irrelevant to the kernel TUs but undo them as
// FA3's setup.py does, and make sure CUTLASS asserts are compiled out.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_OPERATORS__
#ifndef NDEBUG
#define NDEBUG
#endif
#include "inst_mufu_nc.cu"
#include "inst_mufu_c.cu"
#include "inst_mufu_nc_cl2.cu"
#include "inst_emu25_nc.cu"
#include "inst_emu25_c.cu"
#include "inst_emu25_nc_cl2.cu"
#include "inst_mufu_nc_seg.cu"
#include "inst_mufu_c_seg.cu"
#include "inst_mufu_nc_cl2_seg.cu"
#include "inst_emu25_nc_seg.cu"
#include "inst_emu25_c_seg.cu"
#include "inst_emu25_nc_cl2_seg.cu"
#include "inst_mufu_nc_pk.cu"
#include "inst_mufu_c_pk.cu"
#include "inst_emu25_nc_pk.cu"
#include "inst_emu25_c_pk.cu"
#include "inst_mufu_nc_seg_pk.cu"
#include "inst_mufu_c_seg_pk.cu"
#include "inst_emu25_nc_seg_pk.cu"
#include "inst_emu25_c_seg_pk.cu"
#endif

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

#include "hetero_sm90_api.h"
#include "hetero_sm90_segfold.cuh"

namespace {

int env_int(const char* name, int dflt) {
  const char* s = std::getenv(name);
  return (s && *s) ? std::atoi(s) : dflt;
}

void check_bf16_bshd(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.scalar_type() == at::kBFloat16, name, " must be bfloat16");
  TORCH_CHECK(t.dim() == 4 && t.size(3) == 128, name, " must be [B, S, H, 128]");
  TORCH_CHECK(t.stride(3) == 1, name, " must have a contiguous head dim");
  // TMA: 16-byte aligned base and strides
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, " must be 16-byte aligned");
  for (int d = 0; d < 3; ++d)
    TORCH_CHECK(t.size(d) == 1 || (t.stride(d) * 2) % 16 == 0, name, " strides must be multiples of 16 bytes");
}

bool pack_supported(int64_t hq, int64_t hkv) {
  if (hkv <= 0 || hq % hkv) return false;
  const int64_t g = hq / hkv;
  return g >= 1 && g <= 128 && (g & (g - 1)) == 0;
}

template <bool Seg>
cudaError_t launch(int variant, bool causal, bool use_cluster, bool pack, const HeteroAttnSm90Params& p,
                   cudaStream_t stream) {
  if (pack) {
    if (variant == 0) return causal ? run_hetero_attn_sm90<0, true, 1, Seg, true>(p, stream) : run_hetero_attn_sm90<0, false, 1, Seg, true>(p, stream);
    return causal ? run_hetero_attn_sm90<1, true, 1, Seg, true>(p, stream) : run_hetero_attn_sm90<1, false, 1, Seg, true>(p, stream);
  }
  if (variant == 0) {
    return causal ? run_hetero_attn_sm90<0, true, 1, Seg>(p, stream)
                  : (use_cluster ? run_hetero_attn_sm90<0, false, 2, Seg>(p, stream) : run_hetero_attn_sm90<0, false, 1, Seg>(p, stream));
  }
  return causal ? run_hetero_attn_sm90<1, true, 1, Seg>(p, stream)
                : (use_cluster ? run_hetero_attn_sm90<1, false, 2, Seg>(p, stream) : run_hetero_attn_sm90<1, false, 1, Seg>(p, stream));
}

// seg_keys = 0: hetero_attn_v1. seg_keys > 0: hetero_attn_segtree_v1 with SEG = seg_keys.
void run(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out, torch::Tensor lse, bool causal,
         int64_t scale_log2_bits, int64_t variant, int64_t seg_keys, bool pack = false) {
  check_bf16_bshd(q, "q");
  check_bf16_bshd(k, "k");
  check_bf16_bshd(v, "v");
  check_bf16_bshd(out, "out");
  TORCH_CHECK(k.sizes() == v.sizes(), "k and v must have the same shape");
  TORCH_CHECK(out.sizes() == q.sizes(), "out must have the shape of q");
  const int B = q.size(0), Sq = q.size(1), Hq = q.size(2), Sk = k.size(1), Hkv = k.size(2);
  TORCH_CHECK(k.size(0) == B, "batch mismatch");
  TORCH_CHECK(Hkv > 0 && Hq % Hkv == 0, "Hq must be a multiple of Hkv");
  TORCH_CHECK(lse.is_cuda() && lse.scalar_type() == at::kFloat && lse.is_contiguous(), "lse must be contiguous fp32");
  TORCH_CHECK(lse.dim() == 3 && lse.size(0) == B && lse.size(1) == Hq && lse.size(2) == Sq, "lse must be [B, Hq, Sq]");
  TORCH_CHECK(variant == 0 || variant == 1, "variant must be 0 (mufu) or 1 (emu25)");
  TORCH_CHECK(seg_keys >= 0 && seg_keys % 128 == 0, "seg_keys must be 0 or a positive multiple of 128");
  TORCH_CHECK(!pack || pack_supported(Hq, Hkv), "pack needs Hq / Hkv a power of two <= 128");
  const uint32_t sbits = uint32_t(scale_log2_bits);
  float scale_log2;
  std::memcpy(&scale_log2, &sbits, 4);

  c10::cuda::CUDAGuard device_guard(q.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 9 && props->minor == 0, "hetero sm90 kernel requires an sm_90 (H100/H800) GPU, got sm_",
              props->major, props->minor);
  if (B == 0 || Sq == 0 || Hq == 0) return;
  if (Sk == 0) {  // RECIPE §2.2: rows with no valid key
    out.zero_();
    lse.fill_(-INFINITY);
    return;
  }

  HeteroAttnSm90Params p{};
  p.q = q.data_ptr(); p.k = k.data_ptr(); p.v = v.data_ptr(); p.o = out.data_ptr();
  p.lse = lse.data_ptr<float>();
  p.b = B; p.sq = Sq; p.sk = Sk; p.hq = Hq; p.hkv = Hkv;
  p.q_row = q.stride(1); p.q_head = q.stride(2); p.q_batch = q.stride(0);
  p.k_row = k.stride(1); p.k_head = k.stride(2); p.k_batch = k.stride(0);
  p.v_row = v.stride(1); p.v_head = v.stride(2); p.v_batch = v.stride(0);
  p.o_row = out.stride(1); p.o_head = out.stride(2); p.o_batch = out.stride(0);
  p.scale_log2 = scale_log2;
  p.num_sm = env_int("HETERO_SM90_NUM_SM", props->multiProcessorCount);
  p.device = q.get_device();
  if (pack) { int l = 0; while ((Hkv << l) < Hq) ++l; p.pack_log2g = l; }

  torch::Tensor semaphore;
  if (causal) {
    semaphore = torch::zeros({1}, q.options().dtype(torch::kInt32));
    p.tile_count_semaphore = semaphore.data_ptr<int>();
  }
  const bool use_cluster = !pack && !causal && ((Sq + 127) / 128) % 2 == 0 && env_int("HETERO_SM90_NO_CLUSTER", 0) == 0;
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  // §2.6.4: with at most one segment per row (Sk <= SEG) the tree is the leaf, i.e. v1's bits.
  const int64_t n_seg = seg_keys == 0 ? 1 : (int64_t(Sk) + seg_keys - 1) / seg_keys;
  cudaError_t err;
  torch::Tensor ws;
  if (n_seg <= 1) {
    err = launch<false>(int(variant), causal, use_cluster, pack, p, stream);
  } else {
    p.seg_tiles = int(seg_keys / 128);
    p.seg_nslots = hetero_sm90::SegFold::nslots(int(n_seg));
    // one slot per persistent CTA (grid = num_sm rounded down to the cluster size); contents need no init
    ws = torch::empty({int64_t(hetero_sm90::SegFold::bytes(p.num_sm, int(n_seg)) / sizeof(float))},
                      q.options().dtype(torch::kFloat32));
    p.seg_ws = ws.data_ptr();
    err = launch<true>(int(variant), causal, use_cluster, pack, p, stream);
  }
  TORCH_CHECK(err == cudaSuccess, "hetero_attn sm90 launch failed: ", cudaGetErrorString(err));
}

}  // namespace

void hetero_attn_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out,
                     torch::Tensor lse, bool causal, int64_t scale_log2_bits, int64_t variant) {
  run(q, k, v, out, lse, causal, scale_log2_bits, variant, 0);
}

/** hetero_attn_segtree_v1 (RECIPE §2.6). seg_keys = SEG (multiple of 128); 0 = infinity, which equals v1. */
void hetero_attn_fwd_seg(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out,
                         torch::Tensor lse, bool causal, int64_t scale_log2_bits, int64_t variant,
                         int64_t seg_keys) {
  run(q, k, v, out, lse, causal, scale_log2_bits, variant, seg_keys);
}

/** PackGQA (R9): pack = true -> packed (token, q head) tiles; same bits as pack = false (ownership only). */
void hetero_attn_fwd_pack(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out,
                          torch::Tensor lse, bool causal, int64_t scale_log2_bits, int64_t variant,
                          int64_t seg_keys, bool pack) {
  run(q, k, v, out, lse, causal, scale_log2_bits, variant, seg_keys, pack);
}

// Diagnostics: (smem bytes per CTA) for (variant, causal, cluster)
int64_t hetero_attn_smem_bytes(int64_t variant, bool causal, int64_t cluster) {
  if (variant == 0) return causal ? hetero_attn_sm90_smem_bytes<0, true, 1>()
                                  : (cluster == 2 ? hetero_attn_sm90_smem_bytes<0, false, 2>() : hetero_attn_sm90_smem_bytes<0, false, 1>());
  return causal ? hetero_attn_sm90_smem_bytes<1, true, 1>()
                : (cluster == 2 ? hetero_attn_sm90_smem_bytes<1, false, 2>() : hetero_attn_sm90_smem_bytes<1, false, 1>());
}

#if defined(HETERO_SM90_TRACE) && !defined(HETERO_SM90_SEPARATE_INST)
// DIAGNOSTIC (trace build only): int64 buffer, g_trace[0] = record counter, records of 16 at +16 (hetero_sm90_trace.cuh).
void set_trace(torch::Tensor buf) {
  long long* ptr = buf.numel() ? reinterpret_cast<long long*>(buf.data_ptr()) : nullptr;
  C10_CUDA_CHECK(cudaMemcpyToSymbol(hetero_sm90::g_trace, &ptr, sizeof ptr));
}
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#if defined(HETERO_SM90_TRACE) && !defined(HETERO_SM90_SEPARATE_INST)
  m.def("set_trace", &set_trace, "diagnostic: per-item clock trace buffer (empty tensor = off)");
#endif
  m.def("hetero_attn_fwd", &hetero_attn_fwd,
        "hetero_attn_v1 forward, sm_90a (q, k, v, out, lse, causal, scale_log2_bits, variant)");
  m.def("hetero_attn_fwd_seg", &hetero_attn_fwd_seg,
        "hetero_attn_segtree_v1 forward, sm_90a (q, k, v, out, lse, causal, scale_log2_bits, variant, seg_keys)");
  m.def("hetero_attn_fwd_pack", &hetero_attn_fwd_pack,
        "PackGQA-capable forward, sm_90a (q, k, v, out, lse, causal, scale_log2_bits, variant, seg_keys, pack)");
  m.def("pack_supported", &pack_supported, "PackGQA applicability (Hq, Hkv)");
  m.def("smem_bytes", &hetero_attn_smem_bytes, "shared memory per CTA (variant, causal, cluster)");
}
