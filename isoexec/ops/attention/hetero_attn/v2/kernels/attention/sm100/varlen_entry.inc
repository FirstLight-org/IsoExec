// ---------------------------------------------------------------- IsoExec variable-length entry
// Included by ext.cu inside its anonymous namespace. Host side of `hetero_attn_fwd_varlen`: checks
// that read only shapes / strides / dtypes (never a length: no device-to-host copy, no
// synchronization, so the call is capturable in a CUDA graph), the TMA descriptors over the paged
// cache or the packed tensors, and one grid-kernel launch per query-head group (head dim 256: one
// launch over all groups).
//
// OWNERSHIP ONLY. The numerical program is the dense entries': hetero_attn_sm100_vl.cuh holds copies
// of the dense kernels in which only addressing changes (hetero_attn_sm100.cuh itself is the
// upstream file, untouched); head dim 256 is hetero_attn_sm100_d256.cuh.

// Ownership switch (tests): the largest query-head group one launch packs (1, 2, 4, 8 or 16).
int g_vl_max_group = 16;
// Ownership switch: variant A causal calls at head dim 128 run the persistent kernel with the
// cluster-launch-control schedule (the dense entries' R8 production form) instead of the grid
// kernel. 0 = off (default UNTIL the battery has passed with it on a B200: the grid kernel's VL form
// is the smaller change), 1 = the dense rule on the HOST BOUNDS (max_seqlen_q >= 256 / G and
// max_seqlen_k <= kPersistCausalMaxSk), 2 = every causal variant A launch.
int g_vl_persist_causal = 0;
// Ownership switch: the grid's index space (hetero_varlen_items.cuh). 0 = rectangle
// (ceil(max_seqlen_q / ct) x nseq x Hkv items, the dense order; a short sequence leaves items
// without work), 2 = compact ((T / ct + nseq) x Hkv items, at most nseq x Hkv without work),
// 1 (default) = whichever of the two grids is smaller, decided from the host bounds.
int g_vl_compact = 1;

/** 5-D map (feature 64, chunk D / 64, head, token, block) from explicit extents and strides (in
 *  BF16 elements). A size-1 axis gets its canonical nested stride (its tensor stride is free). */
CUtensorMap make_map_vl(const void* base, int head_dim, int64_t H, int64_t S, int64_t B,
                        int64_t stride_h, int64_t stride_s, int64_t stride_b, int head_box,
                        int token_box) {
  TORCH_CHECK(reinterpret_cast<uintptr_t>(base) % 16 == 0, "16 B aligned base");
  if (H == 1) stride_h = head_dim;
  if (S == 1) stride_s = H * stride_h;
  if (B == 1) stride_b = S * stride_s;
  TORCH_CHECK(stride_h >= head_dim && stride_s >= H * stride_h && stride_b >= S * stride_s,
              "K/V view: strides must nest feature < kv head < token < block (token-major pages)");
  for (int64_t st : {stride_h, stride_s, stride_b})
    TORCH_CHECK((st * 2) % 16 == 0, "strides must be 16 B aligned");
  // cuTensorMapEncodeTiled: every stride an integer multiple of the preceding one (64 features =
  // 128 B, then head, token, block). True for a contiguous tensor and for K / V taken as halves
  // of one [blocks, 2, page, Hkv, D] allocation.
  TORCH_CHECK(stride_h % 64 == 0 && stride_s % stride_h == 0 && stride_b % stride_s == 0,
              "K/V view: each stride must be a multiple of the next inner one (head stride a "
              "multiple of 64 elements)");
  CUtensorMap map;
  cuuint64_t dims[5] = {64, cuuint64_t(head_dim / 64), cuuint64_t(H), cuuint64_t(S), cuuint64_t(B)};
  cuuint64_t strides[4] = {128, cuuint64_t(stride_h * 2), cuuint64_t(stride_s * 2),
                           cuuint64_t(stride_b * 2)};
  cuuint32_t box[5] = {64, 1, cuuint32_t(head_box), cuuint32_t(token_box), 1};
  cuuint32_t steps[5] = {1, 1, 1, 1, 1};
  CUresult r = encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 5, const_cast<void*>(base), dims,
                           strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", int(r));
  return map;
}

/** One variable-length call, as the launches see it (host statics only). */
struct VarlenCall {
  const void* q = nullptr;        // [T, Hq, D]
  __nv_bfloat16* out = nullptr;   // [T, Hq, D]
  float* lse = nullptr;           // [T, Hq]
  int64_t T = 0;
  int head_dim = 128, Hq = 0, Hkv = 0, nseq = 0;
  int max_q = 0, max_k = 0;       // host upper bounds (grid / workspace sizing only)
  int kv_tokens = 0;              // extent of the K/V token axis (page, or Tk)
  float scale_log2 = 0.0f;
  hetero_attn::VarlenDesc vl = {nullptr, nullptr, nullptr, 0, 0, 0, 0};
  CUtensorMap mk128, mv128;       // token box 128 (D = 128)
  CUtensorMap mk64, mv64;         // token box 64 (D = 256)
  int device = 0;
};

/** Every grid kernel of the variable-length entry is launched with programmatic stream serialization (PDL): it
 *  may start while the previous grid in the stream runs, waits for it (griddepcontrol.wait) before any global
 *  access, and releases the next grid at once. Schedule only. */
template <typename Kern, typename... Args>
void launch_pdl(Kern kernel, unsigned grid, unsigned threads, size_t smem, Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

/** 0 / 1 for Params::vl_compact from the host bounds; ct = query tokens per CTA. */
int vl_compact_for(const VarlenCall& c, int m_blocks, int ct) {
  if (g_vl_compact == 0) return 0;
  if (g_vl_compact == 2) return 1;
  return c.T / ct + c.nseq < int64_t(m_blocks) * c.nseq ? 1 : 0;
}

/** %nsmid without touching the calling stream (which may be recording a CUDA graph): a private
 *  non-blocking stream and a raw device int. Once per device and process. */
int probe_nsmid_private() {
  cudaStream_t st = nullptr;
  C10_CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  int* dev = nullptr;
  C10_CUDA_CHECK(cudaMalloc(&dev, sizeof(int)));
  nsmid_kernel<<<1, 1, 0, st>>>(dev);
  C10_CUDA_CHECK(cudaGetLastError());
  int host = 0;
  C10_CUDA_CHECK(cudaMemcpyAsync(&host, dev, sizeof(int), cudaMemcpyDeviceToHost, st));
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  C10_CUDA_CHECK(cudaFree(dev));
  C10_CUDA_CHECK(cudaStreamDestroy(st));
  TORCH_CHECK(host > 0, "%nsmid");
  return host;
}

/** Backing slots of the in-CTA fold for the variable-length entry: [%nsmid][wave 2][depth] slots of
 *  `slot_floats` FP32. Grown, never shrunk, and a replaced buffer is NEVER freed: a recorded CUDA
 *  graph replays with the pointer it captured. */
float4* seg_workspace_vl(int device, int depth, int64_t slot_floats) {
  static std::mutex mu;
  static std::vector<at::Tensor> current(64);
  static std::vector<at::Tensor> retired;
  static std::vector<int> nsmid(64, 0);
  std::lock_guard<std::mutex> lock(mu);
  TORCH_CHECK(device >= 0 && device < 64, "device index");
  if (nsmid[device] == 0) nsmid[device] = probe_nsmid_private();
  const int64_t need = int64_t(nsmid[device]) * 2 * depth * slot_floats;
  if (!current[device].defined() || current[device].numel() < need) {
    if (current[device].defined()) retired.push_back(current[device]);
    current[device] = at::empty({need}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, device));
  }
  return reinterpret_cast<float4*>(current[device].data_ptr<float>());
}

// ---- head dim 256 (hetero_attn_sm100_d256.cuh): 64-key tiles, one wave of 128 rows per CTA
template <int G, uint64_t EMU, bool CAUSAL, bool SEG>
void launch_d256(const VarlenCall& c, int hq_off, int groups, const SegArgs& sa) {
  auto kernel = hetero_attn_sm100_d256_kernel<G, EMU, CAUSAL, SEG>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        int(sizeof(Shared256))));
    configured = true;
  }
  constexpr int cta_tokens = 128 / G;
  ParamsVL p;
  p.B = c.nseq; p.Sq = 0; p.Sk = 0;  // per sequence, on the device
  p.Hq = c.Hq; p.Hkv = c.Hkv;
  p.m_blocks = (c.max_q + cta_tokens - 1) / cta_tokens;
  p.scale_log2 = c.scale_log2;
  p.out = c.out;
  p.lse = c.lse;
  p.prof = nullptr;
  p.no_multicast = 0;
  p.cta_trace = nullptr;
  p.seg_tiles = sa.tiles;
  p.seg_depth = sa.depth;
  p.seg_ws = sa.ws;
  p.vl = c.vl;
  p.vl.causal = CAUSAL ? 1 : 0;
  p.hq_ratio = c.Hq / c.Hkv;
  p.hq_off = hq_off;
  p.hq_groups = groups;
  p.kv_oob_token = c.kv_tokens;
  p.vl_max_k = c.max_k;
  TORCH_CHECK(SEG == (sa.ws != nullptr), "SEG needs its workspace");
  // Q: the packed [T, Hq, 256] tensor; a tile = 128 / G tokens x G heads, four 64-feature chunks.
  const CUtensorMap mq = make_map_vl(c.q, 256, c.Hq, c.T, 1, 256, int64_t(c.Hq) * 256,
                                     c.T * int64_t(c.Hq) * 256, G, 128 / G);
  p.vl_compact = vl_compact_for(c, p.m_blocks, cta_tokens);
  const int64_t grid = vl_grid_items(p.vl_compact, c.T, c.nseq, p.m_blocks, c.Hkv, cta_tokens) * groups;
  TORCH_CHECK(grid < (1ll << 31), "grid too large");
  if (grid == 0) return;
  launch_pdl(kernel, unsigned(grid), kThreads256, sizeof(Shared256), mq, c.mk64, c.mv64, p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int G>
void dispatch_d256(const VarlenCall& c, bool causal, int64_t variant, int hq_off, int groups,
                   const SegArgs& sa) {
  const bool seg = sa.ws != nullptr;
  if (variant == 0) {
    if (seg) {
      if (causal) launch_d256<G, kEmuNone, true, true>(c, hq_off, groups, sa);
      else launch_d256<G, kEmuNone, false, true>(c, hq_off, groups, sa);
    } else {
      if (causal) launch_d256<G, kEmuNone, true, false>(c, hq_off, groups, sa);
      else launch_d256<G, kEmuNone, false, false>(c, hq_off, groups, sa);
    }
  } else {
    if (seg) {
      if (causal) launch_d256<G, kEmuVariantB, true, true>(c, hq_off, groups, sa);
      else launch_d256<G, kEmuVariantB, false, true>(c, hq_off, groups, sa);
    } else {
      if (causal) launch_d256<G, kEmuVariantB, true, false>(c, hq_off, groups, sa);
      else launch_d256<G, kEmuVariantB, false, false>(c, hq_off, groups, sa);
    }
  }
}

void launch_varlen_d256(const VarlenCall& c, bool causal, int64_t variant, int g, int hq_off, int groups,
                        const SegArgs& sa) {
  switch (g) {
    case 1: return dispatch_d256<1>(c, causal, variant, hq_off, groups, sa);
    case 2: return dispatch_d256<2>(c, causal, variant, hq_off, groups, sa);
    case 4: return dispatch_d256<4>(c, causal, variant, hq_off, groups, sa);
    case 8: return dispatch_d256<8>(c, causal, variant, hq_off, groups, sa);
    default: return dispatch_d256<16>(c, causal, variant, hq_off, groups, sa);
  }
}

template <int G, uint64_t EMU, bool CAUSAL, uint64_t OPT>
void launch_varlen(const VarlenCall& c, int hq_off, const SegArgs& sa) {
  auto kernel = hetero_attn_sm100_vl_kernel<G, EMU, CAUSAL, OPT>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        int(sizeof(Shared))));
    configured = true;
  }
  constexpr int cta_tokens = 256 / G;
  ParamsVL p;
  p.B = c.nseq; p.Sq = 0; p.Sk = 0;  // per sequence, on the device
  p.Hq = c.Hq; p.Hkv = c.Hkv;
  p.m_blocks = (c.max_q + cta_tokens - 1) / cta_tokens;
  p.scale_log2 = c.scale_log2;
  p.out = c.out;
  p.lse = c.lse;
  p.prof = nullptr;
  p.no_multicast = 0;
  p.cta_trace = nullptr;
  p.seg_tiles = sa.tiles;
  p.seg_depth = sa.depth;
  p.seg_ws = sa.ws;
  p.vl = c.vl;
  p.vl.causal = CAUSAL ? 1 : 0;
  p.hq_ratio = c.Hq / c.Hkv;
  p.hq_off = hq_off;
  p.kv_oob_token = c.kv_tokens;
  p.vl_max_k = c.max_k;
  TORCH_CHECK(((OPT & kOptSeg) != 0) == (sa.ws != nullptr), "kOptSeg needs its workspace");
  // Q: the packed [T, Hq, 128] tensor as one "batch" of T tokens; a tile = 128 / G tokens x G heads.
  const CUtensorMap mq = make_map_vl(c.q, 128, c.Hq, c.T, 1, 128, int64_t(c.Hq) * 128,
                                     c.T * int64_t(c.Hq) * 128, G, 128 / G);
  p.vl_compact = vl_compact_for(c, p.m_blocks, cta_tokens);
  const int64_t grid = vl_grid_items(p.vl_compact, c.T, c.nseq, p.m_blocks, c.Hkv, cta_tokens);
  TORCH_CHECK(grid < (1ll << 31), "grid too large");
  if (grid == 0) return;
  launch_pdl(kernel, unsigned(grid), threads_of<OPT>(), sizeof(Shared), mq, c.mk128, c.mv128, p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

/** The persistent causal kernel (cluster launch control) on a variable-length call: one CTA per
 *  item; a CTA whose item is empty exits at once, the others steal and skip. */
template <int G, uint64_t OPT>
void launch_varlen_persistent(const VarlenCall& c, int hq_off, const SegArgs& sa) {
  auto kernel = hetero_attn_sm100_persistent_vl_kernel<G, kEmuNone, OPT, true>;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        kPersistSmem));
    configured = true;
  }
  constexpr int cta_tokens = 256 / G;
  ParamsVL p;
  p.B = c.nseq; p.Sq = 0; p.Sk = 0;  // per sequence, on the device
  p.Hq = c.Hq; p.Hkv = c.Hkv;
  p.m_blocks = (c.max_q + cta_tokens - 1) / cta_tokens;
  p.scale_log2 = c.scale_log2;
  p.out = c.out;
  p.lse = c.lse;
  p.prof = nullptr;
  p.no_multicast = 0;
  p.cta_trace = nullptr;
  p.seg_tiles = sa.tiles;
  p.seg_depth = sa.depth;
  p.seg_ws = sa.ws;
  p.vl = c.vl;
  p.vl.causal = 1;
  p.hq_ratio = c.Hq / c.Hkv;
  p.hq_off = hq_off;
  p.kv_oob_token = c.kv_tokens;
  p.vl_max_k = c.max_k;
  TORCH_CHECK(((OPT & kOptSeg) != 0) == (sa.ws != nullptr), "kOptSeg needs its workspace");
  const CUtensorMap mq = make_map_vl(c.q, 128, c.Hq, c.T, 1, 128, int64_t(c.Hq) * 128,
                                     c.T * int64_t(c.Hq) * 128, G, 128 / G);
  p.vl_compact = vl_compact_for(c, p.m_blocks, cta_tokens);
  const int64_t items = vl_grid_items(p.vl_compact, c.T, c.nseq, p.m_blocks, c.Hkv, cta_tokens);
  TORCH_CHECK(items < (1ll << 31), "grid too large");
  if (items == 0) return;
  launch_pdl(kernel, unsigned(items), threads_of<OPT>(), kPersistSmem, mq, c.mk128, c.mv128, p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int G>
void dispatch_varlen(const VarlenCall& c, bool causal, int64_t variant, int hq_off,
                     const SegArgs& sa) {
  const bool seg = sa.ws != nullptr;
  // Routing from host bounds only (the same inside and outside a CUDA-graph capture).
  if (causal && variant == 0 && g_vl_persist_causal != 0 &&
      (g_vl_persist_causal == 2 || (c.max_q >= 256 / G && c.max_k <= kPersistCausalMaxSk))) {
    if (seg) launch_varlen_persistent<G, kScheduleA | kOptSeg>(c, hq_off, sa);
    else launch_varlen_persistent<G, kScheduleA>(c, hq_off, sa);
    return;
  }
  if (variant == 0) {
    if (seg) {
      if (causal) launch_varlen<G, kEmuNone, true, kScheduleA | kOptSeg>(c, hq_off, sa);
      else launch_varlen<G, kEmuNone, false, kScheduleA | kOptSeg>(c, hq_off, sa);
    } else {
      if (causal) launch_varlen<G, kEmuNone, true, kScheduleA>(c, hq_off, sa);
      else launch_varlen<G, kEmuNone, false, kScheduleA>(c, hq_off, sa);
    }
  } else {
    if (seg) {
      if (causal) launch_varlen<G, kEmuVariantB, true, kScheduleB | kOptSeg>(c, hq_off, sa);
      else launch_varlen<G, kEmuVariantB, false, kScheduleB | kOptSeg>(c, hq_off, sa);
    } else {
      if (causal) launch_varlen<G, kEmuVariantB, true, kScheduleB>(c, hq_off, sa);
      else launch_varlen<G, kEmuVariantB, false, kScheduleB>(c, hq_off, sa);
    }
  }
}

void hetero_attn_fwd_varlen(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor out,
                            at::Tensor lse, at::Tensor cu_seqlens_q, at::Tensor seq_k,
                            py::object block_table, bool causal, int64_t scale_log2_bits,
                            int64_t variant, int64_t seg_keys, int64_t max_seqlen_q,
                            int64_t max_seqlen_k) {
  // ---- shapes, dtypes, strides: host statics only. NOTHING below reads a tensor's contents.
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3 && q.is_contiguous(),
              "q must be a contiguous CUDA BF16 [T, Hq, D] tensor");
  const int64_t T = q.size(0), Hq = q.size(1), D = q.size(2);
  TORCH_CHECK(D == 128 || D == 256, "head dim must be 128 or 256, got ", D);
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.sizes() == q.sizes() &&
              out.is_contiguous(), "out must be contiguous BF16 like q");
  TORCH_CHECK(lse.is_cuda() && lse.scalar_type() == at::kFloat && lse.is_contiguous() &&
              lse.dim() == 2 && lse.size(0) == T && lse.size(1) == Hq,
              "lse must be FP32 [T, Hq] contiguous");
  const bool paged = !block_table.is_none();
  const at::Tensor table = paged ? block_table.cast<at::Tensor>() : at::Tensor();
  TORCH_CHECK(k.is_cuda() && v.is_cuda() && k.scalar_type() == at::kBFloat16 &&
              v.scalar_type() == at::kBFloat16 && k.sizes() == v.sizes() &&
              k.dim() == (paged ? 4 : 3) && k.size(-1) == D && k.stride(-1) == 1 &&
              v.stride(-1) == 1,
              "k, v must be CUDA BF16 [blocks, page, Hkv, D] with a block table, or [Tk, Hkv, D] "
              "without, last dim contiguous");
  TORCH_CHECK(k.get_device() == q.get_device() && v.get_device() == q.get_device() &&
              out.get_device() == q.get_device() && lse.get_device() == q.get_device(),
              "all tensors on one device");
  const int64_t Hkv = k.size(-2);
  TORCH_CHECK(Hkv >= 1 && Hq >= 1 && Hq % Hkv == 0, "Hq % Hkv");
  TORCH_CHECK(cu_seqlens_q.is_cuda() && cu_seqlens_q.scalar_type() == at::kInt &&
              cu_seqlens_q.dim() == 1 && cu_seqlens_q.is_contiguous() && cu_seqlens_q.size(0) >= 1 &&
              cu_seqlens_q.get_device() == q.get_device(),
              "cu_seqlens_q must be a contiguous CUDA int32 vector [nseq + 1]");
  const int64_t nseq = cu_seqlens_q.size(0) - 1;
  TORCH_CHECK(seq_k.is_cuda() && seq_k.scalar_type() == at::kInt && seq_k.dim() == 1 &&
              seq_k.is_contiguous() && seq_k.size(0) == (paged ? nseq : nseq + 1) &&
              seq_k.get_device() == q.get_device(),
              "seq_k must be a contiguous CUDA int32 vector: keys per sequence [nseq] (paged) or "
              "cumulative key offsets [nseq + 1] (packed)");
  TORCH_CHECK(variant == 0 || variant == 1, "variant must be 0 (mufu) or 1 (emu25)");
  const int64_t tile = D == 128 ? 128 : 64;  // the numerical key tile T(D)
  TORCH_CHECK(seg_keys >= 0 && seg_keys % tile == 0,
              "seg_keys must be 0 or a positive multiple of the key tile ", tile, ", got ", seg_keys);
  TORCH_CHECK(max_seqlen_q >= 0 && max_seqlen_k >= 0, "max_seqlen_q / max_seqlen_k are upper bounds");
  TORCH_CHECK(T < (int64_t(1) << 31) && nseq < (int64_t(1) << 31), "T / nseq too large");

  const at::cuda::CUDAGuard guard(q.device());
  VarlenCall c;
  c.q = q.data_ptr();
  c.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  c.lse = lse.data_ptr<float>();
  c.T = T;
  c.head_dim = int(D);
  c.Hq = int(Hq);
  c.Hkv = int(Hkv);
  c.nseq = int(nseq);
  c.scale_log2 = bits_to_float(scale_log2_bits);
  c.device = int(q.get_device());
  c.vl.cu_q = cu_seqlens_q.data_ptr<int>();
  c.vl.seq_k = seq_k.data_ptr<int>();
  c.vl.nseq = int(nseq);
  c.vl.causal = causal ? 1 : 0;
  int64_t k_capacity;  // keys one sequence can hold (bounds max_seqlen_k)
  int64_t kH, kS, kB, k_sh, k_ss, k_sb, v_sh, v_ss, v_sb;
  if (paged) {
    TORCH_CHECK(table.is_cuda() && table.scalar_type() == at::kInt && table.dim() == 2 &&
                table.size(0) >= nseq && (table.size(1) <= 1 || table.stride(1) == 1) &&
                table.get_device() == q.get_device(),
                "block_table must be CUDA int32 [nseq, blocks] with contiguous rows");
    const int64_t page = k.size(1);
    TORCH_CHECK(page % 128 == 0 && page >= 128 && page < (int64_t(1) << 30),
                "paged K/V: the page (", page, " tokens) must be a multiple of 128 (a key tile "
                "never crosses a page)");
    c.vl.table = table.data_ptr<int>();
    c.vl.table_stride = int(table.stride(0));
    c.vl.page = int(page);
    c.kv_tokens = int(page);
    k_capacity = table.size(1) * page;
    kH = Hkv; kS = page; kB = k.size(0);
    k_sh = k.stride(2); k_ss = k.stride(1); k_sb = k.stride(0);
    v_sh = v.stride(2); v_ss = v.stride(1); v_sb = v.stride(0);
  } else {
    TORCH_CHECK(k.size(0) < (int64_t(1) << 31), "Tk too large");
    c.vl.table = nullptr;
    c.vl.table_stride = 0;
    c.vl.page = 0;
    c.kv_tokens = int(k.size(0));
    k_capacity = k.size(0);
    kH = Hkv; kS = k.size(0); kB = 1;
    k_sh = k.stride(1); k_ss = k.stride(0); k_sb = kS * k_ss;
    v_sh = v.stride(1); v_ss = v.stride(0); v_sb = kS * v_ss;
  }
  // Overstated bounds change no bit; clamp them to what the tensors can hold (smaller grids). A sequence with
  // more keys than c.max_k is POISONED on the device (ParamsVL::vl_max_k, vl_seq): NaN rows, like sm_90a / decode.
  c.max_q = int(std::min<int64_t>(max_seqlen_q, T));
  c.max_k = int(std::min<int64_t>(max_seqlen_k, k_capacity));
  if (T == 0 || nseq == 0 || c.max_q == 0) return;
  TORCH_CHECK(kS >= 1 && kB >= 1, "empty K/V tensor");
  if (D == 128) {
    c.mk128 = make_map_vl(k.data_ptr(), 128, kH, kS, kB, k_sh, k_ss, k_sb, 1, 128);
    c.mv128 = make_map_vl(v.data_ptr(), 128, kH, kS, kB, v_sh, v_ss, v_sb, 1, 128);
  } else {
    c.mk64 = make_map_vl(k.data_ptr(), 256, kH, kS, kB, k_sh, k_ss, k_sb, 1, 64);
    c.mv64 = make_map_vl(v.data_ptr(), 256, kH, kS, kB, v_sh, v_ss, v_sb, 1, 64);
  }

  // §2.6.4: a call whose longest row fits one segment IS the unsegmented program (decided from the
  // host bound: a segmented kernel on single-segment rows runs exactly the unsegmented code path).
  SegArgs sa;
  if (seg_keys > 0 && c.max_k > seg_keys) {
    TORCH_CHECK(seg_keys / tile < (1 << 30), "seg_keys too large");
    // Segments of the longest row the K/V tensors can hold (NOT of max_seqlen_k: the tree depth
    // sizes the fold's workspace, which a row longer than the caller's bound must not overrun).
    const int64_t n_max = (k_capacity + seg_keys - 1) / seg_keys;
    TORCH_CHECK(n_max < (int64_t(1) << kSegMaxDepth), "too many segments per row: ", n_max);
    int depth = 0;  // floor(log2(n_max)) + 1 pending nodes at most
    while ((int64_t(1) << depth) <= n_max) ++depth;
    sa.tiles = int(seg_keys / tile);
    sa.depth = depth;
    sa.ws = seg_workspace_vl(c.device, depth, int64_t(D / 4) * 128 * 4);
  }

  const int ratio = int(Hq / Hkv);
  if (D == 256) {
    // Head dim 256: ONE launch over ratio / g groups of g query heads, g = the largest power of two (<=
    // g_vl_max_group) dividing the ratio (ratio 6: three groups of 2), so every group's items share one grid and
    // its waves (ownership only).
    int g = 1;
    while (ratio % (2 * g) == 0 && 2 * g <= g_vl_max_group) g *= 2;
    launch_varlen_d256(c, causal, variant, g, 0, ratio / g, sa);
    return;
  }
  // Query-head groups: Hq / Hkv = sum of powers of two (each <= g_vl_max_group), largest first.
  // Group [off, off + g) of every kv head is one launch packing g query heads per token.
  for (int off = 0; off < ratio;) {
    int g = 1;
    while (2 * g <= ratio - off && 2 * g <= g_vl_max_group) g *= 2;
    switch (g) {
      case 1: dispatch_varlen<1>(c, causal, variant, off, sa); break;
      case 2: dispatch_varlen<2>(c, causal, variant, off, sa); break;
      case 4: dispatch_varlen<4>(c, causal, variant, off, sa); break;
      case 8: dispatch_varlen<8>(c, causal, variant, off, sa); break;
      default: dispatch_varlen<16>(c, causal, variant, off, sa); break;
    }
    off += g;
  }
}
