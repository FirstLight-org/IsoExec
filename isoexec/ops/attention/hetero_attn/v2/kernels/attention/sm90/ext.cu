// Variable-length forward of the heterogeneous attention recipe for H100 (sm_90a), IsoExec v2 tree.
// FA3-derived machinery (fa3/, BSD-3), numerics in hetero_sm90_softmax.cuh / hetero_sm90_segfold.cuh (RECIPE.md §2).
// Derived from upstream's attention/sm90/ext.cu, whose dense entries (hetero_attn_fwd / _seg / _pack) and 2-CTA
// cluster units are NOT built here: they stay in the vendored tree (the comparator). This extension is the
// variable-length kernel only (ownership only -- every row's bits are those of the dense entries on (its query,
// its sequence's keys)):
//   hetero_attn_fwd_varlen(q, k, v, out, lse, cu_seqlens_q, seq_k, block_table, causal, scale_log2_bits, variant,
//                          seg_keys, max_seqlen_q, max_seqlen_k)
//   q / out [T, Hq, D] bf16 token-packed, lse [T, Hq] fp32, cu_seqlens_q int32 [nseq + 1] (device).
//   D = 128 (key tile 128) or 256 (key tile 64, recipe v2: the same per-row program on 64-key tiles). Any GQA
//   ratio at both; PackGQA (ratios 2..16, hetero_sm90_pack.cuh) is an ownership choice of this entry (varlen_pack).
//   paged:  k / v [blocks, page, Hkv, D] (strided views ok), seq_k int32 [nseq] = keys per sequence,
//           block_table int32 [nseq, W]; page % key tile == 0 (refused otherwise).
//   packed: k / v [Tk, Hkv, D], seq_k int32 [nseq + 1] = cumulative key offsets, block_table None.
//   border(query i of sequence b) = causal ? clamp(k_b - q_b + i + 1, 0, k_b) : k_b (hetero_varlen.cuh).
//   Lengths, offsets and the block table are read on the device only: the host plans nothing and never syncs, so
//   the call can be captured in a CUDA graph and replayed over other lengths written into the same tensors.
//   variant 0 = mufu (A), 1 = emu25 (B). scale_log2_bits = uint32 bits of fp32 scale_log2. seg_keys = SEG
//   (multiple of the key tile; 0 = infinity = hetero_attn_v1).
//   max_seqlen_k: upper bound of every sequence's keys: chooses the Seg / non-Seg kernel (§2.6.4: one segment
//   is v1's bits in either) and sizes the per-CTA SegFold workspace. A sequence with MORE keys than the bound
//   (or than its block-table row / the packed tensor can address) fails loudly: its out rows and lse are NaN,
//   none of its keys is read (decided on the device; the host never reads a length).
//   max_seqlen_q: upper bound of every sequence's query rows. With nseq and the head count it bounds the work
//   tiles of the call, which routes a multi-segment call (fold path / split path, see varlen_split) and sizes the
//   split path's leaf workspace; on the split path a tile beyond that bound (an UNDERSTATED max_seqlen_q) gets
//   NaN rows, like a sequence beyond max_seqlen_k. The fold path and single-segment calls do not depend on it.
//   set_pack(mode): test override of the PackGQA choice (-1 auto, 0 unpacked, 1 packed whenever the ratio is 2..16).
//   set_split(mode): test override of the segment path (-1 auto, 0 fold, 1 split). set_tma_store(bool): O store.
//   Work tiles are found on the device (fa3/tile_scheduler.hpp, VarlenPersistentTileScheduler): no tile is
//   empty whatever the bounds are.
//
// Build: the instantiations live in inst_*.cu. When built with -DHETERO_SM90_SEPARATE_INST they are linked;
// otherwise this file includes them (single-source build -- slower, same code).
//
// Debug knob (environment): HETERO_SM90_NUM_SM=<n>     persistent grid size override
#if !defined(HETERO_SM90_SEPARATE_INST)
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_OPERATORS__
#ifndef NDEBUG
#define NDEBUG
#endif
#include "inst_mufu_nc.cu"
#include "inst_mufu_nc_pk.cu"
#include "inst_mufu_nc_seg.cu"
#include "inst_mufu_nc_seg_pk.cu"
#include "inst_mufu_c.cu"
#include "inst_mufu_c_pk.cu"
#include "inst_mufu_c_seg.cu"
#include "inst_mufu_c_seg_pk.cu"
#include "inst_emu25_nc.cu"
#include "inst_emu25_nc_pk.cu"
#include "inst_emu25_nc_seg.cu"
#include "inst_emu25_nc_seg_pk.cu"
#include "inst_emu25_c.cu"
#include "inst_emu25_c_pk.cu"
#include "inst_emu25_c_seg.cu"
#include "inst_emu25_c_seg_pk.cu"
#include "inst_mufu_nc_d256.cu"
#include "inst_mufu_nc_pk_d256.cu"
#include "inst_mufu_nc_seg_d256.cu"
#include "inst_mufu_nc_seg_pk_d256.cu"
#include "inst_mufu_c_d256.cu"
#include "inst_mufu_c_pk_d256.cu"
#include "inst_mufu_c_seg_d256.cu"
#include "inst_mufu_c_seg_pk_d256.cu"
#include "inst_emu25_nc_d256.cu"
#include "inst_emu25_nc_pk_d256.cu"
#include "inst_emu25_nc_seg_d256.cu"
#include "inst_emu25_nc_seg_pk_d256.cu"
#include "inst_emu25_c_d256.cu"
#include "inst_emu25_c_pk_d256.cu"
#include "inst_emu25_c_seg_d256.cu"
#include "inst_emu25_c_seg_pk_d256.cu"
#endif

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>

#include "hetero_sm90_api.h"
#include "hetero_sm90_segfold.cuh"
#include "hetero_sm90_split.cuh"

namespace {

int env_int(const char* name, int dflt) {
  const char* s = std::getenv(name);
  return (s && *s) ? std::atoi(s) : dflt;
}


// ------------------------------------------------------------------------------------------------- varlen

constexpr int key_tile(int64_t D) { return HETERO_SM90_VARLEN_KEY_TILE_OF(D); }  // numerical (recipe)
// float4 per SegFold node of head dim D (hetero_sm90::SegFoldT<D / 8, key tile>::kNodeF4)
constexpr int64_t node_f4(int64_t D) { return (D / 8 + 1) * 256; }
static_assert(node_f4(128) == hetero_sm90::SegFoldT<16, 128>::kNodeF4 && node_f4(256) == hetero_sm90::SegFoldT<32, HETERO_SM90_D256_KEY_TILE>::kNodeF4);
constexpr int kVlBlockM = HETERO_SM90_VARLEN_BLOCK_M;

int g_varlen_pack_mode = -1;  // -1 auto, 0 never, 1 whenever varlen_pack_supported
int g_varlen_tma_full = 1;    // O store of blocks fully inside a sequence: 1 TMA (default), 0 clipped stores (test)
constexpr int64_t kSplitAutoMaxBytes = int64_t(128) << 20;  // leaf workspace cap of the automatic choice
int g_varlen_split_mode = -1; // segment execution: -1 auto, 0 fold, 1 split whenever there is more than one segment

// PATH CHOICE of a multi-segment call (ownership, host bounds only; same bits either way). The fold path runs a
// work tile's segments in one CTA (key_tiles tile steps per tile); the split path (hetero_sm90_split.cuh) runs one
// item per (tile, segment) (seg_tiles steps each) and pays a second launch, the tile table, and one leaf store +
// one merge per segment. With the persistent scheduler equal work items run in whole waves of num_sm, so in tile
// steps (measured on H100, f2 split_tune: ~1.5 us a step, ~12 us fixed, ~2.3 us a segment):
//     fold   ceil(tiles / num_sm) * key_tiles
//     split  ceil(tiles * n_seg / num_sm) * seg_tiles + 8 + 1.5 * n_seg
// and the split path is taken when it is the smaller one (e.g. a 512-token chunk over 2 x 10240 keys; never a
// prefill batch, whose tiles already fill the device).
bool varlen_split(int64_t tile_bound, int64_t n_seg, int64_t seg_tiles, int64_t key_tiles, int64_t num_sm, int64_t node_bytes) {
  if (n_seg <= 1 || tile_bound <= 0) return false;
  if (g_varlen_split_mode >= 0) return g_varlen_split_mode == 1;
  if (num_sm <= 0 || tile_bound * n_seg * node_bytes > kSplitAutoMaxBytes) return false;
  const int64_t fold2 = 2 * ((tile_bound + num_sm - 1) / num_sm) * key_tiles;
  const int64_t split2 = 2 * ((tile_bound * n_seg + num_sm - 1) / num_sm) * seg_tiles + 16 + 3 * n_seg;
  return split2 <= fold2;
}

// PackGQA of the variable-length entry: any ratio G = Hq / Hkv in 2..16 (hetero_sm90_pack.cuh: a tile is 128 / G
// whole tokens x G heads; G = 3, 6, ... leave 128 % G padding rows).
bool varlen_pack_supported(int64_t hq, int64_t hkv) {
  if (hkv <= 0 || hq % hkv) return false;
  const int64_t g = hq / hkv;
  return g >= 2 && g <= 16;
}

// The static PackGQA choice of the variable-length entry (ownership only: same bits either way), both head dims.
// Packed tiles hold 128 / G tokens x G heads of one kv head, so a call has about as many packed tiles as unpacked
// ones when every sequence's token count is a multiple of 128 and fewer otherwise (ragged prefill, chunks,
// continuation); lengths are device data, so the choice is made from the geometry alone: packed whenever the
// padding rows cost at most 1/16 of a tile (every ratio up to 16 but 13). max_seqlen_q is not used.
bool varlen_pack(int64_t hq, int64_t hkv, int64_t max_seqlen_q, int64_t D = 128) {
  (void)max_seqlen_q; (void)D;
  if (!varlen_pack_supported(hq, hkv)) return false;
  if (g_varlen_pack_mode >= 0) return g_varlen_pack_mode == 1;
  return kVlBlockM % (hq / hkv) <= kVlBlockM / 16;
}

// The PackGQA choice of ONE call (ownership only: same bits either way; set_pack overrides). The geometry rule
// above, refined for a ratio with padding rows (128 % G != 0: 3, 5, 6, 7, ...). There a packed tile holds
// floor(128 / G) tokens, so when the sequences bring a multiple of 128 query tokens each (the chunk of a chunked
// prefill) the UNPACKED grid is the smaller one: at Hq / Hkv = 6 and 512 tokens, 4 * Hq = 24 tiles a (sequence, kv
// head) against ceil(512 / 21) = 25 packed. Equal work tiles run in whole waves of num_sm (the persistent
// scheduler), so a tile more than a wave holds costs a whole wave. From host statics only (T query rows over nseq
// sequences, taken as equal: lengths are device data): unpacked when that saves a whole wave of a call of at most
// kPackWaveMax waves. Measured on H100 against gqa_sm90 (retime r1, 11 interleaved rounds): 24 x 4 heads of 256,
// 4 x 512 tokens over 10240 keys, 400 packed tiles = 4 waves 0.95 ms, 384 unpacked = 3 waves 0.74 ms (gqa_sm90
// 0.82); 12 x 2, 8 x 512 over 2048: 0.178 / 0.156 ms (0.171). Longer calls measured within +-5 % either way and
// keep the geometry rule; ragged calls (continuation) have far fewer packed tiles and stay packed by this count.
constexpr int64_t kPackWaveMax = 8;
bool varlen_pack_call(int64_t hq, int64_t hkv, int64_t tq, int64_t nseq, int64_t max_seqlen_q, int64_t D, int64_t num_sm) {
  if (!varlen_pack(hq, hkv, max_seqlen_q, D)) return false;
  const int64_t g = hq / hkv;
  if (g_varlen_pack_mode >= 0 || kVlBlockM % g == 0 || nseq <= 0 || num_sm <= 0) return true;
  const int64_t tok = kVlBlockM / g;
  const int64_t t = (tq + nseq - 1) / nseq;  // tokens a sequence if they were equal
  const int64_t packed = nseq * hkv * ((t + tok - 1) / tok), unpacked = nseq * hq * ((t + kVlBlockM - 1) / kVlBlockM);
  const int64_t wp = (packed + num_sm - 1) / num_sm, wu = (unpacked + num_sm - 1) / num_sm;
  return !(wu < wp && wp <= kPackWaveMax);
}

template <bool Seg>
cudaError_t launch_varlen(int D, int variant, bool causal, bool pack, const HeteroAttnSm90VarlenParams& p, cudaStream_t stream) {
  if (D == 256) {
    if (variant == 0) {
      if (causal) return pack ? run_hetero_attn_sm90_varlen<0, true, Seg, true, 256>(p, stream) : run_hetero_attn_sm90_varlen<0, true, Seg, false, 256>(p, stream);
      return pack ? run_hetero_attn_sm90_varlen<0, false, Seg, true, 256>(p, stream) : run_hetero_attn_sm90_varlen<0, false, Seg, false, 256>(p, stream);
    }
    if (causal) return pack ? run_hetero_attn_sm90_varlen<1, true, Seg, true, 256>(p, stream) : run_hetero_attn_sm90_varlen<1, true, Seg, false, 256>(p, stream);
    return pack ? run_hetero_attn_sm90_varlen<1, false, Seg, true, 256>(p, stream) : run_hetero_attn_sm90_varlen<1, false, Seg, false, 256>(p, stream);
  }
  if (variant == 0) {
    if (causal) return pack ? run_hetero_attn_sm90_varlen<0, true, Seg, true, 128>(p, stream) : run_hetero_attn_sm90_varlen<0, true, Seg, false, 128>(p, stream);
    return pack ? run_hetero_attn_sm90_varlen<0, false, Seg, true, 128>(p, stream) : run_hetero_attn_sm90_varlen<0, false, Seg, false, 128>(p, stream);
  }
  if (causal) return pack ? run_hetero_attn_sm90_varlen<1, true, Seg, true, 128>(p, stream) : run_hetero_attn_sm90_varlen<1, true, Seg, false, 128>(p, stream);
  return pack ? run_hetero_attn_sm90_varlen<1, false, Seg, true, 128>(p, stream) : run_hetero_attn_sm90_varlen<1, false, Seg, false, 128>(p, stream);
}

// bf16 CUDA tensor of `dims` dims whose last is the contiguous head dim; TMA / 16-byte vector access needs a
// 16-byte aligned base and strides.
void check_bf16_view(const torch::Tensor& t, const char* name, int dims, int64_t kVlD) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.scalar_type() == at::kBFloat16, name, " must be bfloat16");
  TORCH_CHECK(t.dim() == dims && t.size(dims - 1) == kVlD, name, " must have ", dims, " dims with head dim ", kVlD);
  TORCH_CHECK(t.stride(dims - 1) == 1, name, " must have a contiguous head dim");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, " must be 16-byte aligned");
  for (int d = 0; d < dims - 1; ++d)
    TORCH_CHECK(t.size(d) <= 1 || (t.stride(d) > 0 && (t.stride(d) * 2) % 16 == 0), name,
                " strides must be positive multiples of 16 bytes");
}

void check_i32(const torch::Tensor& t, const char* name, const torch::Tensor& like) {
  TORCH_CHECK(t.is_cuda() && t.device() == like.device(), name, " must be a CUDA tensor on q's device");
  TORCH_CHECK(t.scalar_type() == at::kInt, name, " must be int32");
}

}  // namespace

void hetero_attn_fwd_varlen(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out, torch::Tensor lse,
                            torch::Tensor cu_seqlens_q, torch::Tensor seq_k, std::optional<torch::Tensor> block_table,
                            bool causal, int64_t scale_log2_bits, int64_t variant, int64_t seg_keys,
                            int64_t max_seqlen_q, int64_t max_seqlen_k) {
  const bool paged = block_table.has_value();
  TORCH_CHECK(q.dim() == 3 && (q.size(2) == 128 || q.size(2) == 256), "q must be [T, Hq, D] with head dim 128 or 256");
  const int64_t D = q.size(2);
  const int kVlTile = key_tile(D);
  check_bf16_view(q, "q", 3, D);
  check_bf16_view(out, "out", 3, D);
  check_bf16_view(k, "k", paged ? 4 : 3, D);
  check_bf16_view(v, "v", paged ? 4 : 3, D);
  TORCH_CHECK(k.sizes() == v.sizes(), "k and v must have the same shape");
  TORCH_CHECK(out.sizes() == q.sizes(), "out must have the shape of q");
  TORCH_CHECK(k.device() == q.device() && v.device() == q.device() && out.device() == q.device() && lse.device() == q.device(),
              "all tensors must be on q's device");
  const int64_t T = q.size(0), Hq = q.size(1), Hkv = k.size(paged ? 2 : 1);
  TORCH_CHECK(T < (int64_t(1) << 31) && Hq < (1 << 16), "q too large");
  TORCH_CHECK(Hkv > 0 && Hq % Hkv == 0, "Hq must be a multiple of Hkv");
  TORCH_CHECK(lse.is_cuda() && lse.scalar_type() == at::kFloat && lse.is_contiguous(), "lse must be contiguous fp32");
  TORCH_CHECK(lse.dim() == 2 && lse.size(0) == T && lse.size(1) == Hq, "lse must be [T, Hq]");
  check_i32(cu_seqlens_q, "cu_seqlens_q", q);
  check_i32(seq_k, "seq_k", q);
  TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_q.is_contiguous() && cu_seqlens_q.numel() >= 1, "cu_seqlens_q must be [nseq + 1]");
  const int64_t nseq = cu_seqlens_q.numel() - 1;
  TORCH_CHECK(seq_k.dim() == 1 && seq_k.is_contiguous() && seq_k.numel() == (paged ? nseq : nseq + 1),
              paged ? "seq_k must be [nseq] (keys per sequence) with a block table" : "seq_k must be [nseq + 1] (cumulative key offsets) without a block table");
  TORCH_CHECK(variant == 0 || variant == 1, "variant must be 0 (mufu) or 1 (emu25)");
  TORCH_CHECK(seg_keys >= 0 && seg_keys % kVlTile == 0, "seg_keys must be 0 or a positive multiple of ", kVlTile);
  TORCH_CHECK(max_seqlen_q >= 0 && max_seqlen_k >= 0 && max_seqlen_k < (int64_t(1) << 31), "bad max_seqlen");
  int64_t page = 0, table_stride = 0, kv_keys = k.size(0), kv_blocks = 1, bound_k = k.size(0);
  if (paged) {
    const torch::Tensor& bt = *block_table;
    check_i32(bt, "block_table", q);
    TORCH_CHECK(bt.dim() == 2 && bt.size(0) == nseq && (bt.size(1) <= 1 || bt.stride(1) == 1) && bt.stride(0) >= 0,
                "block_table must be [nseq, W] with contiguous rows");
    page = k.size(1);
    TORCH_CHECK(page > 0 && page % kVlTile == 0, "paged K/V: the page (", page, " keys) must be a multiple of the key tile (",
                kVlTile, "); serve this cache through the dense entry");
    table_stride = bt.stride(0);
    kv_keys = page;
    kv_blocks = k.size(0);
    bound_k = bt.size(1) * page;  // a sequence cannot hold more keys than its block-table row addresses
  }
  TORCH_CHECK(table_stride < (int64_t(1) << 31) && kv_keys < (int64_t(1) << 31) && kv_blocks < (int64_t(1) << 31), "K/V too large");
  const uint32_t sbits = uint32_t(scale_log2_bits);
  float scale_log2;
  std::memcpy(&scale_log2, &sbits, 4);

  c10::cuda::CUDAGuard device_guard(q.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 9 && props->minor == 0, "hetero sm90 kernel requires an sm_90 (H100/H800) GPU, got sm_",
              props->major, props->minor);
  if (T == 0 || Hq == 0 || nseq <= 0) return;

  HeteroAttnSm90VarlenParams p{};
  p.q = q.data_ptr(); p.k = k.data_ptr(); p.v = v.data_ptr(); p.o = out.data_ptr();
  p.lse = lse.data_ptr<float>();
  p.tq = int(T); p.hq = int(Hq); p.hkv = int(Hkv);
  p.q_row = q.stride(0); p.q_head = q.stride(1);
  p.o_row = out.stride(0); p.o_head = out.stride(1);
  p.max_seqlen_k = int(std::min<int64_t>(max_seqlen_k, bound_k));
  if (k.numel() == 0) {
    // No key anywhere: every row is +0 / -inf (max_seqlen_k = 0 keeps the kernel from loading K/V). The
    // descriptors still need a non-empty tensor; they are never used.
    p.k = p.v = q.data_ptr();
    p.kv_keys = kVlTile; p.kv_blocks = 1;
    p.k_key = p.v_key = q.stride(0); p.k_head = p.v_head = q.stride(1); p.k_blk = p.v_blk = q.stride(0);
    p.max_seqlen_k = 0;
  } else {
    p.kv_keys = int(kv_keys); p.kv_blocks = int(kv_blocks);
    if (paged) {
      p.k_blk = k.stride(0); p.k_key = k.stride(1); p.k_head = k.stride(2);
      p.v_blk = v.stride(0); p.v_key = v.stride(1); p.v_head = v.stride(2);
    } else {
      p.k_key = k.stride(0); p.k_head = k.stride(1); p.k_blk = k.stride(0) * std::max<int64_t>(k.size(0), 1);
      p.v_key = v.stride(0); p.v_head = v.stride(1); p.v_blk = v.stride(0) * std::max<int64_t>(v.size(0), 1);
    }
    if (p.kv_blocks == 1) {  // the stride of a size-1 dim is arbitrary (TMA still wants a 16-byte multiple)
      p.k_blk = p.k_key * p.kv_keys; p.v_blk = p.v_key * p.kv_keys;
    }
  }
  p.cu_q = cu_seqlens_q.data_ptr<int>();
  p.seq_k = seq_k.data_ptr<int>();
  p.table = paged ? block_table->data_ptr<int>() : nullptr;
  p.table_stride = int(table_stride); p.page = int(page); p.nseq = int(nseq);
  p.scale_log2 = scale_log2;
  p.num_sm = env_int("HETERO_SM90_NUM_SM", props->multiProcessorCount);
  p.device = q.get_device();
  p.tma_full_tiles = g_varlen_tma_full;
  const bool pack = varlen_pack_call(Hq, Hkv, T, nseq, max_seqlen_q, D, p.num_sm);
  p.pack_g = pack ? int(Hq / Hkv) : 1;

  // one zeroed claim counter per launch (inside a CUDA graph capture the fill is a recorded node)
  torch::Tensor semaphore = torch::zeros({1}, q.options().dtype(torch::kInt32));
  p.tile_count_semaphore = semaphore.data_ptr<int>();
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  // §2.6.4: a sequence of at most one segment is the leaf, i.e. v1's bits -- also inside the Seg kernel.
  const int64_t n_seg = seg_keys == 0 ? 1 : (int64_t(p.max_seqlen_k) + seg_keys - 1) / seg_keys;
  cudaError_t err;
  torch::Tensor ws, leaves, tiles;
  // work tiles of the call, from the host bounds: sequences x heads of the tile grid x blocks of max_seqlen_q tokens
  const int64_t tok_per_block = kVlBlockM / p.pack_g;
  const int64_t tile_bound = nseq * (pack ? Hkv : Hq) * ((std::max<int64_t>(max_seqlen_q, 0) + tok_per_block - 1) / tok_per_block);
  if (n_seg <= 1) {
    err = launch_varlen<false>(int(D), int(variant), causal, pack, p, stream);
  } else if (!varlen_split(tile_bound, n_seg, seg_keys / kVlTile, (int64_t(p.max_seqlen_k) + kVlTile - 1) / kVlTile, p.num_sm,
                           node_f4(D) * 16)) {
    p.seg_tiles = int(seg_keys / kVlTile);
    p.seg_nslots = hetero_sm90::SegFold::nslots(int(n_seg));
    ws = torch::empty({int64_t(p.num_sm) * p.seg_nslots * node_f4(D) * 4}, q.options().dtype(torch::kFloat32));
    p.seg_ws = ws.data_ptr();
    err = launch_varlen<true>(int(D), int(variant), causal, pack, p, stream);
  } else {
    // split path: leaves of (tile, segment) parked in `leaves`, then one combine CTA per tile slot folds them by
    // the same canonical tree (its SegFold stack lives in `ws`), finalizes and stores.
    TORCH_CHECK(tile_bound * n_seg < (int64_t(1) << 30), "hetero_attn_fwd_varlen: split workspace too large");
    p.seg_tiles = int(seg_keys / kVlTile);
    p.seg_nslots = hetero_sm90::SegFold::nslots(int(n_seg));
    ws = torch::empty({tile_bound * p.seg_nslots * node_f4(D) * 4}, q.options().dtype(torch::kFloat32));
    leaves = torch::empty({tile_bound * n_seg * node_f4(D) * 4}, q.options().dtype(torch::kFloat32));
    tiles = torch::zeros({tile_bound * 8}, q.options().dtype(torch::kInt32));
    p.seg_ws = ws.data_ptr();  // unused by the main kernel on this path (it must be non-null)
    p.split_nseg = int(n_seg); p.split_cap = int(tile_bound);
    p.split_ws = leaves.data_ptr(); p.split_tiles = tiles.data_ptr();
    err = launch_varlen<true>(int(D), int(variant), causal, pack, p, stream);
    if (err == cudaSuccess) {
      hetero_sm90::SplitCombineParams c{};
      c.tiles = static_cast<const int4*>(p.split_tiles);
      c.part_ws = static_cast<const float4*>(p.split_ws);
      c.fold_ws = static_cast<float4*>(p.seg_ws);
      c.nsplit = int(n_seg); c.seg_tiles = p.seg_tiles; c.seg_nslots = p.seg_nslots;
      c.block_m = kVlBlockM; c.pack_g = p.pack_g; c.causal = causal ? 1 : 0;
      c.scale_log2 = scale_log2;
      c.o = static_cast<uint16_t*>(p.o); c.o_row = p.o_row; c.o_head = p.o_head;
      c.lse = p.lse; c.hq = int(Hq);
      if (D == 128) hetero_sm90::split_combine_kernel<16, 128><<<int(tile_bound), 256, 0, stream>>>(c);
      else hetero_sm90::split_combine_kernel<32, HETERO_SM90_D256_KEY_TILE><<<int(tile_bound), 256, 0, stream>>>(c);
      err = cudaGetLastError();
    }
  }
  TORCH_CHECK(err == cudaSuccess, "hetero_attn sm90 varlen launch failed: ", cudaGetErrorString(err));
}

/** Test override of the variable-length entry's PackGQA choice: -1 auto, 0 unpacked, 1 packed when possible. */
void set_pack(int64_t mode) {
  TORCH_CHECK(mode >= -1 && mode <= 1, "set_pack: mode must be -1 (auto), 0 (unpacked) or 1 (packed)");
  g_varlen_pack_mode = int(mode);
}
int64_t get_pack() { return g_varlen_pack_mode; }
/** Test override of the segment execution path: -1 auto, 0 fold, 1 split whenever the call has > 1 segment. Same bits. */
void set_split(int64_t mode) {
  TORCH_CHECK(mode >= -1 && mode <= 1, "set_split: mode must be -1 (auto), 0 (fold) or 1 (split)");
  g_varlen_split_mode = int(mode);
}
/** Test override of the O store of blocks fully inside a sequence: 1 = TMA (default), 0 = clipped stores. Same bits. */
void set_tma_store(bool on) { g_varlen_tma_full = on ? 1 : 0; }
bool varlen_pack_choice(int64_t hq, int64_t hkv, int64_t max_seqlen_q, int64_t head_dim) {
  return varlen_pack(hq, hkv, max_seqlen_q, head_dim);
}
int64_t varlen_key_tile(int64_t head_dim) {
  TORCH_CHECK(head_dim == 128 || head_dim == 256, "head dim must be 128 or 256");
  return key_tile(head_dim);
}

int64_t hetero_attn_varlen_smem_bytes(int64_t variant, bool causal, bool seg, bool pack, int64_t head_dim) {
  TORCH_CHECK(head_dim == 128 || head_dim == 256, "head dim must be 128 or 256");
#define HETERO_VL_SMEM(V, C) (head_dim == 256 ? (seg ? (pack ? hetero_attn_sm90_varlen_smem_bytes<V, C, true, true, 256>() : hetero_attn_sm90_varlen_smem_bytes<V, C, true, false, 256>()) \
                                                     : (pack ? hetero_attn_sm90_varlen_smem_bytes<V, C, false, true, 256>() : hetero_attn_sm90_varlen_smem_bytes<V, C, false, false, 256>())) \
                              : seg ? (pack ? hetero_attn_sm90_varlen_smem_bytes<V, C, true, true, 128>() : hetero_attn_sm90_varlen_smem_bytes<V, C, true, false, 128>()) \
                                    : (pack ? hetero_attn_sm90_varlen_smem_bytes<V, C, false, true, 128>() : hetero_attn_sm90_varlen_smem_bytes<V, C, false, false, 128>()))
  if (variant == 0) return causal ? HETERO_VL_SMEM(0, true) : HETERO_VL_SMEM(0, false);
  return causal ? HETERO_VL_SMEM(1, true) : HETERO_VL_SMEM(1, false);
#undef HETERO_VL_SMEM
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
  m.def("pack_supported", &varlen_pack_supported, "PackGQA applicability of the varlen entry (Hq, Hkv): ratio 2..16");
  m.def("hetero_attn_fwd_varlen", &hetero_attn_fwd_varlen,
        "variable-length forward, sm_90a (q, k, v, out, lse, cu_seqlens_q, seq_k, block_table | None, causal, "
        "scale_log2_bits, variant, seg_keys, max_seqlen_q, max_seqlen_k)");
  m.def("set_pack", &set_pack, "varlen PackGQA choice override: -1 auto, 0 unpacked, 1 packed when possible");
  m.def("get_pack", &get_pack, "current varlen PackGQA override");
  m.def("set_split", &set_split, "varlen segment path override: -1 auto, 0 fold, 1 split (calls with > 1 segment)");
  m.def("set_tma_store", &set_tma_store, "varlen O store of full blocks: True TMA (default), False clipped stores");
  m.def("varlen_pack", &varlen_pack_choice, "the varlen entry's PackGQA choice for (Hq, Hkv, max_seqlen_q[, head_dim])",
        pybind11::arg("hq"), pybind11::arg("hkv"), pybind11::arg("max_seqlen_q"), pybind11::arg("head_dim") = 128);
  m.def("varlen_smem_bytes", &hetero_attn_varlen_smem_bytes, "shared memory per CTA (variant, causal, seg, pack[, head_dim])",
        pybind11::arg("variant"), pybind11::arg("causal"), pybind11::arg("seg"), pybind11::arg("pack"), pybind11::arg("head_dim") = 128);
  m.def("varlen_key_tile", &varlen_key_tile, "numerical key tile of a head dim (128 -> 128, 256 -> 64): page / seg_keys multiple");
  m.attr("VARLEN_HEAD_DIM") = HETERO_SM90_VARLEN_HEAD_DIM;
  m.attr("VARLEN_KEY_TILE") = HETERO_SM90_VARLEN_KEY_TILE;
  m.attr("VARLEN_HEAD_DIMS") = pybind11::make_tuple(128, 256);
}
