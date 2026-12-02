// Host-side interface between ext.cu (torch binding) and the CUTLASS/CuTe instantiations (inst_*.cu).
// Kept free of torch and CUTLASS includes so every translation unit compiles quickly and independently.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

struct HeteroAttnSm90Params {
  const void* q;  // [B, Sq, Hq, 128] bf16, unit stride in the head dim
  const void* k;  // [B, Sk, Hkv, 128] bf16
  const void* v;  // [B, Sk, Hkv, 128] bf16
  void* o;        // [B, Sq, Hq, 128] bf16
  float* lse;     // [B, Hq, Sq] fp32, contiguous
  int b, sq, sk, hq, hkv;
  // element strides (row, head, batch)
  int64_t q_row, q_head, q_batch;
  int64_t k_row, k_head, k_batch;
  int64_t v_row, v_head, v_batch;
  int64_t o_row, o_head, o_batch;
  float scale_log2;           // RECIPE §2: fp32(softmax_scale) * fp32(log2 e), host-computed
  int num_sm;                 // persistent grid size (rounded down to the cluster size)
  int device;
  int* tile_count_semaphore;  // causal (dynamic scheduler) only: one zeroed int32
  // hetero_attn_segtree_v1 (Seg instantiations only; RECIPE §2.6)
  int seg_tiles;              // SEG / 128 (> 0)
  int seg_nslots;             // SegFold nodes per CTA (hetero_sm90::SegFold::nslots(ceil(Sk / SEG)))
  void* seg_ws;               // >= num_sm * seg_nslots * SegFold::kNodeF4 float4 (16-byte aligned), any contents
  // PackGQA (Pack instantiations only): log2(Hq / Hkv); Hq / Hkv must be a power of two <= 128
  int pack_log2g;
};

// Variant: 0 = mufu (A), 1 = emu25 (B). ClusterM: 1, or 2 (non-causal only, needs ceil(Sq/128) even).
// Seg: false = hetero_attn_v1; true = hetero_attn_segtree_v1 with SEG = 128 * p.seg_tiles.
// Returns cudaSuccess or the launch error.
// Pack: PackGQA tiles (ClusterM = 1 only; Hq / Hkv = 2^pack_log2g <= 128), ownership only -- same bits.
template <int Variant, bool Causal, int ClusterM, bool Seg = false, bool Pack = false>
cudaError_t run_hetero_attn_sm90(const HeteroAttnSm90Params& p, cudaStream_t stream);

// Shared-memory bytes / threads per CTA of an instantiation (for diagnostics).
template <int Variant, bool Causal, int ClusterM, bool Seg = false, bool Pack = false>
int hetero_attn_sm90_smem_bytes();

// ------------------------------------------------------------------------------------------------- varlen
// Variable-length entry (IsoExec; attention/common/hetero_varlen.cuh). Sequence lengths, the packed query
// offsets and the block table are DEVICE memory the kernel reads; the host passes only shapes and bounds.
// Head dims served: 128 (key tile 128) and 256 (key tile 64,
// recipe v2), every GQA ratio, PackGQA or not (an ownership choice of the entry: ext.cu, varlen_pack).
#define HETERO_SM90_VARLEN_HEAD_DIM 128
#define HETERO_SM90_VARLEN_KEY_TILE 128
// The key tile is NUMERICAL (recipe): 64 at head dim 256. -DHETERO_SM90_D256_KEY_TILE=80 builds a TIMING-ONLY
// diagnostic (FA3's width; not the recipe's bits, packed K/V and seg_keys = 0 only) used to measure what 64 costs.
#ifndef HETERO_SM90_D256_KEY_TILE
#define HETERO_SM90_D256_KEY_TILE 64
#endif
#define HETERO_SM90_VARLEN_KEY_TILE_OF(D) ((D) == 128 ? 128 : HETERO_SM90_D256_KEY_TILE)
#define HETERO_SM90_VARLEN_BLOCK_M 128  // packed query rows per work tile  // numerical key tile of this head dim; `page` must be a multiple of it

struct HeteroAttnSm90VarlenParams {
  const void* q;  // [T, Hq, D] bf16 token-packed, unit stride in the head dim
  const void* k;  // paged [blocks, page, Hkv, D] | packed [Tk, Hkv, D] bf16 (any 16-byte-multiple strides)
  const void* v;
  void* o;        // [T, Hq, D] bf16
  float* lse;     // [T, Hq] fp32, contiguous
  int tq, hq, hkv;
  int kv_keys;    // paged: page; packed: Tk
  int kv_blocks;  // paged: blocks; packed: 1
  // element strides
  int64_t q_row, q_head, o_row, o_head;
  int64_t k_key, k_head, k_blk, v_key, v_head, v_blk;
  const int* cu_q;   // [nseq + 1]
  const int* seq_k;  // paged: [nseq] keys per sequence; packed: [nseq + 1] cumulative key offsets
  const int* table;  // paged: block table (row b at table + b * table_stride); packed: nullptr
  int table_stride, page, nseq;
  int max_seqlen_k;  // host bound: every k_len <= max_seqlen_k (a longer sequence gets NaN rows: no key is read)
  int tma_full_tiles;  // 1: O of a block fully inside its sequence leaves by TMA; 0: always the clipped stores
  // Split path (Seg kernels; hetero_sm90_split.cuh). split_nseg = 0: fold path. Otherwise one work item per
  // (work tile, segment < split_nseg); leaves go to split_ws [split_cap * split_nseg nodes], the tile table
  // split_tiles [split_cap * 2 int4, ZEROED by the caller] says which tiles the combine pass must finish.
  int split_nseg, split_cap;
  void* split_ws;
  void* split_tiles;
  float scale_log2;
  int num_sm, device;
  int* tile_count_semaphore;  // one zeroed int32 (both masks)
  int seg_tiles, seg_nslots;  // Seg only: SEG / KEY_TILE; SegFold::nslots(ceil(max_seqlen_k / SEG))
  void* seg_ws;               // Seg only: >= num_sm * seg_nslots * SegFold::kNodeF4 float4
  int pack_g;                 // Pack only: G = Hq / Hkv (any ratio 2..128; hetero_sm90_pack.cuh)
};

// Variant 0 = mufu (A), 1 = emu25 (B); Causal; Seg (segment reset + in-CTA fold; also correct for sequences of one
// segment); Pack (PackGQA tiles of 128 / G whole tokens x G heads). Any Hq % Hkv == 0 ratio in both forms.
template <int Variant, bool Causal, bool Seg, bool Pack, int HeadDim>
cudaError_t run_hetero_attn_sm90_varlen(const HeteroAttnSm90VarlenParams& p, cudaStream_t stream);

template <int Variant, bool Causal, bool Seg, bool Pack, int HeadDim>
int hetero_attn_sm90_varlen_smem_bytes();
