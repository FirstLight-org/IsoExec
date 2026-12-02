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
