// Reference kernel of recipe `hetero_attn_v1` (kernels/RECIPE.md §2): FA2-style mma.sync m16n8k16.
// Runs unchanged on sm_90a and sm_100a; mma.sync K16 == wgmma K16 == tcgen05 K16 (A2-B), MUFU equal
// (SFU-X), so this kernel is the oracle for both architectures. Speed is not a goal.
//
// One warp = 16 query rows of one (b, hq); CTA = 4 warps = 64 rows; K/V tiles of 128 keys in SMEM.
// Accumulator layout: quad lane q holds columns 8j+2q, 8j+2q+1 of rows g and g+8 (g = lane/4), i.e.
// the quad layout of attention/common/hetero_softmax.cuh.
//
// Item to cross-check (documented deviation in mechanism, not in recipe): the recipe's first PV of a
// row is issued "accumulate off" (tensor core zero seed). mma.sync has no accumulate flag, so the
// reference passes C = +0. This is equal iff "+0 seed == no seed" for the tensor core, which the
// A2-B evidence supports (mma.sync with C = +0 matched wgmma/tcgen05 first updates); the only
// conceivable difference is the sign of an all-(-0) dot product. Same for the first QK K16 step.
//
// Entry point (same name/signature as attention/sm90/ext.cu and attention/sm100/ext.cu):
//   hetero_attn_fwd(q, k, v, out, lse, causal, scale_log2_bits, variant)
// hetero_attn_segtree_v1 (RECIPE §2.6; same signature as attention/decode/ext.cu, and the interface the prefill
// kernels' segment folds are to expose):
//   hetero_attn_fwd_seg(q, k, v, out, lse, causal, scale_log2_bits, variant, seg_keys)   seg_keys 0 = infinity = v1
// Each segment's leaf is ref_tile over the segment's tiles from a fresh state; leaves are merged per row by
// hetero_segtree.cuh's SegTreeCounter (the canonical adjacent-pair tree), the root finalized by §2.4.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include "hetero_softmax.cuh"
#include "hetero_segtree.cuh"
#include "hetero_varlen.cuh"
#include <optional>
#include <pybind11/stl.h>

using namespace hetero_attn;

namespace {

constexpr int kRowsPerWarp = 16, kWarps = 4, kRowsPerCta = kRowsPerWarp * kWarps;
constexpr int kD = 128, kTile = 128, kLd = kD + 8;  // padded SMEM row (u16 elements)

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/** Last valid key of query row i (§2.1), or -1 if none / padding row. */
__device__ __forceinline__ int last_key(int i, int Sq, int Sk, bool causal) {
  if (i >= Sq) return -1;
  int lk = Sk - 1;
  if (causal) lk = min(lk, i + Sk - Sq);
  return lk;
}

// One KV tile of §2.3 for the warp's two quad rows (ra = r0+g, rb = r0+g+8): S = QK^T, mask, softmax,
// O rescale (or the +0 seed when `first`: the first tile of the row's chain / of a segment), O += PV.
// Shared by the v1 kernel and the segment-tree kernel (each segment's leaf is this, from a fresh state).
template <int V, bool kRow>
__device__ __forceinline__ void ref_tile(int t, bool first, const uint16_t* Ks, const uint16_t* Vs,
                                         const uint32_t (&qa)[8][4], int lka, int lkb, RowState& sa,
                                         RowState& sb, RowState& srow, float (&o)[16][4], float scale_log2,
                                         float* Sw, uint32_t* Pw, float* Aw, int lane, int g, int qd) {
  // §2.3 step 1: S = Q K^T, ascending K16 chain over features, from +0.
  float s[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const uint16_t* kr = Ks + (8 * j + g) * kLd + 16 * kk + 2 * qd;
      mma16816(s[j], qa[kk], *reinterpret_cast<const uint32_t*>(kr),
               *reinterpret_cast<const uint32_t*>(kr + 8));
    }
  }
  // Mask (§2.1) -> -inf before the max; split into the two rows' quad vectors.
  float va[32], vb[32];
#pragma unroll
  for (int j = 0; j < 16; ++j)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int key = t * kTile + 8 * j + 2 * qd + e;
      va[2 * j + e] = key <= lka ? s[j][e] : -CUDART_INF_F;
      vb[2 * j + e] = key <= lkb ? s[j][2 + e] : -CUDART_INF_F;
    }
  // §2.3 steps 2-7.
  uint32_t pa[16], pb[16];
  float alpha_a, alpha_b;
  if constexpr (!kRow) {
    alpha_a = quad_softmax_tile<V>(va, sa, scale_log2, pa);
    alpha_b = quad_softmax_tile<V>(vb, sb, scale_log2, pb);
  } else {
#pragma unroll
    for (int j = 0; j < 16; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        Sw[g * 128 + 8 * j + 2 * qd + e] = va[2 * j + e];
        Sw[(g + 8) * 128 + 8 * j + 2 * qd + e] = vb[2 * j + e];
      }
    __syncwarp();
    if (lane < 16) {
      float r[128];
      uint32_t P[64];
#pragma unroll
      for (int c = 0; c < 128; ++c) r[c] = Sw[lane * 128 + c];
      Aw[lane] = row_softmax_tile<V>(r, srow, scale_log2, P);
#pragma unroll
      for (int c = 0; c < 64; ++c) Pw[lane * 64 + c] = P[c];
    }
    __syncwarp();
    alpha_a = Aw[g];
    alpha_b = Aw[g + 8];
#pragma unroll
    for (int j = 0; j < 16; ++j) { pa[j] = Pw[g * 64 + 4 * j + qd]; pb[j] = Pw[(g + 8) * 64 + 4 * j + qd]; }
    __syncwarp();
  }
  // §2.3 step 8: first tile starts from the +0 seed; later tiles rescale (non-FTZ mul).
  if (first) {
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
  } else {
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      o[n][0] = rescale_o(o[n][0], alpha_a); o[n][1] = rescale_o(o[n][1], alpha_a);
      o[n][2] = rescale_o(o[n][2], alpha_b); o[n][3] = rescale_o(o[n][3], alpha_b);
    }
  }
  // §2.3 step 9: O += P V, ascending K16 over the tile's keys. P C-fragment -> A-fragment.
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    const uint32_t a[4] = {pa[2 * kk], pb[2 * kk], pa[2 * kk + 1], pb[2 * kk + 1]};
    const int k0 = 16 * kk + 2 * qd;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const int d = 8 * n + g;
      const uint32_t b0 = uint32_t(Vs[k0 * kLd + d]) | (uint32_t(Vs[(k0 + 1) * kLd + d]) << 16);
      const uint32_t b1 =
          uint32_t(Vs[(k0 + 8) * kLd + d]) | (uint32_t(Vs[(k0 + 9) * kLd + d]) << 16);
      mma16816(o[n], a, b0, b1);
    }
  }
}

// kRow = false: softmax in the quad layout (quad_softmax_tile). kRow = true: the same S tile is staged
// through SMEM and one thread per row runs row_softmax_tile (the tcgen05 row-per-thread form);
// both must give identical bits — a self-check of hetero_softmax.cuh's two layouts.
template <int V, bool kRow>
__global__ void __launch_bounds__(128) ref_attn_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out, float* __restrict__ lse, int Sq, int Sk, int Hq, int Hkv,
    bool causal, float scale_log2) {
  extern __shared__ __align__(16) uint16_t smem[];
  uint16_t* Ks = smem;
  uint16_t* Vs = smem + kTile * kLd;
  // kRow staging: per warp S [16][128] f32, P [16][64] bf16x2, alpha [16], M/L [16][2].
  float* Sw = reinterpret_cast<float*>(smem + 2 * kTile * kLd) + (threadIdx.x >> 5) * (16 * 128 + 16 * 64 + 16 + 32);
  uint32_t* Pw = reinterpret_cast<uint32_t*>(Sw + 16 * 128);
  float* Aw = Sw + 16 * 128 + 16 * 64;
  float* MLw = Aw + 16;

  const int b = blockIdx.z, h = blockIdx.y, hk = h / (Hq / Hkv);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, qd = lane & 3;
  const int cta_r0 = blockIdx.x * kRowsPerCta;
  const int r0 = cta_r0 + warp * kRowsPerWarp;
  const int ra = r0 + g, rb = r0 + g + 8;
  const int lka = last_key(ra, Sq, Sk, causal), lkb = last_key(rb, Sq, Sk, causal);

  // Last tile of the warp / CTA: last_key is monotone in i, so take the last live row.
  auto tile_of = [&](int r_first, int nrows) {
    if (r_first >= Sq) return -1;
    const int lk = last_key(min(r_first + nrows - 1, Sq - 1), Sq, Sk, causal);
    return lk < 0 ? -1 : lk / kTile;
  };
  const int T_warp = tile_of(r0, kRowsPerWarp), T_cta = tile_of(cta_r0, kRowsPerCta);

  const int64_t q_row_stride = int64_t(Hq) * kD, kv_row_stride = int64_t(Hkv) * kD;
  const uint16_t* qbase = q + (int64_t(b) * Sq * Hq + h) * kD;
  const uint16_t* kbase = k + (int64_t(b) * Sk * Hkv + hk) * kD;
  const uint16_t* vbase = v + (int64_t(b) * Sk * Hkv + hk) * kD;

  // Q A-fragments: qa[kk] = rows (g, g+8), features 16kk + {2q,2q+1} and +8. Rows >= Sq -> 0.
  uint32_t qa[8][4];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    const int f0 = 16 * kk + 2 * qd, f1 = f0 + 8;
    qa[kk][0] = ra < Sq ? *reinterpret_cast<const uint32_t*>(qbase + ra * q_row_stride + f0) : 0u;
    qa[kk][1] = rb < Sq ? *reinterpret_cast<const uint32_t*>(qbase + rb * q_row_stride + f0) : 0u;
    qa[kk][2] = ra < Sq ? *reinterpret_cast<const uint32_t*>(qbase + ra * q_row_stride + f1) : 0u;
    qa[kk][3] = rb < Sq ? *reinterpret_cast<const uint32_t*>(qbase + rb * q_row_stride + f1) : 0u;
  }

  RowState sa, sb, srow;
  sa.init(); sb.init(); srow.init();
  float o[16][4];

  for (int t = 0; t <= T_cta; ++t) {
    __syncthreads();
    // K, V tile into SMEM; keys >= Sk read as +0 (§2.1).
    for (int idx = threadIdx.x; idx < kTile * (kD / 8); idx += blockDim.x) {
      const int r = idx / (kD / 8), c8 = (idx % (kD / 8)) * 8;
      const int key = t * kTile + r;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (key < Sk) {
        kv = *reinterpret_cast<const uint4*>(kbase + key * kv_row_stride + c8);
        vv = *reinterpret_cast<const uint4*>(vbase + key * kv_row_stride + c8);
      }
      *reinterpret_cast<uint4*>(Ks + r * kLd + c8) = kv;
      *reinterpret_cast<uint4*>(Vs + r * kLd + c8) = vv;
    }
    __syncthreads();
    if (t > T_warp) continue;  // tile fully invalid for every row of this warp (warp-uniform)

    ref_tile<V, kRow>(t, t == 0, Ks, Vs, qa, lka, lkb, sa, sb, srow, o, scale_log2, Sw, Pw, Aw, lane, g,
                      qd);
  }
  if (T_warp < 0) {
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
  }

  if constexpr (kRow) {
    if (lane < 16) { MLw[2 * lane] = srow.M; MLw[2 * lane + 1] = srow.L; }
    __syncwarp();
    sa.M = MLw[2 * g]; sa.L = MLw[2 * g + 1]; sb.M = MLw[2 * (g + 8)]; sb.L = MLw[2 * (g + 8) + 1];
  }
  // §2.4 finalization.
  const float inv_a = finalize_inv(sa.L), inv_b = finalize_inv(sb.L);
  uint16_t* obase = out + (int64_t(b) * Sq * Hq + h) * kD;
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    const int d = 8 * n + 2 * qd;
    if (ra < Sq) *reinterpret_cast<uint32_t*>(obase + ra * q_row_stride + d) = finalize_out2(o[n][0], o[n][1], inv_a);
    if (rb < Sq) *reinterpret_cast<uint32_t*>(obase + rb * q_row_stride + d) = finalize_out2(o[n][2], o[n][3], inv_b);
  }
  if (qd == 0) {
    float* lbase = lse + (int64_t(b) * Hq + h) * Sq;
    if (ra < Sq) lbase[ra] = finalize_lse(sa.M, sa.L, scale_log2);
    if (rb < Sq) lbase[rb] = finalize_lse(sb.M, sb.L, scale_log2);
  }
}


// ---------------------------------------------------------------------------------------------------
// hetero_attn_segtree_v1 (RECIPE.md §2.6). Same CTA/warp ownership as ref_attn_kernel (64 rows of one
// (b, hq)); the CTA walks its segments k = 0, 1, ... in order. Each segment is a LEAF: §2.3 verbatim
// (ref_tile) over the segment's global 128-key tiles from a fresh state. Each row pushes its leaf into
// its own SegTreeCounter (hetero_segtree.cuh) iff the segment holds one of its keys (B_r > k*SEG), so
// the counter evaluates exactly the canonical tree over the row's n_r leaves; the root is finalized by
// §2.4. seg_tiles = SEG / 128, or "infinity" (one segment) when SEG = 0.
struct RefRowNode {
  float M, L;
  float o[16][2];
};

template <int V>
__global__ void __launch_bounds__(128) ref_attn_seg_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out, float* __restrict__ lse, int Sq, int Sk, int Hq, int Hkv,
    bool causal, float scale_log2, int seg_tiles) {
  extern __shared__ __align__(16) uint16_t smem[];
  uint16_t* Ks = smem;
  uint16_t* Vs = smem + kTile * kLd;

  const int b = blockIdx.z, h = blockIdx.y, hk = h / (Hq / Hkv);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, qd = lane & 3;
  const int cta_r0 = blockIdx.x * kRowsPerCta;
  const int r0 = cta_r0 + warp * kRowsPerWarp;
  const int ra = r0 + g, rb = r0 + g + 8;
  const int lka = last_key(ra, Sq, Sk, causal), lkb = last_key(rb, Sq, Sk, causal);
  // last segment index holding a key of the row (-1: no key)
  const int ka_last = lka < 0 ? -1 : (lka / kTile) / seg_tiles;
  const int kb_last = lkb < 0 ? -1 : (lkb / kTile) / seg_tiles;

  auto tile_of = [&](int r_first, int nrows) {
    if (r_first >= Sq) return -1;
    const int lk = last_key(min(r_first + nrows - 1, Sq - 1), Sq, Sk, causal);
    return lk < 0 ? -1 : lk / kTile;
  };
  const int T_warp = tile_of(r0, kRowsPerWarp), T_cta = tile_of(cta_r0, kRowsPerCta);
  const int n_cta = T_cta < 0 ? 0 : T_cta / seg_tiles + 1;

  const int64_t q_row_stride = int64_t(Hq) * kD, kv_row_stride = int64_t(Hkv) * kD;
  const uint16_t* qbase = q + (int64_t(b) * Sq * Hq + h) * kD;
  const uint16_t* kbase = k + (int64_t(b) * Sk * Hkv + hk) * kD;
  const uint16_t* vbase = v + (int64_t(b) * Sk * Hkv + hk) * kD;

  uint32_t qa[8][4];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    const int f0 = 16 * kk + 2 * qd, f1 = f0 + 8;
    qa[kk][0] = ra < Sq ? *reinterpret_cast<const uint32_t*>(qbase + ra * q_row_stride + f0) : 0u;
    qa[kk][1] = rb < Sq ? *reinterpret_cast<const uint32_t*>(qbase + rb * q_row_stride + f0) : 0u;
    qa[kk][2] = ra < Sq ? *reinterpret_cast<const uint32_t*>(qbase + ra * q_row_stride + f1) : 0u;
    qa[kk][3] = rb < Sq ? *reinterpret_cast<const uint32_t*>(qbase + rb * q_row_stride + f1) : 0u;
  }

  auto merge = [scale_log2](RefRowNode& a, const RefRowNode& bn) {
    const MergeScales s = merge_scales(a.M, bn.M, scale_log2);
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      a.o[n][0] = merge_o(a.o[n][0], bn.o[n][0], s);
      a.o[n][1] = merge_o(a.o[n][1], bn.o[n][1], s);
    }
    a.L = merge_l(a.L, bn.L, s);
    a.M = s.M;
  };
  SegTreeCounter<RefRowNode> ca, cb;
  ca.init(); cb.init();

  float o[16][4];
  for (int ks = 0; ks < n_cta; ++ks) {
    const int t0 = ks * seg_tiles;
    const int t1 = min(T_cta, t0 + seg_tiles - 1);
    RowState sa, sb, srow;
    sa.init(); sb.init(); srow.init();  // §2.6.2: fresh state per segment
    for (int t = t0; t <= t1; ++t) {
      __syncthreads();
      for (int idx = threadIdx.x; idx < kTile * (kD / 8); idx += blockDim.x) {
        const int r = idx / (kD / 8), c8 = (idx % (kD / 8)) * 8;
        const int key = t * kTile + r;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
        if (key < Sk) {
          kv = *reinterpret_cast<const uint4*>(kbase + key * kv_row_stride + c8);
          vv = *reinterpret_cast<const uint4*>(vbase + key * kv_row_stride + c8);
        }
        *reinterpret_cast<uint4*>(Ks + r * kLd + c8) = kv;
        *reinterpret_cast<uint4*>(Vs + r * kLd + c8) = vv;
      }
      __syncthreads();
      if (t > T_warp) continue;  // no row of this warp has a key in this tile (warp-uniform)
      ref_tile<V, false>(t, t == t0, Ks, Vs, qa, lka, lkb, sa, sb, srow, o, scale_log2, nullptr, nullptr,
                         nullptr, lane, g, qd);
    }
    // §2.6.1: a row has segment ks iff B_r > ks*SEG; its leaf's first tile then holds key ks*SEG.
    if (ks <= ka_last) {
      RefRowNode leaf;
      leaf.M = sa.M; leaf.L = sa.L;
#pragma unroll
      for (int n = 0; n < 16; ++n) { leaf.o[n][0] = o[n][0]; leaf.o[n][1] = o[n][1]; }
      ca.push(leaf, merge);
    }
    if (ks <= kb_last) {
      RefRowNode leaf;
      leaf.M = sb.M; leaf.L = sb.L;
#pragma unroll
      for (int n = 0; n < 16; ++n) { leaf.o[n][0] = o[n][2]; leaf.o[n][1] = o[n][3]; }
      cb.push(leaf, merge);
    }
  }

  // §2.6.4: root = §2.4 finalization of the tree root; a row without keys -> +0 / -inf.
  RowState fa, fb;
  fa.init(); fb.init();
#pragma unroll
  for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
  if (ca.count() > 0) {
    const RefRowNode& r = ca.finish(merge);
    fa.M = r.M; fa.L = r.L;
#pragma unroll
    for (int n = 0; n < 16; ++n) { o[n][0] = r.o[n][0]; o[n][1] = r.o[n][1]; }
  }
  if (cb.count() > 0) {
    const RefRowNode& r = cb.finish(merge);
    fb.M = r.M; fb.L = r.L;
#pragma unroll
    for (int n = 0; n < 16; ++n) { o[n][2] = r.o[n][0]; o[n][3] = r.o[n][1]; }
  }
  const float inv_a = finalize_inv(fa.L), inv_b = finalize_inv(fb.L);
  uint16_t* obase = out + (int64_t(b) * Sq * Hq + h) * kD;
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    const int d = 8 * n + 2 * qd;
    if (ra < Sq) *reinterpret_cast<uint32_t*>(obase + ra * q_row_stride + d) = finalize_out2(o[n][0], o[n][1], inv_a);
    if (rb < Sq) *reinterpret_cast<uint32_t*>(obase + rb * q_row_stride + d) = finalize_out2(o[n][2], o[n][3], inv_b);
  }
  if (qd == 0) {
    float* lbase = lse + (int64_t(b) * Hq + h) * Sq;
    if (ra < Sq) lbase[ra] = finalize_lse(fa.M, fa.L, scale_log2);
    if (rb < Sq) lbase[rb] = finalize_lse(fb.M, fb.L, scale_log2);
  }
}

}  // namespace

// mode 0: v1 quad layout; 1: v1 row-per-thread softmax; 2: segment tree (seg_keys = SEG, 0 = infinity).
static void run(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out,
                torch::Tensor lse, bool causal, int64_t scale_log2_bits, int64_t variant, int mode,
                int64_t seg_keys) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.is_contiguous() && q.dim() == 4);
  TORCH_CHECK(k.scalar_type() == at::kBFloat16 && k.is_contiguous() && v.is_contiguous());
  TORCH_CHECK(out.is_contiguous() && lse.is_contiguous() && lse.scalar_type() == at::kFloat);
  const int B = q.size(0), Sq = q.size(1), Hq = q.size(2), Sk = k.size(1), Hkv = k.size(2);
  TORCH_CHECK(q.size(3) == kD && k.size(3) == kD && v.size(3) == kD && Hq % Hkv == 0);
  TORCH_CHECK(v.sizes() == k.sizes() && out.sizes() == q.sizes());
  TORCH_CHECK(lse.size(0) == B && lse.size(1) == Hq && lse.size(2) == Sq);
  TORCH_CHECK(seg_keys >= 0 && seg_keys % kTile == 0, "seg_keys must be 0 or a positive multiple of 128");
  const uint32_t sb = uint32_t(scale_log2_bits);
  float scale_log2;
  memcpy(&scale_log2, &sb, 4);
  if (B == 0 || Sq == 0) return;
  const bool row = mode == 1;
  const dim3 grid((Sq + kRowsPerCta - 1) / kRowsPerCta, Hq, B);
  const size_t smem = 2 * kTile * kLd * sizeof(uint16_t) +
                      (row ? kWarps * (16 * 128 + 16 * 64 + 16 + 32) * sizeof(float) : 0);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto ptrs = [&](auto kernel, auto... extra) {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
    kernel<<<grid, kWarps * 32, smem, stream>>>(
        reinterpret_cast<const uint16_t*>(q.data_ptr()), reinterpret_cast<const uint16_t*>(k.data_ptr()),
        reinterpret_cast<const uint16_t*>(v.data_ptr()), reinterpret_cast<uint16_t*>(out.data_ptr()),
        lse.data_ptr<float>(), Sq, Sk, Hq, Hkv, causal, scale_log2, extra...);
  };
  TORCH_CHECK(variant == kMufu || variant == kEmu25, "variant must be 0 (mufu) or 1 (emu25)");
  if (mode == 2) {
    const int seg_tiles = seg_keys == 0 ? (1 << 30) : int(seg_keys / kTile);
    if (variant == kMufu) ptrs(ref_attn_seg_kernel<kMufu>, seg_tiles);
    else ptrs(ref_attn_seg_kernel<kEmu25>, seg_tiles);
  } else if (variant == kMufu) {
    row ? ptrs(ref_attn_kernel<kMufu, true>) : ptrs(ref_attn_kernel<kMufu, false>);
  } else {
    row ? ptrs(ref_attn_kernel<kEmu25, true>) : ptrs(ref_attn_kernel<kEmu25, false>);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hetero_attn_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out,
                     torch::Tensor lse, bool causal, int64_t scale_log2_bits, int64_t variant) {
  run(q, k, v, out, lse, causal, scale_log2_bits, variant, 0, 0);
}
/** Same program, softmax via the row-per-thread helpers (self-check of hetero_softmax.cuh). */
void hetero_attn_fwd_rowlayout(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out,
                               torch::Tensor lse, bool causal, int64_t scale_log2_bits, int64_t variant) {
  run(q, k, v, out, lse, causal, scale_log2_bits, variant, 1, 0);
}
/** hetero_attn_segtree_v1 (§2.6). seg_keys = SEG (multiple of 128); 0 = infinity, which equals v1. */
void hetero_attn_fwd_seg(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out,
                         torch::Tensor lse, bool causal, int64_t scale_log2_bits, int64_t variant,
                         int64_t seg_keys) {
  run(q, k, v, out, lse, causal, scale_log2_bits, variant, 2, seg_keys);
}

// ===================================================================================================
// IsoExec addition: the variable-length entry point, templated on (head dim D, key tile T).
//
//   hetero_attn_fwd_varlen(q, k, v, out, lse, cu_seqlens_q, seq_k, block_table, causal, scale_log2_bits, variant,
//                          seg_keys, max_seqlen_q, max_seqlen_k)
//     q, out [T, Hq, D] bf16 contiguous; lse [T, Hq] fp32 contiguous; D in {128, 256}
//     paged   k, v [num_blocks, page, Hkv, D] (any strides that are multiples of 16 bytes), block_table int32
//             [nseq, nb] (row stride free), seq_k = keys per sequence [nseq]
//     packed  k, v [Tk, Hkv, D], block_table None, seq_k = cumulative key offsets [nseq + 1]
//   Lengths, borders and key addresses are read on the device (common/hetero_varlen.cuh); the host passes bounds.
//
// The program is the recipe's, literally (RECIPE §2, §2.6; v2 for head dim 256): key tile T(128) = 128,
// T(256) = 64. Per row and segment, from a fresh state: per tile S = QK^T as D/16 ascending K16 updates from +0,
// mask by replacement, quad_softmax_tile_n (lazy max, p, P, 8-stream row sum over T/8 terms per stream), O rescale
// (or the +0 seed at the segment's first tile), O += P V as T/16 ascending K16 updates per feature. Leaves merged
// by SegTreeCounter, the root finalized by §2.4. LITERAL also in §2.1: a K or V row at or past the sequence's
// k_len is written as +0 into the tile and never read from memory, whatever the cache holds there.
// The (D, T) = (128, 128) instantiation performs the operations of ref_attn_seg_kernel above in the same order.
namespace varlen_ref {

using namespace hetero_attn;

constexpr int kDepth = 16;  // SegTreeCounter depth: up to 2^15 - 1 segments per row (host-checked)

/** Element strides of a K or V tensor: paged (blk, tok, head) or packed (blk unused). */
struct KvView {
  const uint16_t* base;
  int64_t s_blk, s_tok, s_head;
};

template <int D>
struct RowNode {
  float M, L;
  float o[D / 8][2];
};

template <int V, int D, int T>
__device__ __forceinline__ void tile(int t, bool first, const uint16_t* Ks, const uint16_t* Vs,
                                     const uint32_t (&qa)[D / 16][4], int lka, int lkb, RowState& sa, RowState& sb,
                                     float (&o)[D / 8][4], float scale_log2, int g, int qd) {
  constexpr int kLdG = D + 8, NJ = T / 8;
  // §2.3 step 1: S = Q K^T, ascending K16 chain over the D features, from +0.
  float s[NJ][4];
#pragma unroll
  for (int j = 0; j < NJ; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
#pragma unroll
  for (int kk = 0; kk < D / 16; ++kk) {
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const uint16_t* kr = Ks + (8 * j + g) * kLdG + 16 * kk + 2 * qd;
      mma16816(s[j], qa[kk], *reinterpret_cast<const uint32_t*>(kr), *reinterpret_cast<const uint32_t*>(kr + 8));
    }
  }
  // Mask (§2.1) -> -inf before the max.
  float va[2 * NJ], vb[2 * NJ];
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int key = t * T + 8 * j + 2 * qd + e;
      va[2 * j + e] = key <= lka ? s[j][e] : -CUDART_INF_F;
      vb[2 * j + e] = key <= lkb ? s[j][2 + e] : -CUDART_INF_F;
    }
  // §2.3 steps 2-7.
  uint32_t pa[NJ], pb[NJ];
  const float alpha_a = quad_softmax_tile_n<V, NJ>(va, sa, scale_log2, pa);
  const float alpha_b = quad_softmax_tile_n<V, NJ>(vb, sb, scale_log2, pb);
  // §2.3 step 8.
  if (first) {
#pragma unroll
    for (int n = 0; n < D / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
  } else {
#pragma unroll
    for (int n = 0; n < D / 8; ++n) {
      o[n][0] = rescale_o(o[n][0], alpha_a); o[n][1] = rescale_o(o[n][1], alpha_a);
      o[n][2] = rescale_o(o[n][2], alpha_b); o[n][3] = rescale_o(o[n][3], alpha_b);
    }
  }
  // §2.3 step 9: O += P V, ascending K16 over the tile's keys.
#pragma unroll
  for (int kk = 0; kk < T / 16; ++kk) {
    const uint32_t a[4] = {pa[2 * kk], pb[2 * kk], pa[2 * kk + 1], pb[2 * kk + 1]};
    const int k0 = 16 * kk + 2 * qd;
#pragma unroll
    for (int n = 0; n < D / 8; ++n) {
      const int d = 8 * n + g;
      const uint32_t b0 = uint32_t(Vs[k0 * kLdG + d]) | (uint32_t(Vs[(k0 + 1) * kLdG + d]) << 16);
      const uint32_t b1 = uint32_t(Vs[(k0 + 8) * kLdG + d]) | (uint32_t(Vs[(k0 + 9) * kLdG + d]) << 16);
      mma16816(o[n], a, b0, b1);
    }
  }
}

// One CTA = 64 consecutive query rows of one (sequence, q head); warp = 16 rows; quad layout as above.
template <int V, int D, int T>
__global__ void __launch_bounds__(128) kernel(const uint16_t* __restrict__ q, const KvView kview, const KvView vview,
                                              uint16_t* __restrict__ out, float* __restrict__ lse,
                                              const VarlenDesc vl, int Hq, int Hkv, float scale_log2, int seg_tiles) {
  constexpr int kLdG = D + 8;
  extern __shared__ __align__(16) uint16_t smem[];
  uint16_t* Ks = smem;
  uint16_t* Vs = smem + T * kLdG;

  const int b = blockIdx.z, h = blockIdx.y, hk = h / (Hq / Hkv);
  const SeqInfo si = seq_info(vl, b);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, qd = lane & 3;
  const int cta_r0 = blockIdx.x * kRowsPerCta;
  if (cta_r0 >= si.q_len) return;  // CTA-uniform: no query row of the sequence here
  const int r0 = cta_r0 + warp * kRowsPerWarp;
  const int ra = r0 + g, rb = r0 + g + 8;
  // last valid key of a row (-1: none / padding row)
  const int lka = ra < si.q_len ? seq_border(si, ra, vl.causal) - 1 : -1;
  const int lkb = rb < si.q_len ? seq_border(si, rb, vl.causal) - 1 : -1;
  const int ka_last = lka < 0 ? -1 : (lka / T) / seg_tiles;
  const int kb_last = lkb < 0 ? -1 : (lkb / T) / seg_tiles;
  // the border is non-decreasing in the row index: the last live row of a warp / the CTA has the last tile
  auto tile_of = [&](int r_first, int nrows) {
    if (r_first >= si.q_len) return -1;
    const int lk = seq_border_max(si, r_first + nrows - 1, vl.causal) - 1;
    return lk < 0 ? -1 : lk / T;
  };
  const int T_warp = tile_of(r0, kRowsPerWarp), T_cta = tile_of(cta_r0, kRowsPerCta);
  const int n_cta = T_cta < 0 ? 0 : T_cta / seg_tiles + 1;

  const int64_t q_row_stride = int64_t(Hq) * D;
  const uint16_t* qbase = q + (int64_t(si.q0) * Hq + h) * D;

  uint32_t qa[D / 16][4];
#pragma unroll
  for (int kk = 0; kk < D / 16; ++kk) {
    const int f0 = 16 * kk + 2 * qd, f1 = f0 + 8;
    qa[kk][0] = ra < si.q_len ? *reinterpret_cast<const uint32_t*>(qbase + ra * q_row_stride + f0) : 0u;
    qa[kk][1] = rb < si.q_len ? *reinterpret_cast<const uint32_t*>(qbase + rb * q_row_stride + f0) : 0u;
    qa[kk][2] = ra < si.q_len ? *reinterpret_cast<const uint32_t*>(qbase + ra * q_row_stride + f1) : 0u;
    qa[kk][3] = rb < si.q_len ? *reinterpret_cast<const uint32_t*>(qbase + rb * q_row_stride + f1) : 0u;
  }

  auto merge = [scale_log2](RowNode<D>& a, const RowNode<D>& bn) {
    const MergeScales s = merge_scales(a.M, bn.M, scale_log2);
#pragma unroll
    for (int n = 0; n < D / 8; ++n) {
      a.o[n][0] = merge_o(a.o[n][0], bn.o[n][0], s);
      a.o[n][1] = merge_o(a.o[n][1], bn.o[n][1], s);
    }
    a.L = merge_l(a.L, bn.L, s);
    a.M = s.M;
  };
  SegTreeCounter<RowNode<D>, kDepth> ca, cb;
  ca.init(); cb.init();

  float o[D / 8][4];
  for (int ks = 0; ks < n_cta; ++ks) {
    const int t0 = ks * seg_tiles;
    const int t1 = min(T_cta, t0 + seg_tiles - 1);
    RowState sa, sb;
    sa.init(); sb.init();  // §2.6.2: fresh state per segment
    for (int t = t0; t <= t1; ++t) {
      __syncthreads();
      // K, V tile into SMEM, one key row at a time through the sequence's addressing; keys >= k_len are +0.
      for (int idx = threadIdx.x; idx < T * (D / 8); idx += blockDim.x) {
        const int r = idx / (D / 8), c8 = (idx % (D / 8)) * 8;
        const int key = t * T + r;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
        if (key < si.k_len) {
          int64_t tok, blk;
          if (vl.table != nullptr) {
            const int pg = key / vl.page;
            blk = vl.table[int64_t(b) * vl.table_stride + pg];
            tok = key - pg * vl.page;
          } else {
            blk = 0;
            tok = si.k0 + key;
          }
          kv = *reinterpret_cast<const uint4*>(kview.base + blk * kview.s_blk + tok * kview.s_tok + hk * kview.s_head + c8);
          vv = *reinterpret_cast<const uint4*>(vview.base + blk * vview.s_blk + tok * vview.s_tok + hk * vview.s_head + c8);
        }
        *reinterpret_cast<uint4*>(Ks + r * kLdG + c8) = kv;
        *reinterpret_cast<uint4*>(Vs + r * kLdG + c8) = vv;
      }
      __syncthreads();
      if (t > T_warp) continue;  // no row of this warp has a key in this tile (warp-uniform)
      tile<V, D, T>(t, t == t0, Ks, Vs, qa, lka, lkb, sa, sb, o, scale_log2, g, qd);
    }
    // §2.6.1: a row has segment ks iff B_r > ks * SEG.
    if (ks <= ka_last) {
      RowNode<D> leaf;
      leaf.M = sa.M; leaf.L = sa.L;
#pragma unroll
      for (int n = 0; n < D / 8; ++n) { leaf.o[n][0] = o[n][0]; leaf.o[n][1] = o[n][1]; }
      ca.push(leaf, merge);
    }
    if (ks <= kb_last) {
      RowNode<D> leaf;
      leaf.M = sb.M; leaf.L = sb.L;
#pragma unroll
      for (int n = 0; n < D / 8; ++n) { leaf.o[n][0] = o[n][2]; leaf.o[n][1] = o[n][3]; }
      cb.push(leaf, merge);
    }
  }

  // §2.6.4: root = §2.4 finalization of the tree root; a row without keys -> +0 / -inf.
  RowState fa, fb;
  fa.init(); fb.init();
#pragma unroll
  for (int n = 0; n < D / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
  if (ca.count() > 0) {
    const RowNode<D>& r = ca.finish(merge);
    fa.M = r.M; fa.L = r.L;
#pragma unroll
    for (int n = 0; n < D / 8; ++n) { o[n][0] = r.o[n][0]; o[n][1] = r.o[n][1]; }
  }
  if (cb.count() > 0) {
    const RowNode<D>& r = cb.finish(merge);
    fb.M = r.M; fb.L = r.L;
#pragma unroll
    for (int n = 0; n < D / 8; ++n) { o[n][2] = r.o[n][0]; o[n][3] = r.o[n][1]; }
  }
  const float inv_a = finalize_inv(fa.L), inv_b = finalize_inv(fb.L);
  uint16_t* obase = out + (int64_t(si.q0) * Hq + h) * D;
#pragma unroll
  for (int n = 0; n < D / 8; ++n) {
    const int d = 8 * n + 2 * qd;
    if (ra < si.q_len) *reinterpret_cast<uint32_t*>(obase + ra * q_row_stride + d) = finalize_out2(o[n][0], o[n][1], inv_a);
    if (rb < si.q_len) *reinterpret_cast<uint32_t*>(obase + rb * q_row_stride + d) = finalize_out2(o[n][2], o[n][3], inv_b);
  }
  if (qd == 0) {  // lse [T, Hq]
    float* lbase = lse + int64_t(si.q0) * Hq + h;
    if (ra < si.q_len) lbase[int64_t(ra) * Hq] = finalize_lse(fa.M, fa.L, scale_log2);
    if (rb < si.q_len) lbase[int64_t(rb) * Hq] = finalize_lse(fb.M, fb.L, scale_log2);
  }
}

void check_meta(const torch::Tensor& t, const char* name, const torch::Tensor& q) {
  TORCH_CHECK(t.is_cuda() && t.device() == q.device() && t.scalar_type() == at::kInt, name, " must be an int32 tensor on q's device");
}

KvView view_of(const torch::Tensor& t, bool paged, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16, name, " must be a CUDA bf16 tensor");
  TORCH_CHECK(t.stride(-1) == 1, name, " must have a contiguous head dim");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, " must be 16-byte aligned");
  const int nd = t.dim();
  for (int d = 0; d < nd - 1; ++d)
    TORCH_CHECK(t.size(d) == 1 || (t.stride(d) * 2) % 16 == 0, name, " strides must be multiples of 16 bytes");
  KvView v;
  v.base = reinterpret_cast<const uint16_t*>(t.data_ptr());
  v.s_blk = paged ? t.stride(0) : 0;
  v.s_tok = t.stride(nd - 3);
  v.s_head = t.stride(nd - 2);
  return v;
}

template <int V, int D, int T>
void launch(const torch::Tensor& q, const KvView& kv, const KvView& vv, torch::Tensor& out, torch::Tensor& lse,
            const VarlenDesc& vl, int Hq, int Hkv, float scale_log2, int seg_tiles, int max_q, cudaStream_t stream) {
  const dim3 grid((max_q + kRowsPerCta - 1) / kRowsPerCta, Hq, vl.nseq);
  const size_t smem = 2 * T * (D + 8) * sizeof(uint16_t);
  auto kern = kernel<V, D, T>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
  kern<<<grid, kWarps * 32, smem, stream>>>(reinterpret_cast<const uint16_t*>(q.data_ptr()), kv, vv,
                                            reinterpret_cast<uint16_t*>(out.data_ptr()), lse.data_ptr<float>(), vl, Hq,
                                            Hkv, scale_log2, seg_tiles);
}

}  // namespace varlen_ref

void hetero_attn_fwd_varlen(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out, torch::Tensor lse,
                            torch::Tensor cu_seqlens_q, torch::Tensor seq_k, std::optional<torch::Tensor> block_table,
                            bool causal, int64_t scale_log2_bits, int64_t variant, int64_t seg_keys,
                            int64_t max_seqlen_q, int64_t max_seqlen_k) {
  using namespace varlen_ref;
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.is_contiguous() && q.dim() == 3, "q must be contiguous bf16 [T, Hq, D]");
  const int64_t Tq = q.size(0);
  const int Hq = q.size(1), D = q.size(2);
  TORCH_CHECK(D == 128 || D == 256, "head dim must be 128 or 256 (got ", D, ")");
  const int tile = D == 128 ? 128 : 64;
  const bool paged = block_table.has_value();
  TORCH_CHECK(k.dim() == (paged ? 4 : 3) && k.sizes() == v.sizes(), "k, v must be [blocks, page, Hkv, D] with a block table, or [Tk, Hkv, D] without");
  TORCH_CHECK(k.size(-1) == D, "K/V head dim differs from Q's");
  const int Hkv = k.size(-2);
  TORCH_CHECK(Hkv > 0 && Hq % Hkv == 0, "Hq must be a multiple of Hkv");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.sizes() == q.sizes(), "out must be contiguous bf16 shaped like q");
  TORCH_CHECK(lse.scalar_type() == at::kFloat && lse.is_contiguous() && lse.dim() == 2 && lse.size(0) == Tq && lse.size(1) == Hq, "lse must be contiguous fp32 [T, Hq]");
  check_meta(cu_seqlens_q, "cu_seqlens_q", q);
  check_meta(seq_k, "seq_k", q);
  TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_q.is_contiguous() && cu_seqlens_q.size(0) >= 1, "cu_seqlens_q must be [nseq + 1]");
  const int nseq = int(cu_seqlens_q.size(0)) - 1;
  TORCH_CHECK(seq_k.dim() == 1 && seq_k.is_contiguous() && seq_k.size(0) == nseq + (paged ? 0 : 1), "seq_k must be [nseq] (paged: keys per sequence) or [nseq + 1] (packed: cumulative offsets)");
  TORCH_CHECK(seg_keys >= 0 && seg_keys % tile == 0, "seg_keys must be 0 or a positive multiple of the key tile (", tile, ")");
  TORCH_CHECK(variant == kMufu || variant == kEmu25, "variant must be 0 (mufu) or 1 (emu25)");
  TORCH_CHECK(max_seqlen_q >= 0 && max_seqlen_k >= 0, "max_seqlen_q / max_seqlen_k must be non-negative bounds");
  VarlenDesc vl{};
  vl.cu_q = cu_seqlens_q.data_ptr<int>();
  vl.seq_k = seq_k.data_ptr<int>();
  vl.nseq = nseq;
  vl.causal = causal ? 1 : 0;
  if (paged) {
    const torch::Tensor& bt = *block_table;
    check_meta(bt, "block_table", q);
    TORCH_CHECK(bt.dim() == 2 && bt.size(0) == nseq && (bt.size(1) <= 1 || bt.stride(1) == 1), "block_table must be [nseq, nb] with contiguous rows");
    vl.table = bt.data_ptr<int>();
    vl.table_stride = nseq > 1 ? int(bt.stride(0)) : int(bt.size(1));
    vl.page = int(k.size(1));
    TORCH_CHECK(vl.page > 0, "empty page");
  }
  const KvView kv = view_of(k, paged, "k"), vv = view_of(v, paged, "v");
  if (nseq == 0 || Tq == 0 || max_seqlen_q == 0) return;
  const uint32_t sb = uint32_t(scale_log2_bits);
  float scale_log2;
  memcpy(&scale_log2, &sb, 4);
  const int seg_tiles = seg_keys == 0 ? (1 << 30) : int(seg_keys / tile);
  TORCH_CHECK(seg_keys == 0 || (max_seqlen_k + seg_keys - 1) / seg_keys < (1 << (kDepth - 1)), "too many segments per row for the reference");
  auto stream = at::cuda::getCurrentCUDAStream();
  const int mq = int(max_seqlen_q);
  if (D == 128) {
    if (variant == kMufu) launch<kMufu, 128, 128>(q, kv, vv, out, lse, vl, Hq, Hkv, scale_log2, seg_tiles, mq, stream);
    else launch<kEmu25, 128, 128>(q, kv, vv, out, lse, vl, Hq, Hkv, scale_log2, seg_tiles, mq, stream);
  } else {
    if (variant == kMufu) launch<kMufu, 256, 64>(q, kv, vv, out, lse, vl, Hq, Hkv, scale_log2, seg_tiles, mq, stream);
    else launch<kEmu25, 256, 64>(q, kv, vv, out, lse, vl, Hq, Hkv, scale_log2, seg_tiles, mq, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hetero_attn_fwd_varlen", &hetero_attn_fwd_varlen,
        "variable-length forward (literal reference): (q, k, v, out, lse, cu_seqlens_q, seq_k, block_table | None, "
        "causal, scale_log2_bits, variant, seg_keys, max_seqlen_q, max_seqlen_k)");
  m.def("hetero_attn_fwd_rowlayout", &hetero_attn_fwd_rowlayout,
        "reference with row-per-thread softmax helpers (must equal hetero_attn_fwd bitwise)");
  m.def("hetero_attn_fwd", &hetero_attn_fwd,
        "hetero_attn_v1 forward: (q, k, v, out, lse, causal, scale_log2_bits, variant)");
  m.def("hetero_attn_fwd_seg", &hetero_attn_fwd_seg,
        "hetero_attn_segtree_v1 forward: (q, k, v, out, lse, causal, scale_log2_bits, variant, seg_keys)");
}
