// SPDX-License-Identifier: Apache-2.0
// Engine decode: one token per sequence at absolute position pos, evaluating ROW j = pos mod 64 of the
// open chunk incrementally from the record (csrc/record.cuh) -- the same quantities the chunk kernels
// compute for that row, through the same recipe.cuh / intra_common.cuh arithmetic:
//   KK_j., KQ_j.   off-diagonal blocks: the forward's block-pair mma (A = row j's block of k^ / q^ with
//                  the decay references, B = the earlier blocks' k^), row j taken from the output tile;
//                  diagonal block: the decayed-key product chains T_ji = T_{j-1,i} (*) delta_j over the
//                  open block's rows, T8 over the eighths.
//   X_j.           the block solve's row j: diagonal part from the record's X rows, earlier blocks via
//                  P_j. (T16) and the record's P rows of the open block.
//   u_j, w_j, d_j, o_j   the forward's mma chains with row j placed in row 0 of the A tile. Their B
//                  operands (v, kg, S^, d) are the record's transposed sections, read as fragments straight
//                  into registers (row j patched in, rows past j +0).
// When j == 63 the chunk closes: S_{c+1} = CHAIN64(kd^T, d; S (*) E(G_63)) over the record's rows.
// Two launches: the S-independent row kernel (several rows in flight per SM) and the persistent state pass
// over 64-column value halves (value columns never meet in any chain).
// Row placement inside an mma tile does not enter the bits (gdn_cpr_sm100/tests/test_mma_facts_gpu.py);
// "N decode steps == one N-token prefill" is gated bit for bit by tests/test_engine_gpu.py.
#include <cstdlib>
#include <mutex>
#include <cuda_runtime.h>

#include "intra_common.cuh"
#include "params.cuh"
#include "record_state.cuh"
#include "decode_params.cuh"
#include "../../../gdn/conv_sm100/csrc/common.cuh"

namespace kda_sm100 {

// Programmatic dependent launch (launch structure only): a dependent grid waits in griddepcontrol.wait for this
// grid's completion before its first global access; the trigger at the end of each CTA only lets its CTAs be
// scheduled during this grid's tail. No value, order or rounding changes.
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// layer.cu's sigm (gate / beta stages), repeated for the fused-input decode form.
__device__ __forceinline__ float fused_sigm(float y) { return __fdiv_rn(1.f, fadd(1.f, expf(-y))); }
// A hint, no data movement into the CTA: bring [ptr, ptr + bytes) into L2 (bytes a multiple of 16).
__device__ __forceinline__ void l2_prefetch(const void *ptr, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(ptr), "r"(bytes) : "memory");
}



namespace {

// A 16-row operand whose only live row is `row` (other rows read the zero row).
template <int COLS>
struct OneRowTile {
  const uint16_t *base, *zero;
  int row;
  __device__ __forceinline__ uint32_t saddr(int r, int c) const {
    return uint32_t(__cvta_generic_to_shared(r == row ? base : zero)) + uint32_t(c * 16);
  }
};

// frag_a of a one-live-row operand without the ldmatrix: the same four registers (rows g and g + 8 of
// the m16n8k16 A map, columns k0 + 2t and k0 + 8 + 2t), the live row's words or +0.
__device__ __forceinline__ void frag_a_row(uint32_t (&a)[4], const uint16_t *base, int row, int k0, int lane) {
  const int g = lane >> 2, t = lane & 3;
  const uint32_t lo = (g == row || g + 8 == row) ? *reinterpret_cast<const uint32_t *>(base + k0 + 2 * t) : 0u;
  const uint32_t hi = (g == row || g + 8 == row) ? *reinterpret_cast<const uint32_t *>(base + k0 + 8 + 2 * t) : 0u;
  a[0] = g == row ? lo : 0u;
  a[1] = g + 8 == row ? lo : 0u;
  a[2] = g == row ? hi : 0u;
  a[3] = g + 8 == row ? hi : 0u;
}
template <int COLS>
__device__ __forceinline__ void frag_a(uint32_t (&a)[4], const OneRowTile<COLS> &t, int m0, int k0, int lane) {
  frag_a_row(a, t.base, t.row - m0, k0, lane);
}
template <int COLS>
__device__ __forceinline__ void frag_a(uint32_t (&a)[4], const Row0Tile<COLS> &t, int m0, int k0, int lane) {
  frag_a_row(a, t.base, -m0, k0, lane);
}

}  // namespace

// The B fragments (two n8 tiles at columns n0, n0 + 8; k-step ks) of a transposed [col][64 i] bf16 section,
// rows i > j set to +0 and row j replaced from `rowj` (bf16 by column).
__device__ __forceinline__ void frag_bt(uint32_t (&r)[4], const uint16_t *sec, int n0, int ks, int j,
                                        const uint16_t *rowj, int lane) {
  const int g = lane >> 2, t = lane & 3;
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int col = n0 + g + 8 * (q >> 1), i = 16 * ks + 2 * t + 8 * (q & 1);
    const uint32_t w = *reinterpret_cast<const uint32_t *>(sec + col * 64 + i);
    const uint16_t lo = i < j ? lo16(w) : (i == j ? rowj[col] : uint16_t(0));
    const uint16_t hi = i + 1 < j ? hi16(w) : (i + 1 == j ? rowj[col] : uint16_t(0));
    r[q] = pack(lo, hi);
  }
}

// The same fragments from 4-byte words already loaded (frag_bt's address map), patched for row j.
__device__ __forceinline__ void load_bt(uint32_t (&r)[4], const uint16_t *sec, int n0, int ks, int lane) {
  const int g = lane >> 2, t = lane & 3;
  #pragma unroll
  for (int q = 0; q < 4; ++q)
    r[q] = *reinterpret_cast<const uint32_t *>(sec + (n0 + g + 8 * (q >> 1)) * 64 + 16 * ks + 2 * t + 8 * (q & 1));
}
__device__ __forceinline__ void patch_bt(uint32_t (&r)[4], int n0, int ks, int j, const uint16_t *rowj, int lane) {
  const int g = lane >> 2, t = lane & 3;
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int col = n0 + g + 8 * (q >> 1), i = 16 * ks + 2 * t + 8 * (q & 1);
    const uint16_t lo = i < j ? lo16(r[q]) : (i == j ? rowj[col] : uint16_t(0));
    const uint16_t hi = i + 1 < j ? hi16(r[q]) : (i + 1 == j ? rowj[col] : uint16_t(0));
    r[q] = pack(lo, hi);
  }
}

// ============================================================================ the row kernel
// Everything of row j that does not depend on the state, one CTA of 128 threads per (sequence, head),
// ~41 KB of shared memory so that five rows are in flight on an SM (the step is a chain of short
// dependent phases; concurrency, not bandwidth, is what it needs). Publishes w_j, qg_j, u_j, Mq_j. and pos
// to the hand-off and appends the row's k^, G, X, P, beta, v, kg to the record; at a chunk close it
// replaces the (now dead) k^ section by kd^T = rn(k^_i (*) E(G_63 (-) G_i)) transposed [c][i], the A
// operand of the state pass's S_{c+1} chain.
namespace rowk {
constexpr int RT = 128;
constexpr int OFF_KHB = 0;                       // Tile<16,128> k^ of the open block (row r = i - n0)
constexpr int OFF_GB = OFF_KHB + 4096;           // fp32 [16][128] G of the open block ; delta in place
constexpr int OFF_X = OFF_GB + 8192;             // fp32 X rows, lower-triangular packed (xoff)
constexpr int OFF_P = OFF_X + 4 * X_FLOATS;      // fp32 [16][64] P rows of the open block (48 live columns)
constexpr int OFF_KI = OFF_P + 4096;             // Tile<48,128> ki^b
constexpr int OFF_KGT = OFF_P;                   // closing kd scratch, after publication of w
constexpr int OFF_ROW = OFF_KI + 12288;
static_assert(OFF_KGT + 16384 <= OFF_ROW, "kg rows fit over P and ki^b");
constexpr int R_Q = 0, R_KR = 256, R_QR = 512, R_QG = 768, R_ZERO = 1024, R_XU = 1280, R_MQ = 1408, R_KK = 1536,
              R_XR = 1792, R_PR = 2048, R_BETA = 2304, R_V = 2560, R_KG = 2816, R_GJ = 3072, R_KJ = 3584,
              R_END = 3840;
constexpr int SMEM = OFF_ROW + R_END;
// X rows in shared memory: the record's packed layout (record.cuh xrow_off), loaded as one contiguous run
__device__ __forceinline__ int xoff(int i) { return xrow_off(i); }
// The first three kg blocks fit the ki scratch after the off-diagonal products.
template <int FIRST, int ROWS>
__device__ __forceinline__ void stage_kg(Tile<ROWS, D> dst, const uint16_t *record, const uint16_t *current,
                                         int j, int block_end, int tid) {
  const int rows = min(ROWS, block_end - FIRST);
  for (int idx = tid; idx < rows * (D / 8); idx += RT) {
    const int r = idx / (D / 8), ch = idx % (D / 8), i = FIRST + r;
    if (i == j) *reinterpret_cast<uint4 *>(dst.chunk(r, ch)) = *reinterpret_cast<const uint4 *>(current + 8 * ch);
    else cp16(dst.saddr(r, ch), record + (i < j ? i : 0) * D + ch * 8, i < j);
  }
}
}  // namespace rowk

// Offset the two rows read by each lane by its row-pair index in 32-bit words.
// Final [channel][row-pair] publication then reads a different shared bank in each lane.
// The first 124 bytes of the completed row's scratch are free before its G_j and k_j.
__host__ __device__ constexpr int close_key_row(int r) { return r * D + 2 * (r / 2); }
static_assert(rowk::OFF_KGT + (close_key_row(C - 1) + D) * sizeof(uint16_t) <=
              rowk::OFF_ROW + rowk::R_GJ, "closing transpose overlaps live operands");

// Four channels of one Q/K/V head. The state window and all three shifted words
// remain BF16. Use the standalone convolution's oldest-to-current FP32 recipe
// and its SiLU, then round before the KDA row's normalization or value load.
// The window words already loaded (a, b, c = slots 0, 1, 2): the same arithmetic and stores as convolve_four.
__device__ __forceinline__ uint2 convolve_four_from(uint2 raw, uint2 a, uint2 b, uint2 c, uint16_t *window,
                                                    const float *weights) {
  auto slots = reinterpret_cast<uint2 *>(window);
  const uint16_t taps[12] = {lo16(a.x), hi16(a.x), lo16(a.y), hi16(a.y),
                             lo16(b.x), hi16(b.x), lo16(b.y), hi16(b.y),
                             lo16(c.x), hi16(c.x), lo16(c.y), hi16(c.y)};
  const uint16_t input[4] = {lo16(raw.x), hi16(raw.x), lo16(raw.y), hi16(raw.y)};
  uint16_t out[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 w = reinterpret_cast<const float4 *>(weights)[i];
    const float z = conv_sm100::preact(bf(taps[3*i]), bf(taps[3*i+1]), bf(taps[3*i+2]),
                                      bf(input[i]), w.x, w.y, w.z, w.w);
    out[i] = rn(conv_sm100::silu(z));
  }
  slots[0] = make_uint2(pack(taps[1], taps[2]), pack(input[0], taps[4]));
  slots[1] = make_uint2(pack(taps[5], input[1]), pack(taps[7], taps[8]));
  slots[2] = make_uint2(pack(input[2], taps[10]), pack(taps[11], input[3]));
  return make_uint2(pack(out[0], out[1]), pack(out[2], out[3]));
}

// convolve_four over a tap-major window: the same three taps of the same four channels, read as one 8-byte
// word per tap, the same preact / SiLU / rounding, and the same left shift of each channel's window.
// The three tap words already loaded: the same arithmetic and shifts as the tap-major convolution.
__device__ __forceinline__ uint2 convolve_four_taps_from(uint2 raw, uint2 a, uint2 b, uint2 c, uint16_t *window,
                                                         int64_t tap_stride, const float *weights) {
  uint2 *oldest = reinterpret_cast<uint2 *>(window), *middle = reinterpret_cast<uint2 *>(window + tap_stride),
        *newest = reinterpret_cast<uint2 *>(window + 2 * tap_stride);
  const uint16_t t0[4] = {lo16(a.x), hi16(a.x), lo16(a.y), hi16(a.y)};
  const uint16_t t1[4] = {lo16(b.x), hi16(b.x), lo16(b.y), hi16(b.y)};
  const uint16_t t2[4] = {lo16(c.x), hi16(c.x), lo16(c.y), hi16(c.y)};
  const uint16_t input[4] = {lo16(raw.x), hi16(raw.x), lo16(raw.y), hi16(raw.y)};
  uint16_t out[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 w = reinterpret_cast<const float4 *>(weights)[i];
    const float z = conv_sm100::preact(bf(t0[i]), bf(t1[i]), bf(t2[i]), bf(input[i]), w.x, w.y, w.z, w.w);
    out[i] = rn(conv_sm100::silu(z));
  }
  *oldest = b;
  *middle = c;
  *newest = raw;
  return make_uint2(pack(out[0], out[1]), pack(out[2], out[3]));
}

template <bool CONV, bool TAP_MAJOR = false>
__device__ __forceinline__ void decode_row_body(DecRecParams p) {
  extern __shared__ __align__(128) char smem[];
  using namespace rowk;
  const int n = blockIdx.y, h = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int slot = p.slots[n];
  const int64_t nh = int64_t(n) * p.H + h, row = nh * D;
  const int64_t in_row = p.qkv_ld ? int64_t(n) * p.qkv_ld + int64_t(h) * D : row;
  if (slot < 0 || slot == p.null_slot) {   // NULL lane: output +0, no record byte touched
    if (tid == 0) p.wpos[nh] = -1;
    return;
  }
  char *rec = p.rec.rec(slot, h);
  // ---- loads first (values only): the token's row, its convolution window, the gate and beta inputs, then the
  // position. The record rows the step reads are issued as soon as the position arrives; the convolution and gate
  // arithmetic runs while they are in flight. Same values, same arithmetic, issued earlier.
  uint2 raw = make_uint2(0u, 0u), wa = raw, wb = raw, wc = raw;
  uint16_t *window = nullptr;
  if (warp < 3) {
    raw = *reinterpret_cast<const uint2 *>((warp == 0 ? p.k : (warp == 1 ? p.q : p.v)) + in_row + 4 * lane);
    if constexpr (CONV) {
      const int part = warp == 0 ? 1 : (warp == 1 ? 0 : 2);  // packed columns are Q, K, V
      const int c = (part * p.H + h) * D + 4 * lane;
      if constexpr (TAP_MAJOR) {
        window = p.conv_state + int64_t(slot) * p.conv_slot_stride + c;
        wa = *reinterpret_cast<const uint2 *>(window);
        wb = *reinterpret_cast<const uint2 *>(window + p.conv_tap_stride);
        wc = *reinterpret_cast<const uint2 *>(window + 2 * p.conv_tap_stride);
      } else {
        window = p.conv_state + int64_t(slot) * p.conv_slot_stride + 3 * c;
        wa = reinterpret_cast<const uint2 *>(window)[0];
        wb = reinterpret_cast<const uint2 *>(window)[1];
        wc = reinterpret_cast<const uint2 *>(window)[2];
      }
    }
  }
  uint16_t g_raw = 0, b_raw = 0;
  float g_f = 0.f, dtb = 0.f, alog = 0.f, b_f = 0.f;
  if (p.gate_f) {
    g_raw = static_cast<const uint16_t *>(p.g)[int64_t(n) * p.g_ld + h * D + tid];
    dtb = p.dt_bias[h * D + tid];
    alog = p.A_log[h];
  } else if (p.g_bf16) {
    g_raw = static_cast<const uint16_t *>(p.g)[row + tid];
  } else {
    g_f = static_cast<const float *>(p.g)[row + tid];
  }
  if (p.beta_raw) b_raw = static_cast<const uint16_t *>(p.beta)[int64_t(n) * p.beta_ld + h];
  else if (p.beta_bf16) b_raw = static_cast<const uint16_t *>(p.beta)[nh];
  else b_f = static_cast<const float *>(p.beta)[nh];
  const int pos = *reinterpret_cast<const int *>(rec + Rec::POS);
  const int j = pos % CL, b = j >> 4, n0 = 16 * b, jj = j - n0;
  const bool entry = b >= 1 && j == n0, close = j == CL - 1;

  const Tile<16, 128> Kb{reinterpret_cast<uint16_t *>(smem + OFF_KHB)};
  float *GB = reinterpret_cast<float *>(smem + OFF_GB);
  float *X = reinterpret_cast<float *>(smem + OFF_X);
  float *P = reinterpret_cast<float *>(smem + OFF_P);
  char *rb = smem + OFF_ROW;
  uint16_t *qrow = reinterpret_cast<uint16_t *>(rb + R_Q), *vrow = reinterpret_cast<uint16_t *>(rb + R_V);
  uint16_t *kgrow = reinterpret_cast<uint16_t *>(rb + R_KG), *kjrow = reinterpret_cast<uint16_t *>(rb + R_KJ);
  const uint16_t *zr = reinterpret_cast<const uint16_t *>(rb + R_ZERO);
  const Row0Tile<64> XU{reinterpret_cast<uint16_t *>(rb + R_XU), zr};
  float *KKr = reinterpret_cast<float *>(rb + R_KK), *Xr = reinterpret_cast<float *>(rb + R_XR);
  float *Pr = reinterpret_cast<float *>(rb + R_PR), *beta = reinterpret_cast<float *>(rb + R_BETA);
  float *Gj = reinterpret_cast<float *>(rb + R_GJ);
  const float *grec = reinterpret_cast<const float *>(rec + Rec::GB);

  // ---- the record rows this step reads
  {
    const uint16_t *kb = reinterpret_cast<const uint16_t *>(rec + Rec::KB);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * RT + tid, r = idx >> 4, ch = idx & 15;
      cp16(Kb.saddr(r, ch), kb + (n0 + (r < jj ? r : 0)) * D + ch * 8, r < jj);
    }
    for (int idx = tid; idx < jj * 32; idx += RT) cp16(smem_u32(GB + 4 * idx), grec + n0 * D + 4 * idx, true);
    if (tid < 16) cp16(smem_u32(beta + 4 * tid), reinterpret_cast<const float *>(rec + Rec::BB) + 4 * tid, true);
    cp_commit();   // group 1: what row j's own work needs; group 2 (X, P, ki^b) lands behind it
    const float *xr = reinterpret_cast<const float *>(rec + Rec::XB);
    for (int idx = tid; idx < xrow_off(j) / 4; idx += RT) cp16(smem_u32(X + 4 * idx), xr + 4 * idx, true);
    const float *pr = reinterpret_cast<const float *>(rec + Rec::PB);   // [16][P_COLS] -> smem [16][64]
    for (int idx = tid; idx < 16 * P_COLS / 4; idx += RT) {
      const int i = idx / (P_COLS / 4), c = idx - i * (P_COLS / 4);
      cp16(smem_u32(P + i * 64 + 4 * c), pr + i * P_COLS + 4 * c, true);
    }
    if (KI_STORED && b >= 1 && !entry) {
      const Tile<48, 128> KI{reinterpret_cast<uint16_t *>(smem + OFF_KI)};
      const uint16_t *ki = reinterpret_cast<const uint16_t *>(rec + Rec::KI);
      for (int idx = tid; idx < n0 * 16; idx += RT) cp16(KI.saddr(idx >> 4, idx & 15), ki + idx * 8, true);
    }
    cp_commit();
  }
  // ---- the token's row (independent of the position)
  uint2 rowin = raw;
  if constexpr (CONV) {
    if (warp < 3) {
      const int part = warp == 0 ? 1 : (warp == 1 ? 0 : 2);  // packed columns are Q, K, V
      const int c = (part * p.H + h) * D + 4 * lane;
      if constexpr (TAP_MAJOR)
        rowin = convolve_four_taps_from(raw, wa, wb, wc, window, p.conv_tap_stride, p.conv_weight + 4 * c);
      else
        rowin = convolve_four_from(raw, wa, wb, wc, window, p.conv_weight + 4 * c);
    }
  }
  float gin, bin;
  if (p.gate_f) {   // layer.cu gate_fwd_kernel, channel c = h * 128 + tid
    const float x = fadd(bf(g_raw), dtb);
    gin = fmul(p.lb, fused_sigm(fmul(expf(alog), x)));
  } else {
    gin = p.g_bf16 ? bf(g_raw) : g_f;
  }
  if (p.beta_raw) { // layer.cu beta_fwd_kernel's bf16 output, read back as bf16
    bin = bf(rn(fused_sigm(bf(b_raw))));
  } else {
    bin = p.beta_bf16 ? bf(b_raw) : b_f;
  }
  const float gprev = j == 0 ? 0.f : (jj == 0 ? grec[(j - 1) * D + tid] : 0.f);
  if (tid < 64) reinterpret_cast<uint32_t *>(rb + R_ZERO)[tid] = 0u;
  if (tid < 32) {
    reinterpret_cast<uint32_t *>(rb + R_XU)[tid] = 0u;
    reinterpret_cast<uint32_t *>(rb + R_MQ)[tid] = 0u;
  }
  if (tid < 64) KKr[tid] = 0.f;
  cp_wait<1>();
  __syncthreads();
  // Record rows read later in the step, unchanged until then, brought into L2 (a hint; no shared memory) once the
  // row's own first copies have landed: the state pass's d and v rows < j,
  // the kg rows < j of the w chain, and at a close the k^ and G rows of the closing transpose and the low planes the
  // state pass folds.
  if (tid == 0) {
    if (j > 0) {
      l2_prefetch(rec + Rec::DB, j * D * 2);
      l2_prefetch(rec + Rec::VB, j * D * 2);
      l2_prefetch(rec + Rec::KGB, j * D * 2);
    }
    if (close) {
      l2_prefetch(rec + Rec::KB, (CL - 1) * D * 2);
      l2_prefetch(rec + Rec::GB, (CL - 1) * D * 4);
      l2_prefetch(rec + Rec::SL, uint32_t(SL_BYTES));
      l2_prefetch(rec + Rec::SC, uint32_t(SC_BYTES));
    }
  }
  // ---- row j: k^, q^ (FOLD32), v, beta_j, G_j
  if (warp < 2) {
    float x[4] = {bf(lo16(rowin.x)), bf(hi16(rowin.x)), bf(lo16(rowin.y)), bf(hi16(rowin.y))};
    float inv = inv_norm(fold32(x));
    if (warp == 1) inv = fmul(inv, QSCALE);
    uint2 o2;
    o2.x = rn2(fmul(x[0], inv), fmul(x[1], inv));
    o2.y = rn2(fmul(x[2], inv), fmul(x[3], inv));
    if (warp == 0) {
      *reinterpret_cast<uint2 *>(&Kb.at(jj, 4 * lane)) = o2;
      *reinterpret_cast<uint2 *>(kjrow + 4 * lane) = o2;
    } else {
      *reinterpret_cast<uint2 *>(qrow + 4 * lane) = o2;
    }
  } else if (warp == 2) {
    *reinterpret_cast<uint2 *>(vrow + 4 * lane) = rowin;
  } else if (lane == 0) {
    beta[j] = bin;
  }
  {
    const float gj = cum_gate(jj > 0 ? GB[(jj - 1) * D + tid] : gprev, gin);
    GB[jj * D + tid] = gj;
    Gj[tid] = gj;
  }
  __syncthreads();

  // ---- kg_j, qg_j, kr_j, qr_j ; ki^b when entering a block
  if (tid < 64) {
    const int c0 = 2 * tid;
    const float2 G2 = *reinterpret_cast<const float2 *>(Gj + c0);
    const float e0 = decay0(G2.x), e1 = decay0(G2.y);
    const uint32_t kp = *reinterpret_cast<const uint32_t *>(kjrow + c0), qp = *reinterpret_cast<const uint32_t *>(qrow + c0);
    *reinterpret_cast<uint32_t *>(kgrow + c0) = scale2e(kp, e0, e1);
    *reinterpret_cast<uint32_t *>(rb + R_QG + 2 * c0) = scale2e(qp, e0, e1);
    if (b >= 1) {
      const float2 Gn = *reinterpret_cast<const float2 *>(GB + c0);   // block row 0 is G_n
      const float r0 = decay(G2.x, Gn.x), r1 = decay(G2.y, Gn.y);
      *reinterpret_cast<uint32_t *>(rb + R_KR + 2 * c0) = scale2e(kp, r0, r1);
      *reinterpret_cast<uint32_t *>(rb + R_QR + 2 * c0) = scale2e(qp, r0, r1);
    }
  }
  // ki^b: computed by the entering step (stored for the block's later steps), or by every step of the block
  // (KDA_REC_RECOMPUTE_KI). The reference G_n is the block's first row: Gj at the entry, GB row 0 after (the
  // same value: the entering step wrote Gj to both the record and GB row 0).
  if (entry || (!KI_STORED && b >= 1))   // eight channels a thread-step (16-byte loads in flight); each element its own scale2
    #pragma unroll 2
    for (int idx = tid; idx < n0 * 16; idx += RT) {
      const int r = idx >> 4, ch = idx & 15, c0 = 8 * ch;
      const uint4 k8 = *reinterpret_cast<const uint4 *>(rec + Rec::KB + (r * D + c0) * 2);
      const float4 ga = *reinterpret_cast<const float4 *>(grec + r * D + c0), gb = *reinterpret_cast<const float4 *>(grec + r * D + c0 + 4);
      const float *gref = entry ? Gj : GB;
      const float4 ja = *reinterpret_cast<const float4 *>(gref + c0), jb = *reinterpret_cast<const float4 *>(gref + c0 + 4);
      const uint4 v8 = make_uint4(scale2(k8.x, make_float2(ja.x, ja.y), make_float2(ga.x, ga.y)),
                                  scale2(k8.y, make_float2(ja.z, ja.w), make_float2(ga.z, ga.w)),
                                  scale2(k8.z, make_float2(jb.x, jb.y), make_float2(gb.x, gb.y)),
                                  scale2(k8.w, make_float2(jb.z, jb.w), make_float2(gb.z, gb.w)));
      *reinterpret_cast<uint4 *>(Tile<48, 128>{reinterpret_cast<uint16_t *>(smem + OFF_KI)}.chunk(r, ch)) = v8;
      if (KI_STORED) *reinterpret_cast<uint4 *>(rec + Rec::KI + (r * D + c0) * 2) = v8;
    }
  cp_wait<0>();   // group 2: X, P, ki^b
  __syncthreads();

  {   // delta_t = E(G_t (-) G_{t-1}) over the open block's G rows, in place, descending (channel tid)
    float hi = GB[jj * D + tid];
    for (int r = jj; r >= 1; --r) {
      const float lo = GB[(r - 1) * D + tid];
      GB[r * D + tid] = decay(hi, lo);
      hi = lo;
    }
  }
  // ---- KK_j. / KQ_j. : off-diagonal block pairs (warps < b), then the diagonal block (all warps)
  if (warp < b) {
    const OneRowTile<128> Kt{reinterpret_cast<const uint16_t *>(rb + R_KR), zr, jj};
    const OneRowTile<128> Qt{reinterpret_cast<const uint16_t *>(rb + R_QR), zr, jj};
    const int i0 = 16 * warp;
    float kk[2][4] = {}, kq[2][4] = {};
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t ak[4], aq[4], bb[4];
      frag_a(ak, Kt, 0, 16 * ks, lane);
      frag_a(aq, Qt, 0, 16 * ks, lane);
      frag_b2(bb, (Tile<48, 128>{reinterpret_cast<uint16_t *>(smem + OFF_KI)}), i0, 16 * ks, lane);
      mma(kk[0], ak, bb[0], bb[1]);
      mma(kk[1], ak, bb[2], bb[3]);
      mma(kq[0], aq, bb[0], bb[1]);
      mma(kq[1], aq, bb[2], bb[3]);
    }
    if (g == (jj & 7)) {
      const bool hi8 = jj >> 3;
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt)
        #pragma unroll
        for (int el = 0; el < 2; ++el) {
          const int i = i0 + 8 * nt + 2 * t + el;
          KKr[i] = hi8 ? kk[nt][2 + el] : kk[nt][el];
          reinterpret_cast<uint16_t *>(rb + R_MQ)[i] = rn(hi8 ? kq[nt][2 + el] : kq[nt][el]);
        }
    }
  }
  __syncthreads();   // the off-diagonal MMAs have finished reading KI; diagonal still needs Kb
  const Tile<48, D> kg_early{reinterpret_cast<uint16_t *>(smem + OFF_KI)};
  const uint16_t *kg_record = reinterpret_cast<const uint16_t *>(rec + Rec::KGB);
  stage_kg<0>(kg_early, kg_record, kgrow, j, n0 + 16, tid);
  cp_commit();
  {
    const int cc = 4 * warp + (lane >> 3), p8 = lane & 7, i = n0 + cc;
    float T[16], kj[16], qj[16];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
      const uint2 w2 = *reinterpret_cast<const uint2 *>(&Kb.at(cc, 32 * m + 4 * p8));
      T[4 * m] = bf(lo16(w2.x)); T[4 * m + 1] = bf(hi16(w2.x)); T[4 * m + 2] = bf(lo16(w2.y)); T[4 * m + 3] = bf(hi16(w2.y));
      const uint2 k2 = *reinterpret_cast<const uint2 *>(kjrow + 32 * m + 4 * p8);
      kj[4 * m] = bf(lo16(k2.x)); kj[4 * m + 1] = bf(hi16(k2.x)); kj[4 * m + 2] = bf(lo16(k2.y)); kj[4 * m + 3] = bf(hi16(k2.y));
      const uint2 q2 = *reinterpret_cast<const uint2 *>(qrow + 32 * m + 4 * p8);
      qj[4 * m] = bf(lo16(q2.x)); qj[4 * m + 1] = bf(hi16(q2.x)); qj[4 * m + 2] = bf(lo16(q2.y)); qj[4 * m + 3] = bf(hi16(q2.y));
    }
    for (int tt = cc + 1; tt <= jj; ++tt)
      #pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float4 d4 = *reinterpret_cast<const float4 *>(GB + tt * D + 32 * m + 4 * p8);
        T[4 * m] = fmul(T[4 * m], d4.x);
        T[4 * m + 1] = fmul(T[4 * m + 1], d4.y);
        T[4 * m + 2] = fmul(T[4 * m + 2], d4.z);
        T[4 * m + 3] = fmul(T[4 * m + 3], d4.w);
      }
    float kk = 0.f, kq = 0.f;
    #pragma unroll
    for (int e = 0; e < 16; ++e) {
      kk = ffma(kj[e], T[e], kk);
      kq = ffma(qj[e], T[e], kq);
    }
    kk = oct_t8(kk);
    kq = oct_t8(kq);
    if (p8 == 0 && i <= j) {
      if (i < j) KKr[i] = kk;
      reinterpret_cast<uint16_t *>(rb + R_MQ)[i] = rn(kq);
    }
  }
  __syncthreads();

  // The diagonal has finished reading Kb. The final 16 kg rows can use that storage.
  if (b == 3) {
    stage_kg<48>(Kb, kg_record, kgrow, j, n0 + 16, tid);
    cp_commit();
  }
  // ---- X_j. : diagonal part and P_j. (independent), then the earlier blocks
  const float bj = beta[j];
  if (tid < 16) {
    const int mm = tid, m = n0 + mm;
    if (mm < jj) {
      float lrow[16], xcol[16];
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        lrow[i] = i < jj ? fmul(KKr[n0 + i], bj) : fmul(0.f, bj);
        xcol[i] = i < mm ? 0.f : (i == mm ? 1.f : (i < jj ? X[xoff(n0 + i) + m] : 0.f));
      }
      Xr[m] = x_block(lrow, xcol);
    }
  } else if (tid >= 64 && tid - 64 < n0) {
    const int m = tid - 64;
    Pr[m] = p_entry(b, [&](int i) { return fmul(KKr[i], bj); },
                    [&](int i) { return i < m ? 0.f : X[xoff(i) + m]; });
  }
  __syncthreads();
  if (tid < n0) {
    const int m = tid;
    float y[16], pc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      y[i] = i < jj ? Xr[n0 + i] : (i == jj ? 1.f : 0.f);
      pc[i] = i < jj ? P[i * 64 + m] : (i == jj ? Pr[m] : 0.f);
    }
    Xr[m] = x_block(y, pc);
  }
  if (tid == 0) Xr[j] = 1.f;
  __syncthreads();
  if (tid < 32) {   // xu_j. = rn(X_ji (*) beta_i) (i <= j)
    const int i0 = 2 * tid;
    const float x0 = i0 <= j ? Xr[i0] : 0.f, x1 = i0 + 1 <= j ? Xr[i0 + 1] : 0.f;
    reinterpret_cast<uint32_t *>(rb + R_XU)[tid] =
        rn2(fmul(x0, i0 <= j ? beta[i0] : 0.f), fmul(x1, i0 + 1 <= j ? beta[i0 + 1] : 0.f));
  }
  cp_wait<0>();
  __syncthreads();  // XU and both kg copy groups are ready
  // ---- w_j: CHAIN64^b(j) ; warp w: columns 32 w .. + 31 ; published to the hand-off (u_j is the state
  // pass's: it needs only that pass's value columns)
  {
    #pragma unroll
    for (int np = 0; np < 2; ++np) {
      float w[2][4] = {};
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        if (ks > b) break;
        uint32_t a[4], bk[4];
        frag_a(a, XU, 0, 16 * ks, lane);
        if (ks < 3) frag_b2_t(bk, kg_early, 32 * warp + 16 * np, 16 * ks, lane);
        else frag_b2_t(bk, Kb, 32 * warp + 16 * np, 0, lane);
        mma(w[0], a, bk[0], bk[1]);
        mma(w[1], a, bk[2], bk[3]);
      }
      if (g == 0)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = 32 * warp + 16 * np + 8 * nt + 2 * t;
          *reinterpret_cast<uint32_t *>(p.wW + row + c) = rn2(w[nt][0], w[nt][1]);
        }
    }
  }
  if (tid < 32) *reinterpret_cast<uint32_t *>(p.wU + nh * 64 + 2 * tid) = *reinterpret_cast<const uint32_t *>(rb + R_XU + 4 * tid);
  if (tid < 64) *reinterpret_cast<uint32_t *>(p.wQG + row + 2 * tid) = *reinterpret_cast<const uint32_t *>(rb + R_QG + 4 * tid);
  if (tid < 32) *reinterpret_cast<uint32_t *>(p.wMQ + nh * 64 + 2 * tid) = *reinterpret_cast<const uint32_t *>(rb + R_MQ + 4 * tid);
  if (tid == 0) p.wpos[nh] = pos;
  // ---- append row j to the record
  if (!close && tid < 16)
    *reinterpret_cast<uint4 *>(rec + Rec::KB + (j * D + 8 * tid) * 2) = *reinterpret_cast<const uint4 *>(kjrow + 8 * tid);
  if (tid >= 16 && tid < 48) {
    const int c4 = tid - 16;
    *reinterpret_cast<float4 *>(rec + Rec::GB + (j * D + 4 * c4) * 4) = *reinterpret_cast<const float4 *>(Gj + 4 * c4);
  }
  if (tid >= 64) {
    const int m = tid - 64;
    if (m < xrow_len(j) && !close) reinterpret_cast<float *>(rec + Rec::XB)[xrow_off(j) + m] = m <= j ? Xr[m] : 0.f;   // row 63 is never read
    if (b >= 1 && m < P_COLS) reinterpret_cast<float *>(rec + Rec::PB)[jj * P_COLS + m] = m < n0 ? Pr[m] : 0.f;
  }
  if (tid == 48) reinterpret_cast<float *>(rec + Rec::BB)[j] = bj;
  if (tid >= 96 && tid < 112)
    *reinterpret_cast<uint4 *>(rec + Rec::VB + (j * D + 8 * (tid - 96)) * 2) = *reinterpret_cast<const uint4 *>(vrow + 8 * (tid - 96));
  else if (tid >= 112 && !close)   // row 63 is never read
    *reinterpret_cast<uint4 *>(rec + Rec::KGB + (j * D + 8 * (tid - 112)) * 2) = *reinterpret_cast<const uint4 *>(kgrow + 8 * (tid - 112));
  if (close) {
    // kd_ic = rn(k^_i (*) E(G_63 (-) G_i)) staged [i][c] in the (dead) kg rows' space, then published
    // transposed [c][i]
    __syncthreads();
    uint16_t *kd = reinterpret_cast<uint16_t *>(smem + OFF_KGT);
    // Thread tid owns channels c0 .. c0 + 7 of rows r0 + 8 u (u = 0 .. 7): G_63's words are loaded once, and four
    // rows' k^ and G words are in flight together (two round trips instead of four). Each element: the same scale2.
    const int c0 = 8 * (tid & 15), r0 = tid >> 4;
    const float4 ja = *reinterpret_cast<const float4 *>(Gj + c0), jb = *reinterpret_cast<const float4 *>(Gj + c0 + 4);
    #pragma unroll
    for (int u0 = 0; u0 < 8; u0 += 4) {
      uint4 k8[4];
      float4 ga[4], gb[4];
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int r = r0 + 8 * (u0 + u);
        k8[u] = r == CL - 1 ? *reinterpret_cast<const uint4 *>(kjrow + c0)
                : r < CL ? *reinterpret_cast<const uint4 *>(rec + Rec::KB + (r * D + c0) * 2)
                : make_uint4(0u, 0u, 0u, 0u);   // rows past the chunk length are absent: +0
        const float *gr = r >= CL - 1 ? Gj : grec + r * D;
        ga[u] = *reinterpret_cast<const float4 *>(gr + c0);
        gb[u] = *reinterpret_cast<const float4 *>(gr + c0 + 4);
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int r = r0 + 8 * (u0 + u);
        const uint4 image = make_uint4(scale2(k8[u].x, make_float2(ja.x, ja.y), make_float2(ga[u].x, ga[u].y)),
                       scale2(k8[u].y, make_float2(ja.z, ja.w), make_float2(ga[u].z, ga[u].w)),
                       scale2(k8[u].z, make_float2(jb.x, jb.y), make_float2(gb[u].x, gb[u].y)),
                       scale2(k8[u].w, make_float2(jb.z, jb.w), make_float2(gb[u].z, gb[u].w)));
        auto *dst = reinterpret_cast<uint32_t *>(kd + close_key_row(r) + c0);
        dst[0] = image.x; dst[1] = image.y; dst[2] = image.z; dst[3] = image.w;
      }
    }
    __syncthreads();
    uint16_t *kdt = reinterpret_cast<uint16_t *>(rec + Rec::KB);
    for (int idx = tid; idx < 128 * 32; idx += RT) {
      const int c = idx >> 5, i0 = 2 * (idx & 31);
      *reinterpret_cast<uint32_t *>(kdt + c * 64 + i0) = pack(kd[close_key_row(i0) + c], kd[close_key_row(i0 + 1) + c]);
    }
  }
}

__global__ void __launch_bounds__(rowk::RT, 5) decode_row_kernel(DecRecParams p) {
  decode_row_body<false>(p);
  pdl_trigger();
}
__global__ void __launch_bounds__(rowk::RT, 5) decode_conv_row_kernel(DecRecParams p) {
  decode_row_body<true>(p);
  pdl_trigger();
}
__global__ void __launch_bounds__(rowk::RT, 5) decode_conv_taps_row_kernel(DecRecParams p) {
  decode_row_body<true, true>(p);
  pdl_trigger();
}

// ============================================================================ the state pass
// The part of the step that reads the state: a persistent grid over (sequence, head, 32-column value slice),
// the item's S^ slice, d slice and hand-off rows streaming into shared memory (cp.async, double-buffered)
// while the previous item runs:
//   d_j = rn(bf(u_j) (-) CHAIN128(w_j, S^))   o_j = rn(CHAIN64^b(j)(Mq_j., d; CHAIN128(qg_j, S^)))
//   at a close: S_{c+1} = CHAIN64(kd^T, d; S (*) E(G_63))
// Value columns never meet, so the split is execution only (the chains of an element are the same).
namespace stk {
constexpr int ST = 128, VS = 32, NV = D / VS;      // 4 warps ; 32-column value slices, NV per (seq, head)
constexpr int S_SH = 0;                          // Tile<32 v, 128 k> S^ slice
constexpr int S_DT = S_SH + VS * D * 2;          // Tile<64 i, 32 v> d slice (row j added)
constexpr int S_VT = S_DT + 64 * VS * 2;         // Tile<64 i, 32 v> v slice (row j already appended)
constexpr int S_W = S_VT + 64 * VS * 2, S_QG = S_W + 256, S_U = S_QG + 256, S_MQ = S_U + 128, S_POS = S_MQ + 128;
constexpr int STAGE = S_POS + 128;
constexpr int NSTAGE = 2, MINB = 6;               // the id pipeline of decode_state_rec_kernel is two-stage
constexpr int OFF_ZERO = NSTAGE * STAGE;
constexpr int OFF_GN = OFF_ZERO + 256;           // fused gated norm: the slice's 32 bf16 outputs, two sum slots
constexpr int SMEM = OFF_GN + 128;
}  // namespace stk

// Fold one independent 16-key by 32-value output slab at a time. All four K16 MMAs
// stay in ascending order on the same reconstructed FP32 accumulator. Keeping its
// lifetime inside one function avoids passing a 32-float array through local memory.
__device__ __noinline__ void close_fold_record(const Tile<stk::VS, 128> Sh, const Tile<64, stk::VS> Dt,
                                               char *rec, int warp, int vs, int lane) {
  const int g = lane >> 2, t = lane & 3;
  const float *G63 = reinterpret_cast<const float *>(rec + Rec::GB) + (CL - 1) * D;
  const uint16_t *kdt = reinterpret_cast<const uint16_t *>(rec + Rec::KB);
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int ktile = 2 * warp + mt, k0 = 16 * ktile;
    const float gl0 = decay0(G63[k0 + g]), gl1 = decay0(G63[k0 + g + 8]);
    float S[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      uint16_t high[4];
      #pragma unroll
      for (int e = 0; e < 4; ++e) high[e] = Sh.at(8 * nt + 2 * t + (e & 1), k0 + g + 8 * (e >> 1));
      s_join_tile_nb(S[nt], high, rec, ktile, vs * (stk::VS / 8) + nt, lane);
    }
    asm volatile("" ::: "memory");   // one k-tile's joins (four column tiles) in flight at a time
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      #pragma unroll
      for (int e = 0; e < 4; ++e) S[nt][e] = fmul(S[nt][e], (e >> 1) ? gl1 : gl0);
    #pragma unroll
    for (int ks = 0; ks < CL / 16; ++ks) {
      uint32_t ak[4];
      #pragma unroll
      for (int q = 0; q < 4; ++q)
        ak[q] = *reinterpret_cast<const uint32_t *>(kdt + (k0 + g + 8 * (q & 1)) * 64 + 16 * ks + 2 * t + 8 * (q >> 1));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bv[4];
        frag_b2_t(bv, Dt, 16 * np, 16 * ks, lane);
        mma(S[2 * np], ak, bv[0], bv[1]);
        mma(S[2 * np + 1], ak, bv[2], bv[3]);
      }
    }
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) s_store_tile(rec, S[nt], ktile, vs * (stk::VS / 8) + nt, lane);
    // Every old high element in this slab was read by this warp before writing its new value.
    __syncwarp();
    #pragma unroll
    for (int np = 0; np < 2; ++np) {
      const uint32_t w4[4] = {rn2(S[2 * np][0], S[2 * np][1]), rn2(S[2 * np][2], S[2 * np][3]),
                              rn2(S[2 * np + 1][0], S[2 * np + 1][1]), rn2(S[2 * np + 1][2], S[2 * np + 1][3])};
      store_acc_t(Sh, k0, 16 * np, w4, lane);
    }
  }
}

// (slot, pos) of item it: loaded one item before its prefetch is issued, so their latency is off the path
__device__ __forceinline__ int2 st_ids(const DecRecParams &p, int it) {
  const int nh32 = it / stk::NV;
  return make_int2(p.slots[int(unsigned(nh32) / unsigned(p.H))], p.wpos[nh32]);
}
__device__ __forceinline__ void st_prefetch(const DecRecParams &p, char *st, int it, int tid, int2 ids) {
  using namespace stk;
  const int vs = it % NV, nh32 = it / NV;   // 32-bit index math (N H NV < 2^31)
  const int h = nh32 % p.H;
  const int64_t nh = nh32, row = nh * D;
  const int slot = ids.x, pp = ids.y;
  const Tile<VS, 128> Sh{reinterpret_cast<uint16_t *>(st + S_SH)};
  const Tile<64, VS> Dt{reinterpret_cast<uint16_t *>(st + S_DT)};
  if (slot >= 0 && pp >= 0) {
    const int nrow = 16 * (((pp % CL) >> 4) + 1);   // rows of the blocks up to j's
    const char *rec = p.rec.rec(slot, h);
    const uint16_t *sh = reinterpret_cast<const uint16_t *>(rec + Rec::SH) + vs * VS * D;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = i * ST + tid, r = idx >> 4, ch = idx & 15;
      cp16(Sh.saddr(r, ch), sh + r * D + ch * 8, true);
    }
    const int jq = pp % CL;
    const uint16_t *db = reinterpret_cast<const uint16_t *>(rec + Rec::DB) + vs * VS;
    const uint16_t *vb = reinterpret_cast<const uint16_t *>(rec + Rec::VB) + vs * VS;
    const Tile<64, VS> Vt{reinterpret_cast<uint16_t *>(st + S_VT)};
    for (int idx = tid; idx < nrow * 4; idx += ST) {   // 4 chunks a row
      const int r = idx >> 2, ch = idx & 3;
      cp16(Dt.saddr(r, ch), db + (r < jq ? r : 0) * D + ch * 8, r < jq);    // d rows < j (row j: this step)
      cp16(Vt.saddr(r, ch), vb + (r <= jq ? r : 0) * D + ch * 8, r <= jq);  // v rows <= j (row j appended)
    }
  }
  if (tid < 16) cp16(smem_u32(st + S_W + 16 * tid), p.wW + row + 8 * tid, true);
  else if (tid < 32) cp16(smem_u32(st + S_QG + 16 * (tid - 16)), p.wQG + row + 8 * (tid - 16), true);
  else if (tid < 40) cp16(smem_u32(st + S_U + 16 * (tid - 32)), p.wU + nh * 64 + 8 * (tid - 32), true);
  else if (tid < 48) cp16(smem_u32(st + S_MQ + 16 * (tid - 40)), p.wMQ + nh * 64 + 8 * (tid - 40), true);
  else if (tid == 48)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(smem_u32(st + S_POS)), "l"(p.wpos + nh) : "memory");
}

// One eight-value output tile. The first 16 lanes supply the two m8n8
// addresses for the same first two registers as frag_b2 / frag_b2_t.
template <bool TRANSPOSE, class TT>
__device__ __forceinline__ void state_b8(uint32_t (&v)[2], const TT &tile, int c, int k, int lane) {
  if constexpr (TRANSPOSE) {
    const uint32_t address = tile.saddr(k + (lane & 15), c >> 3);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(v[0]), "=r"(v[1]) : "r"(address));
  } else {
    const uint32_t address = tile.saddr(c + (lane & 7), (k >> 3) + ((lane >> 3) & 1));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(v[0]), "=r"(v[1]) : "r"(address));
  }
}

// layer.cu gnorm_fwd_kernel's program for the 32 columns [32 vs, 32 vs + 32) of one 128-wide output row, evaluated by
// lanes 0..7 of warp 0 (lane l: columns 32 vs + 4 l .. + 3, the separate kernel's lane 8 vs + l): ss = ffma chain over
// the lane's four values, xor butterfly 1, 2, 4 (the separate kernel's first three levels: the slice's root G_vs in
// every lane of the group), then -- across the four slices of the head, through the cluster -- its levels 8 and 16,
// (G0 + G1) + (G2 + G3); r = rsqrt_rn(ss / 128 + eps); y = rn(((x * r) * w) * sigmoid(z)).
__device__ __forceinline__ float gn_partial(const uint16_t *so, int lane, float (&x)[4]) {
  float ss = 0.f;
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    x[e] = lane < 8 ? bf(so[4 * lane + e]) : 0.f;
    ss = ffma(x[e], x[e], ss);
  }
  #pragma unroll
  for (int off = 1; off < 8; off *= 2) ss = fadd(ss, __shfl_xor_sync(0xffffffffu, ss, off));
  return ss;
}
__device__ __forceinline__ void gn_finish(const DecRecParams &p, int64_t n, int h, int vs, int lane, float total,
                                          const float (&x)[4]) {
  if (lane >= 8) return;
  const float r = __frsqrt_rn(fadd(__fdiv_rn(total, float(D)), p.gn_eps));
  const int c = vs * stk::VS + 4 * lane;
  const uint16_t *z = p.gn_z + n * p.gn_z_ld + int64_t(h) * D + c;
  float o[4];
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float w = p.gn_w_bf16 ? bf(static_cast<const uint16_t *>(p.gn_w)[c + e]) : static_cast<const float *>(p.gn_w)[c + e];
    o[e] = fmul(fmul(fmul(x[e], r), w), fused_sigm(bf(z[e])));
  }
  uint2 ow;
  ow.x = rn2(o[0], o[1]);
  ow.y = rn2(o[2], o[3]);
  *reinterpret_cast<uint2 *>(p.gn_y + (n * p.H + h) * D + c) = ow;
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ float ld_cluster_f32(const float *local, uint32_t rank) {
  uint32_t remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(uint32_t(__cvta_generic_to_shared(local))), "r"(rank));
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(remote) : "memory");
  return v;
}
__device__ __forceinline__ void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__global__ void __launch_bounds__(stk::ST, stk::MINB) decode_state_rec_kernel(DecRecParams p) {
  extern __shared__ __align__(128) char smem[];
  using namespace stk;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int items = p.N * p.H * NV;
  pdl_wait();   // nothing below reads global memory before the row kernel has completed
  const uint16_t *zr = reinterpret_cast<const uint16_t *>(smem + OFF_ZERO);
  if (tid < 64) reinterpret_cast<uint32_t *>(smem + OFF_ZERO)[tid] = 0u;
  static_assert(NSTAGE == 2, "the id pipeline below is written for two stages");
  int2 ids = blockIdx.x < items ? st_ids(p, blockIdx.x) : make_int2(-1, -1);
  if (blockIdx.x < items) st_prefetch(p, smem, blockIdx.x, tid, ids);
  cp_commit();
  int slot_cur = ids.x;
  ids = blockIdx.x + gridDim.x < items ? st_ids(p, blockIdx.x + gridDim.x) : make_int2(-1, -1);
  int local = 0;
  #pragma unroll 1
  for (int it = blockIdx.x; it < items; it += gridDim.x, ++local) {
    char *st = smem + (local % NSTAGE) * STAGE;
    const int vs = it % NV, nh32 = it / NV;
    const int h = nh32 % p.H;
    const int64_t nh = nh32, row = nh * D;
    cp_wait<NSTAGE - 2>();
    __syncthreads();                     // item it staged; every warp is done with the previous item
    if (it + gridDim.x < items) st_prefetch(p, smem + ((local + 1) & 1) * STAGE, it + gridDim.x, tid, ids);
    cp_commit();
    const int slot = slot_cur;
    slot_cur = ids.x;
    if (it + 2 * gridDim.x < items) ids = st_ids(p, it + 2 * gridDim.x);
    const int pos = *reinterpret_cast<const int *>(st + S_POS);
    if (pos < 0) {   // NULL lane
      if (tid < VS / 2) reinterpret_cast<uint32_t *>(p.o + row + vs * VS)[tid] = 0u;
      if (p.gn_y != nullptr && warp == 0) {   // the separate norm of the +0 row (every slice +0: no exchange)
        float x[4] = {0.f, 0.f, 0.f, 0.f};
        float ss = 0.f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) ss = ffma(x[e], x[e], ss);
        #pragma unroll
        for (int off = 1; off < 8; off *= 2) ss = fadd(ss, __shfl_xor_sync(0xffffffffu, ss, off));
        gn_finish(p, nh / p.H, h, vs, lane, fadd(fadd(ss, ss), fadd(ss, ss)), x);
      }
      continue;
    }
    const int j = pos % CL, b = j >> 4;
    char *rec = p.rec.rec(slot, h);
    const Tile<VS, 128> Sh{reinterpret_cast<uint16_t *>(st + S_SH)};
    const Tile<64, VS> Dt{reinterpret_cast<uint16_t *>(st + S_DT)};
    const Tile<64, VS> Vt{reinterpret_cast<uint16_t *>(st + S_VT)};
    const Row0Tile<128> Wr{reinterpret_cast<uint16_t *>(st + S_W), zr}, QGr{reinterpret_cast<uint16_t *>(st + S_QG), zr};
    const OneRowTile<64> MQ{reinterpret_cast<uint16_t *>(st + S_MQ), zr, 8};
    const Row0Tile<64> XU{reinterpret_cast<uint16_t *>(st + S_U), zr};
    // One warp owns the same eight value columns through u, both boundary
    // contractions, d and o. Their ordered K16 chains and casts are identical.
    const int cw = 8 * warp;
    float u[4] = {}, oacc[4] = {};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      if (ks > b) break;
      uint32_t a[4], v[2];
      frag_a(a, XU, 0, 16 * ks, lane);
      state_b8<true>(v, Vt, cw, 16 * ks, lane);
      mma(u, a, v[0], v[1]);
    }
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t aw[4], aq[4], v[2];
      frag_a(aw, Wr, 0, 16 * ks, lane);
      frag_a(aq, QGr, 0, 16 * ks, lane);
      aw[1] = aq[0]; aw[3] = aq[2];
      state_b8<false>(v, Sh, cw, 16 * ks, lane);
      mma(oacc, aw, v[0], v[1]);
    }
    if (g == 0) {
      const int vc = cw + 2 * t;
      const uint32_t up = rn2(u[0], u[1]);
      const uint32_t dp = rn2(fsub(bf(lo16(up)), oacc[0]), fsub(bf(hi16(up)), oacc[1]));
      *reinterpret_cast<uint32_t *>(&Dt.at(j, vc)) = dp;
      if (j != CL - 1)
        *reinterpret_cast<uint32_t *>(rec + Rec::DB + (j * D + vs * VS + vc) * 2) = dp;
    }
    __syncwarp();  // this warp alone reads its d columns in the output contraction
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      if (ks > b) break;
      uint32_t am[4], v[2];
      frag_a(am, MQ, 0, 16 * ks, lane);
      state_b8<true>(v, Dt, cw, 16 * ks, lane);
      mma(oacc, am, v[0], v[1]);
    }
    if (g == 0) {
      const uint32_t ow = rn2(oacc[2], oacc[3]);
      *reinterpret_cast<uint32_t *>(p.o + row + vs * VS + cw + 2 * t) = ow;
      if (p.gn_y != nullptr) reinterpret_cast<uint32_t *>(smem + OFF_GN)[(cw + 2 * t) / 2] = ow;
    }
    if (j == CL - 1) {
      __syncthreads();  // close_fold_record also reads other warps' d columns
      close_fold_record(Sh, Dt, rec, warp, vs, lane);
      __syncthreads();  // all new high fragments are visible for the coalesced global store
      uint16_t *sh = reinterpret_cast<uint16_t *>(rec + Rec::SH) + vs * VS * D;
      for (int idx = tid; idx < VS * 16; idx += ST) {
        const int r = idx >> 4, ch = idx & 15;
        *reinterpret_cast<uint4 *>(sh + r * D + ch * 8) = *reinterpret_cast<const uint4 *>(Sh.chunk(r, ch));
      }
    }
    if (vs == 0 && tid == 0) *reinterpret_cast<int *>(rec + Rec::POS) = pos + 1;
    if (p.gn_y != nullptr) {
      __syncthreads();   // the slice's 32 outputs are in shared memory
      float x[4];
      float *slot = reinterpret_cast<float *>(smem + OFF_GN + 64) + (local & 1);
      float part = 0.f;
      if (warp == 0) {
        part = gn_partial(reinterpret_cast<const uint16_t *>(smem + OFF_GN), lane, x);
        if (lane == 0) *slot = part;
      }
      cluster_sync_all();   // the four slices' roots are visible across the cluster
      if (warp == 0) {
        const float g0 = ld_cluster_f32(slot, 0), g1 = ld_cluster_f32(slot, 1);
        const float g2 = ld_cluster_f32(slot, 2), g3 = ld_cluster_f32(slot, 3);
        gn_finish(p, nh / p.H, h, vs, lane, fadd(fadd(g0, g1), fadd(g2, g3)), x);
      }
    }
  }
  cp_wait<0>();
  if (p.gn_y != nullptr) cluster_sync_all();   // no CTA exits while a peer may still read its slot
  pdl_trigger();
}
// The state a record stands for: S_c, or for an open chunk S_c (*) E(G_L) + CHAIN64^b(L)(kd^T, d) with
// L = pos mod 64 - 1 -- the forward's final state of a sequence ending at that row, by the same chains.
// CTA per (slot, head, 64-column value half).
__global__ void __launch_bounds__(NT, 1) record_state_kernel(RecRef rr, const int *slots, float *out) {
  extern __shared__ __align__(128) char smem[];
  const int n = blockIdx.y, h = blockIdx.x >> 1, vs = blockIdx.x & 1;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const char *rec = rr.rec(slots[n], h);
  const int jf = *reinterpret_cast<const int *>(rec + Rec::POS) % CL;
  const T128 KD{reinterpret_cast<uint16_t *>(smem)};
  const Tile<64, 64> Ds{reinterpret_cast<uint16_t *>(smem + 16384)};
  {
    const uint16_t *db = reinterpret_cast<const uint16_t *>(rec + Rec::DB) + 64 * vs;
    for (int idx = tid; idx < 64 * 8; idx += NT) {
      const int r = idx >> 3, ch = idx & 7;
      cp16(Ds.saddr(r, ch), db + (r < jf ? r : 0) * D + ch * 8, r < jf);
    }
    cp_commit();
  }
  const float *Gr = reinterpret_cast<const float *>(rec + Rec::GB);
  for (int idx = tid; idx < 64 * 64; idx += NT) {
    const int r = idx >> 6, c0 = 2 * (idx & 63);
    uint32_t kd = 0u;
    if (r < jf) {
      const uint32_t kp = *reinterpret_cast<const uint32_t *>(rec + Rec::KB + (r * D + c0) * 2);
      kd = scale2(kp, *reinterpret_cast<const float2 *>(Gr + (jf - 1) * D + c0), *reinterpret_cast<const float2 *>(Gr + r * D + c0));
    }
    *reinterpret_cast<uint32_t *>(&KD.at(r, c0)) = kd;
  }
  cp_wait<0>();
  __syncthreads();
  float S[8][4];
  const float gl0 = jf ? decay0(Gr[(jf - 1) * D + 16 * warp + g]) : 1.f;
  const float gl1 = jf ? decay0(Gr[(jf - 1) * D + 16 * warp + g + 8]) : 1.f;
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    float a[4];
    s_load_tile(a, rec, warp, 8 * vs + nt, lane);
    #pragma unroll
    for (int e = 0; e < 4; ++e) S[nt][e] = jf ? fmul(a[e], (e >> 1) ? gl1 : gl0) : a[e];
  }
  if (jf) {
    const int kmax = (jf - 1) >> 4;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      if (ks > kmax) break;
      uint32_t ak[4];
      frag_a_t(ak, KD, 16 * warp, 16 * ks, lane);
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bb[4];
        frag_b2_t(bb, Ds, 16 * np, 16 * ks, lane);
        mma(S[2 * np], ak, bb[0], bb[1]);
        mma(S[2 * np + 1], ak, bb[2], bb[3]);
      }
    }
  }
  float *o = out + (int64_t(n) * rr.H + h) * D * D;
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt)
    #pragma unroll
    for (int eh = 0; eh < 2; ++eh)
      *reinterpret_cast<float2 *>(o + (16 * warp + g + 8 * eh) * D + 64 * vs + 8 * nt + 2 * t) =
          make_float2(S[nt][2 * eh], S[nt][2 * eh + 1]);
}

void decode_rec_launch(const DecRecParams &p, cudaStream_t stream) {
  static int grid_cap_by_dev[64] = {};  // per device: the attribute and the SM count are both per device
  int cur_dev = 0;
  cudaGetDevice(&cur_dev);
  int& grid_cap = grid_cap_by_dev[unsigned(cur_dev) % 64u];
  if (!grid_cap) {
    cudaFuncSetAttribute(decode_row_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, rowk::SMEM);
    cudaFuncSetAttribute(decode_conv_row_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, rowk::SMEM);
    cudaFuncSetAttribute(decode_conv_taps_row_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, rowk::SMEM);
    cudaFuncSetAttribute(decode_state_rec_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, stk::SMEM);
    int dev = 0, sms = 0, per = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, decode_state_rec_kernel, stk::ST, stk::SMEM);
    grid_cap = sms * (per > 0 ? per : 1);
  }
  if (p.N <= 0) return;
  if (p.conv_state && p.conv_tap_stride)
    decode_conv_taps_row_kernel<<<dim3(p.H, p.N), rowk::RT, rowk::SMEM, stream>>>(p);
  else if (p.conv_state) decode_conv_row_kernel<<<dim3(p.H, p.N), rowk::RT, rowk::SMEM, stream>>>(p);
  else decode_row_kernel<<<dim3(p.H, p.N), rowk::RT, rowk::SMEM, stream>>>(p);
  const long items = long(p.N) * p.H * stk::NV;
  cudaLaunchConfig_t cfg = {};
  cfg.blockDim = dim3(stk::ST);
  cfg.dynamicSmemBytes = stk::SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  int na = 0;
  const char *pdl_env = std::getenv("ISOEXEC_SMALL_PDL");
  if (!(pdl_env && pdl_env[0] == '0')) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  long cap = grid_cap;
  if (p.gn_y != nullptr) {   // clusters of one head's NV value slices (item it -> slice it % NV = the CTA's rank)
    static int cluster_cap_by_dev[64] = {};
    int &ccap = cluster_cap_by_dev[unsigned(cur_dev) % 64u];
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = stk::NV;
    attr[na].val.clusterDim.y = 1;
    attr[na].val.clusterDim.z = 1;
    ++na;
    if (!ccap) {
      cudaLaunchConfig_t q = cfg;
      q.gridDim = dim3(unsigned(stk::NV * 1024));
      q.attrs = attr + (na - 1);
      q.numAttrs = 1;
      int clusters = 0;
      cudaOccupancyMaxActiveClusters(&clusters, decode_state_rec_kernel, &q);
      ccap = stk::NV * (clusters > 0 ? clusters : 1);
    }
    cap = ccap;
  }
  cfg.gridDim = dim3(unsigned(items < cap ? items : cap));
  cfg.attrs = attr;
  cfg.numAttrs = na;
  cudaLaunchKernelEx(&cfg, decode_state_rec_kernel, p);
}

void record_state_launch(const RecRef &rr, const int *slots, int N, float *out, cudaStream_t stream) {
  static std::once_flag attr[64];  // the attribute is per device
  int attr_dev = 0;
  cudaGetDevice(&attr_dev);
  std::call_once(attr[unsigned(attr_dev) % 64u], [&] {
    cudaFuncSetAttribute(record_state_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 16384 + 8192);
  });
  if (N > 0) record_state_kernel<<<dim3(rr.H * 2, N), NT, 16384 + 8192, stream>>>(rr, slots, out);
}

}  // namespace kda_sm100
