// SPDX-License-Identifier: Apache-2.0
// Phase 1 of the chunk recipe: everything of one (chunk, head) that does not depend on the state --
// k^, q^, G, the decay-factored operands, KK / KQ, X = (I + L)^-1, u, w -- published to the token-indexed
// workspace (params.cuh). 256 threads, one CTA per (chunk, head), 105 KB of shared memory so that two
// CTAs share an SM (most phases are latency-bound; the second CTA is what hides them). The phases are
// intra_common.cuh's, which the backward recompute calls too.
//
// Warp decomposition (execution only):
//   l2 norm     warp w folds rows 8w..8w+7 of k and of q (lane l owns channels 4l..4l+3).
//   G           threads 0..127 own one channel each and run the chunk's ascending chain.
//   factors     thread per (row, channel pair) for kg, qg, kd.
//   off-diag    warp w < 6 owns one block pair, decay-factored operands formed in registers.
//   diagonal    a quad of lanes per (j, i) pair, lane p of the quad owning channel quarter p.
//   X solve     phase a: thread per column of a diagonal block; phase b: rounds B = 1, 2, 3.
//   u, w        warp w: row block w & 3, column half w >> 2.
#include <mutex>
#include <cuda_runtime.h>

#include "intra_common.cuh"
#include "params.cuh"

namespace kda_sm100 {

namespace {

constexpr int OFF_KH = 0;                        // k^ ; u staging (P8)
constexpr int OFF_QH = OFF_KH + 16384;           // q^ ; v (loaded after the products)
constexpr int OFF_KG = OFF_QH + 16384;           // raw bf16 g (P0) ; kg
constexpr int OFF_G = OFF_KG + 16384;            // float [64][128] G ; then X, P, xu
constexpr int OFF_BETA = OFF_G + 64 * 128 * 4;   // float [64]
constexpr int OFF_MQ = OFF_BETA + 256;           // Tile<64, 64>
constexpr int OFF_KK = OFF_MQ + 8192;            // float [64][LS] KK ; w staging (P8)
constexpr int SMEM = OFF_KK + 64 * LS * 4;
constexpr int OFF_X = OFF_G;                     // float [64][LS]
constexpr int OFF_P = OFF_X + 64 * LS * 4;       // float [16][LS]
constexpr int OFF_XU = OFF_P + 16 * LS * 4;      // Tile<64, 64>
static_assert(OFF_XU + 8192 <= OFF_BETA, "X, P, xu fit in G's space");
static_assert(64 * LS * 4 >= 16384, "w staging fits in KK's space");

}  // namespace

// REC: the call has engine records (launched as REC = plan.rec.base != nullptr). Without records every
// chunk starts at row 0 (lo = 0), so the instantiation drops the record and carry paths; the arithmetic of
// every row is the same.
template <bool REC, bool RAW = false>
__global__ void __launch_bounds__(NT, 2) intra_kernel(FwdParams p) {
  extern __shared__ __align__(128) char smem[];
  const int chunk = blockIdx.x, h = blockIdx.y;
  if (chunk >= p.plan.count[0]) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  
  const int t0 = p.plan.chunk_tok[chunk];
  const int r = p.plan.chunk_rows[chunk], lo = REC ? p.plan.chunk_lo[chunk] : 0, wb = p.plan.chunk_wb[chunk];
  // Prior 16-row blocks feed later blocks, never the reverse. Compute the entire
  // final live block, including its padded P rows exported to the engine record.
  const int live_rows = REC ? (r + 15) & ~15 : 64;
  const int seq = p.plan.chunk_seq[chunk];
  const bool records = REC;
  // A continuation reads [0, lo) from the input record. The last partial chunk publishes the open rows.
  const char *rin = (records && lo > 0) ? p.plan.rec.rec(p.plan.slot_in[seq], h) : nullptr;
  const bool is_last = chunk == p.plan.seq_chunk0[seq + 1] - 1;
  char *cr = (records && is_last && r < CL) ? p.carry + (int64_t(seq) * p.H + h) * Carry::BYTES : nullptr;
  bool direct = false;
  if (cr) {
    // Every phase-one CTA can still be reading its source record. Publish directly
    // only if no sequence reads this destination and this sequence alone writes it.
    const int dst = p.slot_out[seq];
    bool aliases = dst < 0;
    for (int i = tid; i < p.plan.nseq; i += NT) {
      aliases |= (p.plan.slot_in && (!p.plan.has_initial || p.plan.has_initial[i]) && p.plan.slot_in[i] == dst)
                 || (i != seq && p.slot_out[i] == dst);
    }
    __shared__ unsigned alias_masks[NT / 32];
    const unsigned mask = __ballot_sync(0xffffffffu, aliases);
    if (lane == 0) alias_masks[warp] = mask;
    __syncthreads();
    // Every warp sees the same eight masks. Each shared word has one writer.
    const bool warp_aliases = lane < NT / 32 && alias_masks[lane] != 0;
    direct = __ballot_sync(0xffffffffu, warp_aliases) == 0;
    if (tid == 0) *reinterpret_cast<int *>(cr + Carry::DIRECT) = direct;
    if (direct) cr = p.plan.rec.rec(dst, h);
  }
  const auto carry_field = [&](int64_t staged, int64_t final) { return cr + (direct ? final : staged); };
  const int H = p.H;
  const int64_t rowH = int64_t(H) * D;   // elements between consecutive tokens of one head
  const int64_t hoff = int64_t(h) * D;

  const T128 Kh{reinterpret_cast<uint16_t *>(smem + OFF_KH)};
  const T128 Qh{reinterpret_cast<uint16_t *>(smem + OFF_QH)};
  const T128 Kg{reinterpret_cast<uint16_t *>(smem + OFF_KG)};
  float *G = reinterpret_cast<float *>(smem + OFF_G);
  float *beta = reinterpret_cast<float *>(smem + OFF_BETA);
  const T64 Mq{reinterpret_cast<uint16_t *>(smem + OFF_MQ)};
  float *KK = reinterpret_cast<float *>(smem + OFF_KK);

  // ---------------------------------------------------------------- P0: loads and zero fills
  load_rows128(Kh, p.k, t0, lo, r, p.k_stride, hoff, tid);
  load_rows128(Qh, p.q, t0, lo, r, p.q_stride, hoff, tid);
  for (int idx = tid; idx < lo * 16; idx += NT)   // q of the record's rows: +0 (no output of theirs is made)
    *reinterpret_cast<uint4 *>(Qh.chunk(idx >> 4, idx & 15)) = make_uint4(0u, 0u, 0u, 0u);
  load_g(p.g, p.g_bf16, G, Kg.base, t0, r, rowH, hoff, tid, lo);
  if (rin) {   // the record's k^ and G rows [0, lo)
    load_rec_rows128(Kh, reinterpret_cast<const uint16_t *>(rin + Rec::KB), lo, tid);
    const float *gr = reinterpret_cast<const float *>(rin + Rec::GB);
    for (int idx = tid; idx < lo * 32; idx += NT) cp16(smem_u32(G + 4 * idx), gr + 4 * idx, true);
  }
  cp_commit();
  for (int i = tid; i < 64 * LS; i += NT) KK[i] = 0.f;
  for (int i = tid; i < 64 * 64 / 2; i += NT) reinterpret_cast<uint32_t *>(Mq.base)[i] = 0u;
  if (tid < 64) {
    float value = tid < lo ? reinterpret_cast<const float *>(rin + Rec::BB)[tid]
                : tid < r ? ldg_val(p.beta, (int64_t(t0) + tid) * H + h, p.beta_bf16) : 0.f;
    if constexpr (RAW)
      if (tid >= lo && tid < r) value = bf(rn(__fdiv_rn(1.f, fadd(1.f, expf(-value)))));
    beta[tid] = value;
  }
  cp_wait<0>();
  __syncthreads();
  if constexpr (RAW) {
    // Keep one bias per lane across its rows. Prior positions came from the saved cumulative gate;
    // padded positions have the same +0 gate as the original cp.async.
    // Rows j0 + 2 k (k < 32) of channel c, four at a time: the four rows' 1 (+) exp(-x) first, then their divisions
    // and stores, so no row waits in its own branch region. Rows past r (raw +0 there) are evaluated and stored as +0.
    const int c = tid % D, j0 = tid / D;
    const float a = expf(p.gate_A[h]), bias = p.gate_bias[h * D + c];
    #pragma unroll 1
    for (int k0 = 0; k0 < 64 * D / NT; k0 += 4) {
      float y[4];
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float x = fmul(a, fadd(bf(Kg.base[tid + NT * (k0 + u)]), bias));
        y[u] = fadd(1.f, expf(-x));
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = j0 + (NT / D) * (k0 + u);
        const float value = fmul(p.gate_lb, __fdiv_rn(1.f, y[u]));
        if (j >= lo) G[tid + NT * (k0 + u)] = j < r ? value : 0.f;
      }
    }
    __syncthreads();
  }

  // ---------------------------------------------------------------- P1: l2 norms (in place), G chain
  l2norm_tile(Kh, false, nullptr, warp, lane, lo);
  l2norm_tile(Qh, true, nullptr, warp, lane);
  g_chain(G, Kg.base, RAW ? false : p.g_bf16, tid, lo);
  __syncthreads(); 

  // ---------------------------------------------------------------- P3: kg, qg, kd, E(G_L)
  // Thread per (row, 8-channel chunk): k^ / q^ / kg chunks and the qg / kd / carry rows as 16-byte words, G and
  // G_L as two float4; each channel's value is the same scale2e / scale2 of the same words.
  #pragma unroll 2
  for (int it = 0; it < 4; ++it) {
    const int task = it * NT + tid;
    const int j = task >> 4, ch = task & 15, c0 = 8 * ch;
    const uint4 k8 = *reinterpret_cast<const uint4 *>(Kh.chunk(j, ch));
    const uint32_t kw[4] = {k8.x, k8.y, k8.z, k8.w};
    const float4 g0 = *reinterpret_cast<const float4 *>(G + j * D + c0);
    const float4 g1 = *reinterpret_cast<const float4 *>(G + j * D + c0 + 4);
    const float2 Gj[4] = {make_float2(g0.x, g0.y), make_float2(g0.z, g0.w), make_float2(g1.x, g1.y), make_float2(g1.z, g1.w)};
    float eg[8];
    #pragma unroll
    for (int w = 0; w < 4; ++w) { eg[2 * w] = decay0(Gj[w].x); eg[2 * w + 1] = decay0(Gj[w].y); }
    *reinterpret_cast<uint4 *>(Kg.chunk(j, ch)) = make_uint4(scale2e(kw[0], eg[0], eg[1]), scale2e(kw[1], eg[2], eg[3]),
                                                             scale2e(kw[2], eg[4], eg[5]), scale2e(kw[3], eg[6], eg[7]));
    if (j < r) {
      const uint4 q8 = *reinterpret_cast<const uint4 *>(Qh.chunk(j, ch));
      const float4 l0 = *reinterpret_cast<const float4 *>(G + (r - 1) * D + c0);
      const float4 l1 = *reinterpret_cast<const float4 *>(G + (r - 1) * D + c0 + 4);
      const float2 GL[4] = {make_float2(l0.x, l0.y), make_float2(l0.z, l0.w), make_float2(l1.x, l1.y), make_float2(l1.z, l1.w)};
      const int64_t gi = (int64_t(wb) + j) * rowH + hoff + c0;
      *reinterpret_cast<uint4 *>(p.ws.QG + gi) = make_uint4(scale2e(q8.x, eg[0], eg[1]), scale2e(q8.y, eg[2], eg[3]),
                                                            scale2e(q8.z, eg[4], eg[5]), scale2e(q8.w, eg[6], eg[7]));
      *reinterpret_cast<uint4 *>(p.ws.KD + gi) = make_uint4(scale2(kw[0], GL[0], Gj[0]), scale2(kw[1], GL[1], Gj[1]),
                                                            scale2(kw[2], GL[2], Gj[2]), scale2(kw[3], GL[3], Gj[3]));
      if (cr) {   // the open rows' k^ and G ; the open block's ki^b (rows below the block)
        *reinterpret_cast<uint4 *>(carry_field(Carry::KB, Rec::KB) + (j * D + c0) * 2) = k8;
        *reinterpret_cast<float4 *>(carry_field(Carry::GB, Rec::GB) + (j * D + c0) * 4) = g0;
        *reinterpret_cast<float4 *>(carry_field(Carry::GB, Rec::GB) + (j * D + c0 + 4) * 4) = g1;
        const int bo = (r - 1) >> 4;
        if (KI_STORED && bo >= 1 && (r & 15) && j < 16 * bo) {
          const float4 b0 = *reinterpret_cast<const float4 *>(G + 16 * bo * D + c0);
          const float4 b1 = *reinterpret_cast<const float4 *>(G + 16 * bo * D + c0 + 4);
          *reinterpret_cast<uint4 *>(carry_field(Carry::KI, Rec::KI) + (j * D + c0) * 2) =
              make_uint4(scale2(kw[0], make_float2(b0.x, b0.y), Gj[0]), scale2(kw[1], make_float2(b0.z, b0.w), Gj[1]),
                         scale2(kw[2], make_float2(b1.x, b1.y), Gj[2]), scale2(kw[3], make_float2(b1.z, b1.w), Gj[3]));
        }
      }
    }
  }
  if (tid < D) p.ws.GL[(int64_t(chunk) * H + h) * D + tid] = decay0(G[(r - 1) * D + tid]);
  if (cr && tid < 64) reinterpret_cast<float *>(carry_field(Carry::BB, Rec::BB))[tid] = tid < r ? beta[tid] : 0.f;
  if (cr && (r - 1) >> 4 == 0)   // no earlier block: the P rows are all +0
    for (int i = tid; i < 16 * P_COLS; i += NT) reinterpret_cast<float *>(carry_field(Carry::PB, Rec::PB))[i] = 0.f;

  // ---------------------------------------------------------------- P5: off-diagonal KK and Mq (G's last use)
  const int pair_block = warp == 0 ? 1 : (warp < 3 ? 2 : 3);
  if (16 * pair_block < live_rows) offdiag_products<true>(Kh, Qh, G, KK, Mq, warp, lane);
  __syncthreads(); 
  // ---------------------------------------------------------------- P4: diagonal blocks (delta over G)
  delta_in_place(G, tid);
  __syncthreads();
  if (16 * (warp >> 1) < live_rows) diag_products<true>(Kh, Qh, G, KK, Mq, warp, lane);
  __syncthreads(); 

  // ---------------------------------------------------------------- v into q^'s space (async), Mq out
  load_rows128(Qh, p.v, t0, lo, r, p.v_stride, hoff, tid);
  if (rin) load_rec_rows128(Qh, reinterpret_cast<const uint16_t *>(rin + Rec::VB), lo, tid);
  cp_commit();
  for (int idx = tid; idx < 64 * 8; idx += NT) {
    const int row = idx >> 3, ch = idx & 7;
    if (row < r)
      *reinterpret_cast<uint4 *>(p.ws.MQ + (int64_t(wb) + row) * (int64_t(H) * 64) + int64_t(h) * 64 + ch * 8) =
          *reinterpret_cast<const uint4 *>(Mq.chunk(row, ch));
  }
  // ---------------------------------------------------------------- P6/P7: X solve (G is dead), xu
  float *X = reinterpret_cast<float *>(smem + OFF_X);
  float *P = reinterpret_cast<float *>(smem + OFF_P);
  x_solve(KK, beta, X, P, tid, cr ? reinterpret_cast<float *>(carry_field(Carry::PB, Rec::PB)) : nullptr, cr ? (r - 1) >> 4 : -1, live_rows);
  
  const T64 Xu{reinterpret_cast<uint16_t *>(smem + OFF_XU)};
  make_xu(X, beta, Xu, tid, live_rows);
  if (p.save_X) {   // backward recompute: X, KK (fp32), kg rows
    const int64_t rH64 = int64_t(H) * 64, h64 = int64_t(h) * 64;
    for (int idx = tid; idx < 64 * 64; idx += NT) {
      const int j = idx >> 6, i = idx & 63;
      if (j < r) {
        const int64_t gi = (int64_t(t0) + j) * rH64 + h64 + i;
        p.save_X[gi] = i <= j ? X[j * LS + i] : 0.f;
        p.save_KK[gi] = KK[j * LS + i];
      }
    }
    for (int idx = tid; idx < 64 * 16; idx += NT) {
      const int row = idx >> 4, ch = idx & 15;
      if (row < r)
        *reinterpret_cast<uint4 *>(p.save_Kg + (int64_t(t0) + row) * rowH + hoff + ch * 8) =
            *reinterpret_cast<const uint4 *>(Kg.chunk(row, ch));
    }
  }
  if (cr)
    for (int idx = tid; idx < r * 64; idx += NT) {   // packed rows (record layout)
      const int j = idx >> 6, i = idx & 63;
      if (i < xrow_len(j)) reinterpret_cast<float *>(carry_field(Carry::XB, Rec::XB))[xrow_off(j) + i] = i <= j ? X[j * LS + i] : 0.f;
    }
  cp_wait<0>();
  __syncthreads(); 
  if (cr)   // the open rows' v (q^'s space holds v now) and kg
    for (int idx = tid; idx < r * 16; idx += NT) {
      const int row = idx >> 4, ch = idx & 15;
      *reinterpret_cast<uint4 *>(carry_field(Carry::VB, Rec::VB) + (row * D + ch * 8) * 2) = *reinterpret_cast<const uint4 *>(Qh.chunk(row, ch));
      *reinterpret_cast<uint4 *>(carry_field(Carry::KGB, Rec::KGB) + (row * D + ch * 8) * 2) = *reinterpret_cast<const uint4 *>(Kg.chunk(row, ch));
    }
  if (p.save_Xu) {
    for (int idx = tid; idx < 64 * 8; idx += NT) {
      const int row = idx >> 3, ch = idx & 7;
      if (row < r)
        *reinterpret_cast<uint4 *>(p.save_Xu + (int64_t(t0) + row) * (int64_t(H) * 64) + int64_t(h) * 64 + ch * 8) =
            *reinterpret_cast<const uint4 *>(Xu.chunk(row, ch));
    }
  }

  // ---------------------------------------------------------------- P8: u, w (CHAIN64^b(j))
  const T128 &Vt = Qh;
  const T128 Ws{reinterpret_cast<uint16_t *>(smem + OFF_KK)};
  if (16 * (warp & 3) < live_rows) {
    const int mt = warp & 3, ch = warp >> 2;
    float u[8][4] = {}, w[8][4] = {};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#ifndef KDA_PLAIN_CHAINS
      if (ks > mt) break;
#endif
      uint32_t a[4];
      frag_a(a, Xu, 16 * mt, 16 * ks, lane);
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bv[4], bk[4];
        frag_b2_t(bv, Vt, 64 * ch + 16 * np, 16 * ks, lane);
        frag_b2_t(bk, Kg, 64 * ch + 16 * np, 16 * ks, lane);
        mma(u[2 * np], a, bv[0], bv[1]);
        mma(u[2 * np + 1], a, bv[2], bv[3]);
        mma(w[2 * np], a, bk[0], bk[1]);
        mma(w[2 * np + 1], a, bk[2], bk[3]);
      }
    }
    // Kh (last read by the products) stages u; KK (last read by the X solve) stages w.
    #pragma unroll
    for (int np = 0; np < 4; ++np) {
      const uint32_t wu[4] = {rn2(u[2 * np][0], u[2 * np][1]), rn2(u[2 * np][2], u[2 * np][3]),
                              rn2(u[2 * np + 1][0], u[2 * np + 1][1]), rn2(u[2 * np + 1][2], u[2 * np + 1][3])};
      const uint32_t ww[4] = {rn2(w[2 * np][0], w[2 * np][1]), rn2(w[2 * np][2], w[2 * np][3]),
                              rn2(w[2 * np + 1][0], w[2 * np + 1][1]), rn2(w[2 * np + 1][2], w[2 * np + 1][3])};
      store_acc(Kh, 16 * mt, 64 * ch + 16 * np, wu, lane);
      store_acc(Ws, 16 * mt, 64 * ch + 16 * np, ww, lane);
    }
  }
  __syncthreads(); 
  for (int idx = tid; idx < 2 * 64 * 16; idx += NT) {
    const int which = idx >> 10, row = (idx >> 4) & 63, ch = idx & 15;
    if (row < r) {
      const T128 &src = which == 0 ? Kh : Ws;
      uint16_t *dst = (which == 0 ? p.ws.U : p.ws.W) + (int64_t(wb) + row) * rowH + hoff + ch * 8;
      *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src.chunk(row, ch));
    }
  }
}

void intra_launch(const FwdParams &p, cudaStream_t stream) {
  static std::once_flag attr[64];  // the attribute is per device
  int attr_dev = 0;
  cudaGetDevice(&attr_dev);
  std::call_once(attr[unsigned(attr_dev) % 64u], [&] {
    cudaFuncSetAttribute(intra_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(intra_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(intra_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  });
  dim3 grid(p.plan.maxch, p.H);
  if (p.gate_bias) intra_kernel<true, true><<<grid, NT, SMEM, stream>>>(p);
  else if (p.plan.rec.base) intra_kernel<true><<<grid, NT, SMEM, stream>>>(p);
  else intra_kernel<false><<<grid, NT, SMEM, stream>>>(p);
}

}  // namespace kda_sm100
