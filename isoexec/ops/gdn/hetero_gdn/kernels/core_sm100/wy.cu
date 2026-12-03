// SPDX-License-Identifier: Apache-2.0
// Prefill pass 1 of the Blackwell execution (sm_100a; built in place of core_sm90/wy.cu): one CTA per (chunk
// slot, value head), all chunks in parallel, core_sm90/wy_chunk.cuh's program with its tiles written to the
// workspace as prefill.cuh lays them out. Execution only -- every value is the one recipe.cuh states, with the
// same operands, chain steps, trees and rounding points; what differs from core_sm90 is how it runs:
//   k^, q^      FOLD32 with four of its 32 leaves in a lane (norm_rows): its first two levels are the lane's own
//               adds of the same pairs, the last three the butterfly of the row's eight lanes.
//   G, e(G)     the serial G chain and the decay factors run on the gate rows' warps while the rows are copied.
//   solve       the diagonal blocks as before, with M stored by the other warps meanwhile; the earlier-block
//               entries per column (a column of X depends on that column only): a warp owns two column quads and
//               all their targets, so it needs no CTA barrier between steps. X and P rows have a 68-float stride.
//   w, u        CHAIN_i(xw / xu, k^ / v) as the recipe's mma.sync.m16n8k16 K16 steps on register accumulators
//               (in place of the tcgen05 chain protocol), with wy_chunk.cuh's swapped operand roles.
//   narrowing   pairs of rn() as one cvt.rn.bf16x2.f32 (tc_facts: equal on every fp32 input on a B200).
#include <c10/cuda/CUDAException.h>

#include "launch.h"
#include "prefill.cuh"
#include "tile.cuh"

namespace gdn_hsm90 {
namespace {

constexpr int WY_THREADS = 256;
constexpr int LS = 68;   // L row stride in floats (16-byte aligned rows, conflict-free fragment stores)
constexpr int XS = 68;   // X and P row stride in floats (the rows of one column in distinct banks)
__device__ __forceinline__ void named_sync(int id, int threads) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory"); }

// pack(rn(a), rn(b)) as one cvt.rn.bf16x2.f32 (lo = a): the same RN narrowing per element as recipe.cuh's rn()
// (equal on every fp32 input on a B200: tc_facts fact cvt.bf16x2_is_two_rn)
__device__ __forceinline__ uint32_t rn2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
  return r;
}

// Trainer mode: FLA's normalized rows (queries without the scale) and inverse norms, in norm_rows' layout.
__device__ __forceinline__ void save_norms(const PrefillParams &p, const ChunkGeo &g, int hq, bool query,
                                           const float (&x)[2][16], const uint4 (&nrm)[2][2], const float (&inverse_norms)[2], int warp, int lane) {
  const int rsub = lane >> 3, c8 = lane & 7;
  #pragma unroll
  for (int grp = 0; grp < 2; ++grp) {
    const float inv = inverse_norms[grp];
    const int i = 8 * (4 * grp + rsub) + warp;
    if (i < g.r_lo || i >= g.r_hi) continue;
    const int64_t row = g.token(i) * p.hk + hq;
    #pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      uint4 out = nrm[grp][hf];
      if (query) {
        uint32_t w[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) w[e] = rn2(fmul(x[grp][8 * hf + 2 * e], inv), fmul(x[grp][8 * hf + 2 * e + 1], inv));
        out = make_uint4(w[0], w[1], w[2], w[3]);
      }
      *reinterpret_cast<uint4 *>((query ? p.sv.qn : p.sv.kn) + row * D + 16 * c8 + 8 * hf) = out;
    }
    if (c8 == 0) (query ? p.sv.q_rstd : p.sv.k_rstd)[row] = inv;
  }
}

// FOLD32 of recipe.cuh with four of its leaves per lane: lane 8 rsub + c8 holds FOLD32 chunks 4 c8 .. 4 c8 + 3
// (elements 16 c8 .. 16 c8 + 15) of row rsub of a group of four. The tree's first two levels (pairs of
// adjacent chunks, then pairs of pairs) are the lane's own adds, the last three the butterfly over the eight
// lanes of the row (xor 1, 2, 4 = chunk offsets 4, 8, 16); IEEE addition is commutative, so every node, and
// the root every lane ends with, is FOLD32's. The scaled inverse and products per element as l2norm_rows.
__device__ __forceinline__ void norm_rows(const float (&x)[2][16], float scale, bool is_query, uint4 (&out)[2][2],
                                          float (&inverse_norms)[2]) {
  static_assert(NC == 32 && CE == 4, "four FOLD32 chunks of four elements per lane");
  float ss[2];
  #pragma unroll
  for (int grp = 0; grp < 2; ++grp) {
    float leaf[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      leaf[t] = 0.f;
      #pragma unroll
      for (int e = 0; e < CE; ++e) leaf[t] = ffma(x[grp][4 * t + e], x[grp][4 * t + e], leaf[t]);
    }
    ss[grp] = fadd(fadd(leaf[0], leaf[1]), fadd(leaf[2], leaf[3]));
  }
  #pragma unroll
  for (int off = 1; off < 8; off *= 2)
    #pragma unroll
    for (int grp = 0; grp < 2; ++grp) ss[grp] = fadd(ss[grp], __shfl_xor_sync(0xffffffffu, ss[grp], off));
  #pragma unroll
  for (int grp = 0; grp < 2; ++grp) {
    float inv = inv_norm(ss[grp]);
    inverse_norms[grp] = inv;
    if (is_query) inv = fmul(inv, scale);
    #pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      uint32_t w[4];
      #pragma unroll
      for (int e = 0; e < 4; ++e) w[e] = rn2(fmul(x[grp][8 * hf + 2 * e], inv), fmul(x[grp][8 * hf + 2 * e + 1], inv));
      out[grp][hf] = make_uint4(w[0], w[1], w[2], w[3]);
    }
  }
}

// The i-pair x j-pair block of a 64 x 64 product CHAIN128(k^_i, x_j) owned by warp w: rows
// i0 + 16 mt, columns j0 + 8 nt; four independent 8-step chains interleaved.
__device__ __forceinline__ void dots(float (&acc)[2][2][4], const Wide<64> &a_rows, const Wide<64> &b_rows, int i0,
                                     int j0, int lane) {
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt)
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt)
      #pragma unroll
      for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.f;
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    uint32_t b[4];
    frag_b2(b, b_rows, j0, 16 * ks, lane);
    const uint32_t b0[2] = {b[0], b[1]}, b1[2] = {b[2], b[3]};
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      uint32_t a[4];
      frag_a(a, a_rows, i0 + 16 * mt, 16 * ks, lane);
      mma(acc[mt][0], a, b0);
      mma(acc[mt][1], a, b1);
    }
  }
}

// Chunk g (of sequence g.n, dense chunk s) at value head h; si = the sequence's input slot. `sm` names
// the tiles (the layouts are the users'): k, q, v [i][d] Wide<64>; m, xu, xw Tile<64>; L, X, P fp32; w
// (Wide<64>), u (Tile<64>, 128 rows); gt; lg; w, u overlay L, X, P. Ends with the tiles complete for every
// thread and visible to the async proxy.
template <bool SAVE, class Sm>
__device__ __forceinline__ void wy_chunk(const PrefillParams &p, Sm &sm, const ChunkGeo &g, int s, int h, int si) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gq = lane >> 2, tq = lane & 3;
  const int n = g.n, hq = p.key_head(h), so = p.slot_out_of(n);
  const bool leader = p.key_leader(h);
  const bool keep_open = so >= 0 && g.last() && !g.complete();   // the output slot keeps open rows of this chunk
  const Wide<64> kt{sm.k()}, qt{sm.q()}, vt{sm.v()};
  GateTile &gt = sm.gt();

  // ---------------------------------------------------------------- 1. rows -> shared memory
  // The gate inputs first: scalar loads issued behind the row copies wait for them in the memory pipe.
  uint16_t a_raw = 0, b_raw = 0;
  float A_log = 0.f, dt_bias = 0.f;
  const bool gate_row = tid >= g.r_lo && tid < g.r_hi;   // tid < C: row i = tid of this call
  if (gate_row) {
    const int64_t t = g.token(tid);
    a_raw = p.a[t * p.as0 + h * p.as1];
    b_raw = p.b[t * p.bs0 + h * p.bs1];
    A_log = p.A_log_of(h);
    dt_bias = p.dt_bias_of(h);
  }
  for (int x = tid; x < C * 16; x += WY_THREADS) {
    const int i = x >> 4, c = x & 15;
    const uint16_t *ks = p.k, *qs = p.q, *vs = p.v;
    bool old = false, cur = false;
    if (i < g.r_lo) {   // v of old rows is value-major in the record: transposed below
      old = true;
      ks = p.st.kb_tile(si, h).chunk(i, c);
    } else if (i < g.r_hi) {
      cur = true;
      const int64_t t = g.token(i);
      ks = p.k + t * p.ks0 + hq * p.ks1 + c * 8;
      qs = p.q + t * p.qs0 + hq * p.qs1 + c * 8;
      vs = p.v + t * p.vs0 + h * p.vs1 + c * 8;
    }
    cp16(smem_u32(kt.chunk(i, c)), ks, old || cur);
    cp16(smem_u32(qt.chunk(i, c)), qs, cur);   // queries of earlier rows are never needed
  }
  for (int x = tid; x < g.r_lo * D; x += WY_THREADS) {   // the open chunk's v [v][i] -> rows [i][v]
    const int i = x % g.r_lo, v = x / g.r_lo;
    vt.at(i, v) = p.st.vb_tile(si, h).at(v, i);
  }
  // X and P rows of the open chunk from the buffer, zeros after them (the zero extension of recipe.cuh
  // needs finite operands; the zeros are plain stores, not copies)
  for (int x = tid; x < C * 16; x += WY_THREADS) {
    float *dst = sm.X() + (x >> 4) * XS + (x & 15) * 4;
    if (x < g.r_lo * 16) cp16(smem_u32(dst), p.st.xb(si, h) + x * 4, true);
    else *reinterpret_cast<float4 *>(dst) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const int p_old = g.r_lo >= 16 ? g.r_lo & 15 : 0;   // P rows exist only past the first block
  for (int x = tid; x < 3 * 16 * 16; x += WY_THREADS) {
    const int bl = 1 + x / 256, y = x % 256;
    // the record's rows go to every block's buffer: block p_blk reads them, and the open block's saved rows
    // keep them in the columns no step writes (as one shared buffer does)
    float *dst = sm.P(bl) + (y >> 4) * XS + (y & 15) * 4;
    if (y < p_old * 16) cp16(smem_u32(dst), p.st.pb(si, h) + y * 4, true);
    else *reinterpret_cast<float4 *>(dst) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  cp_commit();
  // the values are first read by the u chain (step 6): a second copy group, landing under steps 2-5, so
  // the rows every CTA of a wave needs first (k, q) are a smaller burst
  for (int x = tid; x < C * 16; x += WY_THREADS) {
    const int i = x >> 4, c = x & 15;
    if (i >= g.r_lo)
      cp16(smem_u32(vt.chunk(i, c)), i < g.r_hi ? p.v + g.token(i) * p.vs0 + h * p.vs1 + c * 8 : p.v, i < g.r_hi);
  }
  cp_commit();
  if (tid < C) {
    const int i = tid;
    float G = 0.f, beta = 0.f, lg = 0.f;
    if (i < g.r_lo) {
      G = p.st.gb(si, h)[i];
      beta = p.st.bb(si, h)[i];
    } else if (gate_row) {
      const Gate gg = gate(bf(a_raw), bf(b_raw), A_log, dt_bias);
      lg = gg.lg;
      beta = gg.beta;
    }
    gt.G[i] = G;
    gt.beta[i] = beta;
    sm.lg()[i] = lg;
  }
  // G_i = G_{i-1} (+) lg_i, one serial chain, and the decay factors: warps 0 and 1 (the gate rows) while the
  // rows are in flight
  if (tid < C) {
    named_sync(1, C);
    if (tid == 0) {
      float lg[C], G = g.r_lo > 0 ? gt.G[g.r_lo - 1] : 0.f;
      #pragma unroll
      for (int i = 0; i < C; i += 4) {
        const float4 l4 = *reinterpret_cast<const float4 *>(sm.lg() + i);
        lg[i] = l4.x, lg[i + 1] = l4.y, lg[i + 2] = l4.z, lg[i + 3] = l4.w;
      }
      #pragma unroll
      for (int i = 0; i < C; ++i)
        if (i >= g.r_lo && i < g.r_hi) {
          G = cum_gate(G, lg[i]);
          gt.G[i] = G;
        }
    }
    named_sync(1, C);
    const int i = tid;
    const bool present = i < g.r_hi;
    gt.gam[i] = present ? decay0(gt.G[i]) : 0.f;
    gt.lam[i] = present && g.complete() ? decay(gt.G[C - 1], gt.G[i]) : 0.f;
  }
  cp_wait<1>();   // k, q, X, P (the values may still be in flight)
  __syncthreads();

  // ---------------------------------------------------------------- 2. k^, q^ (8 rows per warp, norm_rows)
  #pragma unroll
  for (int which = 0; which < 2; ++which) {
    const Wide<64> &t = which ? qt : kt;
    const int rsub = lane >> 3, c8 = lane & 7;
    float x[2][16];
    uint4 *e[2][2];
    #pragma unroll
    for (int grp = 0; grp < 2; ++grp)
      #pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        e[grp][hf] = reinterpret_cast<uint4 *>(t.chunk(8 * (4 * grp + rsub) + warp, 2 * c8 + hf));
        const uint4 raw = *e[grp][hf];
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          x[grp][8 * hf + 2 * k] = bf(lo16(w[k]));
          x[grp][8 * hf + 2 * k + 1] = bf(hi16(w[k]));
        }
      }
    uint4 nrm[2][2];
    float inverse_norms[2];
    norm_rows(x, p.scale, which == 1, nrm, inverse_norms);
    #pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
      const int i = 8 * (4 * grp + rsub) + warp;
      if (i >= g.r_lo && i < g.r_hi) {
        *e[grp][0] = nrm[grp][0];
        *e[grp][1] = nrm[grp][1];
      }
    }
    if (SAVE && leader) save_norms(p, g, hq, which == 1, x, nrm, inverse_norms, warp, lane);
  }
  fence_async_smem();
  __syncthreads();
  if (tid == 0 && leader) {   // the K and Q tiles are final
    bulk_store(p.k_tile(s, hq), sm.k(), TILE_BYTES);
    bulk_store(p.q_tile(s, hq), sm.q(), TILE_BYTES);
    bulk_commit();
  }

  // ---------------------------------------------------------------- 3. decay factors; KK -> L, KQ -> M
  const int dj0 = 16 * (warp & 3), di0 = 32 * (warp >> 2);   // this warp's block of the 64 x 64 products
  const bool dneed = dj0 < g.r_hi && dj0 + 16 > g.r_lo && di0 < dj0 + 16;
  uint32_t mpk[2][2][2];   // this warp's M entries, packed; written once q^ is no longer read
  bool l_nonfinite = false;
  {
    float kk[2][2][4], kq[2][2][4];
    if (dneed) {
      dots(kk, kt, kt, di0, dj0, lane);
      dots(kq, kt, qt, di0, dj0, lane);
    }
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt)
        #pragma unroll
        for (int eh = 0; eh < 2; ++eh) {
          float mv[2];   // M_ji (*) before its narrowing: m_entry of recipe.cuh is rn(mv), the pair narrowed at once
          #pragma unroll
          for (int el = 0; el < 2; ++el) {
            const int e = 2 * eh + el;
            const int i = di0 + 16 * mt + gq + eh * 8, j = dj0 + 8 * nt + 2 * tq + el;
            const float dec = decay(gt.G[j], gt.G[i]);
            // L_ji = +0 for i >= j (the zero extension of recipe.cuh); M_ji only for this call's rows j
            const float lv = (dneed && i < j) ? l_entry(kk[mt][nt][e], gt.beta[j], dec) : 0.f;
            sm.L()[j * LS + i] = lv;
            l_nonfinite |= j >= g.r_lo && j < g.r_hi && !isfinite(lv);   // (the rows the solve uses)
            mv[el] = (dneed && i <= j && j >= g.r_lo && j < g.r_hi) ? fmul(kq[mt][nt][e], dec) : 0.f;   // (rn(+0) = +0)
          }
          mpk[mt][nt][eh] = rn2(mv[0], mv[1]);
        }
  }
  if (tid == 0 && leader) bulk_wait_read<0>();   // the Q tile has left q^'s buffer (M overlays it)
  const bool l_all_finite = !__syncthreads_or(l_nonfinite);
  auto store_m = [&]() {
    const Tile<64> mtile{sm.m()};
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt)
        #pragma unroll
        for (int eh = 0; eh < 2; ++eh) {
          const int i = di0 + 16 * mt + gq + eh * 8, j = dj0 + 8 * nt + 2 * tq;
          mtile.at(j, i) = lo16(mpk[mt][nt][eh]);
          mtile.at(j + 1, i) = hi16(mpk[mt][nt][eh]);
        }
  };
  // M is read only by the tile store (step 7): warps 2 .. 7 write theirs while warps 0, 1 solve the diagonal
  if (tid >= C) store_m();

  // ---------------------------------------------------------------- 4. X = (I + L)^-1 by 16-row blocks
  if (tid < C) {   // diagonal blocks, all four at once: lane (block bq, column m = 16bq + r)
    const int bq = tid >> 4, m = tid;
    float xb[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) xb[r] = sm.X()[(16 * bq + r) * XS + m];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {   // branch-free: every row is evaluated, rows outside the call are not kept
      const int j = 16 * bq + r;
      float l[16];
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float4 l4 = *reinterpret_cast<const float4 *>(sm.L() + j * LS + 16 * bq + 4 * c);
        l[4 * c] = l4.x;
        l[4 * c + 1] = l4.y;
        l[4 * c + 2] = l4.z;
        l[4 * c + 3] = l4.w;
      }
      // In a new row, L's diagonal and upper triangle and the still-unwritten xb tail
      // are +0. Evaluate only the nonzero-prefix FMAs of x_block, retaining its
      // four-leaf tree. The first omitted +0 product still contributes an explicit
      // +0 add: a tiny negative partial may have rounded to -0. Later +0 adds are
      // idempotent. Rows already in the input record are evaluated but never kept.
      float part[4];
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        part[c] = 0.f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          if (4 * c + e < r) part[c] = ffma(l[4 * c + e], xb[4 * c + e], part[c]);
          else if (4 * c + e == r) part[c] = fadd(part[c], 0.f);
        }
      }
      const float x = -fadd(fadd(part[0], part[1]), fadd(part[2], part[3]));
      const float xj = m < j ? x : (m == j ? 1.f : 0.f);
      xb[r] = (j >= g.r_lo && j < g.r_hi) ? xj : xb[r];
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int j = 16 * bq + r;
      if (j >= g.r_lo && j < g.r_hi) sm.X()[j * XS + m] = xb[r];
    }
    store_m();
  }
  __syncthreads();
  // Earlier-block entries X_jm (j in block bl, m in block b < bl). Column m of X depends on column m only, so a
  // warp owns two column quads -- Q = warp (blocks 0, 1) and Q = 15 - warp (blocks 3, 2) -- with all their
  // targets, and solves them in steps s = bl - b with no barrier but its own: block (b + s, b) after (b + s - 1,
  // b). recipe.cuh's P_jm = T16 over the 4-row chunks of rows i < 16 bl is the adjacent-pairs tree ((B0 + B1) +
  // (B2 + B3)) of the block sums B_k = T4 over block k's chunks, with B_k = +0 for k >= bl (the chunks the
  // evaluator zeroes). B_k needs the X rows of block k in the warp's columns: the diagonal block (k = b) or a
  // target of an earlier step. Blocks k < b hold X_im = +0 (m > i): with every used L entry finite their chains
  // are +0 and the leading +0 leaves change nothing (recipe.cuh, zero extension), so they are skipped; otherwise
  // (a non-finite L entry, `l_all_finite` false) they are evaluated as well, which keeps a NaN where the full sum
  // has one. Then X_jm = x_block(X_j[block bl], P_.m). Lane (r, h): row 16 bl + r, columns 4 Q + 2 h, + 1.
  {
    const int r = lane >> 1, h = lane & 1;
    #pragma unroll
    for (int st = 1; st <= 3; ++st) {
      #pragma unroll
      for (int qi = 0; qi < 2; ++qi) {   // P rows of this step's targets
        const int Q = qi ? 15 - warp : warp, b = Q >> 2, bl = b + st;
        if (bl > 3) continue;
        const int lo = max(16 * bl, g.r_lo), hi = min(16 * bl + 16, g.r_hi), j = 16 * bl + r, m2 = 4 * Q + 2 * h;
        if (lo >= hi || j < lo) continue;   // (rows before r_lo keep the record's P)
        const int k_lo = l_all_finite ? b : 0;
        float leaf[3][2];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
          leaf[k][0] = leaf[k][1] = 0.f;
          if (k < k_lo || k >= bl || j >= hi) continue;   // (rows past this call stay finite zeros)
          float part[4][2];
          #pragma unroll
          for (int c = 0; c < 4; ++c) {
            part[c][0] = part[c][1] = 0.f;
            const float4 l4 = *reinterpret_cast<const float4 *>(sm.L() + j * LS + 16 * k + 4 * c);
            const float lv[4] = {l4.x, l4.y, l4.z, l4.w};
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float2 x2 = *reinterpret_cast<const float2 *>(sm.X() + (16 * k + 4 * c + e) * XS + m2);
              part[c][0] = ffma(lv[e], x2.x, part[c][0]);
              part[c][1] = ffma(lv[e], x2.y, part[c][1]);
            }
          }
          #pragma unroll
          for (int x = 0; x < 2; ++x) leaf[k][x] = fadd(fadd(part[0][x], part[1][x]), fadd(part[2][x], part[3][x]));
        }
        // T16 = (B0 + B1) + (B2 + B3), the leaves past bl the evaluator's +0
        float pv[2];
        #pragma unroll
        for (int x = 0; x < 2; ++x)
          pv[x] = fadd(fadd(leaf[0][x], bl >= 2 ? leaf[1][x] : 0.f), fadd(bl >= 3 ? leaf[2][x] : 0.f, 0.f));
        *reinterpret_cast<float2 *>(sm.P(bl) + r * XS + m2) = make_float2(pv[0], pv[1]);
      }
      __syncwarp();
      #pragma unroll
      for (int qi = 0; qi < 2; ++qi) {   // X: the targets, X_jm = x_block(X_j[block bl], P_.m)
        const int Q = qi ? 15 - warp : warp, b = Q >> 2, bl = b + st;
        if (bl > 3) continue;
        const int lo = max(16 * bl, g.r_lo), hi = min(16 * bl + 16, g.r_hi), j = 16 * bl + r, m2 = 4 * Q + 2 * h;
        if (j < lo || j >= hi) continue;
        float y[16];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {   // Y_j.: X_ji (i < j), 1, then zeros
          const float4 y4 = *reinterpret_cast<const float4 *>(sm.X() + j * XS + 16 * bl + 4 * c);
          y[4 * c] = y4.x;
          y[4 * c + 1] = y4.y;
          y[4 * c + 2] = y4.z;
          y[4 * c + 3] = y4.w;
        }
        float pc[2][16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float2 p2 = *reinterpret_cast<const float2 *>(sm.P(bl) + i * XS + m2);
          pc[0][i] = p2.x;
          pc[1][i] = p2.y;
        }
        *reinterpret_cast<float2 *>(sm.X() + j * XS + m2) = make_float2(x_block(y, pc[0]), x_block(y, pc[1]));
      }
      __syncwarp();
    }
  }
  __syncthreads();
  // the output slot's open 16-row block keeps its P rows (they are the last level solved)
  if (keep_open && g.r_hi > 16 && (g.r_hi & 15))
    for (int x = tid; x < (g.r_hi & 15) * 16; x += WY_THREADS)
      *reinterpret_cast<float4 *>(p.fp_tile(n, h) + x * 4) = *reinterpret_cast<const float4 *>(sm.P(g.r_hi >> 4) + (x >> 4) * XS + (x & 15) * 4);

  // ---------------------------------------------------------------- 5. xu, xw rows; the open-chunk X rows
  {
    const Tile<64> xut{sm.xu()}, xwt{sm.xw()};
    for (int x = tid; x < C * 8; x += WY_THREADS) {
      const int j = x >> 3, c = x & 7;
      uint32_t pu[4] = {0u, 0u, 0u, 0u}, pw[4] = {0u, 0u, 0u, 0u};
      if (j >= g.r_lo && j < g.r_hi) {
        const float *r = sm.X() + j * XS + c * 8;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 8 * c + 2 * e;
          // xu_entry, xw_entry of recipe.cuh (rn(x (*) beta), rn((x (*) beta) (*) gam)), each pair narrowed at once
          pu[e] = rn2(fmul(r[2 * e], gt.beta[i]), fmul(r[2 * e + 1], gt.beta[i + 1]));
          pw[e] = rn2(fmul(fmul(r[2 * e], gt.beta[i]), gt.gam[i]), fmul(fmul(r[2 * e + 1], gt.beta[i + 1]), gt.gam[i + 1]));
        }
        if (SAVE) {   // trainer mode: FLA's A = (I + L)^-1 row j, bf16
          uint32_t pa[4];
          #pragma unroll
          for (int e = 0; e < 4; ++e) pa[e] = rn2(r[2 * e], r[2 * e + 1]);
          *reinterpret_cast<uint4 *>(p.sv.A + (g.token(j) * p.hv + h) * C + c * 8) = make_uint4(pa[0], pa[1], pa[2], pa[3]);
        }
      }
      *reinterpret_cast<uint4 *>(xut.chunk(j, c)) = make_uint4(pu[0], pu[1], pu[2], pu[3]);
      *reinterpret_cast<uint4 *>(xwt.chunk(j, c)) = make_uint4(pw[0], pw[1], pw[2], pw[3]);
    }
  }
  if (keep_open)
    for (int x = tid; x < g.r_hi * 16; x += WY_THREADS)
      *reinterpret_cast<float4 *>(p.fx_tile(n, h) + x * 4) = *reinterpret_cast<const float4 *>(sm.X() + (x >> 4) * XS + (x & 15) * 4);
  cp_wait<0>();         // the values
  fence_async_smem();   // xu, xw (and v, k^) are read by the WGMMAs below
  __syncthreads();

  // ---------------------------------------------------------------- 6. w (warpgroup 0) and u (warpgroup 1)
  // Transposed products: W[j][d] = CHAIN64_i(xw[j][i], k^[i][d]) and U^T[j][v] = CHAIN64_i(xu[j][i], v[i][v])
  // (A = the xw / xu tile, B = the k^ / v tile read MN-major), each element the recipe's chain with the
  // operand roles swapped (tests/test_mma_facts_gpu.py). Rows j outside the call are zeros.
  {
    const int wg = warp >> 2, wgw = warp & 3;
    const Tile<64> xut{sm.xu()}, xwt{sm.xw()};
    const Wide<64> wt{sm.w()};
    const Tile<64> ut{sm.u()};
    float acc[64];   // (j = 16 wgw + gq (+8), column 8 nt + 2 tq (+1)): d for warpgroup 0, v for warpgroup 1
    // The chains as the recipe's literal mma.sync.m16n8k16 steps on registers (A = xw / xu rows j, B = k^ / v
    // rows i read transposed), seeded +0, k16 steps of i ascending: 16 n8 chains of four steps per warp.
    #pragma unroll
    for (int e = 0; e < 64; ++e) acc[e] = 0.f;
    {
      const Tile<64> &at_ = wg ? xut : xwt;
      const Wide<64> &bt_ = wg ? vt : kt;
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t a[4];
        frag_a(a, at_, 16 * wgw, 16 * s, lane);
        #pragma unroll
        for (int np = 0; np < 8; ++np) {
          uint32_t b[4];
          frag_b2_t(b, bt_, 16 * np, 16 * s, lane);
          const uint32_t b0[2] = {b[0], b[1]}, b1[2] = {b[2], b[3]};
          float (&d0)[4] = *reinterpret_cast<float (*)[4]>(&acc[4 * (2 * np)]);
          float (&d1)[4] = *reinterpret_cast<float (*)[4]>(&acc[4 * (2 * np + 1)]);
          mma(d0, a, b0);
          mma(d1, a, b1);
        }
      }
    }
    wg_pin(acc);
    const int j0r = 16 * wgw + gq;   // this thread's rows j0r, j0r + 8
    const bool c0 = j0r >= g.r_lo && j0r < g.r_hi, c1 = j0r + 8 >= g.r_lo && j0r + 8 < g.r_hi;
    const int mm = lane >> 3, rr = lane & 7;
    #pragma unroll
    for (int np = 0; np < 8; ++np) {   // n8 tiles 2np, 2np + 1 = columns 16np..16np+15
      uint32_t r4[4];
      #pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        const int nt = 2 * np + h2;
        r4[2 * h2] = c0 ? rn2(acc[4 * nt], acc[4 * nt + 1]) : 0u;
        r4[2 * h2 + 1] = c1 ? rn2(acc[4 * nt + 2], acc[4 * nt + 3]) : 0u;
      }
      if (wg == 0)   // W [j][d] as computed
        stsm_x4(smem_u32(wt.half(np >> 2).chunk(16 * wgw + rr + 8 * (mm & 1), 2 * (np & 3) + (mm >> 1))), r4[0], r4[1],
                r4[2], r4[3]);
      else           // U [v][j], transposed
        stsm_x4_t(smem_u32(ut.chunk(8 * (2 * np + (mm >> 1)) + rr, 2 * wgw + (mm & 1))), r4[0], r4[1], r4[2], r4[3]);
    }
  }
  fence_async_smem();
  __syncthreads();

  if (SAVE)   // trainer mode: the values and w rows as FLA lays them out
    for (int x = tid; x < (g.r_hi - g.r_lo) * 16; x += WY_THREADS) {
      const int j = g.r_lo + (x >> 4), c = x & 15;
      const int64_t row = g.token(j) * p.hv + h;
      *reinterpret_cast<uint4 *>(p.sv.v + row * D + c * 8) = *reinterpret_cast<const uint4 *>(vt.chunk(j, c));
      if (p.sv.w)
        *reinterpret_cast<uint4 *>(p.sv.w + row * D + c * 8) = *reinterpret_cast<const uint4 *>(Wide<64>{sm.w()}.chunk(j, c));
    }
}

struct WySmem {
  uint16_t k_[C * D];    // Wide<64>: raw keys, then k^ (the K tile)
  union {
    uint16_t q[C * D];   // Wide<64>: raw queries, then q^ (the Q tile) -- dead after the KQ products
    struct {
      uint16_t m[C * C];   // Tile<64>: M [j][i]
      uint16_t xu[C * C];  // Tile<64>: xu [j][i] = rn(X_ji (*) beta_i)
    } mx;
  } qm;
  uint16_t v_[C * D];    // Wide<64>: values v [i][d]
  uint16_t xw_[C * C];   // Tile<64>: xw [j][i] = rn((X_ji (*) beta_i) (*) e(G_i))
  union {
    struct {
      float L[C * LS];   // L [j][i]
      float X[C * XS];   // X [j][m] (row stride XS)
      float P[3][16 * XS];   // P rows of blocks 1, 2, 3 (row 16 bl + r of block bl at P[bl - 1][r * XS])
    } a;
    struct {
      uint16_t w[C * D];   // Wide<64>: the W tile
      uint16_t u[D * C];   // Tile<64> (128 rows): the U tile, value-major
    } b;
  } r;
  GateTile gt_;          // the GT tile
  float lg_[C];
  __device__ uint16_t *k() { return k_; }
  __device__ uint16_t *q() { return qm.q; }
  __device__ uint16_t *m() { return qm.mx.m; }
  __device__ uint16_t *xu() { return qm.mx.xu; }
  __device__ uint16_t *v() { return v_; }
  __device__ uint16_t *xw() { return xw_; }
  __device__ float *L() { return r.a.L; }
  __device__ float *X() { return r.a.X; }
  __device__ float *P(int bl) { return r.a.P[bl - 1]; }
  __device__ uint16_t *w() { return r.b.w; }
  __device__ uint16_t *u() { return r.b.u; }
  __device__ GateTile &gt() { return gt_; }
  __device__ float *lg() { return lg_; }
};

// CTA (s, h): chunk s of the pack (dense order, prefill.cuh), value head h. The grid is the host's bound on
// the chunks; the plan's chunk count is known on the device only, and a chunk past it owns no sequence.
// SAVE: trainer mode, also write the backward's tensors (p.sv); a separate instantiation.
template <bool SAVE, bool FULL>
__global__ __launch_bounds__(WY_THREADS, 2) void wy_kernel(const __grid_constant__ PrefillParams p) {
  extern __shared__ __align__(1024) char smem_raw[];
  WySmem &sm = *reinterpret_cast<WySmem *>(smem_raw);
  const int s = blockIdx.x, h = blockIdx.y;
  if (p.seq_of[s] < 0) return;
  const int n = p.seq_of_chunk(s);
  const int cs = p.cu[n], len = p.cu[n + 1] - cs;
  const int si = FULL ? -1 : p.slot_in_of(n);
  // the input position from the record, not the plan's copy: one dependent load less, and no record is
  // written before pass 2's commit (a fresh sequence needs no load at all)
  const int pos_in = si >= 0 ? *p.st.pos(si, h) : 0;
  ChunkGeo g = chunk_geo(n, s - p.chunk0[n], cs, len, pos_in & (C - 1));
  if constexpr (FULL) { g.r_lo = 0; g.r_hi = C; }
  wy_chunk<SAVE>(p, sm, g, s, h, si);

  // ---------------------------------------------------------------- 7. tiles -> workspace
  if (threadIdx.x == 0) {
    bulk_store(p.w_tile(s, h), sm.w(), TILE_BYTES);
    bulk_store(p.u_tile(s, h), sm.u(), TILE_BYTES);
    bulk_store(p.m_tile(s, h), sm.m(), MT_BYTES);
    bulk_store(p.gt_tile(s, h), &sm.gt(), GT_BYTES);
    bulk_commit();
    bulk_wait_read<0>();   // the tiles have left shared memory: the next item may overwrite it
  }
}

}  // namespace

void launch_wy(const PrefillParams &p, int64_t max_chunks, cudaStream_t stream) {
  const int bytes = int(sizeof(WySmem));
  if (max_chunks <= 0) return;
  const dim3 grid(unsigned(max_chunks), unsigned(p.hv));
  // The preceding device plan rejects underestimated bounds. With no state and
  // T divisible by C, an accepted bound of T / C forces sum ceil(len / C) == T / C:
  // every nonempty sequence has whole chunks. Empty sequences contribute nothing;
  // an overestimated bound or any state pool selects the general kernel.
  const bool full = !p.st.base && p.T % C == 0 && max_chunks == p.T / C;
  if (full) {
    if (p.sv.kn) {
      C10_CUDA_CHECK((allow_smem<wy_kernel<true, true>>(bytes)));
      wy_kernel<true, true><<<grid, WY_THREADS, bytes, stream>>>(p);
    } else {
      C10_CUDA_CHECK((allow_smem<wy_kernel<false, true>>(bytes)));
      wy_kernel<false, true><<<grid, WY_THREADS, bytes, stream>>>(p);
    }
  } else {
    if (p.sv.kn) {
      C10_CUDA_CHECK((allow_smem<wy_kernel<true, false>>(bytes)));
      wy_kernel<true, false><<<grid, WY_THREADS, bytes, stream>>>(p);
    } else {
      C10_CUDA_CHECK((allow_smem<wy_kernel<false, false>>(bytes)));
      wy_kernel<false, false><<<grid, WY_THREADS, bytes, stream>>>(p);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace gdn_hsm90
