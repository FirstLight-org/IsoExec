// SPDX-License-Identifier: Apache-2.0
// Prefill pass 2 of the Blackwell execution (sm_100a): the sequential sweep with the boundary state held in
// mma.sync accumulator registers, then core_sm90's output units (unchanged).
//
// The sweep of core_sm90/sweep.cu runs every chunk's two chains on tcgen05: a tensor-memory round trip (seed
// store, one issuing thread, commit barrier, load) per chain, about 1.5 us per chunk on a B200, and the chains
// are the whole sequential part of a prefill. Here each chain is the recipe's literal instruction,
// mma.sync.m16n8k16, on registers, in the recipe's orientation (A = S^ / d~ [v][*]): the state is the
// accumulator of the boundary chain, and an m16n8 accumulator pair is directly the A fragment of a k16 step,
// so S^ = rn(S) feeds the delta chain and d~ the boundary chain without transposes, and the record's
// A-fragment image (state.cuh s_index) moves with 16-byte accesses.
//
//   slab        16 value rows v of one head, owned by WPS warps (1, 2 or 4); warp hh of the slab holds S[v][d]
//               for d in [128 hh / WPS, 128 (hh + 1) / WPS) as m16n8 accumulators.
//   delta       d[v][j] = rn(bf(u) (-) CHAIN128_d(S^, w_j; +0)): warp hh evaluates the columns j in
//               [64 hh / WPS, 64 (hh + 1) / WPS), every chain over all eight k16 steps of d. With WPS > 1 each
//               warp stores its own S^ A fragments to shared memory and, after a barrier of the slab's warps,
//               loads all eight.
//   boundary    S_{c+1}[v][d] = CHAIN64_i(d~[v][i], k^_i; S_c (*) e(G_63)): the warp's d columns, four k16 steps
//               of i; with WPS > 1 the d~ A fragments are exchanged the same way.
// A CTA runs NS slabs of the same head (WPS NS warps) that share one stage of chunk tiles (W, k^, the slabs' u
// rows, gates), filled by a loader warp with bulk copies NSTAGE chunks ahead. (WPS, NS) = (4, 1), (2, 2) or
// (1, 4) is an execution choice by the size of the call (launch_sweep): more warps a slab shorten the chain of a
// chunk, one warp a slab moves no fragments and four slabs a stage read the stage once for four. S^ and the deltas of every chunk go straight from registers
// to the workspace slabs (prefill.cuh: Wide<16> / Tile<64> images of 16 value rows) that core_sm90's output
// units read; the output launch follows on the stream, as in core_sm90.
//
// Execution only: every element is the chain recipe.cuh defines -- the same operands, k16 steps in the same
// order, the same seeds and the same scalar steps (delta_entry, dtilde_entry, state_seed) -- and the record
// fragments are s_store8 / s_load8 of the same values at the same image indices.
#define launch_sweep launch_sweep_tcgen05_form   // core_sm90's launcher of its own sweep: not used here
#include "sweep.cu"
#undef launch_sweep

namespace gdn_hsm90 {
namespace {

constexpr int SLAB = 16;      // value rows of a slab (one m16 tile)
constexpr int MS_NSTAGE = 3;  // chunk tiles in flight per CTA
constexpr int MS_PD = 4;      // B fragments loaded ahead of their k16 step

template <int NS>
struct MsStage {   // one chunk's tiles (every member a multiple of 1024 bytes)
  uint16_t w[C * D];           // Wide<64>: W [i][d]
  uint16_t k[C * D];           // Wide<64>: k^ [i][d]
  uint16_t u[NS * SLAB * C];   // Tile<64>: the CTA's rows of U [v][i]
  GateTile gt;
};

struct MsXchg {                // one slab's exchange of A fragments (16 bytes a lane), WPS > 1
  uint4 sh[D / 16][32];        // S^ = rn(S_c), k16 steps over d
  uint4 dt[C / 16][32];        // d~, k16 steps over i
};

template <int WPS, int NS>
struct MsSmem {
  MsStage<NS> stage[MS_NSTAGE];
  MsXchg x[WPS > 1 ? NS : 1];
  uint64_t full[MS_NSTAGE], empty[MS_NSTAGE];
};

template <int WPS>
__device__ __forceinline__ void slab_sync(int ls) { asm volatile("bar.sync %0, %1;" ::"r"(1 + ls), "n"(32 * WPS) : "memory"); }
template <int WARPS>
__device__ __forceinline__ void slabs_sync() { asm volatile("bar.sync 7, %0;" ::"n"(32 * WARPS) : "memory"); }

// rn() of two values at once, packed (lo = a): one cvt.rn.bf16x2.f32. The same RN narrowing per element as
// recipe.cuh's rn() (equal on every fp32 input on a B200: tc_facts fact cvt.bf16x2_is_two_rn)
__device__ __forceinline__ uint32_t rn2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
  return r;
}

__device__ __forceinline__ void lds128(uint32_t (&r)[4], const uint4 *p) {
  const uint4 x = *p;
  r[0] = x.x, r[1] = x.y, r[2] = x.z, r[3] = x.w;
}

// The open-chunk rows and the position of an output slot whose sequence moves without new tokens (len == 0):
// a copy of the input slot's, this role's share (core_sm90/sweep.cu commit, the same split).
template <int THREADS>
__device__ void move_open_rows(const PrefillParams &p, const SeqGeo &sg, int h, int part, int parts, int v0, int rows) {
  const int tid = threadIdx.x, si = sg.si, so = sg.so;
  if (si >= 0) {
    const int jf = sg.j0;
    for (int x = tid; x < jf * 16; x += THREADS) {
      const int i = x >> 4, c = x & 15;
      if (i % parts != part) continue;
      *reinterpret_cast<uint4 *>(p.st.kb_tile(so, h).chunk(i, c)) = *reinterpret_cast<const uint4 *>(p.st.kb_tile(si, h).chunk(i, c));
      *reinterpret_cast<float4 *>(p.st.xb(so, h) + i * C + c * 4) = *reinterpret_cast<const float4 *>(p.st.xb(si, h) + i * C + c * 4);
      if (i < 16) *reinterpret_cast<float4 *>(p.st.pb(so, h) + i * C + c * 4) = *reinterpret_cast<const float4 *>(p.st.pb(si, h) + i * C + c * 4);
    }
    for (int x = tid; x < rows * 8; x += THREADS) {
      const int v = v0 + (x >> 3), c = x & 7;
      *reinterpret_cast<uint4 *>(p.st.vb_tile(so, h).chunk(v, c)) = *reinterpret_cast<const uint4 *>(p.st.vb_tile(si, h).chunk(v, c));
      *reinterpret_cast<uint4 *>(p.st.db_tile(so, h).chunk(v, c)) = *reinterpret_cast<const uint4 *>(p.st.db_tile(si, h).chunk(v, c));
    }
    if (tid < jf && tid % parts == part) {
      p.st.gb(so, h)[tid] = p.st.gb(si, h)[tid];
      p.st.bb(so, h)[tid] = p.st.bb(si, h)[tid];
    }
  }
  if (part == 0 && tid < NPOS) p.st.pos(so, h)[tid] = sg.pos_in;
}

// Role r: sequence group g = r / (hv R), head h, slabs [NS (r mod R), NS (r mod R) + NS) of R = 8 / NS roles per head.
template <int WPS, int NS>
__device__ void ms_sweep(const PrefillParams &p, char *smem_raw, int r) {
  constexpr int WARPS = WPS * NS, R = D / (SLAB * NS);
  constexpr int NT = 16 / WPS;   // S n8 tiles of a warp (d)
  constexpr int JT = 8 / WPS;    // delta n8 tiles of a warp (j)
  constexpr int KO = 8 / WPS;    // the warp's k16 steps of d (its S^ A fragments)
  constexpr int IO = 4 / WPS;    // the warp's k16 steps of i (its d~ A fragments)
  constexpr int DQ = 8 * (JT / 2), BQ = 4 * (NT / 2);   // B fragment loads of the delta / boundary chains
  MsSmem<WPS, NS> &sm = *reinterpret_cast<MsSmem<WPS, NS> *>(smem_raw);
  const int g0 = r / (p.hv * R), h = (r / R) % p.hv, part = r % R;
  const int vs0 = part * NS;           // the CTA's first slab
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gq = lane >> 2, tq = lane & 3;
  const int hq = p.key_head(h);
  const SeqGeo first = seq_geo(p, g0);
  auto geo = [&](int n) { return n == g0 ? first : seq_geo(p, n); };

  if (tid == 0) {
    for (int b = 0; b < MS_NSTAGE; ++b) {
      mbar_init(&sm.full[b], 1);
      mbar_init(&sm.empty[b], WARPS);
    }
    fence_async_smem();
  }
  __syncthreads();

  // ---------------------------------------------------------------- loader warp
  if (warp == WARPS) {
    if (lane == 0)
      for (int n = g0, t = 0; n < p.nseq; n += p.groups) {
        const SeqGeo sg = geo(n);
        if (sg.idle()) continue;
        for (int k = 0; k < sg.nch; ++k, ++t) {
          const int b = t % MS_NSTAGE, slot = sg.base + k;
          if (t >= MS_NSTAGE) mbar_wait(&sm.empty[b], ((t / MS_NSTAGE) - 1) & 1);
          MsStage<NS> &st = sm.stage[b];
          mbar_expect(&sm.full[b], 2 * TILE_BYTES + NS * SLAB * C * 2 + GT_BYTES);
          bulk_load(st.w, p.w_tile(slot, h), TILE_BYTES, &sm.full[b]);
          bulk_load(st.k, p.k_tile(slot, hq), TILE_BYTES, &sm.full[b]);
          bulk_load(st.u, p.u_tile(slot, h) + SLAB * vs0 * C, NS * SLAB * C * 2, &sm.full[b]);
          bulk_load(&st.gt, p.gt_tile(slot, h), GT_BYTES, &sm.full[b]);
        }
      }
    return;
  }

  // ---------------------------------------------------------------- slabs
  const int ls = warp / WPS, hh = warp % WPS;
  const int vh = vs0 + ls, v0 = SLAB * vh;          // this warp's slab
  const int dw0 = (D / WPS) * hh, jw0 = (C / WPS) * hh;   // its d and j columns
  MsXchg &xs = sm.x[WPS > 1 ? ls : 0];
  // byte offsets of this thread's 4-byte column pair (gq, 8 c + 2 tq) in a 128-byte-swizzle [16][64] tile:
  // chunk c = the warp's first S column chunk + c' (offS) or first delta column chunk + c' (offD), c' = 0 .. 7
  int offS[8], offD[8];
  #pragma unroll
  for (int c = 0; c < 8; ++c) {
    offS[c] = gq * 128 + (((((dw0 >> 3) + c) & 7) ^ gq) << 4) + 4 * tq;
    offD[c] = gq * 128 + (((((jw0 >> 3) + c) & 7) ^ gq) << 4) + 4 * tq;
  }
  int t = 0;
  for (int n = g0; n < p.nseq; n += p.groups) {
    const SeqGeo sg = geo(n);
    if (sg.idle()) continue;
    const int si = sg.si, so = sg.so, len = sg.len, j0 = sg.j0, nch = sg.nch;
    // S[nt][e]: S(v0 + gq + 8 (e >> 1), dw0 + 8 nt + 2 tq + (e & 1)) -- record fragments KO hh .. KO hh + KO - 1 of slab vh
    float S[NT][4];
    if (si >= 0) {
      #pragma unroll
      for (int m = 0; m < NT / 2; ++m) {
        float x[8];
        s_load8(p.st, si, h, 8 * ((vh * 8 + KO * hh + m) * 32 + lane), x);
        #pragma unroll
        for (int e = 0; e < 8; ++e) S[2 * m + (e >> 2)][e & 3] = x[e];
      }
    } else {
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        #pragma unroll
        for (int e = 0; e < 4; ++e) S[nt][e] = 0.f;
    }

    for (int k = 0; k < nch; ++k, ++t) {
      const int b = t % MS_NSTAGE, ph = (t / MS_NSTAGE) & 1;
      const ChunkGeo cg = chunk_geo(n, k, sg.cs, len, j0);
      const int slot = sg.base + k;
      const bool complete = cg.complete();
      MsStage<NS> &st = sm.stage[b];
      const Wide<64> wt{st.w}, kt{st.k};
      const Tile<64> ut{st.u};
      // the workspace slabs of this chunk (S^: Wide<16>, deltas: Tile<64>), every chunk (a zero-start chunk's
      // are not read: the output units use zeros and the U tile)
      char *const shw = reinterpret_cast<char *>(p.sh_tile(slot, h, v0));
      char *const dws = reinterpret_cast<char *>(p.d_tile(slot, h, v0));
      mbar_wait(&sm.full[b], ph);

      // 0. the first B fragments of the delta chains (w), this thread's u entries and gates
      uint32_t bw[MS_PD][4];
      #pragma unroll
      for (int q = 0; q < MS_PD; ++q) frag_b2(bw[q], wt, jw0 + 16 * (q % (JT / 2)), 16 * (q / (JT / 2)), lane);
      uint32_t u2[JT][2];
      float2 lam[JT];
      #pragma unroll
      for (int jt = 0; jt < JT; ++jt) {
        const int jb = jw0 + 8 * jt + 2 * tq;
        lam[jt] = *reinterpret_cast<const float2 *>(st.gt.lam + jb);
        #pragma unroll
        for (int eh = 0; eh < 2; ++eh) u2[jt][eh] = *reinterpret_cast<const uint32_t *>(&ut.at(SLAB * ls + gq + 8 * eh, jb));
      }
      const float gam_last = st.gt.gam[C - 1];

      // 1. S^ = rn(S_c) as A fragments: k16 step ks is n8 tiles 2 ks, 2 ks + 1 of its owner. WPS > 1: the
      //    warp's own fragments -> the exchange, then all eight back.
      uint32_t ax[WPS > 1 ? 8 : 1][4];
      auto s_frag = [&](uint32_t (&a)[4], int m) {
        a[0] = rn2(S[2 * m][0], S[2 * m][1]);
        a[1] = rn2(S[2 * m][2], S[2 * m][3]);
        a[2] = rn2(S[2 * m + 1][0], S[2 * m + 1][1]);
        a[3] = rn2(S[2 * m + 1][2], S[2 * m + 1][3]);
        // S^ to the workspace slab: rows gq, gq + 8, columns dw0 + 16 m + 8 s + 2 tq
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int c = 2 * m + s;   // the warp's column chunk (d = dw0 + 8 c + 2 tq)
          char *const at0 = shw + ((dw0 >> 6) + (WPS == 1 ? c >> 3 : 0)) * (SLAB * 128) + offS[c & 7];
          *reinterpret_cast<uint32_t *>(at0) = a[2 * s];
          *reinterpret_cast<uint32_t *>(at0 + 8 * 128) = a[2 * s + 1];
        }
      };
      auto seed = [&](int m) {   // the boundary chain's seeds S_c (*) e(G_63), once S^ of the tiles is taken
        if (!complete) return;
        #pragma unroll
        for (int s = 0; s < 2; ++s)
          #pragma unroll
          for (int e = 0; e < 4; ++e) S[2 * m + s][e] = state_seed(S[2 * m + s][e], gam_last);
      };
      if constexpr (WPS > 1) {
        #pragma unroll
        for (int m = 0; m < KO; ++m) {
          uint32_t a[4];
          s_frag(a, m);
          xs.sh[KO * hh + m][lane] = make_uint4(a[0], a[1], a[2], a[3]);
          seed(m);
        }
        slab_sync<WPS>(ls);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) lds128(ax[ks], &xs.sh[ks][lane]);
      }

      // 2. D[v][j] = CHAIN128_d(S^[v][d], w_j[d]; +0), the warp's j columns: JT chains, k16 steps ascending
      float acc[JT][4];
      #pragma unroll
      for (int jt = 0; jt < JT; ++jt)
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[jt][e] = 0.f;
      #pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        uint32_t a[4];
        if constexpr (WPS == 1) {
          s_frag(a, ks);
          seed(ks);
        } else {
          #pragma unroll
          for (int x = 0; x < 4; ++x) a[x] = ax[ks][x];
        }
        #pragma unroll
        for (int jp = 0; jp < JT / 2; ++jp) {
          const int q = ks * (JT / 2) + jp;
          uint32_t bf4[4];
          #pragma unroll
          for (int x = 0; x < 4; ++x) bf4[x] = bw[q % MS_PD][x];
          if (q + MS_PD < DQ)
            frag_b2(bw[q % MS_PD], wt, jw0 + 16 * ((q + MS_PD) % (JT / 2)), 16 * ((q + MS_PD) / (JT / 2)), lane);
          const uint32_t b0[2] = {bf4[0], bf4[1]}, b1[2] = {bf4[2], bf4[3]};
          mma(acc[2 * jp], a, b0);
          mma(acc[2 * jp + 1], a, b1);
        }
      }

      // the first B fragments of the boundary chains (k^), loaded under the deltas
      uint32_t bk[MS_PD][4];
      #pragma unroll
      for (int q = 0; q < MS_PD; ++q) frag_b2_t(bk[q], kt, dw0 + 16 * (q % (NT / 2)), 16 * (q / (NT / 2)), lane);

      // 3. deltas d = rn(bf(u) (-) D) (the input slot's before r_lo, zeros from r_hi) and d~ = rn(bf(d) (*)
      //    e(G_63 - G_j)) (delta_entry, dtilde_entry), in pairs (j, j + 1)
      uint32_t dpk[JT][2], tpk[JT][2];   // [jt][eh]: (v = gq + 8 eh, j = jw0 + 8 jt + 2 tq + {0, 1})
      #pragma unroll
      for (int jt = 0; jt < JT; ++jt)
        #pragma unroll
        for (int eh = 0; eh < 2; ++eh) {
          const uint32_t uu = u2[jt][eh];
          dpk[jt][eh] = rn2(fsub(bf(lo16(uu)), acc[jt][2 * eh]), fsub(bf(hi16(uu)), acc[jt][2 * eh + 1]));
        }
      if (cg.r_lo > 0 || cg.r_hi < C) {   // a sequence's first or last chunk (uniform)
        const Cols<D> db = p.st.db_tile(si >= 0 ? si : 0, h);
        #pragma unroll
        for (int jt = 0; jt < JT; ++jt) {
          const int jb = jw0 + 8 * jt + 2 * tq;
          #pragma unroll
          for (int eh = 0; eh < 2; ++eh) {
            uint16_t d0 = lo16(dpk[jt][eh]), d1 = hi16(dpk[jt][eh]);
            d0 = jb < cg.r_lo ? db.at(v0 + gq + 8 * eh, jb) : (jb >= cg.r_hi ? uint16_t(0) : d0);
            d1 = jb + 1 < cg.r_lo ? db.at(v0 + gq + 8 * eh, jb + 1) : (jb + 1 >= cg.r_hi ? uint16_t(0) : d1);
            dpk[jt][eh] = pack(d0, d1);
          }
        }
      }
      #pragma unroll
      for (int jt = 0; jt < JT; ++jt)
        #pragma unroll
        for (int eh = 0; eh < 2; ++eh)
          tpk[jt][eh] = rn2(fmul(bf(lo16(dpk[jt][eh])), lam[jt].x), fmul(bf(hi16(dpk[jt][eh])), lam[jt].y));
      uint32_t at[C / 16][4];   // d~ A fragments: k16 step is = n8 tiles 2 is, 2 is + 1 of its owner
      if constexpr (WPS > 1) {
        #pragma unroll
        for (int m = 0; m < IO; ++m)
          xs.dt[IO * hh + m][lane] = make_uint4(tpk[2 * m][0], tpk[2 * m][1], tpk[2 * m + 1][0], tpk[2 * m + 1][1]);
        slab_sync<WPS>(ls);
        if (complete) {
          #pragma unroll
          for (int is = 0; is < C / 16; ++is) lds128(at[is], &xs.dt[is][lane]);
        }
      } else {
        #pragma unroll
        for (int is = 0; is < C / 16; ++is) {
          at[is][0] = tpk[2 * is][0];
          at[is][1] = tpk[2 * is][1];
          at[is][2] = tpk[2 * is + 1][0];
          at[is][3] = tpk[2 * is + 1][1];
        }
      }

      // 4. S_{c+1}[v][d] = CHAIN64_i(d~[v][i], k^_i[d]; S_c (*) e(G_63)), complete chunks: NT chains
      if (complete) {
        #pragma unroll
        for (int is = 0; is < C / 16; ++is)
          #pragma unroll
          for (int np = 0; np < NT / 2; ++np) {
            const int q = is * (NT / 2) + np;
            uint32_t bf4[4];
            #pragma unroll
            for (int x = 0; x < 4; ++x) bf4[x] = bk[q % MS_PD][x];
            if (q + MS_PD < BQ)
              frag_b2_t(bk[q % MS_PD], kt, dw0 + 16 * ((q + MS_PD) % (NT / 2)), 16 * ((q + MS_PD) / (NT / 2)), lane);
            const uint32_t b0[2] = {bf4[0], bf4[1]}, b1[2] = {bf4[2], bf4[3]};
            mma(S[2 * np], at[is], b0);
            mma(S[2 * np + 1], at[is], b1);
          }
      }
      // meanwhile: the deltas to the workspace slab: rows gq, gq + 8, columns jw0 + 8 jt + 2 tq
      #pragma unroll
      for (int jt = 0; jt < JT; ++jt) {
        char *const at0 = dws + offD[jt];
        *reinterpret_cast<uint32_t *>(at0) = dpk[jt][0];
        *reinterpret_cast<uint32_t *>(at0 + 8 * 128) = dpk[jt][1];
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.empty[b]);
    }

    // commit: S of this slab to the output slot, then the open rows (this role's share) unless the output
    // units write them
    if (so >= 0) {
      #pragma unroll
      for (int m = 0; m < NT / 2; ++m) {
        float x[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) x[e] = S[2 * m + (e >> 2)][e & 3];
        s_store8(p.st, so, h, 8 * ((vh * 8 + KO * hh + m) * 32 + lane), x);
      }
      if (len > 0) {
        if (!units_commit(p, si, so, len, nch)) {
          slabs_sync<WARPS>();   // every warp's deltas of the last chunk are in the workspace
          const ChunkGeo gl = chunk_geo(n, nch - 1, sg.cs, len, j0);
          write_open_rows<32 * WARPS>(p, gl, h, part, R, SLAB * vs0, SLAB * NS,
                                      Tile<64>{p.d_tile(sg.base + nch - 1, h, SLAB * vs0)}, *p.gt_tile(sg.base + nch - 1, h));
        }
      } else {
        move_open_rows<32 * WARPS>(p, sg, h, part, R, SLAB * vs0, SLAB * NS);
      }
    }
    slabs_sync<WARPS>();   // (the next sequence's first exchange overwrites nothing still read)
  }
}

template <int WPS, int NS>
__global__ __launch_bounds__(32 * WPS * NS + 32, 1) void ms_state_kernel(const __grid_constant__ PrefillParams p) {
  extern __shared__ __align__(1024) char raw[];
  ms_sweep<WPS, NS>(p, raw, blockIdx.x);
  __syncthreads();
  if (threadIdx.x == 0) {
    MsSmem<WPS, NS> &sm = *reinterpret_cast<MsSmem<WPS, NS> *>(raw);
    for (int b = 0; b < MS_NSTAGE; ++b) {
      mbar_inval(&sm.full[b]);
      mbar_inval(&sm.empty[b]);
    }
  }
}

template <int WPS, int NS>
void ms_launch(const PrefillParams &p, int64_t max_chunks, int per_sm, cudaStream_t stream) {
  PrefillParams q = p;
  q.units = int(max_chunks * p.hv * (D / OROWS));
  const int roles = p.groups * p.hv * (D / (SLAB * NS));
  const int64_t outputs = std::min<int64_t>(per_sm * int64_t(device_sms()), q.units);
  if (roles > 0) {
    C10_CUDA_CHECK((allow_smem<ms_state_kernel<WPS, NS>>(sizeof(MsSmem<WPS, NS>))));
    ms_state_kernel<WPS, NS><<<roles, 32 * WPS * NS + 32, sizeof(MsSmem<WPS, NS>), stream>>>(q);
  }
  if (outputs > 0) {
    C10_CUDA_CHECK(allow_smem<output_kernel<SLAB>>(sizeof(OutSmem)));
    output_kernel<SLAB><<<unsigned(outputs), CONSUMERS + 32, sizeof(OutSmem), stream>>>(q);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// The Blackwell sweep (core_sm90/prefill.cu calls it). `rows` 16 or 32 forces (WPS, NS) = (4, 1) or (2, 2) (a
// test hook: every choice is bitwise identical); 0 chooses by an estimate of the sweep's length.
void launch_sweep(const PrefillParams &p0, int64_t max_chunks, int rows, bool on_demand, int ctas_per_sm,
                  bool one_group, cudaStream_t stream) {
  PrefillParams p = p0;
  (void)on_demand;
  (void)one_group;   // prefill.cu has already put every sequence in one group (p.groups == 1)
  TORCH_CHECK(rows == 0 || rows == 16 || rows == 32, "gdn_hetero_sm90: sweep rows must be 16 or 32, got ", rows);
  TORCH_CHECK(ctas_per_sm >= 2, "gdn_hetero_sm90: the output grid needs at least 2 CTAs per SM");
  // p.groups is the plan's sequence grouping (prefill.cu, from `rows`): its output order assumes it, so the
  // sweep keeps it and chooses only how a head's slabs map to warps and CTAs
  int cfg = rows == 16 ? 0 : rows == 32 ? 1 : -1;
  if (cfg < 0) {
    // A role walks about per_role chunks. An SM holds up to k roles of a configuration at once (shared memory);
    // a chunk step takes t1 alone and t2 with k side by side (10 ns units; measured on a B200 with the 27B heads,
    // TP1 / TP2 / TP4, 1 x 8192 and 4 x 2048). The busiest SM runs ceil(roles / sms) roles: full rounds of k,
    // then the rest alone, each round paying ~3 us of start and drain.
    const int64_t sms = device_sms();
    const int64_t per_role = (max_chunks + p.groups - 1) / p.groups;
    struct { int ns, k; int64_t t1, t2; } c[3] = {{1, 2, 68, 105}, {2, 2, 115, 227}, {4, 1, 145, 145}};   // (4, 1), (2, 2), (1, 4)
    int64_t best = -1;
    for (int i = 0; i < 3; ++i) {
      const int64_t roles = int64_t(p.groups) * p.hv * (D / (SLAB * c[i].ns)), r = (roles + sms - 1) / sms;
      const int64_t est = per_role * ((r / c[i].k) * c[i].t2 + (r % c[i].k) * c[i].t1) + 300 * ((r + c[i].k - 1) / c[i].k);
      if (best < 0 || est < best) best = est, cfg = i;
    }
  }
  if (cfg == 0) ms_launch<4, 1>(p, max_chunks, ctas_per_sm, stream);
  else if (cfg == 1) ms_launch<2, 2>(p, max_chunks, ctas_per_sm, stream);
  else ms_launch<1, 4>(p, max_chunks, ctas_per_sm, stream);
}

}  // namespace gdn_hsm90
