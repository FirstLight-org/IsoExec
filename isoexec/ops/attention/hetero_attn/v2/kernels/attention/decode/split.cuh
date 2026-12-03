// Split leaf of the decode path (head dim 256; included by decode/ext.cu inside its anonymous namespace). Used on
// sm_100a only: when a call has too few work items to give every SM one (ext.cu run(): a small batch, a long
// segment), and in the hybrid launch of a large call for the few sequences that would set its duration (ext.cu
// hybrid_threshold: cluster z serves the plan's z-th long sequence; the leaf grid serves the rest at the same time).
// OWNERSHIP ONLY: every value is computed by the leaf's operations in the leaf's order (RECIPE §2.3 over the
// segment's tiles from a fresh state, §2.4 at the root); what changes is which CTA computes it.
//
// A work item (sequence, kv head, segment, 16-row block) is served by a CLUSTER of C CTAs (C = 2, 4, 8, 16; the
// host picks the cluster size). Rank r of the cluster
//   * owns the item's tiles u = r, r + C, r + 2C, ... (u = tile index inside the segment): its S warps read their K
//     (TMA, full 256 features), compute S = Q K^T (16 ascending K16 mma.sync updates from +0 per element, the
//     leaf's fragments), mask by replacement and take the tile's row maxima, running ahead of the softmax (S is kept
//     in a small shared-memory stash); its E warps, once the tile's lazy step is known, form p = exp_col(affine(S,
//     scale, bias)), P = cvt.rn.bf16 and the row sums (8 streams, sum_tree8) -- the leaf's phases B and C1, for its
//     own tiles only;
//   * owns features [r D/C, (r + 1) D/C) of O for EVERY tile: it reads that slice of each V tile (TMA) and runs
//     the O chain of those features (rescale or the +0 seed, then 4 ascending K16 updates with A = P), the leaf's
//     phase C2 restricted to its features (the O chains of different features are independent);
//   * runs the lazy-max chain M_u = lazy_step(M_{u-1}, rowmax_u) of every row over every tile (a scalar recurrence
//     every CTA repeats on the same row maxima, so every copy holds the same M): the M warp for the bias of the own
//     tiles, and each PV warp in its lanes (rows g, g + 8) for alpha and the L chain L = L alpha_u + T_u.
// Per tile u, its owner broadcasts the row maxima (64 B, slot u % kRM of every CTA's max ring), then the row sums,
// the row maxima again and the block's rows of P (128 B + 144 B per row, slot u % kR of every CTA's exchange ring),
// as cp.async.bulk shared::cta -> shared::cluster with completion on the receiver's mbarrier. Each CTA frees an
// exchange slot by one arrival on the owner's mbarrier once its PV warps are done with the tile; the owner writes
// tile u's maxima only once tile u - kR is free everywhere, which also bounds every reader of the max ring
// (kRM = 2 kR >= kR + C). Integer arrivals only; no value is ever combined across CTAs.
//
// The PV warps meet a barrier once per batch of kBt tiles: the V warp waits for a batch's exchange slots and V
// slices and arrives on its `ready` barrier; after a batch the PV warps arrive on its `pvdone` barrier, and the V
// warp frees the batch's exchange slots (remote arrivals) and refills its V slots, a lane per tile. Inside a batch
// the PV warps run a software pipeline: while tile u's four K16 updates are in flight they load tile u + 1's P and
// V fragments and take its lazy step.
//
// Warps: 0-3 S and 4-7 E (columns [16 w, 16 w + 16) of an own tile, as the leaf's warp w), 8-11 PV (feature blocks
// of the CTA's slice), 12 M, 13 K TMA, 14 V (TMA, batch readiness and release).
#pragma once

namespace split {

constexpr int kD = 256, kT = 64, kPb = Geo<256>::kPb, kPs = Geo<256>::kPs;
constexpr int kQ = 2;                           // S stash slots (own tiles), 4 KiB each
constexpr int kXSum = 0, kXMx = 64, kXP = 128;  // exchange slot: row sums [16] f32 | row maxima [16] f32 | P bf16
constexpr int kXBytes = kXP + 16 * kPb * 2;      // 2432
constexpr int kWarps = 15, kThreads = 32 * kWarps;
constexpr int kWS = 0, kWE = 4, kWPV = 8, kWM = 12, kWK = 13, kWV = 14;

template <int C>
struct SCfg {
  static_assert(C == 2 || C == 4 || C == 8 || C == 16, "cluster size");
  static constexpr int FS = kD / C;                       // features per CTA
  static constexpr int NB = FS / 8;                       // n8 feature blocks per CTA
  static constexpr int kPvWarps = NB >= 4 ? 4 : NB;       // PV warps with work
  static constexpr int kNbw = NB / kPvWarps;              // n8 blocks per PV warp
  static constexpr int kVBytes = kT * FS * 2;             // one tile's V slice
  static constexpr int kBt = C >= 4 ? 4 : 2;              // tiles per PV batch
  static constexpr int kVS = C >= 8 ? 16 : C == 4 ? 12 : 6;  // V ring slots (kVB batches)
  static constexpr int kVB = kVS / kBt;                   // V ring / ready / pvdone ring, in batches
  static constexpr int kKS = 2;                           // K ring (32 KiB slots, own tiles)
  static constexpr int kR = C >= 8 ? 32 : 16;             // exchange ring slots (a multiple of C, >= 2 kBt)
  static constexpr int kRM = 2 * kR;                      // max ring slots (>= kR + C)
  static constexpr int kG = kQ * C < 8 ? kQ * C : 8;      // M warp batch (<= kQ C: the S warps run that far ahead)
  // V slice layout: FS >= 64: FS / 64 boxes [64 keys][64 dims] 128-byte swizzle (kv_off); FS = 32 / 16: one box
  // [64 keys][FS dims], 64- / 32-byte swizzle.
  static constexpr size_t kOffK = 0;
  static constexpr size_t kOffV = kOffK + size_t(kKS) * kSlotBytes;
  static constexpr size_t kOffX = kOffV + size_t(kVS) * kVBytes;
  static constexpr size_t kOffM = kOffX + size_t(kR) * kXBytes;        // row maxima [kRM][16] f32
  static constexpr size_t kOffSt = kOffM + size_t(kRM) * 64;            // S stash [kQ][128 threads][8] f32
  static constexpr size_t kOffPs = kOffSt + size_t(kQ) * 128 * 8 * 4;   // fp32 p [16][kPs] (E warps)
  static constexpr size_t kOffRed = kOffPs + 16 * kPs * 4;               // partial maxima [2][4][16]
  static constexpr size_t kOffB = kOffRed + 2 * 4 * 16 * 4;              // bias [kR][16] (own tiles)
  static constexpr size_t kOffBar = kOffB + size_t(kR) * 16 * 4;
  // kfull[kKS] kempty[kKS] vfull[kVS] ready[kVB] pvdone[kVB] xmx[kRM] xp[kR] xfree[kR] mready[kR] sfull[kQ]
  // sempty[kQ]
  static constexpr int kBars = 2 * kKS + kVS + 2 * kVB + kRM + 3 * kR + 2 * kQ;
  static constexpr size_t kSmem = kOffBar + 8 * kBars + 1024;
  static_assert(kSmem <= 232448, "split leaf shared memory");
  static_assert(kR % C == 0 && kR > kG && kR >= 2 * kBt && kR % kBt == 0 && kVS % kBt == 0 && kVB >= 2,
                "exchange / V rings");
};

__device__ __forceinline__ uint32_t cta_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
/** The shared::cluster address of local shared address `a` in CTA `rank` of the cluster. */
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release;\n\tbarrier.cluster.wait.acquire;\n" ::: "memory");
}
/** Arrival on the mbarrier at shared::cluster address `bar` (default semantics, as CUTLASS's ClusterBarrier: a
 *  receiver frees a buffer its producer then refills through the async proxy). */
__device__ __forceinline__ void arrive_remote(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void arrive_expect_remote(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
/** `bytes` from local shared `src` to shared::cluster `dst`, completion (bytes) on shared::cluster mbarrier `bar`. */
__device__ __forceinline__ void copy_to_peer(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                   dst), "r"(src), "r"(bytes), "r"(bar)
               : "memory");
}
__device__ __forceinline__ void fence_proxy_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void named_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads) : "memory");
}

/** Byte offset of 16-byte chunk c (8 features) of key row `key` in a V slice of FS features (see SCfg). */
template <int FS>
__device__ __forceinline__ uint32_t v_off(int key, int c) {
  if constexpr (FS >= 64) return kv_off<kT>(key, c);
  else if constexpr (FS == 32) return uint32_t(key * 64 + ((c ^ ((key >> 1) & 3)) << 4));
  else return uint32_t(key * 32 + ((c ^ ((key >> 2) & 1)) << 4));
}

__device__ __forceinline__ float lds_f32(uint32_t a) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(a));
  return v;
}
/** Blocking wait for the phase of parity `par` of local mbarrier `bar`. The suspend-time hint lets a waiting warp
 *  sleep until the phase completes instead of re-polling: 15 warps poll otherwise, and their polls queue in front of
 *  the PV warps' barrier operations. */
__device__ __forceinline__ void swait(uint32_t bar, uint32_t par) {
  asm volatile(
      "{\n\t.reg .pred P;\n"
      "SW_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1, %2;\n\t"
      "@!P bra SW_%=;\n}\n" ::"r"(bar), "r"(par), "r"(0x989680u) : "memory");
}
#ifdef HETERO_SPLIT_PROF
__device__ long long g_split_prof[12][16][256];  // [event][rank][tile] clock64 (cluster 0 only)
#define SPLIT_STAMP(ev, u) do { if (blockIdx.x < C && blockIdx.y == 0 && blockIdx.z == 0 && (u) < 256) \
    g_split_prof[ev][rank][u] = clock64(); } while (0)
#else
#define SPLIT_STAMP(ev, u) do { } while (0)
#endif

template <int V, int C>
__global__ void __launch_bounds__(kThreads, 1)
    decode_split_kernel(const __grid_constant__ Params p, const __grid_constant__ CUtensorMap kmap,
                        const __grid_constant__ CUtensorMap vmap) {
  using S = SCfg<C>;
  constexpr int FS = S::FS, kVS = S::kVS, kKS = S::kKS, kR = S::kR, kRM = S::kRM, kNbw = S::kNbw;
  constexpr int kBt = S::kBt, kVB = S::kVB;
  constexpr int kQk = kD / 16, kPv = kT / 16, kJw = kT / 32;

  // ---- work item (cluster-uniform)
  const int rank = int(cta_rank());
  int b = blockIdx.z;
  // Hybrid launch (a programmatic dependent of the leaf grid): cluster z serves the plan's z-th long sequence. CTA
  // (0, 0, 0) leaves only once the leaf grid has completed, so this grid's completion orders both for the next
  // kernel in the stream.
  struct HybridExit {
    bool on;
    __device__ ~HybridExit() { if (on) asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
  } hybrid_exit{p.hybrid > 0 && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0};
  if (p.hybrid > 0) {
    __shared__ int hyb_red[2 * (kThreads / 32) + 1];
    const int t0 = int(threadIdx.x) < p.nseq ? hyb_tiles(p, threadIdx.x) : 0;
    const int T = hybrid_threshold<kThreads>(p, t0, hyb_red);
    b = T == kHybOff ? -1 : hybrid_pick<kThreads>(p, t0, T, int(blockIdx.z), hyb_red);
    if (b < 0) return;  // the whole cluster
  }
  const int ks = blockIdx.x / C, hkv = blockIdx.y / p.nrb;
  const SeqInfo si = item_seq(p, b);
  const bool dead = item_poisoned(p, b);
  const int rows = si.q_len * p.ratio;
  const int rb0 = (blockIdx.y % p.nrb) * 16;
  if (rb0 >= rows) return;  // the whole cluster
  const int bmax = row_border(p, si, min(rows - 1, rb0 + 15));
  const int t0 = ks * p.seg_tiles;
  const int t1 = min(t0 + p.seg_tiles, (bmax + kT - 1) / kT) - 1;
  const int nt = t1 - t0 + 1;
  if (nt <= 0 && ks > 0) return;  // the whole cluster

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const uint32_t base = smem_u32(smem);
  const uint32_t k_a = base + S::kOffK, v_a = base + S::kOffV, x_a = base + S::kOffX, m_a = base + S::kOffM;
  const float* mring = reinterpret_cast<const float*>(smem + S::kOffM);
  float* stash = reinterpret_cast<float*>(smem + S::kOffSt);
  float* ps_s = reinterpret_cast<float*>(smem + S::kOffPs);
  float* red = reinterpret_cast<float*>(smem + S::kOffRed);  // [2][4 warps][16] partial maxima
  float* bias_s = reinterpret_cast<float*>(smem + S::kOffB);
  const uint32_t bar0 = base + S::kOffBar;
  const uint32_t kfull = bar0, kempty = kfull + 8 * kKS, vfull = kempty + 8 * kKS, ready = vfull + 8 * kVS;
  const uint32_t pvdone = ready + 8 * kVB, xmx = pvdone + 8 * kVB, xp = xmx + 8 * kRM, xfree = xp + 8 * kR;
  const uint32_t mready = xfree + 8 * kR;
  const uint32_t sfull = mready + 8 * kR, sempty = sfull + 8 * kQ;
  auto xslot = [&](int s) { return smem + S::kOffX + size_t(s) * kXBytes; };

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3;
  if (tid == 0) {
    for (int i = 0; i < kKS; ++i) { mbar_init(kfull + 8 * i, 1); mbar_init(kempty + 8 * i, 4); }
    for (int i = 0; i < kVS; ++i) mbar_init(vfull + 8 * i, 1);
    for (int i = 0; i < kVB; ++i) { mbar_init(ready + 8 * i, 2 * kBt); mbar_init(pvdone + 8 * i, S::kPvWarps); }
    for (int i = 0; i < kRM; ++i) mbar_init(xmx + 8 * i, 1);
    for (int i = 0; i < kR; ++i) {
      mbar_init(xp + 8 * i, 1);
      mbar_init(xfree + 8 * i, C);  // one arrival per CTA (its V warp, after its PV warps)
      mbar_init(mready + 8 * i, 1);
    }
    for (int i = 0; i < kQ; ++i) { mbar_init(sfull + 8 * i, 4); mbar_init(sempty + 8 * i, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  cluster_sync();  // barriers initialised in every CTA before any remote operation

  if (warp_id == kWK) {  // ---- K of the own tiles (lane 0)
    if (lane == 0 && rank < nt) {
      asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&kmap)) : "memory");
      for (int i = 0;; ++i) {
        const int u = rank + i * C;
        if (u >= nt) break;
        const int slot = i % kKS;
        if (i >= kKS) swait(kempty + 8 * slot, uint32_t(((i / kKS) - 1) & 1));
        const KvCoord kc = item_coord(p, si, b, (t0 + u) * kT);
        const uint32_t dst = k_a + uint32_t(slot) * kSlotBytes, bar = kfull + 8 * slot;
        mbar_expect_tx(bar, uint32_t(kSlotBytes));
#pragma unroll
        for (int x = 0; x < kD / 64; ++x) tma_load_4d(dst + x * (kT * 128), &kmap, 64 * x, hkv, kc.key, kc.blk, bar);
      }
    }
  } else if (warp_id == kWV) {  // ---- V warp: the CTA's V slices, batch readiness, slot release (a lane per tile)
    if (nt > 0) {
      if (lane == 0) asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&vmap)) : "memory");
      const int nb = (nt + kBt - 1) / kBt;
      auto load_v = [&](int u) {  // into slot u % kVS (free: batch u / kBt - kVB is done)
        const KvCoord kc = item_coord(p, si, b, (t0 + u) * kT);
        const uint32_t dst = v_a + uint32_t(u % kVS) * S::kVBytes, bar = vfull + 8 * (u % kVS);
        mbar_expect_tx(bar, uint32_t(S::kVBytes));
        if constexpr (FS >= 64) {
#pragma unroll
          for (int x = 0; x < FS / 64; ++x)
            tma_load_4d(dst + x * (kT * 128), &vmap, rank * FS + 64 * x, hkv, kc.key, kc.blk, bar);
        } else {
          tma_load_4d(dst, &vmap, rank * FS, hkv, kc.key, kc.blk, bar);
        }
      };
      for (int u = lane; u < min(nt, kVS); u += 32) load_v(u);
      for (int j = 0; j <= nb; ++j) {
        // Lanes stay in step: a lane must not arrive for batch j + kVB (same `ready` slot) while another still owes
        // batch j's arrival (a lane past the last tile arrives without waiting).
        __syncwarp();
        if (j < nb) {  // batch j has landed: lane t < kBt its tile t's exchange slot, lane kBt + t its V slice
          if (lane < 2 * kBt) {
            const int u = j * kBt + lane % kBt;
            if (u < nt) {
              if (lane < kBt) swait(xp + 8 * (u % kR), uint32_t((u / kR) & 1));
              else swait(vfull + 8 * (u % kVS), uint32_t((u / kVS) & 1));
            }
            mbar_arrive(ready + 8 * (j % kVB));
          }
          if (j == 0) continue;
        }
        // the PV warps are done with batch j - 1: lane t frees tile t's exchange slot everywhere, refills its V slot
        const int jd = j - 1;
        if (lane < kBt) {
          swait(pvdone + 8 * (jd % kVB), uint32_t((jd / kVB) & 1));
          const int u = jd * kBt + lane;
          if (u < nt) {
            arrive_remote(mapa(xfree + 8 * (u % kR), uint32_t(u % C)));
            if (u + kVS < nt) load_v(u + kVS);
          }
        }
      }
    }
  } else if (warp_id < kWE) {  // ---- S warps: own tiles, ahead of the softmax
    const int warp = warp_id;
    uint32_t qreg[kQk][4];
#pragma unroll
    for (int h2 = 0; h2 < 2; ++h2) {
      const int r = rb0 + g + 8 * h2;
      const uint16_t* qrow = nullptr;
      if (r < rows) qrow = p.q + ((int64_t(si.q0) + r / p.ratio) * p.Hq + hkv * p.ratio + r % p.ratio) * kD;
#pragma unroll
      for (int kk = 0; kk < kQk; ++kk) {
        qreg[kk][h2] = qrow ? *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 2 * qd) : 0u;
        qreg[kk][2 + h2] = qrow ? *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 8 + 2 * qd) : 0u;
      }
    }
    const int bor[2] = {row_border(p, si, rb0 + g), row_border(p, si, rb0 + g + 8)};
    for (int i = 0;; ++i) {
      const int u = rank + i * C;
      if (u >= nt) break;
      const int t = t0 + u, sm = u % kRM;
      const uint32_t ka = k_a + uint32_t(i % kKS) * kSlotBytes;
      // S = Q K^T for columns [16 warp, 16 warp + 16): the leaf's chain (D/16 ascending K16 updates from +0).
      float sacc[kJw][4];
#pragma unroll
      for (int jj = 0; jj < kJw; ++jj) sacc[jj][0] = sacc[jj][1] = sacc[jj][2] = sacc[jj][3] = 0.0f;
      swait(kfull + 8 * (i % kKS), uint32_t((i / kKS) & 1));
      if (tid == 0) SPLIT_STAMP(0, u);
      {
        uint32_t bk[2][kJw][2];
        auto load = [&](int buf, int kk) {
          const int m = lane >> 3;
          const int key = 8 * (kJw * warp + (m >> 1)) + (lane & 7);
          ldsm_x4(ka + kv_off<kT>(key, 2 * kk + (m & 1)), bk[buf][0][0], bk[buf][0][1], bk[buf][1][0], bk[buf][1][1]);
        };
        static_assert(kJw == 2, "S warp fragments");
        load(0, 0);
#pragma unroll
        for (int kk = 0; kk < kQk; ++kk) {
          if (kk + 1 < kQk) load((kk + 1) & 1, kk + 1);
#pragma unroll
          for (int jj = 0; jj < kJw; ++jj) mma16816(sacc[jj], qreg[kk], bk[kk & 1][jj][0], bk[kk & 1][jj][1]);
        }
      }
      // Mask (§2.1, replacement by -inf before the max) + this warp's partial row maxima. The K slot is dead once
      // the masking has read the accumulators (every ldmatrix of it has completed).
      float ma = -CUDART_INF_F, mb = -CUDART_INF_F;
#pragma unroll
      for (int jj = 0; jj < kJw; ++jj)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = t * kT + 8 * (kJw * warp + jj) + 2 * qd + e;
          if (!(key < bor[0])) sacc[jj][e] = -CUDART_INF_F;
          if (!(key < bor[1])) sacc[jj][2 + e] = -CUDART_INF_F;
          ma = max_f32(ma, sacc[jj][e]);
          mb = max_f32(mb, sacc[jj][2 + e]);
        }
      __syncwarp();
      if (lane == 0) mbar_arrive(kempty + 8 * (i % kKS));
      ma = max_f32(ma, __shfl_xor_sync(0xffffffffu, ma, 1));
      ma = max_f32(ma, __shfl_xor_sync(0xffffffffu, ma, 2));
      mb = max_f32(mb, __shfl_xor_sync(0xffffffffu, mb, 1));
      mb = max_f32(mb, __shfl_xor_sync(0xffffffffu, mb, 2));
      if (qd == 0) {
        red[64 * (i & 1) + warp * 16 + g] = ma;
        red[64 * (i & 1) + warp * 16 + g + 8] = mb;
      }
      // S -> stash slot i % kQ (each thread its fragments; the E warp of the same index reads them back)
      if (i >= kQ) swait(sempty + 8 * (i % kQ), uint32_t(((i / kQ) - 1) & 1));
      {
        float4* st4 = reinterpret_cast<float4*>(stash + ((i % kQ) * 128 + tid) * 8);
        st4[0] = make_float4(sacc[0][0], sacc[0][1], sacc[0][2], sacc[0][3]);
        st4[1] = make_float4(sacc[1][0], sacc[1][1], sacc[1][2], sacc[1][3]);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(sfull + 8 * (i % kQ));
      // Tile u - kR must be free everywhere (its exchange slot is tile u's; it also bounds the max ring's readers).
      if (tid == 0) SPLIT_STAMP(1, u);
      if (u >= kR) swait(xfree + 8 * (u % kR), uint32_t(((u / kR) - 1) & 1));
      if (tid == 0) SPLIT_STAMP(2, u);
      named_sync(1, 128);
      // ---- row maxima -> max ring slot (tile max = fmaxf of the 4 partial maxima, order free) -> every CTA
      if (warp == 0) {
        const uint32_t ms = m_a + uint32_t(sm) * 64;
        if (lane < 16) {
          const float* rd = red + 64 * (i & 1);
          const float mx = max_f32(max_f32(rd[lane], rd[16 + lane]), max_f32(rd[32 + lane], rd[48 + lane]));
          const_cast<float*>(mring)[sm * 16 + lane] = mx;
          fence_proxy_async_smem();
        }
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(xmx + 8 * sm);
        } else if (lane < C) {  // lane c -> peer rank + c
          const uint32_t peer = uint32_t((rank + lane) % C);
          const uint32_t bar = mapa(xmx + 8 * sm, peer);
          arrive_expect_remote(bar, 64);
          copy_to_peer(mapa(ms, peer), ms, 64, bar);
        }
      }
    }
  } else if (warp_id < kWPV) {  // ---- E warps: p, P, row sums of the own tiles once their lazy step is known
    const int warp = warp_id - kWE, et = tid - 32 * kWE;  // et: the S thread whose fragments this thread takes
    // Bytes of a P broadcast: the row sums and the rows of P this block has (padding rows are never read for output).
    const uint32_t pbytes = uint32_t(kXP + min(16, rows - rb0) * kPb * 2);
    for (int i = 0;; ++i) {
      const int u = rank + i * C;
      if (u >= nt) break;
      const int s = u % kR;
      const uint32_t xs = x_a + uint32_t(s) * kXBytes;
      float sacc[kJw][4];
      swait(sfull + 8 * (i % kQ), uint32_t((i / kQ) & 1));
      {
        const float4* st4 = reinterpret_cast<const float4*>(stash + ((i % kQ) * 128 + et) * 8);
        const float4 x0 = st4[0], x1 = st4[1];
        sacc[0][0] = x0.x; sacc[0][1] = x0.y; sacc[0][2] = x0.z; sacc[0][3] = x0.w;
        sacc[1][0] = x1.x; sacc[1][1] = x1.y; sacc[1][2] = x1.z; sacc[1][3] = x1.w;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(sempty + 8 * (i % kQ));
      // ---- p, P for this warp's columns once the tile's lazy step is known (this CTA's M warp). The exchange slot
      //      is free: the M warp took the step from the tile's maxima, sent only once tile u - kR was free.
      swait(mready + 8 * s, uint32_t((u / kR) & 1));
      if (et == 0) SPLIT_STAMP(3, u);
      uint16_t* pb = reinterpret_cast<uint16_t*>(xslot(s) + kXP);
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        const int r = g + 8 * h2;
        const float bias = bias_s[s * 16 + r];
#pragma unroll
        for (int jj = 0; jj < kJw; ++jj) {
          const int j = kJw * warp + jj;
          const float p0 = exp_col<V>(8 * j, affine(sacc[jj][2 * h2], p.scale_log2, bias));
          const float p1 = exp_col<V>(8 * j, affine(sacc[jj][2 * h2 + 1], p.scale_log2, bias));
          *reinterpret_cast<float2*>(ps_s + r * kPs + 8 * j + 2 * qd) = make_float2(p0, p1);
          *reinterpret_cast<uint32_t*>(pb + r * kPb + 8 * j + 2 * qd) = pack_bf16x2(p0, p1);
        }
      }
      named_sync(2, 128);
      // ---- row sums: thread (row et / 8, stream k = et % 8), the leaf's C1
      {
        const float* pr = ps_s + (et >> 3) * kPs + (et & 7);
        float sk = pr[0];
#pragma unroll
        for (int j = 1; j < kT / 8; ++j) sk = add_ftz(sk, pr[8 * j]);
        sk = add_ftz(sk, __shfl_xor_sync(0xffffffffu, sk, 1));
        sk = add_ftz(sk, __shfl_xor_sync(0xffffffffu, sk, 2));
        sk = add_ftz(sk, __shfl_xor_sync(0xffffffffu, sk, 4));
        if ((et & 7) == 0) reinterpret_cast<float*>(xslot(s) + kXSum)[et >> 3] = sk;
        if (et < 16) reinterpret_cast<float*>(xslot(s) + kXMx)[et] = mring[(u % kRM) * 16 + et];
      }
      fence_proxy_async_smem();
      named_sync(2, 128);
      if (et == 0) {
        mbar_arrive(xp + 8 * s);
        SPLIT_STAMP(4, u);
      } else if (et < C) {  // thread c -> peer rank + c: the row sums and the block's rows of P
        const uint32_t peer = uint32_t((rank + et) % C);
        const uint32_t bar = mapa(xp + 8 * s, peer);
        arrive_expect_remote(bar, pbytes);
        copy_to_peer(mapa(xs, peer), xs, pbytes, bar);
      }
    }
  } else if (warp_id == kWM) {  // ---- M warp: the lazy-max chain (lane = row) -> the bias of the own tiles
    RowState st;
    st.init();
    for (int u0 = 0; u0 < nt; u0 += S::kG) {
      float mx[S::kG];
#pragma unroll
      for (int j = 0; j < S::kG; ++j)
        if (u0 + j < nt) swait(xmx + 8 * ((u0 + j) % kRM), uint32_t(((u0 + j) / kRM) & 1));
#pragma unroll
      for (int j = 0; j < S::kG; ++j) mx[j] = (u0 + j < nt && lane < 16) ? mring[((u0 + j) % kRM) * 16 + lane] : 0.0f;
      if (lane == 0) SPLIT_STAMP(5, u0);
#pragma unroll
      for (int j = 0; j < S::kG; ++j) {
        const int u = u0 + j;
        if (u < nt) {
          const TileStep ts = lazy_step(st, mx[j], p.scale_log2);
          if (u % C == rank && lane < 16) bias_s[(u % kR) * 16 + lane] = ts.bias;
        }
      }
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < S::kG; ++j)
          if (u0 + j < nt && (u0 + j) % C == rank) mbar_arrive(mready + 8 * ((u0 + j) % kR));
      }
    }
  } else {  // ---- PV warps: features [FS rank, FS (rank + 1)) of O, every tile
    const int w = warp_id - kWPV;
    if (w < S::kPvWarps) {  // (the other PV warps own nothing)
    float o[kNbw][4];
#pragma unroll
    for (int nn = 0; nn < kNbw; ++nn) o[nn][0] = o[nn][1] = o[nn][2] = o[nn][3] = 0.0f;
    RowState st[2];  // rows g, g + 8: M (lazy-max chain) and L
    st[0].init();
    st[1].init();
    struct Frag {
      uint32_t pa[kPv][4];
      uint32_t bv[kPv][kNbw][2];
      float a[2], t[2], mx[2];
    };
    // Tile u's fragments: P (rows 0..15, keys 16 kk..), the V slice (ldmatrix.trans), its row sums and maxima.
    auto load_p = [&](int u, Frag& f) {
      const int s = u % kR;
      const uint32_t xs = x_a + uint32_t(s) * kXBytes;
      const int prow = (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
      for (int kk = 0; kk < kPv; ++kk)
        ldsm_x4(xs + kXP + uint32_t(prow * kPb * 2 + (16 * kk + 8 * (lane >> 4)) * 2), f.pa[kk][0], f.pa[kk][1],
                f.pa[kk][2], f.pa[kk][3]);
      f.t[0] = lds_f32(xs + kXSum + 4 * g);
      f.t[1] = lds_f32(xs + kXSum + 4 * (g + 8));
      f.mx[0] = lds_f32(xs + kXMx + 4 * g);
      f.mx[1] = lds_f32(xs + kXMx + 4 * (g + 8));
    };
    auto load_v = [&](int u, Frag& f) {
      const uint32_t va = v_a + uint32_t(u % kVS) * S::kVBytes;
#pragma unroll
      for (int kk = 0; kk < kPv; ++kk) {
        if constexpr (kNbw >= 2) {
#pragma unroll
          for (int np = 0; np < kNbw / 2; ++np) {
            const int m = lane >> 3;
            const int key = 16 * kk + (lane & 7) + 8 * (m & 1);
            ldsm_x4_t(va + v_off<FS>(key, kNbw * w + 2 * np + (m >> 1)), f.bv[kk][2 * np][0], f.bv[kk][2 * np][1],
                      f.bv[kk][2 * np + 1][0], f.bv[kk][2 * np + 1][1]);
          }
        } else {
          const int key = 16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1);
          uint32_t d2, d3;
          ldsm_x4_t(va + v_off<FS>(key, w), f.bv[kk][0][0], f.bv[kk][0][1], d2, d3);  // matrices 2, 3 repeat 0, 1
        }
      }
    };
    auto step_m = [&](Frag& f) {
#pragma unroll
      for (int h = 0; h < 2; ++h) f.a[h] = lazy_step(st[h], f.mx[h], p.scale_log2).alpha;
    };
    auto mma_k = [&](const Frag& f, int kk) {
#pragma unroll
      for (int nn = 0; nn < kNbw; ++nn) mma16816(o[nn], f.pa[kk], f.bv[kk][nn][0], f.bv[kk][nn][1]);
    };
    // Tile u: rescale (or the +0 seed), L, then its four K16 updates with tile u + 1's loads and lazy step in their
    // shadow (a new batch's are waited for first). The last tile of a batch ends it (pvdone).
    auto step = [&](int u, const Frag& cur, Frag& nxt) {
      if (w == 0 && lane == 0) SPLIT_STAMP(6, u);
#pragma unroll
      for (int nn = 0; nn < kNbw; ++nn) {
        if (u == 0) {
          o[nn][0] = o[nn][1] = o[nn][2] = o[nn][3] = 0.0f;
        } else {
          o[nn][0] = rescale_o(o[nn][0], cur.a[0]);
          o[nn][1] = rescale_o(o[nn][1], cur.a[0]);
          o[nn][2] = rescale_o(o[nn][2], cur.a[1]);
          o[nn][3] = rescale_o(o[nn][3], cur.a[1]);
        }
      }
      update_L(st[0], cur.a[0], cur.t[0]);
      update_L(st[1], cur.a[1], cur.t[1]);
      mma_k(cur, 0);
      const bool more = u + 1 < nt;
      if (more && (u + 1) % kBt == 0) {
        const int j = (u + 1) / kBt;
        swait(ready + 8 * (j % kVB), uint32_t((j / kVB) & 1));
      }
      if (more) load_p(u + 1, nxt);
      mma_k(cur, 1);
      if (more) load_v(u + 1, nxt);
      mma_k(cur, 2);
      if (more) step_m(nxt);
      mma_k(cur, 3);
      if (!more || (u + 1) % kBt == 0) {  // batch u / kBt is done (its fragments were consumed above)
        __syncwarp();
        if (lane == 0) mbar_arrive(pvdone + 8 * ((u / kBt) % kVB));
      }
    };
    if (nt > 0) {
      Frag fa, fb;
      swait(ready, 0u);
      load_p(0, fa);
      load_v(0, fa);
      step_m(fa);
      for (int u = 0; u < nt; u += 2) {
        step(u, fa, fb);
        if (u + 1 < nt) step(u + 1, fb, fa);
      }
    }
    // ---- Epilogue: publish the leaf, or (n_r == 1) finalize per §2.4 -- the leaf's epilogue over this CTA's
    //      features; rank 0 writes lse / (M, L).
#pragma unroll
    for (int h2 = 0; h2 < 2; ++h2) {
      const int r = g + 8 * h2, rg = rb0 + r;
      if (rg >= rows) continue;
      const int border = row_border(p, si, rg);
      const int i = rg / p.ratio, h = hkv * p.ratio + rg % p.ratio;
      const int64_t orow = (int64_t(si.q0) + i) * p.Hq + h;  // packed out / workspace row (token, head)
      const int n_r = border <= 0 ? 0 : (border - 1) / kT / p.seg_tiles + 1;
      const int f0 = FS * rank + 8 * kNbw * w + 2 * qd;  // feature of o[0][2 h2] (o[nn]: + 8 nn)
      if (n_r == 0) {  // no valid key (§2.2): +0 / -inf, written by the k = 0 item
        if (ks == 0) {
#pragma unroll
          for (int nn = 0; nn < kNbw; ++nn)
            *reinterpret_cast<uint32_t*>(p.out + orow * kD + f0 + 8 * nn) = dead ? 0x7FC07FC0u : 0u;
          if (rank == 0 && w == 0 && qd == 0)
            p.lse[lse_index(p, si, b, i, h)] = dead ? __uint_as_float(0x7FC00000u) : -CUDART_INF_F;
        }
        continue;
      }
      if (ks >= n_r) continue;  // this segment holds none of the row's keys
      const float L = st[h2].L, M = st[h2].M;
      if (n_r == 1) {  // root = leaf (ks == 0): §2.4
        const float inv = finalize_inv(L);
#pragma unroll
        for (int nn = 0; nn < kNbw; ++nn)
          *reinterpret_cast<uint32_t*>(p.out + orow * kD + f0 + 8 * nn) =
              finalize_out2(o[nn][2 * h2], o[nn][2 * h2 + 1], inv);
        if (rank == 0 && w == 0 && qd == 0) p.lse[lse_index(p, si, b, i, h)] = finalize_lse(M, L, p.scale_log2);
      } else {
        const int64_t slot = orow * p.nseg + ks;
#pragma unroll
        for (int nn = 0; nn < kNbw; ++nn)
          *reinterpret_cast<float2*>(p.part_o + slot * kD + f0 + 8 * nn) = make_float2(o[nn][2 * h2], o[nn][2 * h2 + 1]);
        if (rank == 0 && w == 0 && qd == 0) *reinterpret_cast<float2*>(p.part_ml + slot * 2) = make_float2(M, L);
      }
    }
    }
  }
  cluster_sync();  // no CTA leaves while a peer may still copy into / arrive on its shared memory
}

}  // namespace split
