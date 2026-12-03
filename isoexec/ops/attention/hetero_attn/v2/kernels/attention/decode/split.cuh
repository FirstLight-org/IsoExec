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
//     leaf's fragments), mask by replacement and post partial row maxima, running ahead of the softmax (S is kept
//     in a small shared-memory stash); its K warp combines them into the tile's row maxima (fmaxf, order free);
//     its E warps, once the tile's lazy step is known, form p = exp_col(affine(S,
//     scale, bias)), P = cvt.rn.bf16 and the row sums (8 streams, sum_tree8) -- the leaf's phases B and C1, for its
//     own tiles only;
//   * owns features [r D/C, (r + 1) D/C) of O for EVERY tile: it reads that slice of each V tile (TMA) and runs
//     the O chain of those features (rescale or the +0 seed, then 4 ascending K16 updates with A = P), the leaf's
//     phase C2 restricted to its features (the O chains of different features are independent);
//   * runs the lazy-max chain M_u = lazy_step(M_{u-1}, rowmax_u) of every row over every tile (a scalar recurrence
//     every CTA repeats on the same row maxima, so every copy holds the same M) in its M warp, for the bias and
//     alpha of the own tiles (alpha travels with the tile's P); each PV warp runs the L chain L = L alpha_u + T_u
//     of its rows g, g + 8.
// Per tile u, its owner broadcasts the row maxima (64 B, slot u % kRM of every CTA's max ring), then the row sums,
// alpha and the block's rows of P (128 B + 144 B per row, slot u % kR of every CTA's exchange ring),
// as cp.async.bulk shared::cta -> shared::cluster with completion on the receiver's mbarrier. Each CTA frees an
// exchange slot by one arrival per PV warp on the owner's mbarrier once they are done with the tile; the owner
// writes tile u's maxima only once tile u - kR is free everywhere, which also bounds every reader of the
// max ring (kRM = 2 kR >= kR + C). Integer arrivals only; no value is ever combined across CTAs.
//
// The PV warps meet a barrier once per batch of kBt tiles: the R warp waits for a batch's exchange slots and V
// slices and arrives on its `ready` barrier; after a batch the PV warps arrive on its `pvdone` barrier (the V warp
// then refills the batch's V slots, a lane per tile) and free its exchange slots at their owners (remote arrivals).
// Inside a batch the PV warps run a software pipeline: while tile u's four K16 updates are in flight they load tile
// u + 1's P, V fragments, alpha and row sums.
//
// Warps: 0-3 S and 4-7 E (columns [16 w, 16 w + 16) of an own tile, as the leaf's warp w), 8-11 PV (feature blocks
// of the CTA's slice), 12 M (lazy-max chain, in batches of the tiles whose maxima have landed), 13 K (TMA of the
// own tiles' K; their row maxima, sent before the next K load), 14 V TMA, 15 R (batch readiness).
#pragma once

namespace split {

constexpr int kD = 256, kT = 64, kPb = Geo<256>::kPb, kPs = Geo<256>::kPs;
constexpr int kQ = 2;                           // S stash slots (own tiles), 4 KiB each
constexpr int kXSum = 0, kXA = 64, kXP = 128;  // exchange slot: row sums [16] f32 | alpha [16] f32 | P bf16
constexpr int kXBytes = kXP + 16 * kPb * 2;      // 2432
constexpr int kWarps = 16, kThreads = 32 * kWarps;
constexpr int kWS = 0, kWE = 4, kWPV = 8, kWM = 12, kWK = 13, kWV = 14, kWR = 15;

template <int C>
struct SCfg {
  static_assert(C == 2 || C == 4 || C == 8 || C == 16, "cluster size");
  static constexpr int FS = kD / C;                       // features per CTA
  static constexpr int NB = FS / 8;                       // n8 feature blocks per CTA
  static constexpr int kPvWarps = NB >= 4 ? 4 : NB;       // PV warps with work
  static constexpr int kNbw = NB / kPvWarps;              // n8 blocks per PV warp
  static constexpr int kVBytes = kT * FS * 2;             // one tile's V slice
  static constexpr int kBt = C >= 4 ? 4 : 2;              // tiles per PV batch
  static constexpr int kVS = C >= 16 ? 28 : C == 8 ? 20 : C == 4 ? 12 : 6;  // V ring slots (kVB batches)
  static constexpr int kVB = kVS / kBt;                   // V ring / pvdone ring, in batches
  static constexpr int kKS = 2;                           // K ring (32 KiB slots, own tiles)
  static constexpr int kR = C >= 16 ? 32 : C == 8 ? 24 : 16;  // exchange ring slots (a multiple of C and kBt)
  static constexpr int kRM = 2 * kR;                      // max ring slots (>= kR + C)
  static constexpr int kG = 8;                            // M warp batch (most tiles per batch)
  // V slice layout: FS >= 64: FS / 64 boxes [64 keys][64 dims] 128-byte swizzle (kv_off); FS = 32 / 16: one box
  // [64 keys][FS dims], 64- / 32-byte swizzle.
  static constexpr size_t kOffK = 0;
  static constexpr size_t kOffV = kOffK + size_t(kKS) * kSlotBytes;
  static constexpr size_t kOffX = kOffV + size_t(kVS) * kVBytes;
  static constexpr size_t kOffM = kOffX + size_t(kR) * kXBytes;        // row maxima [kRM][16] f32
  static constexpr size_t kOffSt = kOffM + size_t(kRM) * 64;            // S stash [kQ][128 threads][8] f32
  static constexpr size_t kOffPs = kOffSt + size_t(kQ) * 128 * 8 * 4;   // fp32 p [16][kPs] (E warps)
  static constexpr size_t kOffRed = kOffPs + 16 * kPs * 4;               // partial maxima [2 kKS][4][16]
  static constexpr size_t kOffB = kOffRed + size_t(2 * kKS) * 4 * 16 * 4; // bias [kRM][16] (own tiles)
  static constexpr size_t kOffA = kOffB + size_t(kRM) * 16 * 4;          // alpha [kRM][16] (own tiles)
  static constexpr size_t kOffMf = kOffA + size_t(kRM) * 16 * 4;         // final M [16] (M warp -> PV warps)
#ifdef HETERO_SPLIT_PROF
  static constexpr int kProfE = 12, kProfT = C >= 8 ? 24 : 64;  // profile stamps [kProfE][kProfT tiles] u32 (prof builds)
  static constexpr size_t kOffProf = kOffMf + 16 * 4;
  static constexpr size_t kOffBar = kOffProf + kProfE * kProfT * 4;
#else
  static constexpr size_t kOffBar = kOffMf + 16 * 4;
#endif
  // kfull[kKS] kempty[kKS] vfull[kVS] pvdone[kVB] ready[kVB] xmx[kRM] xp[kR] xfree[kR] mready[kR]
  // sfull[kQ] sempty[kQ] redfull[2 kKS]
  static constexpr int kBars = 2 * kKS + kVS + 2 * kVB + kRM + 3 * kR + 2 * kQ + 2 * kKS;
  static constexpr size_t kSmem = kOffBar + 8 * kBars + 1024;
  static_assert(kSmem <= 232448, "split leaf shared memory");
  static_assert(kBt % 2 == 0 && kR % C == 0 && kR > kG && kR >= 2 * kBt && kR % kBt == 0 && kVS % kBt == 0 &&
                    kVB >= 2 && kR >= kQ * C,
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
/** Non-blocking: the phase of parity `par` of local mbarrier `bar` has completed (1) or not (0). */
__device__ __forceinline__ uint32_t mbar_test1(uint32_t bar, uint32_t par) {
  uint32_t ok;
  asm volatile(
      "{\n\t.reg .pred P;\n\t"
      "mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2;\n\t"
      "selp.u32 %0, 1, 0, P;\n}\n"
      : "=r"(ok) : "r"(bar), "r"(par) : "memory");
  return ok;
}
#ifdef HETERO_SPLIT_PROF
__device__ long long g_split_prof[12][16][256];  // [event][rank][tile] clock64 (cluster 0 only)
// Stamps go to shared memory (a global store before an mbarrier arrive would stall the arrive's release) and
// are copied out at the end; u32 clock64 low words.
#define SPLIT_STAMP(ev, u) do { if ((u) < S::kProfT) prof_s[(ev) * S::kProfT + (u)] = uint32_t(clock64()); } while (0)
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
  // PDL (ext.cu pdl_wait): a split grid of its own waits for the previous grid here. The hybrid's split grid does
  // not: the leaf grid released it only after every leaf CTA had passed that wait.
  if (p.hybrid == 0) pdl_wait();
  pdl_release();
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
  const float* red = reinterpret_cast<const float*>(smem + S::kOffRed);  // [2 kKS][4 S warps][16] partial maxima
  float* bias_s = reinterpret_cast<float*>(smem + S::kOffB);
  float* alpha_s = reinterpret_cast<float*>(smem + S::kOffA);
  float* mfin = reinterpret_cast<float*>(smem + S::kOffMf);
#ifdef HETERO_SPLIT_PROF
  volatile uint32_t* prof_s = reinterpret_cast<volatile uint32_t*>(smem + S::kOffProf);
#endif
  const uint32_t bar0 = base + S::kOffBar;
  const uint32_t kfull = bar0, kempty = kfull + 8 * kKS, vfull = kempty + 8 * kKS, pvdone = vfull + 8 * kVS;
  const uint32_t ready = pvdone + 8 * kVB, xmx = ready + 8 * kVB, xp = xmx + 8 * kRM, xfree = xp + 8 * kR;
  const uint32_t mready = xfree + 8 * kR;
  const uint32_t sfull = mready + 8 * kR, sempty = sfull + 8 * kQ, redfull = sempty + 8 * kQ;
  auto xslot = [&](int s) { return smem + S::kOffX + size_t(s) * kXBytes; };

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3;
  if (tid == 0) {
    for (int i = 0; i < kKS; ++i) { mbar_init(kfull + 8 * i, 1); mbar_init(kempty + 8 * i, 4); }
    for (int i = 0; i < kVS; ++i) mbar_init(vfull + 8 * i, 1);
    for (int i = 0; i < kVB; ++i) { mbar_init(pvdone + 8 * i, S::kPvWarps); mbar_init(ready + 8 * i, 1); }
    for (int i = 0; i < kRM; ++i) mbar_init(xmx + 8 * i, 1);
    for (int i = 0; i < kR; ++i) {
      mbar_init(xp + 8 * i, 1);
      mbar_init(xfree + 8 * i, C * S::kPvWarps);  // one arrival per PV warp of every CTA
      mbar_init(mready + 8 * i, 1);
    }
    for (int i = 0; i < kQ; ++i) { mbar_init(sfull + 8 * i, 4); mbar_init(sempty + 8 * i, 4); }
    for (int i = 0; i < 2 * kKS; ++i) mbar_init(redfull + 8 * i, 4);  // one arrival per S warp
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
#ifdef HETERO_SPLIT_PROF
  for (int i = int(threadIdx.x); i < S::kProfE * S::kProfT; i += kThreads) prof_s[i] = 0u;
#endif
  cluster_sync();  // barriers initialised in every CTA before any remote operation

  if (warp_id == kWK) {  // ---- K warp: K of the own tiles (lane 0); their row maxima -> every CTA
    if (rank < nt) {
      if (lane == 0) asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&kmap)) : "memory");
      auto load_k = [&](int i, const KvCoord& kc) {  // own tile i (u = rank + i C) -> K slot i % kKS
        const uint32_t dst = k_a + uint32_t(i % kKS) * kSlotBytes, bar = kfull + 8 * (i % kKS);
        mbar_expect_tx(bar, uint32_t(kSlotBytes));
#pragma unroll
        for (int x = 0; x < kD / 64; ++x) tma_load_4d(dst + x * (kT * 128), &kmap, 64 * x, hkv, kc.key, kc.blk, bar);
      };
      if (lane == 0)
        for (int i = 0; i < kKS && rank + i * C < nt; ++i) load_k(i, item_coord(p, si, b, (t0 + rank + i * C) * kT));
      for (int i = 0;; ++i) {
        const int u = rank + i * C;
        if (u >= nt) break;
        // Tile u's maxima go out first (every CTA's lazy-max chain waits for them); then own tile i + kKS into tile
        // i's K slot, which the S warps released before they posted these partial maxima (the table read overlaps).
        const bool ld = lane == 0 && u + kKS * C < nt;
        KvCoord kc{};
        if (ld) kc = item_coord(p, si, b, (t0 + u + kKS * C) * kT);
        // ---- tile u's row maxima (fmaxf of the S warps' 4 partial maxima, order free) -> max ring slot u % kRM
        //      -> every CTA. The S warps write partial-maxima slot i % (2 kKS) again for own tile i + 2 kKS, whose
        //      K this warp loads (iteration i + kKS) after it has read the slot here.
        const int sm = u % kRM, rs = i % (2 * kKS);
        swait(redfull + 8 * rs, uint32_t((i / (2 * kKS)) & 1));
        // Every CTA's M warp has read tile u - kRM's maxima (max ring slot u % kRM): implied once every PV warp is
        // done with own tile u - kR (its xfree arrivals come here; the E warps wait for the same phase). A CTA's PV
        // warps need the P of that CTA's own tiles <= u - kR, whose E warps waited for its M warp, which reads the
        // maxima in order: it is past tile u - kR - C + 1 >= u - kRM. The slot's next phase is tile u's, which
        // cannot complete before these maxima exist, so the parity wait never sees a later phase.
        if (u >= kR) swait(xfree + 8 * (u % kR), uint32_t(((u / kR) - 1) & 1));
        const uint32_t ms = m_a + uint32_t(sm) * 64;
        if (lane < 16) {
          const float* rd = red + 64 * rs;
          const float mx = max_f32(max_f32(rd[lane], rd[16 + lane]), max_f32(rd[32 + lane], rd[48 + lane]));
          const_cast<float*>(mring)[sm * 16 + lane] = mx;
          fence_proxy_async_smem();
        }
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(xmx + 8 * sm);
          SPLIT_STAMP(10, u);
        } else if (lane < C) {  // lane c -> peer rank + c
          const uint32_t peer = uint32_t((rank + lane) % C);
          const uint32_t bar = mapa(xmx + 8 * sm, peer);
          arrive_expect_remote(bar, 64);
          copy_to_peer(mapa(ms, peer), ms, 64, bar);
        }
        if (ld) {
          swait(kempty + 8 * (i % kKS), uint32_t((i / kKS) & 1));
          load_k(i + kKS, kc);
        }
      }
    }
  } else if (warp_id == kWV) {  // ---- V warp: the CTA's V slices; frees a batch's slots once the PV warps are done
    if (nt > 0) {
      if (lane == 0) asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&vmap)) : "memory");
      const int nb = (nt + kBt - 1) / kBt;
      auto load_v = [&](int u, const KvCoord& kc) {  // into slot u % kVS (free: batch u / kBt - kVB is done)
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
      for (int u = lane; u < min(nt, kVS); u += 32) load_v(u, item_coord(p, si, b, (t0 + u) * kT));
      // the PV warps are done with batch j: lane t refills tile t's V slot
      for (int j = 0; j < nb; ++j) {
        if (lane < kBt) {
          const int u = j * kBt + lane;
          KvCoord kc{};
          if (u + kVS < nt) kc = item_coord(p, si, b, (t0 + u + kVS) * kT);  // overlaps the wait
          swait(pvdone + 8 * (j % kVB), uint32_t((j / kVB) & 1));
          if (u + kVS < nt) load_v(u + kVS, kc);
        }
        __syncwarp();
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
      const int t = t0 + u;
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
        float* rd = const_cast<float*>(red) + 64 * (i % (2 * kKS)) + warp * 16;
        rd[g] = ma;
        rd[g + 8] = mb;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(redfull + 8 * (i % (2 * kKS)));  // the K warp takes it from here
      // S -> stash slot i % kQ (each thread its fragments; the E warp of the same index reads them back)
      if (i >= kQ) swait(sempty + 8 * (i % kQ), uint32_t(((i / kQ) - 1) & 1));
      {
        const uint32_t sa = smem_u32(stash + ((i % kQ) * 128 + tid) * 8);
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(sa), "f"(sacc[0][0]), "f"(sacc[0][1]),
                     "f"(sacc[0][2]), "f"(sacc[0][3]) : "memory");
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(sa + 16), "f"(sacc[1][0]), "f"(sacc[1][1]),
                     "f"(sacc[1][2]), "f"(sacc[1][3]) : "memory");
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(sfull + 8 * (i % kQ));
      if (tid == 0) SPLIT_STAMP(1, u);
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
      if (et == 0) SPLIT_STAMP(9, u);
      {
        const uint32_t sa = smem_u32(stash + ((i % kQ) * 128 + et) * 8);
        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(sacc[0][0]), "=f"(sacc[0][1]), "=f"(sacc[0][2]),
                     "=f"(sacc[0][3]) : "r"(sa) : "memory");
        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(sacc[1][0]), "=f"(sacc[1][1]), "=f"(sacc[1][2]),
                     "=f"(sacc[1][3]) : "r"(sa + 16) : "memory");
      }
      // ---- p, P for this warp's columns once the tile's lazy step is known (this CTA's M warp: bias and alpha,
      //      slot u % kRM). The stash slot is released only after they are read: the M warp can then be at most
      //      kQ C tiles ahead of this read (kRM, kR >= kQ C).
      swait(mready + 8 * s, uint32_t((u / kR) & 1));
      if (et == 0) SPLIT_STAMP(3, u);
      const float bias[2] = {bias_s[(u % kRM) * 16 + g], bias_s[(u % kRM) * 16 + g + 8]};
      const float alpha = et < 16 ? alpha_s[(u % kRM) * 16 + et] : 0.0f;
      __syncwarp();
      if (lane == 0) mbar_arrive(sempty + 8 * (i % kQ));
      uint32_t pk[2][kJw];
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        const int r = g + 8 * h2;
#pragma unroll
        for (int jj = 0; jj < kJw; ++jj) {
          const int j = kJw * warp + jj;
          const float p0 = exp_col<V>(8 * j, affine(sacc[jj][2 * h2], p.scale_log2, bias[h2]));
          const float p1 = exp_col<V>(8 * j, affine(sacc[jj][2 * h2 + 1], p.scale_log2, bias[h2]));
          *reinterpret_cast<float2*>(ps_s + r * kPs + 8 * j + 2 * qd) = make_float2(p0, p1);
          pk[h2][jj] = pack_bf16x2(p0, p1);
        }
      }
      named_sync(2, 128);
      if (et == 0) SPLIT_STAMP(11, u);
      // ---- row sums: thread (row et / 8, stream k = et % 8), the leaf's C1
      {
        const float* pr = ps_s + (et >> 3) * kPs + (et & 7);
        float sk = pr[0];
#pragma unroll
        for (int j = 1; j < kT / 8; ++j) sk = add_ftz(sk, pr[8 * j]);
        sk = add_ftz(sk, __shfl_xor_sync(0xffffffffu, sk, 1));
        sk = add_ftz(sk, __shfl_xor_sync(0xffffffffu, sk, 2));
        sk = add_ftz(sk, __shfl_xor_sync(0xffffffffu, sk, 4));
        // ---- exchange slot u % kR: free once every PV warp of every CTA is done with tile u - kR
        if (u >= kR) swait(xfree + 8 * s, uint32_t(((u / kR) - 1) & 1));
        uint16_t* pb = reinterpret_cast<uint16_t*>(xslot(s) + kXP);
#pragma unroll
        for (int h2 = 0; h2 < 2; ++h2)
#pragma unroll
          for (int jj = 0; jj < kJw; ++jj)
            *reinterpret_cast<uint32_t*>(pb + (g + 8 * h2) * kPb + 8 * (kJw * warp + jj) + 2 * qd) = pk[h2][jj];
        if ((et & 7) == 0) reinterpret_cast<float*>(xslot(s) + kXSum)[et >> 3] = sk;
        if (et < 16) reinterpret_cast<float*>(xslot(s) + kXA)[et] = alpha;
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
  } else if (warp_id == kWR) {  // ---- R warp: batch j has landed (exchange slots and V slices) -> ready[j]
    const int nb = (nt + kBt - 1) / kBt;
    for (int j = 0; j < nb; ++j) {
      if (lane < 2 * kBt) {
        const int u = j * kBt + lane % kBt;
        if (u < nt) {
          if (lane < kBt) swait(xp + 8 * (u % kR), uint32_t((u / kR) & 1));
          else swait(vfull + 8 * (u % kVS), uint32_t((u / kVS) & 1));
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(ready + 8 * (j % kVB));
    }
  } else if (warp_id == kWM) {  // ---- M warp: the lazy-max chain (lane = row) -> bias and alpha of the own tiles
    RowState st;
    st.init();
    const int rl = lane & 15;  // lanes 16..31 repeat rows 0..15 and store nothing
    // Batches: tile u0 (blocking), then the following tiles whose maxima have already landed (non-blocking, at most
    // kG): a step is never held back by a later tile's maxima, and landed maxima are read together.
    for (int u0 = 0; u0 < nt;) {
      swait(xmx + 8 * (unsigned(u0) % kRM), (unsigned(u0) / kRM) & 1u);
      int n = 1;
      while (n < S::kG && u0 + n < nt &&
             mbar_test1(xmx + 8 * (unsigned(u0 + n) % kRM), (unsigned(u0 + n) / kRM) & 1u))
        ++n;
      float mx[S::kG];
#pragma unroll
      for (int j = 0; j < S::kG; ++j) mx[j] = j < n ? mring[(unsigned(u0 + j) % kRM) * 16 + rl] : 0.0f;
      if (lane == 0) SPLIT_STAMP(5, u0);
#pragma unroll
      for (int j = 0; j < S::kG; ++j) {
        if (j < n) {
          const unsigned u = unsigned(u0 + j);
          const TileStep ts = lazy_step(st, mx[j], p.scale_log2);
          if (u % C == unsigned(rank)) {  // own tile: its E warps send alpha with the tile's P
            if (lane < 16) {
              bias_s[(u % kRM) * 16 + lane] = ts.bias;
              alpha_s[(u % kRM) * 16 + lane] = ts.alpha;
            }
            __syncwarp();
            if (lane == 0) {
              mbar_arrive(mready + 8 * (u % kR));
              SPLIT_STAMP(8, u);
            }
          }
        }
      }
      if (lane == 0) SPLIT_STAMP(7, u0);
      u0 += n;
    }
    if (lane < 16) mfin[lane] = st.M;
    asm volatile("bar.arrive 3, %0;\n" ::"r"(32 * (S::kPvWarps + 1)) : "memory");
  } else {  // ---- PV warps: features [FS rank, FS (rank + 1)) of O, every tile
    const int w = warp_id - kWPV;
    if (w < S::kPvWarps) {  // (the other PV warps own nothing)
    float o[kNbw][4];
#pragma unroll
    for (int nn = 0; nn < kNbw; ++nn) o[nn][0] = o[nn][1] = o[nn][2] = o[nn][3] = 0.0f;
    float lr[2] = {0.0f, 0.0f};  // L of rows g, g + 8
    struct Frag {
      uint32_t pa[kPv][4];
      uint32_t bv[kPv][kNbw][2];
      float a[2], t[2];
    };
    // This lane's fragment offsets: P (rows 0..15, keys 16 kk..: + 32 kk bytes), the V slice (ldmatrix.trans).
    constexpr int kVq = kNbw >= 2 ? kNbw / 2 : 1;
    const uint32_t p_off = uint32_t(kXP + ((lane & 7) + 8 * ((lane >> 3) & 1)) * kPb * 2 + 16 * (lane >> 4));
    uint32_t v_offs[kPv][kVq];
#pragma unroll
    for (int kk = 0; kk < kPv; ++kk) {
      if constexpr (kNbw >= 2) {
#pragma unroll
        for (int np = 0; np < kVq; ++np) {
          const int m = lane >> 3;
          v_offs[kk][np] = v_off<FS>(16 * kk + (lane & 7) + 8 * (m & 1), kNbw * w + 2 * np + (m >> 1));
        }
      } else {
        v_offs[kk][0] = v_off<FS>(16 * kk + (lane & 7) + 8 * ((lane >> 3) & 1), w);
      }
    }
    // Tile fragments from its exchange slot `xs` and V slot `vs`: P, the V slice, alpha and the row sums.
    auto load_p = [&](uint32_t xs, Frag& f) {
#pragma unroll
      for (int kk = 0; kk < kPv; ++kk) ldsm_x4(xs + p_off + 32 * kk, f.pa[kk][0], f.pa[kk][1], f.pa[kk][2], f.pa[kk][3]);
    };
    auto load_v = [&](uint32_t vs, Frag& f) {
#pragma unroll
      for (int kk = 0; kk < kPv; ++kk) {
        if constexpr (kNbw >= 2) {
#pragma unroll
          for (int np = 0; np < kVq; ++np)
            ldsm_x4_t(vs + v_offs[kk][np], f.bv[kk][2 * np][0], f.bv[kk][2 * np][1], f.bv[kk][2 * np + 1][0],
                      f.bv[kk][2 * np + 1][1]);
        } else {
          uint32_t d2, d3;
          ldsm_x4_t(vs + v_offs[kk][0], f.bv[kk][0][0], f.bv[kk][0][1], d2, d3);  // matrices 2, 3 repeat 0, 1
        }
      }
    };
    auto load_at = [&](uint32_t xs, Frag& f) {
      f.a[0] = lds_f32(xs + kXA + 4 * g);
      f.a[1] = lds_f32(xs + kXA + 4 * (g + 8));
      f.t[0] = lds_f32(xs + kXSum + 4 * g);
      f.t[1] = lds_f32(xs + kXSum + 4 * (g + 8));
    };
    auto mma_k = [&](const Frag& f, int kk) {
#pragma unroll
      for (int nn = 0; nn < kNbw; ++nn) mma16816(o[nn], f.pa[kk], f.bv[kk][nn][0], f.bv[kk][nn][1]);
    };
    // Batches of kBt tiles; the rings hold whole batches (kR, kVS multiples of kBt), so batch j's slots and
    // barriers are a consecutive run, with one parity per ring.
    constexpr int kXB = kR / kBt;
    const int nb = (nt + kBt - 1) / kBt;
    auto xbase = [&](int j) { return x_a + uint32_t((j % kXB) * kBt) * kXBytes; };
    auto vbase = [&](int j) { return v_a + uint32_t((j % kVB) * kBt) * S::kVBytes; };
    // Batch j has landed (the R warp's ready[j % kVB]; it is at most kVB batches ahead of the PV warps).
    auto batch_test = [&](int j) { return mbar_test1(ready + 8 * (j % kVB), uint32_t((j / kVB) & 1)); };
    auto batch_wait = [&](int j) { swait(ready + 8 * (j % kVB), uint32_t((j / kVB) & 1)); };
    Frag f[2];
    // Batch j: tile u = j kBt + t uses f[t & 1] (kBt even). Rescale (tile 0: the +0 seed), then the tile's four
    // K16 updates with tile u + 1's loads in their shadow (past the last tile they read stale slots, never used).
    // Batch j + 1 is tested at the start, waited for only if it had not landed.
    auto batch = [&](int j, auto tail_c) {
      constexpr bool tail = decltype(tail_c)::value;
      const uint32_t xb = xbase(j), vb = vbase(j), xn = xbase(j + 1), vn = vbase(j + 1);
      const uint32_t ok = batch_test(j + 1);
#pragma unroll
      for (int t = 0; t < kBt; ++t) {
        const int u = j * kBt + t;
        if (tail && u >= nt) break;
        Frag& cur = f[t & 1];
        Frag& nxt = f[(t + 1) & 1];
        const uint32_t xs1 = t + 1 < kBt ? xb + uint32_t(t + 1) * kXBytes : xn;
        const uint32_t vs1 = t + 1 < kBt ? vb + uint32_t(t + 1) * S::kVBytes : vn;
        if (t > 0 || j > 0) {
#pragma unroll
          for (int nn = 0; nn < kNbw; ++nn) {
            o[nn][0] = rescale_o(o[nn][0], cur.a[0]);
            o[nn][1] = rescale_o(o[nn][1], cur.a[0]);
            o[nn][2] = rescale_o(o[nn][2], cur.a[1]);
            o[nn][3] = rescale_o(o[nn][3], cur.a[1]);
          }
        }
        if (t == 0 && w == 0 && lane == 0) SPLIT_STAMP(6, u);
        mma_k(cur, 0);
        if (t == kBt - 1 && !ok && j + 1 < nb) batch_wait(j + 1);
        load_p(xs1, nxt);
        mma_k(cur, 1);
        load_v(vs1, nxt);
        mma_k(cur, 2);
        load_at(xs1, nxt);
        lr[0] = add_ftz(mul_ftz(lr[0], cur.a[0]), cur.t[0]);
        lr[1] = add_ftz(mul_ftz(lr[1], cur.a[1]), cur.t[1]);
        mma_k(cur, 3);
      }
      __syncwarp();  // batch j is done (its fragments were consumed above): the V warp refills the batch's V slots;
                     // lane t frees tile t's exchange slot at its owner (after the local arrival, which would
                     // otherwise wait for the remote ones to complete)
      if (lane == 0) mbar_arrive(pvdone + 8 * (j % kVB));
      if (lane < kBt && j * kBt + lane < nt) {
        const int u = j * kBt + lane;
        arrive_remote(mapa(xfree + 8 * (u % kR), uint32_t(u % C)));
      }
    };
    if (nt > 0) {
      batch_wait(0);
      load_p(xbase(0), f[0]);
      load_v(vbase(0), f[0]);
      load_at(xbase(0), f[0]);
      const int nfull = nt / kBt;
      for (int j = 0; j < nfull; ++j) batch(j, std::false_type{});
      if (nfull * kBt < nt) batch(nfull, std::true_type{});
    }
    asm volatile("bar.sync 3, %0;\n" ::"r"(32 * (S::kPvWarps + 1)) : "memory");  // the M warp's final M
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
      const float L = lr[h2], M = mfin[r];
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
#ifdef HETERO_SPLIT_PROF
  __syncthreads();
  if (blockIdx.x < C && blockIdx.y == 0 && blockIdx.z == 0)
    for (int i = threadIdx.x; i < S::kProfE * S::kProfT; i += kThreads) g_split_prof[i / S::kProfT][rank][i % S::kProfT] = prof_s[i];
#endif
  cluster_sync();  // no CTA leaves while a peer may still copy into / arrive on its shared memory
}

}  // namespace split
