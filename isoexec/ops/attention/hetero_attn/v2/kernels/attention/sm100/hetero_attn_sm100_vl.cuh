/**
 * @file hetero_attn_sm100_vl.cuh -- the sm_100a kernels of hetero_attn_sm100.cuh on a
 * variable-length call (IsoExec addition; entry hetero_attn_fwd_varlen, varlen_entry.inc).
 *
 * NOT YET EXECUTED ON ANY DEVICE: written on a Hopper node, compiled for sm_100a only.
 *
 * hetero_attn_sm100.cuh is the upstream file, byte for byte: the dense kernels keep their device
 * code. The two kernels below are COPIES of its grid kernel and of its persistent (cluster launch
 * control) kernel in which a work item is (query block, sequence, kv head) and every length,
 * offset and block-table entry is read on the device (common/hetero_varlen.cuh,
 * hetero_varlen_items.cuh). OWNERSHIP ONLY (RECIPE §2.5): every numerical statement -- softmax_tile,
 * the QK / PV chains, the segment fold, the epilogue arithmetic -- is the shared code of
 * hetero_attn_sm100.cuh, called exactly as the dense kernels call it. To review: diff each copy
 * against its original; the differences are the `VL` branches (addressing), the item lookup and,
 * in the persistent kernel, next_item (items without work are skipped).
 */
#pragma once
#include "hetero_attn_sm100.cuh"
#include "hetero_varlen.cuh"
#include "hetero_varlen_items.cuh"

namespace hetero_sm100 {

/**
 * IsoExec variable-length entry (hetero_attn_fwd_varlen): the launch parameters of a kernel
 * instantiated with VL = true. A SEPARATE type, so that Params -- the parameter of every dense
 * kernel -- keeps the upstream layout and the dense kernels their upstream device code.
 * B = number of sequences, m_blocks = ceil(host bound on the query count / CTA tokens); Sq / Sk are
 * unused: each work item reads its sequence's own q_len / k_len from `vl` on the device
 * (hetero_varlen.cuh). out = [T, Hq, D], lse = [T, Hq] (token-major).
 */
struct ParamsVL : Params {
  hetero_attn::VarlenDesc vl = {nullptr, nullptr, nullptr, 0, 0, 0, 0};
  // Query head of packed row r of the launch: kv_head * hq_ratio + hq_off + r % G. hq_ratio is the
  // call's Hq / Hkv; a ratio that is not one of the kernel's packings is served as several launches
  // over disjoint query-head groups [hq_off, hq_off + G) (ownership only, RECIPE §2.5).
  int hq_ratio = 0, hq_off = 0;
  // Token coordinate past the K/V map's token axis: a sequence WITHOUT keys loads this (all-zero,
  // out-of-bounds) tile instead of reading a block-table entry it does not have.
  int kv_oob_token = 0;
  // VL: 1 = the rows of a sequence's last V tile at or past its k_len are overwritten with +0 in
  // shared memory before the tile is published to the MMA issuer (zero_v_tail below).
  int vl_zero_v_tail = 0;
  // VL: index space of the grid (hetero_varlen_items.cuh): 0 rectangle (m_blocks x nseq x Hkv),
  // 1 compact ((T / cta tokens + nseq) x Hkv). Chosen on the host from the bounds.
  int vl_compact = 0;
  // VL: min(the host bound max_seqlen_k, the keys the K/V tensors or a block-table row can address). A sequence
  // with more keys is POISONED (vl_seq below): the grids, segment counts and fold workspaces were sized for at
  // most this many keys.
  int vl_max_k = 0x7fffffff;
};

/**
 * IsoExec, variable-length calls: sequence b's lengths. A sequence whose key count exceeds `vl_max_k` (the caller
 * understated max_seqlen_k) fails loudly instead of being served from grids sized for fewer keys: `dead` is set,
 * the sequence is run as one WITHOUT keys (k_len = 0: no block-table entry and no K/V row of it is read -- the
 * existing no-key route) and its rows are stored as NaN (out and lse) by the epilogues. Same result as the
 * sm_90a kernel (fa3/tile_scheduler.hpp) and the decode kernel (decode/ext.cu: item_poisoned).
 */
__device__ __forceinline__ hetero_attn::SeqInfo vl_seq(const ParamsVL& params, int b, bool& dead) {
  hetero_attn::SeqInfo s = hetero_attn::seq_info(params.vl, b);
  dead = s.k_len > params.vl_max_k;
  if (dead) s.k_len = 0;
  return s;
}
/** A poisoned sequence's stored words: two bf16 quiet NaNs / one f32 quiet NaN. */
constexpr uint32_t kVlPoisonBf16x2 = 0x7FC07FC0u;
__device__ __forceinline__ float vl_poison_f32() { return __uint_as_float(0x7FC00000u); }

/**
 * IsoExec, variable-length calls: rows [first_row, rows) of a V tile := +0 (all `chunks` 64-feature
 * chunks). RECIPE §2.1 reads V at or past a sequence's keys as +0; the dense entries get that from
 * the TMA out-of-bounds fill, a tile read from a page or from the packed tensor holds whatever
 * follows the sequence there. Its P is +0 either way; only the SIGN of an all-zero P V sum can see
 * the difference. Layout: a chunk is `rows` lines of 128 B (64 BF16); the 128 B swizzle permutes
 * 16 B units inside a line, so row r of a chunk is exactly the line at 128 r. Called by the
 * completion publisher between the tile's TMA completion and its values_ready arrival; the proxy
 * fence orders these generic-proxy stores before the MMA's reads of the tile.
 */
__device__ __forceinline__ void zero_v_tail(uint16_t* tile, int chunks, int rows, int first_row) {
  if (first_row >= rows) return;
  if (first_row < 0) first_row = 0;
  #pragma unroll 1
  for (int chunk = 0; chunk < chunks; ++chunk) {
    uint4* const line = reinterpret_cast<uint4*>(tile + chunk * rows * 64);
    #pragma unroll 1
    for (int i = first_row * 8; i < rows * 8; ++i) line[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

/** SegFold (hetero_attn_sm100.cuh) with the backing-slot size as a template parameter: kSlotQuads =
 *  float4 per slot = (head dim / 4) x 128 rows. A COPY of that struct, identical but for
 *  kSegSlotQuads -> kSlotQuads; the head-dim-256 kernel uses SegFoldT<64 * 128>. */
template <int kSlotQuads>
struct SegFoldT {
  SegTreeCounter<SegNode, kSegMaxDepth> ctr;
  int nrec;  // merges recorded for the pending O replay
  int src;   // chain source: -1 = the TMEM accumulator, else a backing slot
  int rslot[kSegMaxDepth];
  float rsa[kSegMaxDepth], rsb[kSegMaxDepth];
  float4* row_base;  // backing slot 0, feature quad 0, this row

  __device__ __forceinline__ void init(float4* base) {
    ctr.init();
    nrec = 0;
    src = -1;
    row_base = base;
  }
  __device__ __forceinline__ float4* slot_at(int s, int col) const {
    return row_base + s * kSlotQuads + (col >> 2) * 128;
  }
  __device__ __forceinline__ auto recorder(float scale_log2) {
    return [this, scale_log2](SegNode& a, const SegNode& b) {
      const MergeScales s = merge_scales(a.M, b.M, scale_log2);  // §2.6.3
      rslot[nrec] = a.slot;
      rsa[nrec] = s.sa;
      rsb[nrec] = s.sb;
      ++nrec;
      a.L = merge_l(a.L, b.L, s);
      a.M = s.M;
      a.slot = -1;  // the result is the (unmaterialized) chain
    };
  }
  /** Push the leaf (M, L, O = TMEM accumulator), ascending segment order: scalar part + records. */
  __device__ __forceinline__ void push_leaf(float M, float L, float scale_log2) {
    nrec = 0;
    src = -1;
    ctr.push(SegNode{M, L, -1}, recorder(scale_log2));
  }
  /** After push_leaf at a boundary: the chain's slot (its stack position). */
  __device__ __forceinline__ int materialize() {
    const int d = ctr.top - 1;
    ctr.stk[d].slot = d;
    return d;
  }
  /** Root (count() >= 1). `pushed`: push_leaf ran for the TMEM leaf; otherwise the top node is
   *  materialized in its slot and becomes the chain source. */
  __device__ __forceinline__ SegNode finish(bool pushed, float scale_log2) {
    if (!pushed) {
      nrec = 0;
      SegNode& t = ctr.stk[ctr.top - 1];
      src = t.slot;
      t.slot = -1;
    }
    return ctr.finish(recorder(scale_log2));
  }
  __device__ __forceinline__ bool trivial() const { return nrec == 0 && src < 0; }
  /** O replay on features [col, col + N): `v` holds the TMEM accumulator's values there. */
  template <int N>
  __device__ __forceinline__ void replay(int col, float (&v)[N]) const {
    static_assert(N % 4 == 0, "chunk of feature quads");
    if (src >= 0) {
      const float4* p = slot_at(src, col);
      #pragma unroll
      for (int i = 0; i < N / 4; ++i) {
        const float4 x = __ldcg(p + i * 128);
        v[4 * i] = x.x; v[4 * i + 1] = x.y; v[4 * i + 2] = x.z; v[4 * i + 3] = x.w;
      }
    }
    #pragma unroll 1
    for (int r = 0; r < nrec; ++r) {
      const MergeScales s{0.0f, rsa[r], rsb[r]};
      const float4* p = slot_at(rslot[r], col);
      #pragma unroll
      for (int i = 0; i < N / 4; ++i) {
        const float4 x = __ldcg(p + i * 128);
        v[4 * i] = merge_o(x.x, v[4 * i], s);  // left = the lower segment range (§2.6.3)
        v[4 * i + 1] = merge_o(x.y, v[4 * i + 1], s);
        v[4 * i + 2] = merge_o(x.z, v[4 * i + 2], s);
        v[4 * i + 3] = merge_o(x.w, v[4 * i + 3], s);
      }
    }
  }
  template <int N>
  __device__ __forceinline__ void store(int s, int col, const float (&v)[N]) const {
    float4* p = slot_at(s, col);
    #pragma unroll
    for (int i = 0; i < N / 4; ++i)
      __stcg(p + i * 128, make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]));
  }
};

/**
 * hetero_attn_sm100_kernel (hetero_attn_sm100.cuh) on a variable-length call: a COPY of that function
 * with VL = true; every difference from it is behind `VL` (a constant here). A work
 * item is (query block, sequence, kv head); `Sq` / `Sk` below are the SEQUENCE's q_len / k_len read
 * from Params::vl, the Q tile is read from the packed [T, Hq, 128] tensor at row q0 + token, the K/V
 * tiles straight from the paged cache (block = table[b][key / page], token = key % page) or from the
 * packed [Tk, Hkv, 128] tensor (token = k0 + key), and out / lse are token-major. Ownership only:
 * every `if constexpr (VL)` below is addressing; masking is the dense kernel's (a row's `limit` is
 * its last valid key, the tile holding it and every later tile are masked by replacement, §2.1), so
 * K rows at or past k_len are never observed and V rows there are multiplied by P = +0.
 */
template <int G, uint64_t EMU, bool CAUSAL, uint64_t OPT>
__global__ __launch_bounds__(threads_of<OPT>(), 1) void hetero_attn_sm100_vl_kernel(
    const __grid_constant__ CUtensorMap mapq,
    const __grid_constant__ CUtensorMap mapk,
    const __grid_constant__ CUtensorMap mapv,
    const ParamsVL params) {
  constexpr bool VL = true;
  static_assert(G == 1 || G == 2 || G == 4 || G == 8 || G == 16, "GQA ratio");
  static_assert(!VL || !(OPT & (kOpt2Cta | kOptPair | kOptCorr | kOptDescending | kOptQkSplit |
                                kOptNoKVLoad | kOptTwoIssuers | kOptProfile | kOptCycles |
                                kOptTrace | kOptTraceSm | kOptTraceMma)),
                "VL: production grid schedules only");
  constexpr int wave_tokens = 128 / G;
  constexpr int cta_tokens = 2 * wave_tokens;
  constexpr bool descending = (OPT & kOptDescending) != 0;
  extern __shared__ __align__(1024) unsigned char storage[];
  auto& s = *reinterpret_cast<Shared*>(storage);
  __shared__ __align__(8) uint64_t loaded_q[2], loaded_k[kKVMax], loaded_v[kKVMax];
  __shared__ __align__(8) uint64_t keys_ready[kKVMax], values_ready[kKVMax];
  __shared__ __align__(8) uint64_t qk_done[2][kKVMax], pv_done[2][kKVMax];
  __shared__ __align__(8) uint64_t probabilities[2][4];
  __shared__ __align__(8) uint64_t seq[2][4];
  __shared__ __align__(8) uint64_t s_loaded[2];  // kOptQkSplit: S(u) of wave w is in registers
  __shared__ __align__(8) uint64_t query_ready[2], output_ready[2];
  // Pair mode: [K/V][slot] "this slot is free in both CTAs" (one arrival from each CTA's producer).
  __shared__ __align__(8) uint64_t kv_free[2][kKV];
  // kOptCorr: softmax -> correction stats. stats_ready[w][u & 1] / alpha_of[w][u & 1][row] per tile
  // (double-buffered: softmax(u + 2) needs PV(u), which needs the correction's arrival for u, which
  // follows its read of alpha(u)); final_ready[w] / final_lm[w][0 = L, 1 = M][row] once.
  __shared__ __align__(8) uint64_t stats_ready[2][2], final_ready[2], stats_free[2][2];
  __shared__ float alpha_of[2][2][128];
  __shared__ float final_lm[2][2][128];
  __shared__ uint32_t tmem_slot;
  static_assert(!((OPT & kOptPair) && (OPT & (kOptDescending | kOptNoKVLoad))),
                "pair mode multicasts ascending tiles");
  constexpr bool two = (OPT & kOpt2Cta) != 0;
  constexpr bool corr = (OPT & kOptCorr) != 0;
  constexpr int PROD = producer_base<OPT>();
  constexpr int kIssuerOff = (OPT & kOptIssuer9) ? 32 : 0;  // MMA issuer thread = PROD + this
  static_assert(!(OPT & kOptIssuer9) || !(OPT & (kOptTwoIssuers | kOpt2Cta)), "issuer placement");
  // TMEM is allocated (and freed) by warp 0, or under kOptCorr without kOpt2Cta by the correction's
  // first warp, which is the last TMEM reader.
  // kOptCorrIdle (diagnostic): the four-role layout, but the softmax keeps the rescale (SOPT).
  constexpr bool handoff = corr && !(OPT & kOptCorrIdle);
  constexpr bool hybrid = handoff && (OPT & kOptCorrHybrid) != 0;
  constexpr uint64_t SOPT = handoff ? OPT : (OPT & ~kOptCorr);
  constexpr bool corr_epi = handoff && !(OPT & kOptCorrSoftEpi);  // the correction writes O
  constexpr int ALLOC = (corr_epi && !two) ? 256 : 0;
  constexpr int KVS = kv_stages<OPT>();
  static_assert(!two || (!CAUSAL && !(OPT & (kOptPair | kOptDescending | kOptNoKVLoad |
                                              kOptSeq | kOptProfile)) && (OPT & kOptFlatVote)),
                "kOpt2Cta: non-causal production-style schedules only");
  // K/V slot base: full 128 x 128 tiles, or (kOpt2Cta) this CTA's 16 KB halves, 4 stages.
  auto kslot = [&](int slot) { return two ? s.k[0] + slot * 64 * 128 : s.k[slot]; };
  constexpr bool seg = (OPT & kOptSeg) != 0;
  static_assert(!seg || !(OPT & (kOpt2Cta | kOptPair | kOptCorr | kOptDescending | kOptQkSplit)),
                "kOptSeg: production schedules only");
  // §2.6: tile u opens a segment iff u % seg_tiles == 0; its PV is then issued accumulate-off.
  // (Tracked with a running "next segment start" instead of a modulo: an integer division costs a
  // MUFU.RCP on the softmax's critical unit.) pv_accumulate: call once per tile, ascending.
  const int seg_tiles = seg ? params.seg_tiles : 1;
  int pv_next_open = 0;
  auto pv_accumulate = [&](int update) {
    if constexpr (seg) {
      if (update != pv_next_open) return true;
      pv_next_open += seg_tiles;
      return false;
    } else {
      return update != 0;
    }
  };
  std::conditional_t<seg, SegFold, char> fold;  // kOptSeg: the row's tree (softmax threads)
  bool seg_replay = false;                       // kOptSeg: the epilogue replays fold's O merges
  auto vslot = [&](int slot) { return two ? s.k[0] + (KVS + slot) * 64 * 128 : s.v[slot]; };

  const int thread = threadIdx.x;
  const unsigned long long trace_t0 = params.cta_trace ? global_ns() : 0;
  const int row = thread & 127;
  // Work item: longest causal extent first (LPT), then (batch, kv head).
  constexpr bool pair = (OPT & kOptPair) != 0;
  const int bh_count = params.B * params.Hkv;
  // Pair mode: cluster c = (pair index mp, bh) owns query blocks m_blocks-1-2mp (rank 0) and
  // m_blocks-2-2mp (rank 1); with an odd block count the last pair's rank 1 is empty.
  const uint32_t rank = (pair || two) ? cluster_rank() : 0;
  const int item = (pair || two) ? int(blockIdx.x) >> 1 : int(blockIdx.x);
  // VL: (sequence, query block, kv head) of this grid index; an index without work leaves here
  // (every thread of the CTA: nothing was initialized, allocated or written).
  VlWork vw = {0, 0, 0};
  SeqInfo vseq = {0, 0, 0, 0};
  bool vdead = false;  // VL: the sequence has more keys than the host bound (vl_seq): NaN rows
  int vl_q_head0 = 0;
  if constexpr (VL) {
    vw = vl_work(params.vl, params.vl_compact, params.m_blocks, params.Hkv, cta_tokens,
                 int(blockIdx.x));
    if (vw.block < 0) return;
    // The sequence's lengths and offsets, read here once per thread.
    vseq = vl_seq(params, vw.seq, vdead);
    vl_q_head0 = vw.kv_head * params.hq_ratio + params.hq_off;
  }
  const int m_block = VL ? vw.block
                         : (pair || two) ? params.m_blocks - 1 - 2 * (item / bh_count) - int(rank)
                                         : params.m_blocks - 1 - item / bh_count;
  const int bh = item % bh_count;
  const int batch = VL ? vw.seq : bh / params.Hkv, kv_head = VL ? vw.kv_head : bh % params.Hkv;
  // VL: `batch` is the sequence; its lengths and offsets are read here, once per thread.
  const int Sq = VL ? vseq.q_len : params.Sq, Sk = VL ? vseq.k_len : params.Sk;
  // VL: the grid is sized from the host bound; a block past this sequence's queries has no work
  // (every thread of the CTA leaves here: nothing was initialized, allocated or written).
  if (VL && m_block * cta_tokens >= Sq) return;
  // Query head of row 0 of the item, and where (token row 0, batch) of the item live in Q / out.
  const int q_head0 = VL ? vl_q_head0 : kv_head * G;
  const int q_token0 = VL ? vseq.q0 : 0;   // added to a token index of the sequence
  const int q_batch = VL ? 0 : batch;      // Q map batch coordinate
  // Where K/V tile `key_begin` of the item lives: (token coordinate, batch / block coordinate).
  // VL paged: one integer division per tile, on the TMA submitter thread only.
  auto kv_token = [&](int key_begin, int& block) {
    if constexpr (VL) {
      if (key_begin >= Sk) {  // only for a sequence without keys (its one tile is fully masked)
        block = 0;
        return params.kv_oob_token;
      }
      const KvCoord c = kv_coord(params.vl, vseq, batch, key_begin);
      block = c.blk;
      return c.key;
    } else {
      block = batch;
      return key_begin;
    }
  };
  // Tiles a CTA runs: up to the last tile with a valid key for its last live token (§2.2).
  auto updates_of = [&](int mb) {
    if (mb < 0) return 0;
    const int last_token = min(mb * cta_tokens + cta_tokens - 1, Sq - 1);
    const int lk = last_key<CAUSAL>(last_token, Sq, Sk);
    return lk < 0 ? 1 : lk / 128 + 1;
  };
  // kOpt2Cta (non-causal): every CTA, including an empty rank 1 (m_block -1), runs all tiles.
  const int updates = updates_of(two ? max(m_block, 0) : m_block);
  // Pair mode: tiles 0 .. shared-1 are multicast (both CTAs run them; never true for an empty peer).
  const int n_shared = pair ? min(updates, updates_of(m_block + (rank == 0 ? -1 : 1))) : 0;
  if (pair && m_block < 0) return;  // empty CTA: its peer runs alone (n_shared == 0), no cluster ops
  const int token_begin = m_block * cta_tokens;
  const int waves = (two || token_begin + wave_tokens < Sq) ? 2 : 1;
  const int peer_block = m_block + (rank == 0 ? -1 : 1);
  const int peer_waves = peer_block * cta_tokens + wave_tokens < Sq ? 2 : 1;
  auto tile_of = [&](int update) { return descending ? updates - 1 - update : update; };
  // Single-wave CTAs double-buffer S/P in the idle wave's TMEM slot (see the MMA issuer).
  const bool ahead = !two && (OPT & kOptAhead1) != 0 && waves == 1;
  // R8 (§2.2): wave 0's last valid key can lie one tile before the CTA's last tile (G = 1, or a
  // causal offset Sk - Sq not a multiple of 128); that tile is fully masked for wave 0, so wave 0
  // does not run it (its QK / PV are replaced by empty commits, its P arrivals by
  // skip_tile_arrivals). Tiles after T_r are optional, so the bits are unchanged.
  // (Grid kernel: disabled -- the A/B showed +0.5-1.5 % on the long G = 1 grid path; see R8 LOG.)
  constexpr bool skip0 = false && CAUSAL && skip_wave0_ok<G, OPT>();
  const int u0 = [&] {
    if (!skip0 || waves != 2) return updates;
    const int lk = last_key<CAUSAL>(min(token_begin + wave_tokens - 1, Sq - 1), Sq, Sk);
    return min(updates, lk < 0 ? 1 : lk / 128 + 1);
  }();

  if (thread == 0) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      init_barrier(&loaded_q[i], 1);
      init_barrier(&query_ready[i], 1);
      init_barrier(&output_ready[i], 1);
    }
    #pragma unroll
    for (int i = 0; i < KVS; ++i) {
      init_barrier(&loaded_k[i], 1);
      init_barrier(&loaded_v[i], 1);
      init_barrier(&keys_ready[i], 1);
      init_barrier(&values_ready[i], 1);
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      #pragma unroll
      for (int j = 0; j < KVS; ++j) {
        init_barrier(&qk_done[i][j], 1);
        init_barrier(&pv_done[i][j], 1);
      }
      // [0]: "P first half stored" + "O rescaled (or no rescale)" from each of 4 warps (of both
      // CTAs under kOpt2Cta: the leader's MMA consumes both CTAs' P).
      init_barrier(&probabilities[i][0], two ? 16 : 8);
      init_barrier(&probabilities[i][1], two ? 8 : 4);
      init_barrier(&probabilities[i][2], two ? 8 : 4);
      init_barrier(&probabilities[i][3], two ? 8 : 4);
      #pragma unroll
      for (int j = 0; j < 4; ++j) init_barrier(&seq[i][j], 1);
      init_barrier(&s_loaded[i], 4);
      #pragma unroll
      for (int j = 0; j < kKV; ++j) init_barrier(&kv_free[i][j], waves + peer_waves);
      if constexpr (corr) {
        init_barrier(&stats_ready[i][0], 4);
        init_barrier(&stats_ready[i][1], 4);
        init_barrier(&stats_free[i][0], 4);
        init_barrier(&stats_free[i][1], 4);
        init_barrier(&final_ready[i], 4);
      }
    }
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  // Pair mode: the peer's barriers must be initialized before any multicast lands in them.
  if (two || (pair && n_shared > 0)) synchronize_cluster();
  else synchronize_cta();
  // One K or V tile into its slot: multicast halves (this CTA's chunk = its rank) while both CTAs
  // run the tile, else both chunks locally. Either way 32 KB land in this CTA's slot.
  auto load_kv = [&](bool is_key, int update) {
    const int slot = update % KVS;
    uint64_t* barrier = is_key ? &loaded_k[slot] : &loaded_v[slot];
    uint16_t* target = is_key ? kslot(slot) : vslot(slot);
    const int key_begin = tile_of(update) * 128;
    if constexpr (two) {
      // K: keys 64 rank .. +63 of the tile, both feature chunks (map token box 64). V: feature
      // chunk `rank` of all 128 keys. 16 KB per CTA, 32 KB counted on the leader's barrier.
      if (rank == 0) expect_tx(barrier, 32768);
      if (is_key) {
        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk)
          load_tile_pair(mapk, target + chunk * 64 * 64, barrier, chunk, kv_head,
                         key_begin + 64 * int(rank), batch);
      } else {
        load_tile_pair(mapv, target, barrier, int(rank), kv_head, key_begin, batch);
      }
      return;
    }
    // (Select the tensor map by branching, never `is_key ? mapk : mapv`: a runtime select of two
    // __grid_constant__ maps can make the compiler hand TMA a local-memory copy of the descriptor.)
    auto issue = [&](const CUtensorMap& map) {
      if (pair && update < n_shared && !params.no_multicast) {
        load_tile_multicast(map, target + rank * 128 * 64, barrier, int(rank), kv_head, key_begin,
                            batch, uint16_t(3));
      } else {
        int block;
        const int token = kv_token(key_begin, block);
        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk)
          load_tile(map, target + chunk * 128 * 64, barrier, chunk, kv_head, token, block);
      }
    };
    expect_tx(barrier, 32768);
    if (is_key) issue(mapk);
    else issue(mapv);
  };
  if (thread == PROD + 64) {
    // Prologue order Q0, K(first), Q1, K(second), each on its own barrier.
    const int q_head = q_head0;
    if constexpr (two) {
      // Both CTAs' Q waves on the leader's barriers (an empty CTA's tokens are out of range:
      // TMA zero-fills them and still counts the bytes).
      #pragma unroll
      for (int w = 0; w < 2; ++w) {
        if (rank == 0) expect_tx(&loaded_q[w], 4 * 16384);
        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk)
          load_tile_pair(mapq, s.q[w] + chunk * 128 * 64, &loaded_q[w], chunk, q_head,
                         token_begin + w * wave_tokens, batch);
        if (w == 0) load_kv(true, 0);
      }
      if (updates > 1) load_kv(true, 1);
    } else {
    expect_tx(&loaded_q[0], 2 * 16384);
    #pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk)
      load_tile(mapq, s.q[0] + chunk * 128 * 64, &loaded_q[0], chunk, q_head,
                q_token0 + token_begin, q_batch);
    load_kv(true, 0);
    if (waves == 2) {
      expect_tx(&loaded_q[1], 2 * 16384);
      #pragma unroll
      for (int chunk = 0; chunk < 2; ++chunk)
        load_tile(mapq, s.q[1] + chunk * 128 * 64, &loaded_q[1], chunk, q_head,
                  q_token0 + token_begin + wave_tokens, q_batch);
    }
    if (updates > 1) load_kv(true, 1);
    }
  }
  if (thread >= ALLOC && thread < ALLOC + 32) {
    if constexpr (two)
      asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0],%1;"
                   :: "r"(shared_address(&tmem_slot)), "r"(512) : "memory");
    else
      asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1;"
                   :: "r"(shared_address(&tmem_slot)), "r"(512) : "memory");
  }
  synchronize_cta();
  const uint32_t tmem = tmem_slot;

  // Instruction descriptor: BF16 x BF16 -> FP32, K-major A; M = 128 (or 256 = the CTA pair).
  constexpr uint32_t mma_m = two ? 256u : 128u;
  constexpr uint32_t base_instruction = (1u << 4) | (1u << 7) | (1u << 10) | ((mma_m / 16) << 24);
  constexpr uint32_t qk_instruction = base_instruction | ((128u / 8) << 17);
  constexpr uint32_t pv_instruction = base_instruction | ((128u / 8) << 17) | (1u << 16);
  static_assert(two || (qk_instruction == 0x08200490u && pv_instruction == 0x08210490u));

  float maximum = -CUDART_INF_F;
  float denominator = 0.0f;

  // Epilogue of one row (§2.4): `prow` = 128 * wave + row is the CTA tile row. The staging tile
  // overlays s.q and the start of s.k[0]: every QK has retired when a wave's last PV has (the MMA
  // unit completes in order, and the last QK precedes wave 0's last PV in issue order).
  uint16_t* const stage = reinterpret_cast<uint16_t*>(storage);
  auto write_output = [&](int wave, int prow, float denominator, float maximum) {
    const int r = prow & 127;
    const int wave_token = token_begin + wave * wave_tokens;
    constexpr bool fast_final = (OPT & kOptFastFinal) != 0;
    float inverse;
    if constexpr (fast_final) {
      asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(inverse) : "f"(denominator));
    } else {
      inverse = finalize_inv(denominator);
    }
    const int token = wave_token + r / G;
    const int head = q_head0 + r % G;
    const bool live = token >= 0 && token < Sq;  // token < 0: empty kOpt2Cta CTA
    #pragma unroll
    for (int col = 0; col < 128; col += 16) {
      float values[16];
      load16(tmem + output_column(wave) + col, values);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int block = 0; block < 2; ++block) {
        uint4 line;
        uint32_t* words = reinterpret_cast<uint32_t*>(&line);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float lo = values[block * 8 + 2 * j], hi = values[block * 8 + 2 * j + 1];
          multiply_pair<(OPT & kOptFtzRescale) != 0>(lo, hi, inverse);
          words[j] = vdead ? kVlPoisonBf16x2 : (!fast_final && inverse == 0.0f) ? 0u : pack_bf16x2(lo, hi);
        }
        *reinterpret_cast<uint4*>(stage + prow * 136 + col + block * 8) = line;
      }
    }
    if constexpr (!(OPT & kOptNoLse)) {
      if (live) {
        // dense: lse [B, Hq, Sq]; VL: lse [T, Hq], row q0 + token of the packed call
        const int64_t at = VL ? int64_t(q_token0 + token) * params.Hq + head
                              : (int64_t(batch) * params.Hq + head) * Sq + token;
        params.lse[at] = vdead ? vl_poison_f32() : finalize_lse(maximum, denominator, params.scale_log2);
      }
    }
    __syncwarp();
    // Coalesced store: a warp's 32 rows, 16 B per lane per step, two rows per step.
    const int lane = prow & 31;
    const int warp_row0 = r & ~31;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int rl = 2 * i + (lane >> 4);
      const int col = (lane & 15) * 8;
      const int rr = warp_row0 + rl;
      const int t = wave_token + rr / G;
      const int h = q_head0 + rr % G;
      // VL: rows of the tile past the sequence's last query (the next sequence's rows, or rows past
      // the tensor) were computed and are NOT stored: t < Sq is the sequence's own q_len.
      const int64_t out_row = VL ? int64_t(q_token0 + t) : int64_t(batch) * Sq + t;
      if (t >= 0 && t < Sq)
        *reinterpret_cast<uint4*>(params.out + (out_row * params.Hq + h) * 128 + col) =
            *reinterpret_cast<const uint4*>(stage + ((prow & ~31) + rl) * 136 + col);
    }
  };

  if (thread >= PROD) {
    // Register redistribution (FA4 does the same): producer warpgroup gives registers to the
    // two softmax warpgroups.
    if constexpr (corr)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(corr_regs_other<OPT>()));
    else if constexpr (!(OPT & kOptNoMaxnreg))
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(regs_other<OPT>()));
    if (pair && thread == PROD + 64) {
      // Same load order (K0, K1, V0, K2, V1, ...), extended by "virtual" events up to
      // n_shared + kKV - 1: event u >= kKV reuses the slot of u - kKV. While u - kKV was a shared
      // tile, both CTAs must have retired it before either multicasts into the slot, and before
      // either CTA may exit (so no multicast or MMA-commit arrival ever targets an exited CTA):
      // kv_free[K/V][slot] collects one tcgen05.commit arrival per wave of each CTA (the MMA
      // issuer multicasts them, see release() below). Otherwise only the local consumer matters.
      const int events = max(updates, n_shared > 0 ? n_shared + kKV : 0);
      for (int ordinal = 2; ordinal <= 2 * events; ++ordinal) {
        const bool is_key = (ordinal & 1) != 0;
        const int update = is_key ? (ordinal + 1) / 2 : ordinal / 2 - 1;
        if (update >= events) continue;
        const int slot = update % kKV, cycle = update / kKV;
        if (update >= kKV) {
          if (update - kKV < n_shared) {
            wait_cluster(&kv_free[is_key ? 0 : 1][slot], (cycle - 1) & 1);
          } else {
            // update - kKV < updates always holds here: this CTA's own consumer of the slot.
            uint64_t (*done)[kKVMax] = is_key ? qk_done : pv_done;
            wait(&done[0][slot], (cycle - 1) & 1);
            if (waves == 2) wait(&done[1][slot], (cycle - 1) & 1);
          }
        }
        if (update < updates) load_kv(is_key, update);
      }
    } else if (thread == PROD + 64) {
      // Load order K0, K1, V0, K2, V1, ..., Vlast.
      for (int ordinal = (updates > 1 ? 2 : 1); ordinal < 2 * updates; ++ordinal) {
        const bool is_key = (ordinal & 1) != 0 && ordinal < 2 * updates - 1;
        const int update = is_key ? (ordinal + 1) / 2 : (ordinal - 1) / 2;
        const int slot = update % KVS, cycle = update / KVS;
        const int key_begin = tile_of(update) * 128;
        if constexpr (two) {
          // Slot reuse: the leader's commits for both waves land in both CTAs (commit_pair).
          if (update >= KVS) {
            uint64_t (*done)[kKVMax] = is_key ? qk_done : pv_done;
            wait(&done[0][slot], (cycle - 1) & 1);
            wait(&done[1][slot], (cycle - 1) & 1);
          }
          load_kv(is_key, update);
          continue;
        }
        if (is_key) {
          if (update >= kKV) {
            wait(&qk_done[0][slot], (cycle - 1) & 1);
            if (waves == 2) wait(&qk_done[1][slot], (cycle - 1) & 1);
          }
          if ((OPT & kOptNoKVLoad) && update >= kKV) { arrive_local(&loaded_k[slot]); continue; }
          expect_tx(&loaded_k[slot], 32768);
          int block;
          const int token = kv_token(key_begin, block);
          #pragma unroll
          for (int chunk = 0; chunk < 2; ++chunk)
            load_tile(mapk, s.k[slot] + chunk * 128 * 64, &loaded_k[slot], chunk, kv_head,
                      token, block);
        } else {
          if (update >= kKV) {
            wait(&pv_done[0][slot], (cycle - 1) & 1);
            if (waves == 2) wait(&pv_done[1][slot], (cycle - 1) & 1);
          }
          if ((OPT & kOptNoKVLoad) && update >= kKV) { arrive_local(&loaded_v[slot]); continue; }
          expect_tx(&loaded_v[slot], 32768);
          int block;
          const int token = kv_token(key_begin, block);
          #pragma unroll
          for (int chunk = 0; chunk < 2; ++chunk)
            load_tile(mapv, s.v[slot] + chunk * 128 * 64, &loaded_v[slot], chunk, kv_head,
                      token, block);
        }
      }
    } else if (thread == PROD + 96 && (!two || rank == 0)) {
      // (kOpt2Cta: the leader publishes for the pair; kOptPair: every CTA publishes its own.)
      // Completion publisher: fixed order so values_ready(u) implies K(u+1) landed.
      wait(&loaded_q[0], 0);
      arrive_local(&query_ready[0]);
      wait(&loaded_k[0], 0);
      arrive_local(&keys_ready[0]);
      if (waves == 2) {
        wait(&loaded_q[1], 0);
        arrive_local(&query_ready[1]);
      }
      for (int ordinal = 1; ordinal < 2 * updates; ++ordinal) {
        const bool is_key = (ordinal & 1) != 0 && ordinal < 2 * updates - 1;
        const int update = is_key ? (ordinal + 1) / 2 : (ordinal - 1) / 2;
        const int slot = update % KVS, phase = (update / KVS) & 1;
        if (is_key) {
          wait(&loaded_k[slot], phase);
          arrive_local(&keys_ready[slot]);
        } else {
          wait(&loaded_v[slot], phase);
          if constexpr (VL) {
            // §2.1: V at or past the sequence's keys reads +0 (VL: no descending order, the tile
            // of `update` starts at key 128 update).
            if (params.vl_zero_v_tail) zero_v_tail(s.v[slot], 2, 128, Sk - update * 128);
          }
          arrive_local(&values_ready[slot]);
        }
      }
    } else if (two && thread == PROD) {
      // kOpt2Cta: the leader issues every M = 256 MMA for both CTAs; its commits arrive in both.
      if (rank == 0) {
        auto qk = [&](int wave, int slot) {
          qk_sequence128_2(tmem + score_column(wave), descriptor(s.q[wave], false),
                           descriptor(kslot(slot), false), qk_instruction);
          commit_pair(&qk_done[wave][slot]);
        };
        wait(&query_ready[0], 0);
        wait(&keys_ready[0], 0);
        qk(0, 0);
        wait(&query_ready[1], 0);
        qk(1, 0);
        for (int update = 0; update < updates; ++update) {
          const int slot = update % KVS, parity = update & 1, next = (update + 1) % KVS;
          #pragma unroll 1
          for (int wave = 0; wave < 2; ++wave) {
            wait_cluster(&probabilities[wave][0], parity);
            // values_ready(u) also implies K(u + 1) landed (publisher order).
            wait(&values_ready[slot], (update / KVS) & 1);
            const uint32_t out = tmem + output_column(wave);
            const uint32_t probability = tmem + score_column(wave);
            const uint64_t values = descriptor(vslot(slot), true);
            const bool accumulate = update != 0;
            if constexpr (OPT & kOptSplit3) {
              pv_keys_0_63_2(out, probability, values, pv_instruction, accumulate);
              wait_cluster(&probabilities[wave][2], parity);
              pv_keys_64_95_2(out, probability, values, pv_instruction, true);
              wait_cluster(&probabilities[wave][3], parity);
              pv_keys_96_127_2(out, probability, values, pv_instruction, true);
            } else if constexpr (OPT & kOptSplit96) {
              pv_keys_0_95_2(out, probability, values, pv_instruction, accumulate);
              wait_cluster(&probabilities[wave][1], parity);
              pv_keys_96_127_2(out, probability, values, pv_instruction, true);
            } else if constexpr (OPT & kOptSplit4) {
              pv_keys_0_31_2(out, probability, values, pv_instruction, accumulate);
              wait_cluster(&probabilities[wave][1], parity);
              pv_keys_32_63_2(out, probability, values, pv_instruction, true);
              wait_cluster(&probabilities[wave][2], parity);
              pv_keys_64_95_2(out, probability, values, pv_instruction, true);
              wait_cluster(&probabilities[wave][3], parity);
              pv_keys_96_127_2(out, probability, values, pv_instruction, true);
            } else {
              pv_keys_0_63_2(out, probability, values, pv_instruction, accumulate);
              wait_cluster(&probabilities[wave][1], parity);
              pv_keys_64_127_2(out, probability, values, pv_instruction, true);
            }
            commit_pair(&pv_done[wave][slot]);
            if (update + 1 < updates) qk(wave, next);
            // Output complete: signalled straight into both CTAs (the peer's own thread could
            // not wait on pv_done: it would run phases ahead, and a parity wait aliases them).
            else commit_pair(&output_ready[wave]);
          }
        }
      }
    } else if (thread == PROD + kIssuerOff ||
               ((OPT & kOptTwoIssuers) && thread == PROD + 32)) {
      static_assert(!(OPT & kOptTwoIssuers) || !(OPT & (kOptPair | kOptCorr)),
                    "kOptTwoIssuers: production grid kernel only");
      // Waves this thread issues for: [w_lo, w_hi). Single-wave CTAs: issuer 0 only.
      const int issuer = (OPT & kOptTwoIssuers) ? (thread - PROD) >> 5 : 0;
      const int w_lo = (OPT & kOptTwoIssuers) ? issuer : 0;
      const int w_hi = (OPT & kOptTwoIssuers) ? min(issuer + 1, waves) : waves;
      int cur_v_cycle = 0;
      auto parity_of_v = [&](int) { return cur_v_cycle; };
      // Pair mode: the MMAs reading a shared K (kv = 0) or V (kv = 1) tile also signal both CTAs'
      // kv_free for its slot, so the producers need no thread hop to release it.
      auto release = [&](int kv, int tile, int slot) {
        if (pair && tile < n_shared) commit_multicast(&kv_free[kv][slot], uint16_t(3));
      };
      if (w_lo == 0) {
      wait(&query_ready[0], 0);
      wait(&keys_ready[0], 0);
      if (params.cta_trace) params.cta_trace[16 * blockIdx.x + 4] = global_ns();
      qk_tile<OPT>(tmem + score_column(0), descriptor(s.q[0], false),
                     descriptor(s.k[0], false), qk_instruction);
      commit_one(&qk_done[0][0]);
      release(0, 0, 0);
      }
      if (w_lo <= 1 && 1 < w_hi) {
        if (w_lo == 1) wait(&keys_ready[0], 0);
        wait(&query_ready[1], 0);
        qk_tile<OPT>(tmem + score_column(1), descriptor(s.q[1], false),
                       descriptor(s.k[0], false), qk_instruction);
        commit_one(&qk_done[1][0]);
        release(0, 0, 0);
      }
      long long prof_p0 = 0, prof_v = 0, prof_p1 = 0;
      const long long prof_start = (OPT & (kOptProfile | kOptCycles)) ? clock64() : 0;
      // PV of one S/P slot into one output tile, P announced in parts (see kOptSplit*).
      unsigned long long* mtrace = nullptr;
      auto mstamp = [&](int k) {
        if constexpr (OPT & (kOptTrace | kOptTraceMma)) { if (mtrace) mtrace[k] = clock64(); }
      };
      auto issue_pv = [&](int out_wave, int pslot, int parity, int vslot, bool accumulate) {
        long long t0 = 0;
        if constexpr (OPT & kOptProfile) t0 = clock64();
        wait_issuer<OPT>(&probabilities[pslot][0], parity);
        if constexpr (OPT & kOptProfile) { const long long t1 = clock64(); prof_p0 += t1 - t0; t0 = t1; }
        mstamp(1);
        wait_opt<OPT>(&values_ready[vslot], (parity_of_v(vslot)) & 1);
        if constexpr (OPT & kOptProfile) { const long long t1 = clock64(); prof_v += t1 - t0; t0 = t1; }
        const uint32_t out = tmem + output_column(out_wave);
        const uint32_t probability = tmem + score_column(pslot) + ((OPT & kOptQkSplit) ? 64 : 0);
        const uint64_t values = descriptor(s.v[vslot], true);
        if constexpr ((OPT & kOptSplit112) && (OPT & kOptSplit96)) {
          pv_keys_0_95(out, probability, values, pv_instruction, accumulate);
          wait_issuer<OPT>(&probabilities[pslot][2], parity);
          pv_keys_96_111(out, probability, values, pv_instruction, true);
          wait_issuer<OPT>(&probabilities[pslot][3], parity);
          pv_keys_112_127(out, probability, values, pv_instruction, true);
        } else if constexpr (OPT & kOptSplit112) {
          pv_keys_0_111(out, probability, values, pv_instruction, accumulate);
          wait_issuer<OPT>(&probabilities[pslot][1], parity);
          pv_keys_112_127(out, probability, values, pv_instruction, true);
        } else if constexpr (OPT & kOptSplit3) {
          pv_keys_0_63(out, probability, values, pv_instruction, accumulate);
          wait_issuer<OPT>(&probabilities[pslot][2], parity);
          pv_keys_64_95(out, probability, values, pv_instruction, true);
          wait_issuer<OPT>(&probabilities[pslot][3], parity);
          pv_keys_96_127(out, probability, values, pv_instruction, true);
        } else if constexpr (OPT & kOptSplit96) {
          pv_keys_0_95(out, probability, values, pv_instruction, accumulate);
          wait_issuer<OPT>(&probabilities[pslot][1], parity);
          pv_keys_96_127(out, probability, values, pv_instruction, true);
        } else if constexpr (OPT & kOptSplit4) {
          pv_keys_0_31(out, probability, values, pv_instruction, accumulate);
          wait_issuer<OPT>(&probabilities[pslot][1], parity);
          mstamp(2);
          pv_keys_32_63(out, probability, values, pv_instruction, true);
          wait_issuer<OPT>(&probabilities[pslot][2], parity);
          mstamp(3);
          pv_keys_64_95(out, probability, values, pv_instruction, true);
          wait_issuer<OPT>(&probabilities[pslot][3], parity);
          mstamp(4);
          pv_keys_96_127(out, probability, values, pv_instruction, true);
        } else {
          pv_keys_0_63(out, probability, values, pv_instruction, accumulate);
          wait_issuer<OPT>(&probabilities[pslot][1], parity);
          if constexpr (OPT & kOptProfile) prof_p1 += clock64() - t0;
          pv_keys_64_127(out, probability, values, pv_instruction, true);
        }
      };
      if (ahead && issuer != 0) {
        // kOptTwoIssuers, single-wave CTA: issuer 0 runs it alone.
      } else if (ahead) {
        // One wave, two S/P slots (FA4's s_stage = 2 at q_stage = 1): QK(u + 2) is issued right
        // after PV(u) into the slot PV(u) just read, so it runs while softmax(u + 1) works.
        if (updates > 1) {
          wait(&keys_ready[1], 0);
          qk_tile<OPT>(tmem + score_column(1), descriptor(s.q[0], false),
                         descriptor(s.k[1], false), qk_instruction);
          commit_one(&qk_done[0][1]);
          release(0, 1, 1);
        }
        for (int update = 0; update < updates; ++update) {
          const int slot = update & 1;
          cur_v_cycle = update >> 1;
          const bool accumulate = pv_accumulate(update);
          issue_pv(0, slot, (update >> 1) & 1, slot, accumulate);
          commit_one(&pv_done[0][slot]);
          release(1, update, slot);
          if (update + 2 < updates) {
            wait(&keys_ready[slot], ((update + 2) >> 1) & 1);
            qk_tile<OPT>(tmem + score_column(slot), descriptor(s.q[0], false),
                           descriptor(s.k[slot], false), qk_instruction);
            commit_one(&qk_done[0][slot]);
            release(0, update + 2, slot);
          }
        }
      } else {
      for (int base = 0; base < updates; base += kKV) {
        const int cycle = base / kKV;
        cur_v_cycle = cycle;
        #pragma unroll
        for (int slot = 0; slot < kKV; ++slot) {
          const int update = base + slot;
          if (update >= updates) break;
          const int parity = update & 1;
          const int next = (slot + 1) % kKV;
          const bool accumulate = pv_accumulate(update);
          #pragma unroll 1
          for (int wave = w_lo; wave < w_hi; ++wave) {
            // kOptTrace: [8192 + 16 update + 8 wave + k], k: 0 PV wait start, 1-4 P part 0-3 seen,
            // 5 PV issued, 6 QK issued
            unsigned long long* const tr = params.prof + 8192 + 16 * update + 8 * wave;
            const bool trace = (OPT & (kOptTrace | kOptTraceMma)) && blockIdx.x == 0;
            mtrace = trace ? tr : nullptr;
            if (trace) tr[0] = clock64();
            if constexpr (OPT & kOptQkSplit) {
              // QK(u + 1), keys 0-63 -> S columns 0-63, once softmax(u) has loaded S(u)
              if (update + 1 < updates) {
                wait_issuer<OPT>(&s_loaded[wave], update & 1);
                wait(&keys_ready[next], ((update + 1) / kKV) & 1);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                qk_sequence128(tmem + score_column(wave), descriptor(s.q[wave], false),
                               descriptor(s.k[next], false), with_n(qk_instruction, 64));
              }
            }
            if (!skip0 || wave != 0 || update < u0) issue_pv(wave, wave, parity, slot, accumulate);
            if (trace) tr[5] = clock64();
            commit_one(&pv_done[wave][slot]);
            release(1, update, slot);
            if (update + 1 < updates) {
              if (trace) tr[6] = clock64();
              if (skip0 && wave == 0 && update + 1 >= u0) {
                // wave 0's skipped tail tile: empty commit below
              } else if constexpr (OPT & kOptQkSplit) {
                // keys 64-127 -> S columns 64-127, after PV(u) (it reads P there)
                qk_sequence128(tmem + score_column(wave) + 64, descriptor(s.q[wave], false),
                               descriptor(s.k[next], false) + 512, with_n(qk_instruction, 64));
              } else {
                qk_tile<OPT>(tmem + score_column(wave), descriptor(s.q[wave], false),
                               descriptor(s.k[next], false), qk_instruction);
              }
              commit_one(&qk_done[wave][next]);
              release(0, update + 1, next);
            }
          }
        }
      }
      }
      if constexpr (OPT & (kOptProfile | kOptCycles)) {
        if (issuer == 0) {
          unsigned long long* pr = params.prof + blockIdx.x * 16;
          pr[0] = clock64() - prof_start; pr[1] = prof_p0; pr[2] = prof_v; pr[3] = prof_p1;
          pr[4] = updates;
        }
      }
      if (params.cta_trace) params.cta_trace[16 * blockIdx.x + 8] = global_ns();
      for (int wave = w_lo; wave < w_hi; ++wave) {
        wait(&pv_done[wave][(updates - 1) % kKV], ((updates - 1) / kKV) & 1);
        arrive_local(&output_ready[wave]);
      }
    }
  } else if (corr && thread >= 256) {
    // ---- kOptCorr correction warpgroup: thread `row` owns TMEM lane `row` of every wave's O. Per
    // (tile, wave), in the MMA issuer's order: wait the softmax's alpha, rescale O if any row of the
    // warp needs it (RECIPE §2.3 step 8: mul.rn by 1.0 is exact, so a warp-wide rescale is legal),
    // then the "O ready" arrival PV(u) waits on. Then each wave's epilogue (§2.4).
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(corr_regs_correction<OPT>()));
    // Tight loop: 32-bit shared addresses hoisted (stats_ready[w][s] at +8 (2w + s), alpha_of at
    // +512 (2w + s), probabilities[slot][0] at +32 slot), the rescale a cold branch.
    const int n_updates = handoff ? updates : 0;
    const uint32_t stats_at = shared_address(&stats_ready[0][0]);
    const uint32_t alpha_at = shared_address(&alpha_of[0][0][row]);
    const uint32_t prob_at = two ? leader_address(&probabilities[0][0])
                                 : shared_address(&probabilities[0][0]);
    // Hybrid: stats only for tiles 1.. (n = update - 1); "slot read" goes back on stats_free.
    const uint32_t free_at = shared_address(&stats_free[0][0]);
    for (int update = hybrid ? 1 : 0; update < n_updates; ++update) {
      const uint32_t n = hybrid ? update - 1 : update;
      const uint32_t s = n & 1, phase = (n >> 1) & 1;
      #pragma unroll 1
      for (int wave = 0; wave < waves; ++wave) {
        const uint32_t k = 2 * wave + s;
        wait_at(stats_at + 8 * k, phase);
        const float e = load_shared_f32(alpha_at + 512 * k);
        const bool rescale = update != 0 && __any_sync(0xffffffffu, corr_needs_rescale<OPT>(e));
        if (hybrid) arrive_warp_at<false>(free_at + 8 * k);  // after the vote consumed e
        if (rescale) {
          // PV(u - 1) must have retired (single-wave CTAs issue QK(u) before PV(u - 1)).
          wait_opt<OPT>(&pv_done[wave][(update - 1) % KVS], ((update - 1) / KVS) & 1);
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
          correction128<(OPT & kOptFtzRescale) != 0>(tmem + output_column(wave),
                                                           corr_alpha<OPT>(e));
          // Only after a rescale: no tcgen05 op of this warp is unordered otherwise.
          asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        }
        // Hybrid: the softmax arrived itself unless its warp voted rescale.
        if (!hybrid || rescale)
          arrive_warp_at<two>(prob_at + 32 * (ahead ? uint32_t(update & 1) : uint32_t(wave)));
      }
    }
    if constexpr (corr_epi) {
    for (int wave = 0; wave < waves; ++wave) {
      wait(&final_ready[wave], 0);
      const float L = final_lm[wave][0][row], M = final_lm[wave][1][row];
      wait(&output_ready[wave], 0);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      write_output(wave, wave * 128 + row, L, M);
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    if constexpr (!two) {
      asm volatile("bar.sync 2,128;" ::: "memory");
      if (thread < ALLOC + 32) {
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;"
                     :: "r"(tmem), "r"(512) : "memory");
      }
    }
    }
  } else {
    if constexpr (corr)
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(corr_regs_softmax<OPT>()));
    else if constexpr (!(OPT & kOptNoMaxnreg))
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(regs_softmax<OPT>()));
    const int wave = thread >> 7;
    const int wave_token = token_begin + wave * wave_tokens;
    long long pw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const long long prof_start = (OPT & kOptProfile) ? clock64() : 0;
    if (wave < waves) {
      const int token = wave_token + row / G;
      const int limit = last_key<CAUSAL>(token, Sq, Sk);
      // Tiles every live row of the wave sees unmasked: the first token has the smallest limit.
      const int wave_limit = last_key<CAUSAL>(wave_token, Sq, Sk);
      // Tiles this wave runs (wave 0: u0, see above).
      const int wave_updates = (skip0 && wave == 0) ? u0 : updates;
      int interior = wave_limit < 0 ? 0 : (wave_limit + 1) / 128;
      if (interior > wave_updates) interior = wave_updates;
      // kOptSeg: n_r = ceil(B_r / SEG) segments (§2.6.1), B_r = limit + 1.
      const int n_r = seg ? seg_count(limit + 1, seg_tiles * 128) : 1;
      // The fold's state (local memory) is touched only once the row's first boundary is crossed:
      // a CTA with one segment runs exactly the v1 code path (no local-memory traffic).
      bool seg_started = false;
      int seg_k = 0;  // kOptSeg: index of the current (finally: the last) segment
      auto tile = [&](auto masked, int update, int first_update) {
        softmax_tile<EMU, SOPT, decltype(masked)::value>(
            update, tile_of(update) * 128, limit, wave, tmem, params.scale_log2, maximum,
            denominator, qk_done, pv_done, probabilities, pw, seq, waves, ahead, first_update,
            &alpha_of[wave][0][row], &stats_ready[wave][0], &stats_free[wave][0],
            hybrid ? update - 1 : update,
            ((OPT & (kOptTrace | kOptTraceSm)) && blockIdx.x == 0) ? params.prof + 4096 * wave
                                                                   : nullptr,
            32 * params.no_multicast,  // kOptTrace diagnostic: traced warp of the wave
            &s_loaded[wave]);
      };
      using Unmasked = std::integral_constant<bool, false>;
      using Masked = std::integral_constant<bool, true>;
      if constexpr (seg) {
        // §2.6: one pass per segment [lo, hi), the boundary work outside the tile loops.
        for (int lo = 0; lo < wave_updates; lo += seg_tiles, ++seg_k) {
          if (lo > 0) {
            // §2.6.2: segment seg_k opens. Leaf seg_k - 1 (its last PV retired) is pushed by every
            // row that has it, then the row state restarts fresh; tile lo is the segment's first
            // (the vote arrives "O ready" without a rescale) and its PV is issued accumulate-off.
            wait_opt<SOPT>(&pv_done[wave][(lo - 1) % KVS], ((lo - 1) / KVS) & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if (!seg_started) {
              fold.init(params.seg_ws +
                        (int64_t(sm_id() * 2 + wave) * params.seg_depth) * kSegSlotQuads + row);
              seg_started = true;
            }
            const bool stamp_push = params.cta_trace && (thread & 127) == 0 && lo == seg_tiles;
            if (stamp_push) params.cta_trace[16 * blockIdx.x + 13 + wave] = global_ns();
            seg_boundary_push(fold, seg_k - 1 < n_r, maximum, denominator,
                              params.scale_log2, tmem + output_column(wave));
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            if (stamp_push && wave == 0) params.cta_trace[16 * blockIdx.x + 15] = global_ns();
            maximum = -CUDART_INF_F;
            denominator = 0.0f;
          }
          const int hi = min(lo + seg_tiles, wave_updates), mid = max(lo, min(interior, hi));
          for (int update = lo; update < mid; ++update) tile(Unmasked{}, update, lo);
          for (int update = mid; update < hi; ++update) tile(Masked{}, update, lo);
        }
        --seg_k;
        if (params.cta_trace && (thread & 127) == 0) params.cta_trace[16 * blockIdx.x + 5 + 5 * wave] = global_ns();
      } else if constexpr (!descending) {
        for (int update = 0; update < interior; ++update) tile(Unmasked{}, update, 0);
        for (int update = interior; update < wave_updates; ++update) tile(Masked{}, update, 0);
        if (params.cta_trace && (thread & 127) == 0) params.cta_trace[16 * blockIdx.x + 5 + 5 * wave] = global_ns();
      } else {
        for (int update = 0; update < updates - interior; ++update) tile(Masked{}, update, 0);
        for (int update = updates - interior; update < updates; ++update) tile(Unmasked{}, update, 0);
      }
      // (A skipped tail tile needs no P arrivals here: no later phase of probabilities[0] exists.)
      if constexpr (seg) {
        // §2.6.3/4: the last segment's leaf (if the row has it) and the root. The scalar part runs
        // here, overlapping the last PV; the epilogue replays the O merges (none for n_r = 1:
        // exactly the v1 epilogue).
        const bool pushed = seg_k < n_r;  // seg_k: the last segment's index
        if (seg_started && pushed) fold.push_leaf(maximum, denominator, params.scale_log2);
        if (seg_started && fold.ctr.count() > 0) {
          const SegNode root = fold.finish(pushed, params.scale_log2);
          maximum = root.M;
          denominator = root.L;
          seg_replay = !fold.trivial();
        }
      }
      if constexpr (corr_epi) {
        final_lm[wave][0][row] = denominator;
        final_lm[wave][1][row] = maximum;
        __syncwarp();
        arrive_warp_release(&final_ready[wave]);
      }
    }
    if constexpr (OPT & kOptProfile) {
      if (thread == 0) {
        unsigned long long* pr = params.prof + blockIdx.x * 16;
        pr[8] = clock64() - prof_start;
        for (int i = 0; i < 7; ++i) pr[9 + i] = pw[i];
      }
    }
  }

  // Epilogue (§2.4) in the softmax threads (without kOptCorr).
  if (!corr_epi && thread < 256) {
    const int wave = thread >> 7;
    if (wave < waves) {
      wait(&output_ready[wave], 0);
      if (params.cta_trace && (thread & 127) == 0) params.cta_trace[16 * blockIdx.x + 6 + 5 * wave] = global_ns();
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      if constexpr (seg) seg_root_to_tmem(fold, seg_replay, tmem + output_column(wave));
      write_output(wave, thread, denominator, maximum);
      if (params.cta_trace && (thread & 127) == 0) params.cta_trace[16 * blockIdx.x + 7 + 5 * wave] = global_ns();
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    if constexpr (!two) {
      asm volatile("bar.sync 2,256;" ::: "memory");
      if (thread < 32) {
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;"
                     :: "r"(tmem), "r"(512) : "memory");
      }
      if (thread == 0 && params.cta_trace) {
        unsigned long long* tr = params.cta_trace + 16 * blockIdx.x;
        tr[0] = trace_t0; tr[1] = global_ns(); tr[2] = sm_id(); tr[3] = updates;
      }
    }
  }
  if constexpr (two) {
    // Neither CTA frees its (paired) TMEM or exits while the other may still signal it.
    synchronize_cluster();
    if (thread < 32) {
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0,%1;"
                   :: "r"(tmem), "r"(512) : "memory");
    }
  }
}

/**
 * hetero_attn_sm100_persistent_kernel (hetero_attn_sm100.cuh) on a variable-length call (causal
 * only): a COPY of that function with VL = true; every difference from it is behind `VL` or is the
 * item fetch (next_item), as the grid kernel's VL form: an item is (query block, sequence, kv head) and carries its
 * sequence's own q_len / k_len / offsets (Item::Sq, Sk, q0, sk); addressing only. The grid is sized
 * from the host bound on the query count, so an item can lie past its sequence's queries: a CTA
 * whose OWN item is empty leaves before any setup, and a stolen empty item is skipped by every
 * role (next_item), so the per-item ordinal `it` -- every per-item barrier phase -- counts the
 * items that run.
 */
template <int G, uint64_t EMU, uint64_t OPT, bool CAUSAL = true>
__global__ __launch_bounds__(threads_of<OPT>(), 1) void hetero_attn_sm100_persistent_vl_kernel(
    const __grid_constant__ CUtensorMap mapq,
    const __grid_constant__ CUtensorMap mapk,
    const __grid_constant__ CUtensorMap mapv,
    const ParamsVL params) {
  constexpr bool VL = true;
  static_assert(!VL || (CAUSAL && !(OPT & kOptCorr)), "VL: the causal production schedule only");
  static_assert(!(OPT & (kOpt2Cta | kOptPair | kOptDescending | kOptNoKVLoad | kOptSeq |
                         kOptProfile | kOptSumAfter | kOptComputeAll | kOptLateArrive |
                         kOptQkSplit)),
                "persistent: production-style schedules only");
  constexpr int wave_tokens = 128 / G;
  constexpr int cta_tokens = 2 * wave_tokens;
  extern __shared__ __align__(1024) unsigned char storage[];
  auto& s = *reinterpret_cast<Shared*>(storage);
  __shared__ __align__(8) uint64_t loaded_q[2], loaded_k[kKVMax], loaded_v[kKVMax];
  __shared__ __align__(8) uint64_t keys_ready[kKVMax], values_ready[kKVMax];
  __shared__ __align__(8) uint64_t qk_done[2][kKVMax], pv_done[2][kKVMax];
  __shared__ __align__(8) uint64_t probabilities[2][4];
  __shared__ __align__(8) uint64_t query_ready[2], output_ready[2], q_free[2];
  // kOptCorr (see the production kernel): alpha per global update g (slot g & 1), final (L, M) per
  // item (slot it & 1: with one tile per item the softmax can finish item it + 1 before the
  // correction has written item it's epilogue).
  __shared__ __align__(8) uint64_t stats_ready[2][2], final_ready[2][2], stats_free[2][2], o_free[2];
  __shared__ float alpha_of[2][2][128];
  __shared__ float final_lm[2][2][2][128];
  __shared__ uint32_t tmem_slot;
  // Causal (R8): dynamic schedule by cluster launch control. The grid has one CTA per item; a
  // running CTA steals the next unlaunched CTA's item (hardware launch order = LPT order). The
  // scheduler (thread PROD + 32, an otherwise idle warp) keeps one request ahead: response n
  // (slot n & 1) is the CTA's item n + 1; clc_empty[slot] collects every consumer's read (loader,
  // publisher, MMA issuer: one arrival each; the 8 softmax warps: one each).
  __shared__ __align__(16) uint4 clc_resp[2];
  __shared__ __align__(8) uint64_t clc_full[2], clc_empty[2];
  constexpr int kClcConsumers = 3 + 8;
  constexpr bool corr = (OPT & kOptCorr) != 0;
  constexpr int PROD = producer_base<OPT>();
  constexpr int ALLOC = corr ? 256 : 0;
  constexpr bool hybrid = corr && (OPT & kOptCorrHybrid) != 0;
  constexpr bool seg = (OPT & kOptSeg) != 0;
  static_assert(!seg || !corr, "kOptSeg: production schedules only");
  // §2.6 (see the grid kernel): tile u of an item opens a segment iff u % seg_tiles == 0.
  const int seg_tiles = seg ? params.seg_tiles : 1;

  const int thread = threadIdx.x;
  const int row = thread & 127;
  const int bh_count = params.B * params.Hkv;
  const int n_items = params.m_blocks * bh_count;
  // Items in the production (LPT) order: item i = (query block m_blocks - 1 - i / bh_count, bh =
  // i % bh_count). Non-causal: grid = min(#SMs, #items), CTA b runs items b, b + grid, ...
  // Causal: grid = #items, CTA b starts with item b and continues with stolen items (clc_*).
  const int grid = int(gridDim.x), cta = int(blockIdx.x);
  const int items = CAUSAL ? 0 : (n_items - cta + grid - 1) / grid;  // non-causal only
  // The CTA's it-th item index (-1: none left). Every role calls it once per it, in order; causal
  // consumers then call clc_consumed(it, warp) after reading.
  auto fetch = [&](int it) -> int {
    if constexpr (!CAUSAL) {
      return it < items ? cta + it * grid : -1;
    } else {
      if (it == 0) return cta;
      const int n = it - 1;
      wait(&clc_full[n & 1], (n >> 1) & 1);
      return clc_query(&clc_resp[n & 1]);
    }
  };
  auto clc_consumed = [&](int it, bool warp) {
    if constexpr (CAUSAL) {
      if (it == 0) return;
      if (warp) {
        __syncwarp();
        arrive_warp_local(&clc_empty[(it - 1) & 1]);
      } else {
        arrive_local(&clc_empty[(it - 1) & 1]);
      }
    }
  };
  // Tiles of an item (= the grid kernel's `updates`): up to the last tile with a valid key for
  // its last live token (§2.2); non-causal: every row sees every key.
  auto tiles_of = [&](int token_begin, int Sq, int Sk) {
    if constexpr (!CAUSAL) return (Sk - 1) / 128 + 1;
    const int lk = last_key<CAUSAL>(min(token_begin + cta_tokens - 1, Sq - 1), Sq, Sk);
    return lk < 0 ? 1 : lk / 128 + 1;
  };
  // U0: tiles wave 0 runs (the grid kernel's u0: its tail tile can be fully masked for it).
  constexpr bool skip0 = CAUSAL && skip_wave0_ok<G, OPT>();
  // Sq / Sk: the query / key counts the item's rows see (dense: the call's; VL: its sequence's);
  // q0 / sk: VL only, the sequence's first packed query row and its SeqInfo::k0.
  struct Item { int token_begin, batch, kv_head, U, idx, U0, Sq, Sk, q0, sk, dead; };
  auto item_from = [&](int item) {
    int m_block = params.m_blocks - 1 - item / bh_count;
    const int bh = item % bh_count;
    int batch = bh / params.Hkv, kv_head = bh % params.Hkv;
    int Sq = params.Sq, Sk = params.Sk, q0 = 0, sk = 0;
    bool dead = false;  // VL: more keys than the host bound (vl_seq): served without keys, stored as NaN
    if constexpr (VL) {
      // (Only called for an item that runs: block >= 0.)
      const VlWork vw = vl_work(params.vl, params.vl_compact, params.m_blocks, params.Hkv,
                                cta_tokens, item);
      m_block = vw.block; batch = vw.seq; kv_head = vw.kv_head;
      const SeqInfo v = vl_seq(params, batch, dead);
      Sq = v.q_len; Sk = v.k_len; q0 = v.q0; sk = v.k0;
    }
    const int tb = m_block * cta_tokens, U = tiles_of(tb, Sq, Sk);
    int U0 = U;
    if constexpr (skip0) {
      const int lk = last_key<CAUSAL>(min(tb + wave_tokens - 1, Sq - 1), Sq, Sk);
      U0 = min(U, lk < 0 ? 1 : lk / 128 + 1);
    }
    return Item{tb, batch, kv_head, U, item, U0, Sq, Sk, q0, sk, dead ? 1 : 0};
  };
  // VL: a grid index without work (hetero_varlen_items.cuh).
  auto item_empty = [&](int item) {
    if constexpr (VL) {
      return vl_work(params.vl, params.vl_compact, params.m_blocks, params.Hkv, cta_tokens,
                     item).block < 0;
    } else {
      return false;
    }
  };
  // A CTA whose own item is empty leaves before any setup (nothing initialized or allocated; the
  // CTAs that run steal the rest of the grid).
  if (VL && item_empty(cta)) return;
  // The CTA's next item that runs (-1: none left). `nf` is the role's fetch ordinal (the CLC
  // response it reads next); every role reads every response once, in order, so skipping an empty
  // item is the same decision in every role. Non-VL: exactly fetch(it) + clc_consumed(it, warp).
  auto next_item = [&](int& nf, bool warp) -> int {
    for (;;) {
      const int idx = fetch(nf);
      clc_consumed(nf, warp);
      ++nf;
      if (idx < 0 || !item_empty(idx)) return idx;
    }
  };
  // Where K/V tile `key_begin` of an item lives: (token coordinate, batch / block coordinate).
  auto kv_token = [&](const Item& w, int key_begin, int& block) {
    if constexpr (VL) {
      if (key_begin >= w.Sk) {  // only a sequence without keys (its one tile is fully masked)
        block = 0;
        return params.kv_oob_token;
      }
      const KvCoord c = kv_coord(params.vl, SeqInfo{w.q0, w.Sq, w.Sk, w.sk}, w.batch, key_begin);
      block = c.blk;
      return c.key;
    } else {
      block = w.batch;
      return key_begin;
    }
  };
  // Query head of packed row 0 of an item.
  auto q_head_of = [&](const Item& w) {
    if constexpr (VL) return w.kv_head * params.hq_ratio + params.hq_off;
    else return w.kv_head * G;
  };
  // Static schedule only (non-causal kOptCorr paths).
  auto item_at = [&](int it) { return item_from(cta + it * grid); };

  if (thread == 0) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      init_barrier(&loaded_q[i], 1);
      init_barrier(&query_ready[i], 1);
      init_barrier(&output_ready[i], 1);
      init_barrier(&q_free[i], 1);
      init_barrier(&o_free[i], 4);
      init_barrier(&clc_full[i], 1);
      init_barrier(&clc_empty[i], kClcConsumers);
    }
    #pragma unroll
    for (int i = 0; i < kKV; ++i) {
      init_barrier(&loaded_k[i], 1);
      init_barrier(&loaded_v[i], 1);
      init_barrier(&keys_ready[i], 1);
      init_barrier(&values_ready[i], 1);
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      #pragma unroll
      for (int j = 0; j < kKV; ++j) {
        init_barrier(&qk_done[i][j], 1);
        init_barrier(&pv_done[i][j], 1);
      }
      init_barrier(&probabilities[i][0], 8);
      init_barrier(&probabilities[i][1], 4);
      init_barrier(&probabilities[i][2], 4);
      init_barrier(&probabilities[i][3], 4);
      if constexpr (corr) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          init_barrier(&stats_ready[i][j], 4);
          init_barrier(&final_ready[i][j], 4);
          init_barrier(&stats_free[i][j], 4);
        }
      }
    }
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  synchronize_cta();
  if (thread >= ALLOC && thread < ALLOC + 32)
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1;"
                 :: "r"(shared_address(&tmem_slot)), "r"(512) : "memory");
  synchronize_cta();
  const uint32_t tmem = tmem_slot;
  constexpr uint32_t base_instruction = (1u << 4) | (1u << 7) | (1u << 10) | ((128u / 16) << 24);
  constexpr uint32_t qk_instruction = base_instruction | ((128u / 8) << 17);
  constexpr uint32_t pv_instruction = base_instruction | ((128u / 8) << 17) | (1u << 16);

  // Global update g = g0(it) + u (g0 = the CTA's tiles before item it): slot g % kKV, phase
  // (g / kKV) & 1; per-item barriers (Q, output) use phase it & 1. Per-item order (as the
  // production kernel): Q0, K0, Q1, K1, V0, K2, V1, ...
  auto kv_of = [&](int ordinal, int U, bool& is_key, int& u) {  // ordinal >= 1 within an item
    is_key = (ordinal & 1) != 0 && ordinal < 2 * U - 1;
    u = is_key ? (ordinal + 1) / 2 : (ordinal - 1) / 2;
  };
  if (thread >= PROD) {
    if constexpr (corr)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(corr_regs_other<OPT>()));
    else if constexpr (!(OPT & kOptNoMaxnreg))
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(regs_other<OPT>()));
    if (thread == PROD + 64) {
      auto load_kv = [&](bool is_key, int g, const Item& w, int u) {
        const int slot = g % kKV, cycle = g / kKV;
        if (g >= kKV) {
          uint64_t (*done)[kKVMax] = is_key ? qk_done : pv_done;
          wait(&done[0][slot], (cycle - 1) & 1);
          wait(&done[1][slot], (cycle - 1) & 1);
        }
        uint64_t* barrier = is_key ? &loaded_k[slot] : &loaded_v[slot];
        expect_tx(barrier, 32768);
        int block;
        const int token = kv_token(w, u * 128, block);
        if (is_key) {
          #pragma unroll
          for (int chunk = 0; chunk < 2; ++chunk)
            load_tile(mapk, s.k[slot] + chunk * 128 * 64, barrier, chunk, w.kv_head, token, block);
        } else {
          #pragma unroll
          for (int chunk = 0; chunk < 2; ++chunk)
            load_tile(mapv, s.v[slot] + chunk * 128 * 64, barrier, chunk, w.kv_head, token, block);
        }
      };
      auto load_q = [&](int wave, int it, const Item& w) {
        if (it > 0) wait(&q_free[wave], (it - 1) & 1);  // every QK of the previous item retired
        expect_tx(&loaded_q[wave], 2 * 16384);
        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk)
          load_tile(mapq, s.q[wave] + chunk * 128 * 64, &loaded_q[wave], chunk, q_head_of(w),
                    w.q0 + w.token_begin + wave * wave_tokens, VL ? 0 : w.batch);
      };
      for (int it = 0, g0 = 0, nf = 0;; ++it) {
        const int idx = next_item(nf, false);
        if (idx < 0) break;
        const Item w = item_from(idx);
        const int U = w.U;
        load_q(0, it, w);
        load_kv(true, g0, w, 0);
        load_q(1, it, w);
        for (int ordinal = 1; ordinal < 2 * U; ++ordinal) {
          bool is_key; int u;
          kv_of(ordinal, U, is_key, u);
          load_kv(is_key, g0 + u, w, u);
        }
        g0 += U;
      }
    } else if (thread == PROD + 96) {
      int fetched = 0;
      for (int it = 0, g0 = 0, nf = 0;; g0 += item_from(fetched).U, ++it) {
        const int idx = next_item(nf, false);
        if (idx < 0) break;
        fetched = idx;
        const int U = item_from(idx).U;
        const int item_sk = item_from(idx).Sk;
        wait(&loaded_q[0], it & 1);
        arrive_local(&query_ready[0]);
        wait(&loaded_k[g0 % kKV], (g0 / kKV) & 1);
        arrive_local(&keys_ready[g0 % kKV]);
        wait(&loaded_q[1], it & 1);
        arrive_local(&query_ready[1]);
        for (int ordinal = 1; ordinal < 2 * U; ++ordinal) {
          bool is_key; int u;
          kv_of(ordinal, U, is_key, u);
          const int g = g0 + u, slot = g % kKV, phase = (g / kKV) & 1;
          if (is_key) {
            wait(&loaded_k[slot], phase);
            arrive_local(&keys_ready[slot]);
          } else {
            wait(&loaded_v[slot], phase);
            if constexpr (VL) {
              if (params.vl_zero_v_tail) zero_v_tail(s.v[slot], 2, 128, item_sk - u * 128);
            }
            arrive_local(&values_ready[slot]);
          }
        }
      }
    } else if (CAUSAL && thread == PROD + 32) {
      // CLC scheduler: request n (the CTA's item n + 1) once every consumer has read response
      // n - 1, i.e. has started item n; stop after the first failed request.
      for (int n = 0;; ++n) {
        if (n > 0) wait(&clc_empty[(n - 1) & 1], ((n - 1) >> 1) & 1);
        clc_try_cancel(&clc_resp[n & 1], &clc_full[n & 1]);
        wait(&clc_full[n & 1], (n >> 1) & 1);
        if (clc_query(&clc_resp[n & 1]) < 0) break;
      }
    } else if (thread == PROD) {
      auto qk = [&](int wave, int slot) {
        qk_sequence128(tmem + score_column(wave), descriptor(s.q[wave], false),
                       descriptor(s.k[slot], false), qk_instruction);
        commit_one(&qk_done[wave][slot]);
      };
      int fetched = 0;
      for (int it = 0, g0 = 0, nf = 0;; g0 += item_from(fetched).U, ++it) {
        const int idx = next_item(nf, false);
        if (idx < 0) break;
        fetched = idx;
        const int U = item_from(idx).U, U0 = item_from(idx).U0;
        wait(&query_ready[0], it & 1);
        wait(&keys_ready[g0 % kKV], (g0 / kKV) & 1);
        qk(0, g0 % kKV);
        wait(&query_ready[1], it & 1);
        qk(1, g0 % kKV);
        int next_open = 0;  // §2.6: next segment start (no modulo, see the grid kernel)
        for (int u = 0; u < U; ++u) {
          const int g = g0 + u, slot = g % kKV, parity = g & 1;
          bool accumulate = u != 0;
          if constexpr (seg) {
            accumulate = u != next_open;
            if (!accumulate) next_open += seg_tiles;
          }
          #pragma unroll 1
          for (int wave = 0; wave < 2; ++wave) {
            if (hybrid && u == 0 && it > 0) {  // the correction's epilogue has read O[wave]
              wait(&o_free[wave], (it - 1) & 1);
              asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            }
            if (skip0 && wave == 0 && u >= U0) {
              // wave 0's skipped tail tile (see the grid kernel): empty commits only
            } else {
            wait_opt<OPT>(&probabilities[wave][0], parity);
            // values_ready(g) also implies K(g + 1) of this item landed (publisher order).
            wait_opt<OPT>(&values_ready[slot], (g / kKV) & 1);
            const uint32_t out = tmem + output_column(wave);
            const uint32_t probability = tmem + score_column(wave);
            const uint64_t values = descriptor(s.v[slot], true);
            if constexpr (OPT & kOptSplit3) {
              pv_keys_0_63(out, probability, values, pv_instruction, accumulate);
              wait_opt<OPT>(&probabilities[wave][2], parity);
              pv_keys_64_95(out, probability, values, pv_instruction, true);
              wait_opt<OPT>(&probabilities[wave][3], parity);
              pv_keys_96_127(out, probability, values, pv_instruction, true);
            } else if constexpr (OPT & kOptSplit96) {
              pv_keys_0_95(out, probability, values, pv_instruction, accumulate);
              wait_opt<OPT>(&probabilities[wave][1], parity);
              pv_keys_96_127(out, probability, values, pv_instruction, true);
            } else if constexpr (OPT & kOptSplit4) {
              pv_keys_0_31(out, probability, values, pv_instruction, accumulate);
              wait_opt<OPT>(&probabilities[wave][1], parity);
              pv_keys_32_63(out, probability, values, pv_instruction, true);
              wait_opt<OPT>(&probabilities[wave][2], parity);
              pv_keys_64_95(out, probability, values, pv_instruction, true);
              wait_opt<OPT>(&probabilities[wave][3], parity);
              pv_keys_96_127(out, probability, values, pv_instruction, true);
            } else {
              pv_keys_0_63(out, probability, values, pv_instruction, accumulate);
              wait_opt<OPT>(&probabilities[wave][1], parity);
              pv_keys_64_127(out, probability, values, pv_instruction, true);
            }
            }
            commit_one(&pv_done[wave][slot]);
            if (u + 1 < U) {
              if (skip0 && wave == 0 && u + 1 >= U0) commit_one(&qk_done[0][(g + 1) % kKV]);
              else qk(wave, (g + 1) % kKV);
            } else {
              commit_one(&q_free[wave]);        // all of this item's QKs of the wave retired
              commit_one(&output_ready[wave]);  // O of the wave final
            }
          }
        }
      }
    }
  } else {
    // Epilogue (§2.4) of one row of one item, straight from TMEM to global (row = one thread,
    // 256 B; s.q, the production staging area, is already being refilled for the next item; a
    // per-warp smem staging pass measured slower). Returns once O's TMEM loads have completed.
    std::conditional_t<seg, SegFold, char> fold;  // kOptSeg: the row's tree, per item
    bool seg_replay = false;
    auto item_epilogue = [&](Item w, int wave, float denominator, float maximum) {
      const int wave_token = w.token_begin + wave * wave_tokens;
      constexpr bool fast_final = (OPT & kOptFastFinal) != 0;
      float inverse;
      if constexpr (fast_final) {
        asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(inverse) : "f"(denominator));
      } else {
        inverse = finalize_inv(denominator);
      }
      const int token = wave_token + row / G;
      const int head = q_head_of(w) + row % G;
      const int Sq = w.Sq;
      const bool live = token >= 0 && token < Sq;
      // dense: out [B, Sq, Hq, 128], lse [B, Hq, Sq]; VL: out [T, Hq, 128], lse [T, Hq], row q0 +
      // token (a row past the sequence's last query is computed and not stored).
      const int64_t out_row = VL ? int64_t(w.q0) + (live ? token : 0)
                                 : int64_t(w.batch) * Sq + (live ? token : 0);
      __nv_bfloat16* const dst = params.out + (out_row * params.Hq + head) * 128;
      #pragma unroll
      for (int col = 0; col < 128; col += 16) {
        float values[16];
        load16(tmem + output_column(wave) + col, values);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        uint32_t words[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          float lo = values[2 * j], hi = values[2 * j + 1];
          multiply_pair<(OPT & kOptFtzRescale) != 0>(lo, hi, inverse);
          words[j] = w.dead ? kVlPoisonBf16x2 : (!fast_final && inverse == 0.0f) ? 0u : pack_bf16x2(lo, hi);
        }
        if (live)
          asm volatile("st.global.v8.b32 [%0],{%1,%2,%3,%4,%5,%6,%7,%8};"
                       :: "l"(dst + col), "r"(words[0]), "r"(words[1]), "r"(words[2]),
                          "r"(words[3]), "r"(words[4]), "r"(words[5]), "r"(words[6]),
                          "r"(words[7]) : "memory");
      }
      if constexpr (!(OPT & kOptNoLse)) {
        if (live) {
          const int64_t at = VL ? (int64_t(w.q0) + token) * params.Hq + head
                                : (int64_t(w.batch) * params.Hq + head) * Sq + token;
          params.lse[at] = w.dead ? vl_poison_f32() : finalize_lse(maximum, denominator, params.scale_log2);
        }
      }
    };
    if (corr && thread >= 256) {
      // ---- kOptCorr correction warpgroup (see the production kernel). Item it's epilogue of
      // wave w runs at item it + 1's first tile, just before the arrival that lets PV(it + 1, 0, w)
      // overwrite O[w], so it overlaps item it + 1's QK and first softmax tile.
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(corr_regs_correction<OPT>()));
      auto epilogue_of = [&](int it, int wave) {
        wait(&final_ready[wave][it & 1], (it >> 1) & 1);
        const float L = final_lm[wave][it & 1][0][row], M = final_lm[wave][it & 1][1][row];
        wait(&output_ready[wave], it & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        item_epilogue(item_at(it), wave, L, M);
      };
      // Tight loop (see the production kernel's correction): hoisted 32-bit shared addresses.
      const uint32_t stats_at = shared_address(&stats_ready[0][0]);    // + 8 (2w + s)
      const uint32_t alpha_at = shared_address(&alpha_of[0][0][row]);  // + 512 (2w + s)
      const uint32_t prob_at = shared_address(&probabilities[0][0]);   // + 32 w
      const uint32_t free_at = shared_address(&stats_free[0][0]);      // + 8 (2w + s)
      static_assert(!CAUSAL || !corr, "persistent kOptCorr: non-causal only");
      const int U = tiles_of(0, params.Sq, params.Sk);  // non-causal: every item runs the same tiles
      for (int it = 0; it < items; ++it) {
        const int g0 = it * U;
        #pragma unroll 1
        for (int wave = 0; wave < 2; ++wave) {
          if (it > 0) epilogue_of(it - 1, wave);
          asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
          if constexpr (hybrid) {
            // O[wave] read: the MMA may issue item it's first PV into it (o_free).
            if (it > 0) arrive_warp_at<false>(shared_address(&o_free[wave]));
          } else {
            // No rescale at a row's first tile: arrive first (after the previous item's
            // epilogue has read O[wave]; the softmax delegates this arrival), then consume the
            // stats phase.
            arrive_warp_at<false>(prob_at + 32 * wave);
            wait_at(stats_at + 8 * (2 * wave + (g0 & 1)), (g0 >> 1) & 1);
          }
        }
        for (int g = g0 + 1; g < g0 + U; ++g) {
          // Hybrid: stats only for an item's tiles 1.. (n = it (U - 1) + u - 1).
          const uint32_t n = hybrid ? it * (U - 1) + (g - g0) - 1 : g;
          const uint32_t s = n & 1, phase = (n >> 1) & 1;
          #pragma unroll 1
          for (int wave = 0; wave < 2; ++wave) {
            const uint32_t k = 2 * wave + s;
            wait_at(stats_at + 8 * k, phase);
            const float e = load_shared_f32(alpha_at + 512 * k);
            const bool rescale = __any_sync(0xffffffffu, corr_needs_rescale<OPT>(e));
            if (hybrid) arrive_warp_at<false>(free_at + 8 * k);  // after the vote consumed e
            if (rescale) {
              wait_opt<OPT>(&pv_done[wave][(g - 1) % kKV], ((g - 1) / kKV) & 1);
              asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
              correction128<(OPT & kOptFtzRescale) != 0>(tmem + output_column(wave),
                                                               corr_alpha<OPT>(e));
              // Only after a rescale: no tcgen05 op of this warp is unordered otherwise.
              asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            }
            if (!hybrid || rescale) arrive_warp_at<false>(prob_at + 32 * wave);
          }
        }
      }
      if (items > 0) {
        epilogue_of(items - 1, 0);
        epilogue_of(items - 1, 1);
      }
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      asm volatile("bar.sync 2,128;" ::: "memory");
      if (thread < ALLOC + 32) {
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;"
                     :: "r"(tmem), "r"(512) : "memory");
      }
      return;
    }
    if constexpr (corr)
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(corr_regs_softmax<OPT>()));
    else if constexpr (!(OPT & kOptNoMaxnreg))
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(regs_softmax<OPT>()));
    const int wave = thread >> 7;
    float4* const seg_base =
        seg ? params.seg_ws + (int64_t(sm_id() * 2 + wave) * params.seg_depth) * kSegSlotQuads + row
            : nullptr;
    int fetched = 0;
    for (int it = 0, g0 = 0, nf = 0;; g0 += item_from(fetched).U, ++it) {
      const int idx = next_item(nf, true);
      if (idx < 0) break;
      fetched = idx;
      const Item w = item_from(idx);
      const int U = w.U, UW = wave == 0 ? w.U0 : w.U;  // UW: tiles this wave runs
      // The row's last valid key (non-causal: Sk - 1); tiles before `interior` are unmasked for
      // every row of the wave (its first token has the smallest limit), as in the grid kernel.
      const int wave_token = w.token_begin + wave * wave_tokens;
      const int limit = last_key<CAUSAL>(wave_token + row / G, w.Sq, w.Sk);
      const int wave_limit = last_key<CAUSAL>(wave_token, w.Sq, w.Sk);
      const int interior = wave_limit < 0 ? 0 : min((wave_limit + 1) / 128, UW);
      // kOptSeg: n_r = ceil(B_r / SEG) segments (§2.6.1), B_r = limit + 1.
      const int n_r = seg ? seg_count(limit + 1, seg_tiles * 128) : 1;
      float maximum = -CUDART_INF_F, denominator = 0.0f;
      bool seg_started = false;  // see the grid kernel
      if constexpr (seg) seg_replay = false;
      // §2.6.2 (see the grid kernel): push leaf seg_k - 1, restart the row state.
      int seg_k = 0;  // kOptSeg: index of the current (finally: the last) segment
      auto run = [&](int lo, int hi, int first) {  // tiles [lo, hi) of the item
        const int mid = max(lo, min(interior, hi));
        for (int u = lo; u < mid; ++u)
          softmax_tile<EMU, OPT, false>(g0 + u, u * 128, limit, wave, tmem, params.scale_log2,
                                        maximum, denominator, qk_done, pv_done, probabilities,
                                        nullptr, nullptr, 2, false, first,
                                        &alpha_of[wave][0][row], &stats_ready[wave][0], &stats_free[wave][0],
                                        hybrid ? it * (U - 1) + u - 1 : g0 + u);
        for (int u = mid; u < hi; ++u)
          softmax_tile<EMU, OPT, true>(g0 + u, u * 128, limit, wave, tmem, params.scale_log2,
                                       maximum, denominator, qk_done, pv_done, probabilities,
                                       nullptr, nullptr, 2, false, first,
                                       &alpha_of[wave][0][row], &stats_ready[wave][0], &stats_free[wave][0],
                                       hybrid ? it * (U - 1) + u - 1 : g0 + u);
      };
      if constexpr (seg) {
        // §2.6 (see the grid kernel): one pass per segment, boundary work outside the tile loops.
        for (int lo = 0; lo < UW; lo += seg_tiles, ++seg_k) {
          if (lo > 0) {
            const int g = g0 + lo;
            wait_opt<OPT>(&pv_done[wave][(g - 1) % kKV], ((g - 1) / kKV) & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if (!seg_started) {
              fold.init(seg_base);
              seg_started = true;
            }
            seg_boundary_push(fold, seg_k - 1 < n_r, maximum, denominator, params.scale_log2,
                              tmem + output_column(wave));
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            maximum = -CUDART_INF_F;
            denominator = 0.0f;
          }
          run(lo, min(lo + seg_tiles, UW), g0 + lo);
        }
        --seg_k;
      } else {
        run(0, UW, g0);
      }
      // Skipped tail tile: its P arrivals keep probabilities[0]'s phases in step with g. They must
      // not count toward the previous tile's phase, so they wait until PV(previous) retired (which
      // the issuer issues only after that phase completed by every warp).
      for (int u = UW; u < U; ++u) {
        wait(&pv_done[wave][(g0 + u - 1) % kKV], ((g0 + u - 1) / kKV) & 1);
        skip_tile_arrivals(probabilities[wave]);
      }
      if constexpr (seg) {
        const bool pushed = seg_k < n_r;  // seg_k: the last segment's index
        if (seg_started && pushed) fold.push_leaf(maximum, denominator, params.scale_log2);
        if (seg_started && fold.ctr.count() > 0) {
          const SegNode root = fold.finish(pushed, params.scale_log2);
          maximum = root.M;
          denominator = root.L;
          seg_replay = !fold.trivial();
        }
      }
      if constexpr (corr) {
        final_lm[wave][it & 1][0][row] = denominator;
        final_lm[wave][it & 1][1][row] = maximum;
        __syncwarp();
        arrive_warp_release(&final_ready[wave][it & 1]);
        continue;
      }
      wait(&output_ready[wave], it & 1);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      if constexpr (seg) seg_root_to_tmem(fold, seg_replay, tmem + output_column(wave));
      item_epilogue(w, wave, denominator, maximum);
      // The next item's first PV overwrites O; it waits for this wave's next P arrivals, which
      // follow these TMEM loads in program order (fenced here).
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    if constexpr (corr) return;
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile("bar.sync 2,256;" ::: "memory");
    if (thread < 32) {
      asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;"
                   :: "r"(tmem), "r"(512) : "memory");
    }
  }
}

}  // namespace hetero_sm100
