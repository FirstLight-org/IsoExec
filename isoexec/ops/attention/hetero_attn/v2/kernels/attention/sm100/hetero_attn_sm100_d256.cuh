/**
 * @file hetero_attn_sm100_d256.cuh -- B200 (sm_100a) forward attention at HEAD DIM 256 (IsoExec
 * addition; the extended recipe's numerical key tile at head dim 256 is 64 keys).
 *
 * NOT YET EXECUTED ON ANY DEVICE: written on a Hopper node, compiled for sm_100a only.
 *
 * Variable-length entry only (hetero_attn_fwd_varlen): work item = (query block, sequence, kv head),
 * lengths / offsets / block table read on the device (common/hetero_varlen.cuh), exactly as the
 * head-dim-128 grid kernel does with VL = true.
 *
 * Numerical program (RECIPE §2 with tile width T(256) = 64; every per-element operation is the
 * head-dim-128 kernel's, from hetero_softmax.cuh / the packed f32x2 forms of hetero_attn_sm100.cuh):
 *   S = Q K^T    16 tcgen05.mma (M = 128, N = 64, K = 16) per tile, ascending over the 256 features
 *                (features 16 j .. 16 j + 15 in instruction j), the first accumulate-off: every S
 *                element is one ascending K16 chain from +0 (§2.3 step 1).
 *   mask         invalid scores replaced by -inf before the max (§2.1), on the tile-local column.
 *   max / keep   lazy max with threshold 8, alpha, bias: §2.3 steps 2-4 unchanged.
 *   exp          variant A ex2 on every column; variant B poly on tile-local columns with
 *                ((c >> 3) & 3) == 1 (pairs 4-7 and 20-23 of the tile's 32 pairs).
 *   P            cvt.rn.bf16 (pack_bf16x2), stored to TMEM as BF16.
 *   row sum      8 streams by c mod 8 (four f32x2 accumulators = stream pairs (2q, 2q + 1)), each
 *                seeded with its first column and added left to right over its 8 terms, then the
 *                fixed tree ((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7)); L = L * alpha + T (ftz).
 *   O rescale    mul.rn (non-FTZ) over the 256 FP32 columns in TMEM, warp-wide when any row of the
 *                warp does not keep (alpha = 1.0 is exact).
 *   O += P V     4 tcgen05.mma (M = 128, N = 256, K = 16) per tile, ascending over the tile's 64
 *                keys (keys 16 i .. 16 i + 15 in instruction i); the first carries accumulate-off at
 *                a row's / segment's first tile: every O element is one ascending K16 chain (§2.3
 *                step 9), 4 updates per tile.
 *   SEG tree     §2.6 unchanged (segments of seg_tiles 64-key tiles anchored at key 0, SegFoldT).
 *   finalize     §2.4 unchanged (IEEE 1/L, explicit +0 / -inf for a row without a valid key).
 *
 * Schedule (free, §2.5): one CTA = ONE wave of 128 GQA-packed rows (row r = token r / G, query head
 * r % G of the launch's head group) of one (sequence, kv head); 256 threads: warps 0-3 softmax +
 * epilogue, thread 128 MMA issuer, thread 192 TMA submitter, thread 224 completion publisher.
 * Shared memory 192 KiB: Q tile 64 KiB (4 chunks of [128 rows][64 features], 128 B swizzle), two K
 * and two V stages of 32 KiB (4 chunks of [64 keys][64 features]). Two full waves do not fit
 * (2 x 64 + 4 x 32 = 256 KiB > 227 KiB), hence one wave; its S/P is double-buffered in TMEM and QK
 * runs two tiles ahead (the head-dim-128 kernel's single-wave form, kOptAhead1).
 * TMEM (512 columns allocated): S/P slot j at column 128 j (64 columns of S; P = 32 columns of
 * BF16 pairs), O at columns 256..511: 2 x 64 + 256 = 384 columns in use.
 */
#pragma once
#include "hetero_attn_sm100_vl.cuh"

namespace hetero_sm100 {

constexpr int kTile256 = 64;                 // numerical key tile at head dim 256
constexpr int kSegSlotQuads256 = 64 * 128;   // float4 per backing slot (256 features x 128 rows)
constexpr int kThreads256 = 256;
constexpr int kStagePitch256 = 264;          // epilogue staging row pitch in BF16 (528 B)
static_assert(kKV == 2, "two K/V stages: stage = S/P slot = update & 1 throughout this file");

struct alignas(1024) Shared256 {
  uint16_t q[128 * 256];
  uint16_t k[kKV][64 * 256];
  uint16_t v[kKV][64 * 256];
};
static_assert(sizeof(Shared256) == 196608, "192 KiB");
static_assert(128 * kStagePitch256 * 2 <= int(sizeof(Shared256::q) + sizeof(Shared256::k) / kKV),
              "the epilogue staging tile overlays q and the first K stage");

/** descriptor() with the leading-dimension byte offset (the distance between two 64-feature chunks
 *  of an MN-major operand) given in 16 B units: 512 = 8 KiB = one [64 keys][64 features] chunk. */
__device__ __forceinline__ uint64_t descriptor_lbo(const void* p, uint32_t lbo16) {
  return uint64_t((shared_address(p) >> 4) & 0x3FFFu) | (uint64_t(lbo16) << 16) |
         (uint64_t(64) << 32) | (uint64_t(1) << 46) | (uint64_t(2) << 61);
}

/** QK at head dim 256: sixteen K16 updates ascending over the features, the first with accumulate
 *  off (§2.3 step 1). Feature chunk c (64 features) of Q starts 1024 c (16 KiB), of the 64-key K
 *  tile 512 c (8 KiB), in 16 B descriptor units; inside a chunk a K16 step is 2 units (32 B). */
#define HQK256_STEP(ao, bo)                                                               \
  "add.u64 a,%1," #ao ";\n" "add.u64 b,%2," #bo ";\n"                                     \
  "tcgen05.mma.cta_group::1.kind::f16 [%0],a,b,%3,p;\n"
__device__ __forceinline__ void qk_sequence256(uint32_t dst, uint64_t q, uint64_t k,
                                               uint32_t instruction) {
  asm volatile(
    "{ .reg .b64 a,b; .reg .pred p,leader; elect.sync _|leader,1; @!leader bra DONE;\n"
    "setp.ne.b32 p,0,0;\n"
    HQK256_STEP(0, 0)
    "setp.ne.b32 p,1,0;\n"
    HQK256_STEP(2, 2) HQK256_STEP(4, 4) HQK256_STEP(6, 6)
    HQK256_STEP(1024, 512) HQK256_STEP(1026, 514) HQK256_STEP(1028, 516) HQK256_STEP(1030, 518)
    HQK256_STEP(2048, 1024) HQK256_STEP(2050, 1026) HQK256_STEP(2052, 1028) HQK256_STEP(2054, 1030)
    HQK256_STEP(3072, 1536) HQK256_STEP(3074, 1538) HQK256_STEP(3076, 1540) HQK256_STEP(3078, 1542)
    "DONE: }\n"
    :: "r"(dst), "l"(q), "l"(k), "r"(instruction) : "memory");
}

/** RECIPE §2.3 step 8 at head dim 256: O *= alpha over the 256 FP32 columns (non-FTZ mul.rn). */
__device__ __forceinline__ void correction256(uint32_t base, float alpha) {
  #pragma unroll
  for (int chunk = 0; chunk < 8; ++chunk) {
    float values[32];
    load32(base + chunk * 32, values);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    #pragma unroll
    for (int j = 0; j < 32; j += 2) multiply_pair<false>(values[j], values[j + 1], alpha);
    store16(base + chunk * 32, *reinterpret_cast<float(*)[16]>(values));
    store16(base + chunk * 32 + 16, *reinterpret_cast<float(*)[16]>(values + 16));
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

using SegFold256 = SegFoldT<kSegSlotQuads256>;

/** seg_boundary_push for 256 features (four 64-feature chunks); see the head-dim-128 function. */
__device__ __forceinline__ void seg_boundary_push256(SegFold256& f, bool push, float M, float L,
                                                     float scale_log2, uint32_t o_tmem) {
  int dst = 0;
  if (push) {
    f.push_leaf(M, L, scale_log2);
    dst = f.materialize();
  }
  if (__any_sync(0xffffffffu, push)) {
    #pragma unroll 1
    for (int part = 0; part < 4; ++part) {
      float v[64];
      load32(o_tmem + 64 * part, *reinterpret_cast<float(*)[32]>(v));
      load32(o_tmem + 64 * part + 32, *reinterpret_cast<float(*)[32]>(v + 32));
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      if (push) {
        f.replay(64 * part, v);
        f.store(dst, 64 * part, v);
      }
    }
  }
}

/** seg_root_to_tmem for 256 features. */
__device__ __forceinline__ void seg_root_to_tmem256(const SegFold256& f, bool replay,
                                                    uint32_t o_tmem) {
  if (!__any_sync(0xffffffffu, replay)) return;
  #pragma unroll 1
  for (int part = 0; part < 4; ++part) {
    float v[64];
    load32(o_tmem + 64 * part, *reinterpret_cast<float(*)[32]>(v));
    load32(o_tmem + 64 * part + 32, *reinterpret_cast<float(*)[32]>(v + 32));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    if (replay) f.replay(64 * part, v);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      store16(o_tmem + 64 * part + 16 * i, *reinterpret_cast<float(*)[16]>(v + 16 * i));
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

/**
 * Softmax of one 64-key tile for one row (one thread): RECIPE §2.3 steps 2-8 and the TMEM handoff.
 * `update` = tile index of the item (S/P slot update & 1), `limit` = the row's last valid key (-1:
 * none), `first_update` = first tile of the row's current segment (no rescale there).
 * probabilities[slot] collects 8 arrivals per tile: per warp, "O ready" (the vote's, or after the
 * rescale) and "P stored".
 */
template <uint64_t EMU, bool MASKED>
__device__ __forceinline__ void softmax_tile64(
    int update, int limit, uint32_t tmem, float scale_log2, float& maximum, float& denominator,
    uint64_t* qk_done, uint64_t* pv_done, uint64_t* probabilities, int first_update) {
  const int sslot = update & 1;
  const uint32_t sbase = tmem + 128 * sslot;
  wait(&qk_done[sslot], (update >> 1) & 1);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  float scores[2][32];
  load32(sbase, scores[0]);
  load32(sbase + 32, scores[1]);
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  if constexpr (MASKED) {
    // §2.1: invalid scores -> -inf before the max (tile-local column c is key 64 update + c).
    const int local_limit = limit - update * kTile256;
    #pragma unroll
    for (int c = 0; c < 64; ++c)
      if (c > local_limit) scores[c / 32][c % 32] = -CUDART_INF_F;
  }
  // §2.3 step 2 (order free): mx = max(M, max_c S).
  float m[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) m[i] = maximum;
  #pragma unroll
  for (int c = 0; c < 64; ++c) m[c % 8] = max_f32(m[c % 8], scores[c / 32][c % 32]);
  float next_maximum = max_f32(max_f32(max_f32(m[0], m[1]), max_f32(m[2], m[3])),
                               max_f32(max_f32(m[4], m[5]), max_f32(m[6], m[7])));
  // §2.3 step 3.
  float safe_maximum = next_maximum == -CUDART_INF_F ? 0.0f : next_maximum;
  const float shift = mul_rn(sub_rn(maximum, safe_maximum), scale_log2);
  const bool keep = shift >= -8.0f;
  if (keep) {
    next_maximum = maximum;
    safe_maximum = maximum;
  }
  // §2.3 step 4.
  const float bias = mul_rn(-safe_maximum, scale_log2);
  // Warp-wide rescale is legal: non-FTZ mul by alpha = 1.0 is exact (§2.3 step 8).
  const bool rescale = vote_and_arrive(&probabilities[sslot], !keep, update != first_update);
  const float alpha = keep ? 1.0f : ex2(shift);
  // §2.3 steps 5-7: acc[q] = streams (2q, 2q + 1), seeded with columns 0..7, columns ascending.
  FloatPair acc[4];
  uint32_t packed[32];
  #pragma unroll
  for (int pair = 0; pair < 32; ++pair) {
    const int c = 2 * pair;
    const FloatPair x = affine_pair(scores[c / 32][c % 32], scores[c / 32][c % 32 + 1], scale_log2, bias);
    const FloatPair p = emu_pair(EMU, pair) ? poly_exp2_pair(x.lo, x.hi)
                                            : FloatPair{ex2(x.lo), ex2(x.hi)};
    packed[pair] = pack_bf16x2(p.lo, p.hi);
    if (c < 8) acc[(c & 7) >> 1] = p;
    else acc[(c & 7) >> 1] = add_pair_ftz(acc[(c & 7) >> 1], p);
  }
  // P (BF16 pairs) over S: keys 0..31 -> TMEM columns 0..15, keys 32..63 -> 16..31 of the slot.
  store16_bits(sbase, packed);
  store16_bits(sbase + 16, packed + 16);
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  arrive_warp_local(&probabilities[sslot]);
  const float T = add_ftz(add_ftz(add_ftz(acc[0].lo, acc[0].hi), add_ftz(acc[1].lo, acc[1].hi)),
                          add_ftz(add_ftz(acc[2].lo, acc[2].hi), add_ftz(acc[3].lo, acc[3].hi)));
  denominator = add_ftz(mul_ftz(denominator, alpha), T);
  maximum = next_maximum;
  if (rescale) {
    // PV(update - 1) must have retired before O is rescaled (QK(update) was issued before it).
    wait(&pv_done[(update - 1) & 1], ((update - 1) >> 1) & 1);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    correction256(tmem + 256, alpha);
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    arrive_warp_local(&probabilities[sslot]);
  }
}
static_assert([] {
  for (int c = 0; c < 64; ++c)
    if (emu_pair(kEmuVariantB, c / 2) != hetero_attn::emulated(c)) return false;
  return true;
}(), "variant-1 pair mask on a 64-column tile must equal the oracle's predicate");

/**
 * G = query heads packed per token in this launch (1, 2, 4, 8 or 16; CTA x serves head group
 * [hq_off + G (x % hq_groups), + G) of every kv head). EMU: kEmuNone (variant A) or kEmuVariantB.
 * SEG: recipe hetero_attn_segtree (§2.6) with Params::seg_tiles 64-key tiles per segment.
 */
template <int G, uint64_t EMU, bool CAUSAL, bool SEG>
__global__ __launch_bounds__(kThreads256, 1) void hetero_attn_sm100_d256_kernel(
    const __grid_constant__ CUtensorMap mapq,
    const __grid_constant__ CUtensorMap mapk,
    const __grid_constant__ CUtensorMap mapv,
    const ParamsVL params) {
  static_assert(G == 1 || G == 2 || G == 4 || G == 8 || G == 16, "GQA group");
  constexpr int cta_tokens = 128 / G;
  constexpr int PROD = 128;  // MMA issuer = PROD, TMA submitter = PROD + 64, publisher = PROD + 96
  extern __shared__ __align__(1024) unsigned char storage[];
  auto& s = *reinterpret_cast<Shared256*>(storage);
  __shared__ __align__(8) uint64_t loaded_q, loaded_k[kKV], loaded_v[kKV];
  __shared__ __align__(8) uint64_t query_ready, keys_ready[kKV], values_ready[kKV];
  __shared__ __align__(8) uint64_t qk_done[kKV], pv_done[kKV];
  __shared__ __align__(8) uint64_t probabilities[2], output_ready;
  __shared__ uint32_t tmem_slot;

  // PDL (launched with programmatic stream serialization): no global memory is read or written before the previous
  // grid has completed; the next grid is released at once (its own wait still waits for this grid). Schedule only.
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int thread = threadIdx.x;
  const int row = thread & 127;
  // Work item (hetero_varlen_items.cuh). The grid is sized from the host bounds: an index without
  // work leaves here (every thread; nothing was initialized, allocated or written).
  const int hq_group = int(blockIdx.x) % params.hq_groups;
  const VlWork vw = vl_work(params.vl, params.vl_compact, params.m_blocks, params.Hkv, cta_tokens,
                            int(blockIdx.x) / params.hq_groups);
  if (vw.block < 0) return;
  const int seq = vw.seq, kv_head = vw.kv_head;
  bool vdead;  // more keys than the host bound (vl_seq): served without keys, stored as NaN
  const SeqInfo vseq = vl_seq(params, seq, vdead);
  const int Sq = vseq.q_len, Sk = vseq.k_len;
  const int token_begin = vw.block * cta_tokens;
  if (token_begin >= Sq) return;
  const int q_head0 = kv_head * params.hq_ratio + params.hq_off + hq_group * G;
  // Tiles the CTA runs: up to the last tile with a valid key for its last live token (§2.2); a
  // block without any valid key runs one (fully masked) tile.
  const int lk_last = last_key<CAUSAL>(min(token_begin + cta_tokens - 1, Sq - 1), Sq, Sk);
  const int updates = lk_last < 0 ? 1 : lk_last / kTile256 + 1;
  // §2.6: tile u opens a segment iff u % seg_tiles == 0; its PV is then issued accumulate-off.
  const int seg_tiles = SEG ? params.seg_tiles : 1;

  if (thread == 0) {
    init_barrier(&loaded_q, 1);
    init_barrier(&query_ready, 1);
    init_barrier(&output_ready, 1);
    #pragma unroll
    for (int i = 0; i < kKV; ++i) {
      init_barrier(&loaded_k[i], 1);
      init_barrier(&loaded_v[i], 1);
      init_barrier(&keys_ready[i], 1);
      init_barrier(&values_ready[i], 1);
      init_barrier(&qk_done[i], 1);
      init_barrier(&pv_done[i], 1);
      init_barrier(&probabilities[i], 8);
    }
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  synchronize_cta();

  // K or V tile `update` of the sequence into stage update % 2: four [64 keys][64 features] chunks.
  auto load_kv = [&](bool is_key, int update) {
    const int slot = update % kKV;
    const int key_begin = update * kTile256;
    int block, token;
    if (key_begin >= Sk) {  // only a sequence without keys: an all-zero out-of-bounds tile
      block = 0;
      token = params.kv_oob_token;
    } else {
      const KvCoord c = kv_coord(params.vl, vseq, seq, key_begin);
      block = c.blk;
      token = c.key;
    }
    // (Branch on the map, never select it: see the head-dim-128 kernel.)
    if (is_key) {
      expect_tx(&loaded_k[slot], 32768);
      #pragma unroll
      for (int chunk = 0; chunk < 4; ++chunk)
        load_tile(mapk, s.k[slot] + chunk * 64 * 64, &loaded_k[slot], chunk, kv_head, token, block);
    } else {
      expect_tx(&loaded_v[slot], 32768);
      #pragma unroll
      for (int chunk = 0; chunk < 4; ++chunk)
        load_tile(mapv, s.v[slot] + chunk * 64 * 64, &loaded_v[slot], chunk, kv_head, token, block);
    }
  };
  if (thread == PROD + 64) {
    // Prologue order Q, K0, K1.
    expect_tx(&loaded_q, 65536);
    #pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk)
      load_tile(mapq, s.q + chunk * 128 * 64, &loaded_q, chunk, q_head0, vseq.q0 + token_begin, 0);
    load_kv(true, 0);
    if (updates > 1) load_kv(true, 1);
  }
  if (thread < 32)
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1;"
                 :: "r"(shared_address(&tmem_slot)), "r"(512) : "memory");
  synchronize_cta();
  const uint32_t tmem = tmem_slot;
  const uint32_t o_tmem = tmem + 256;

  // Instruction descriptors: BF16 x BF16 -> FP32, K-major A, M = 128; QK N = 64, PV N = 256 with
  // the MN-major B operand (V).
  constexpr uint32_t base_instruction = (1u << 4) | (1u << 7) | (1u << 10) | ((128u / 16) << 24);
  constexpr uint32_t qk_instruction = base_instruction | ((64u / 8) << 17);
  constexpr uint32_t pv_instruction = base_instruction | ((256u / 8) << 17) | (1u << 16);

  float maximum = -CUDART_INF_F;
  float denominator = 0.0f;
  std::conditional_t<SEG, SegFold256, char> fold;  // SEG: the row's tree (softmax threads)
  bool seg_replay = false;

  if (thread >= PROD) {
    if (thread == PROD + 64) {
      // Load order K0, K1, V0, K2, V1, ..., Vlast. A stage is refilled once its consumer retired.
      for (int ordinal = (updates > 1 ? 2 : 1); ordinal < 2 * updates; ++ordinal) {
        const bool is_key = (ordinal & 1) != 0 && ordinal < 2 * updates - 1;
        const int update = is_key ? (ordinal + 1) / 2 : (ordinal - 1) / 2;
        const int slot = update % kKV, cycle = update / kKV;
        if (update >= kKV) wait(is_key ? &qk_done[slot] : &pv_done[slot], (cycle - 1) & 1);
        load_kv(is_key, update);
      }
    } else if (thread == PROD + 96) {
      // Completion publisher: fixed order, so values_ready(u) implies K(u + 1) landed.
      wait(&loaded_q, 0);
      arrive_local(&query_ready);
      wait(&loaded_k[0], 0);
      arrive_local(&keys_ready[0]);
      for (int ordinal = 1; ordinal < 2 * updates; ++ordinal) {
        const bool is_key = (ordinal & 1) != 0 && ordinal < 2 * updates - 1;
        const int update = is_key ? (ordinal + 1) / 2 : (ordinal - 1) / 2;
        const int slot = update % kKV, phase = (update / kKV) & 1;
        if (is_key) {
          wait(&loaded_k[slot], phase);
          arrive_local(&keys_ready[slot]);
        } else {
          wait(&loaded_v[slot], phase);
          arrive_local(&values_ready[slot]);
        }
      }
    } else if (thread == PROD) {
      // MMA issuer. One wave, two S/P slots: QK(u + 2) is issued right after PV(u) into the slot
      // PV(u) just read, so it runs while softmax(u + 1) works.
      const uint64_t qd = descriptor(s.q, false);
      wait(&query_ready, 0);
      wait(&keys_ready[0], 0);
      qk_sequence256(tmem, qd, descriptor(s.k[0], false), qk_instruction);
      commit_one(&qk_done[0]);
      if (updates > 1) {
        wait(&keys_ready[1], 0);
        qk_sequence256(tmem + 128, qd, descriptor(s.k[1], false), qk_instruction);
        commit_one(&qk_done[1]);
      }
      int pv_next_open = 0;
      for (int update = 0; update < updates; ++update) {
        const int slot = update & 1, parity = (update >> 1) & 1;
        bool accumulate = update != 0;
        if constexpr (SEG) {
          accumulate = update != pv_next_open;
          if (!accumulate) pv_next_open += seg_tiles;
        }
        wait(&probabilities[slot], parity);   // P stored and O rescaled (or no rescale), 4 warps
        wait(&values_ready[slot], parity);    // also implies K(update + 1) landed
        // Keys 0..63 of the tile: four K16 steps ascending (V rows 16 i.. start 2 KiB i into every
        // 64-feature chunk; P columns 8 i..).
        pv_keys_0_63(o_tmem, tmem + 128 * slot, descriptor_lbo(s.v[slot], 512), pv_instruction,
                     accumulate);
        commit_one(&pv_done[slot]);
        if (update + 2 < updates) {
          wait(&keys_ready[slot], ((update + 2) >> 1) & 1);
          qk_sequence256(tmem + 128 * slot, qd, descriptor(s.k[slot], false), qk_instruction);
          commit_one(&qk_done[slot]);
        }
      }
      wait(&pv_done[(updates - 1) & 1], ((updates - 1) >> 1) & 1);
      arrive_local(&output_ready);
    }
    return;
  }

  // ---- softmax threads (one row each)
  const int token = token_begin + row / G;
  const int limit = last_key<CAUSAL>(token, Sq, Sk);
  {
    // Tiles every row of the wave sees unmasked: the first token has the smallest limit.
    const int wave_limit = last_key<CAUSAL>(token_begin, Sq, Sk);
    int interior = wave_limit < 0 ? 0 : (wave_limit + 1) / kTile256;
    if (interior > updates) interior = updates;
    auto tile = [&](auto masked, int update, int first_update) {
      softmax_tile64<EMU, decltype(masked)::value>(update, limit, tmem, params.scale_log2, maximum,
                                                   denominator, qk_done, pv_done, probabilities,
                                                   first_update);
    };
    using Unmasked = std::integral_constant<bool, false>;
    using Masked = std::integral_constant<bool, true>;
    if constexpr (SEG) {
      // §2.6: n_r = ceil(B_r / SEG) segments, B_r = limit + 1; one pass per segment [lo, hi).
      const int n_r = seg_count(limit + 1, seg_tiles * kTile256);
      bool seg_started = false;
      int seg_k = 0;
      for (int lo = 0; lo < updates; lo += seg_tiles, ++seg_k) {
        if (lo > 0) {
          // Segment seg_k opens: leaf seg_k - 1 (its last PV retired) is pushed by every row that
          // has it, then the row state restarts; tile lo is the segment's first (its vote arrives
          // "O ready" without a rescale) and its PV is issued accumulate-off.
          wait(&pv_done[(lo - 1) & 1], ((lo - 1) >> 1) & 1);
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
          if (!seg_started) {
            fold.init(params.seg_ws +
                      (int64_t(sm_id() * 2) * params.seg_depth) * kSegSlotQuads256 + row);
            seg_started = true;
          }
          seg_boundary_push256(fold, seg_k - 1 < n_r, maximum, denominator, params.scale_log2,
                               o_tmem);
          asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
          maximum = -CUDART_INF_F;
          denominator = 0.0f;
        }
        const int hi = min(lo + seg_tiles, updates), mid = max(lo, min(interior, hi));
        for (int update = lo; update < mid; ++update) tile(Unmasked{}, update, lo);
        for (int update = mid; update < hi; ++update) tile(Masked{}, update, lo);
      }
      --seg_k;
      // §2.6.3/4: the last segment's leaf (if the row has it) and the root.
      const bool pushed = seg_k < n_r;
      if (seg_started && pushed) fold.push_leaf(maximum, denominator, params.scale_log2);
      if (seg_started && fold.ctr.count() > 0) {
        const SegNode root = fold.finish(pushed, params.scale_log2);
        maximum = root.M;
        denominator = root.L;
        seg_replay = !fold.trivial();
      }
    } else {
      for (int update = 0; update < interior; ++update) tile(Unmasked{}, update, 0);
      for (int update = interior; update < updates; ++update) tile(Masked{}, update, 0);
    }
  }

  // ---- epilogue (§2.4), softmax threads
  wait(&output_ready, 0);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if constexpr (SEG) seg_root_to_tmem256(fold, seg_replay, o_tmem);
  {
    // Staging tile: overlays s.q and the start of s.k[0] (every QK / PV has retired).
    uint16_t* const stage = reinterpret_cast<uint16_t*>(storage);
    const float inverse = finalize_inv(denominator);
    const int head = q_head0 + row % G;
    #pragma unroll 4
    for (int col = 0; col < 256; col += 16) {
      float values[16];
      load16(o_tmem + col, values);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int block = 0; block < 2; ++block) {
        uint4 line;
        uint32_t* words = reinterpret_cast<uint32_t*>(&line);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float lo = values[block * 8 + 2 * j], hi = values[block * 8 + 2 * j + 1];
          multiply_pair<false>(lo, hi, inverse);
          words[j] = vdead ? kVlPoisonBf16x2 : inverse == 0.0f ? 0u : pack_bf16x2(lo, hi);   // §2.2: explicit +0
        }
        *reinterpret_cast<uint4*>(stage + row * kStagePitch256 + col + block * 8) = line;
      }
    }
    if (token < Sq)
      params.lse[int64_t(vseq.q0 + token) * params.Hq + head] =
          vdead ? vl_poison_f32() : finalize_lse(maximum, denominator, params.scale_log2);
    __syncwarp();
    // Coalesced store: the warp's 32 rows, one row per step, 16 B per lane. Rows past the
    // sequence's last query (the next sequence's rows) were computed and are NOT stored.
    const int lane = thread & 31;
    const int warp_row0 = row & ~31;
    #pragma unroll 4
    for (int i = 0; i < 32; ++i) {
      const int rr = warp_row0 + i;
      const int t = token_begin + rr / G;
      const int h = q_head0 + rr % G;
      if (t < Sq)
        *reinterpret_cast<uint4*>(params.out + (int64_t(vseq.q0 + t) * params.Hq + h) * 256 + lane * 8) =
            *reinterpret_cast<const uint4*>(stage + rr * kStagePitch256 + lane * 8);
    }
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  asm volatile("bar.sync 2,128;" ::: "memory");
  if (thread < 32) {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;"
                 :: "r"(tmem), "r"(512) : "memory");
  }
}

}  // namespace hetero_sm100
