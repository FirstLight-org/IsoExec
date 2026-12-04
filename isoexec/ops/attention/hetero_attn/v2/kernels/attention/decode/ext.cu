// hetero_attn_segtree (kernels/RECIPE.md §2.6; recipe v2 adds head dim 256) decode path: mma.sync m16n8k16, ONE
// source for sm_90a and sm_100a (the same program on both arches, like gemm/decode).
//
// IsoExec v2 of the upstream file. What changed is OWNERSHIP ONLY for head dim 128 (the numerical program of a row
// is the upstream one, operation for operation):
//   * variable-length entry point `hetero_attn_fwd_varlen`: a work item is (sequence, kv head, segment[, row block]);
//     the grid is sized from host BOUNDS only (nseq, max_seqlen_q, max_seqlen_k) and every length, border, block
//     table entry and tile address is read on the device (common/hetero_varlen.cuh), so a call can be recorded in a
//     CUDA graph and replayed over different lengths / block tables written in place.
//   * K/V tiles come by TMA straight from the caller's memory: a paged cache [blocks, page, Hkv, D] (any 16-byte
//     strides one descriptor can express, e.g. K = cache[:, 0] of [blocks, 2, page, Hkv, D]; page a multiple of
//     the key tile, so a tile is one box inside one page) or packed rows [Tk, Hkv, D]. No gather, no host read.
//     Key rows at or past a sequence's k_len inside its last tile are whatever the memory holds (stale cache rows,
//     the next sequence's rows, +0 past the end of the tensor): their scores are replaced by -inf (§2.1), so K is
//     never observed and P = +0 multiplies V (finite memory is the caller's contract, hetero_varlen.cuh).
//   * head dim 256 (recipe v2): key tile T(256) = 64 keys. S = QK^T is 16 ascending K16 updates, the row sum has
//     8 terms per stream, O += P V is 4 ascending K16 updates per feature; everything else is the D = 128 program.
//     A K or V tile is 32 KiB at both head dims (128 x 128 or 64 x 256 bf16), so the rings are shared.
//   * the dense-rectangle entries (hetero_attn_fwd / hetero_attn_fwd_seg) are the same kernels with arithmetic
//     lengths (no metadata tensors).
//
// NUMERICAL PROGRAM: identical to attention/reference (the oracle). Each row's segment k is a leaf: §2.3 over the
// segment's global key tiles from a fresh state -- per tile S = QK^T as D/16 ascending K16 mma.sync updates from
// +0 per output, mask by replacement, lazy max (hetero_softmax.cuh lazy_step), p = exp_col<V>, P = cvt.rn.bf16,
// the 8-stream row sum (stream k = column k mod 8, left to right over j, then sum_tree8), L update, O rescale
// (mul.rn.f32, or the +0 seed at the segment's first tile), O += P V as T/16 ascending K16 updates. Leaves are
// merged by the canonical adjacent-pair tree (hetero_segtree.cuh SegTreeCounter / merge_*) and the root is
// finalized by §2.4. Every per-element operation and operand order equals the reference's; only ownership
// differs (which warp computes which columns / features, where p crosses through shared memory).
//
// Execution (all free per RECIPE §2.5 / §2.6.5). T = key tile, D = head dim.
//   leaf  : one CTA per work item (sequence, kv head, segment[, row block]); the item's rows are the GQA group's q
//           heads x the sequence's query tokens (packed row r = token r / ratio, head hkv*ratio + r % ratio; any
//           ratio). One WARPGROUP per 16 packed rows (NWG = 1 or 2; 33+ rows use 32-row CTAs); a CTA's warpgroups
//           share its K/V stream (each tile read once). NWG == 1 runs two CTAs per SM (one, with a deeper ring,
//           when the grid fits on the SMs); one producer warp issues every TMA. K/V tiles arrive by TMA (4-D
//           tensor map (d, kv head, key in page, block), D/64 128-byte-swizzled [T keys][64 dims] boxes per
//           tile) into a ring of 32 KiB slots holding K0, V0, K1, V1, ... with full / empty mbarriers. Per tile
//           and warpgroup (two named barriers):
//             B  every warp: tile max = fmaxf of the 4 warps' partial maxima (order free), lazy_step (all warps hold
//                identical M), p / P for its own T/4 columns -> smem (fp32 p for the sum, bf16 P for the PV)
//                                                                                       | barrier 2
//             C1 thread (row, stream k): s_k left to right over j from fp32 p, sum_tree8 by shfl_xor 1, 2, 4
//                (commutative pairs, all lanes equal), L update
//             C2 warp w: O[:, D/4 w, D/4 (w+1)) rescale (or the +0 seed at the segment's first tile) + T/16 K16
//                updates (A = P by ldmatrix, B = V by ldmatrix.trans), interleaved with the NEXT tile's S columns
//                [T/4 w, T/4 (w+1)) (Q fragments in registers, K by ldmatrix), mask, partial row max -> smem
//                                                                                       | barrier 1
//           A row with n_r == 1 writes its output and lse (§2.4) directly; otherwise the leaf publishes
//           (O[D], M, L) fp32 to the workspace [row][segment]. Rows without keys write +0 / -inf (k == 0 item).
//           An item without rows, or whose segment holds no key of its rows, returns at once.
//   leaf, row-owner layout (decode_rows_kernel; 17..64 rows when its grid fills the SMs): a warp owns 16 rows and
//           all T columns / D features of them, so the whole softmax of a row stays in one quad (no shared p, no
//           barriers, P straight from the S accumulator into the PV A fragments); two work items per CTA, one compute
//           warp per SM sub-partition. Same bits: every per-element operation and order is the reference's (only
//           ownership and the K/V schedule differ). At D = 256 the Q fragments are read from shared memory
//           (ldmatrix) instead of being held in registers (register budget).
//   combine: one warp per row with n_r > 1; lane owns D/32 features; SegTreeCounter over the row's leaves (each lane
//           repeats the scalar M / L merges, all lanes bit-equal), §2.4 on the root. Launched only if the host
//           bound max_seqlen_k exceeds SEG.
//
// Entry points:
//   hetero_attn_fwd_varlen(q, k, v, out, lse, cu_seqlens_q, seq_k, block_table | None, causal, scale_log2_bits,
//                          variant, seg_keys, max_seqlen_q, max_seqlen_k)
//       q, out [T, Hq, D] bf16; lse [T, Hq] fp32; int32 metadata on the device
//       paged   k, v [blocks, page, Hkv, D], block_table [nseq, nb], seq_k [nseq] keys per sequence
//       packed  k, v [Tk, Hkv, D], block_table None, seq_k [nseq + 1] cumulative key offsets
//       max_seqlen_q / max_seqlen_k: host upper bounds (grid, workspace); overstating them changes no bit. A
//       sequence with more keys than max_seqlen_k gets NaN rows (out and lse): loud, never a truncated result.
//   hetero_attn_fwd(q, k, v, out, lse, causal, scale_log2_bits, variant)              == seg_keys 0 (v1), dense
//   hetero_attn_fwd_seg(q, k, v, out, lse, causal, scale_log2_bits, variant, seg_keys)                   dense
// Requires (query tokens of a sequence) * (Hq / Hkv) <= 256 (decode / spec-decode shapes).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <type_traits>
#include <unordered_map>
#include <cuda.h>
#include <cudaTypedefs.h>

#include "hetero_softmax.cuh"
#include "hetero_segtree.cuh"
#include "hetero_varlen.cuh"

// The module is built once per device family (one -gencode each), and __CUDA_ARCH_LIST__ names that family in both
// the host and the device pass. DECODE_BLACKWELL (sm_100a build) compiles the Blackwell-only parts: the split leaf
// and the hybrid launch, the leaf's second producer warp, the combine kernel's batched loads. The sm_90a build
// compiles none of them: its device code is the code these parts were added to, unchanged.
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ >= 1000
#define DECODE_BLACKWELL 1
#else
#define DECODE_BLACKWELL 0
#endif

namespace hetero_attn_decode {
namespace {

using namespace hetero_attn;

constexpr int kMaxRows = 256;
constexpr int kSlotBytes = 32768;  // one K or V tile at either head dim: D/64 TMA boxes [T keys][64 dims]
constexpr int kHalfBytes = 16384;  // one T/2-key half of a K or V tile (row-owner layout)

/** Key tile T(D) of the recipe (numerical): 128 keys at head dim 128, 64 keys at head dim 256. */
template <int D>
struct Geo {
  static_assert(D == 128 || D == 256, "head dim");
  static constexpr int kT = D == 128 ? 128 : 64;
  static constexpr int kPs = kT + 8;  // fp32 p row stride (floats): conflict-free float2 stores / stream loads
  static constexpr int kPb = kT + 8;  // bf16 P row stride (elements): conflict-free ldmatrix
  static_assert(kT * D * 2 == kSlotBytes && (kT / 2) * D * 2 == kHalfBytes, "tile bytes");
};

//: One CTA per (sequence, kv head, segment[, row block]) with NWG warpgroups; warpgroup w owns 16 packed rows
//: [row0 + 16 w, row0 + 16 w + 16) and all of them share one K/V ring (each tile is read from memory once).
//: NWG == 1 runs two CTAs per SM (the per-warpgroup tile loop is latency-bound; a second CTA overlaps its
//: phases), so its ring is 3 slots -- unless DEEP: when the grid has no more CTAs than SMs, one CTA per SM with a
//: 6-slot ring (a lone CTA is bound by its bytes in flight). NWG >= 2 runs one CTA per SM with a deeper ring.
//: sm_100a: a one-CTA-per-SM ring is fed by TWO producer warps, one for the K chunks and one for the V chunks (a
//: 6-slot ring gives each its own three slots): one warp's TMA stream tops out near 80 GB/s on B200, the rate a lone
//: CTA was bound by; two streams reach about twice that. The 3-slot ring shares its slots between K and V, so one.
template <int D, int NWG, int DEEP>
struct Cfg {
  static constexpr int kCtasPerSm = (NWG == 1 && !DEEP) ? 2 : 1;
  static constexpr int kSlots = NWG == 1 ? (DEEP ? 6 : 3) : 6;
#if DECODE_BLACKWELL
  static constexpr int kProducers = kSlots % 2 == 0 ? 2 : 1;      // producer warps (TMA issue)
#else
  static constexpr int kProducers = 1;
#endif
  static constexpr int kThreads = 128 * NWG + 32 * kProducers;
  static constexpr size_t kKvBytes = size_t(kSlots) * kSlotBytes;
  // per warpgroup: P bf16 [16][kPb], p fp32 [16][kPs], partial maxima [4][16], alpha [16], L [16]
  static constexpr size_t kWgBytes = 16 * Geo<D>::kPb * 2 + 16 * Geo<D>::kPs * 4 + 4 * 16 * 4 + 16 * 4 + 16 * 4;
  static constexpr size_t kSmem = kKvBytes + NWG * kWgBytes + 16 * kSlots + 1024;  // + mbarriers + alignment
};

struct Params {
  const uint16_t* q;   // [T, Hq, D] packed query rows (dense: [B, Sq, Hq, D])
  uint16_t* out;
  float* lse;          // [T, Hq] (dense: [B, Hq, Sq])
  float* part_o;       // [T*Hq][nseg][D]   workspace row = packed out row (token, head)
  float* part_ml;      // [T*Hq][nseg][2]  (M, L)
  VarlenDesc vl;       // vl.cu_q == nullptr: dense rectangle (Sq, Sk below; block = batch index)
  int Sq, Sk;          // dense only
  int kcap;            // paged: keys a block-table row can address (memory safety of the table read)
  int max_k;           // varlen: the host bound max_seqlen_k (sized nseg); a sequence with more keys is POISONED
  int Hq, Hkv, ratio;
  int seg_tiles;       // SEG / T, or a huge value for SEG = 0 (infinity)
  int nseg;            // workspace segment stride = segments of the longest possible row (host bound)
  int nrb;             // CTAs per (sequence, kv head, segment): packed rows are split into blocks of 16 NWG rows
  int nseq;
  float scale_log2;
#if DECODE_BLACKWELL
  int hybrid;          // > 0: hybrid launch (one segment, <= 16 rows): the plan below picks the long items
  int hyb_alpha10;     // plan constants (ownership only): latency factor x10,
  int hyb_cap;         // most split clusters
  int hyb_sms;         // SMs of the device
#endif
};

/** Lengths of work item b's sequence, read on the device (dense: arithmetic). */
__device__ __forceinline__ SeqInfo item_seq(const Params& p, int b) {
  SeqInfo s;
  if (p.vl.cu_q == nullptr) {
    s.q0 = b * p.Sq; s.q_len = p.Sq; s.k_len = p.Sk; s.k0 = 0;
    return s;
  }
  s = seq_info(p.vl, b);
  // The host understated max_seqlen_k for this sequence: its segments would not fit the workspace stride. Fail
  // loudly instead of truncating: the sequence is served as one without keys (border 0: no key is read, the
  // tested no-key path) and that path's store writes NaN instead of +0 / -inf (item_poisoned).
  if (s.k_len > p.max_k) s.k_len = 0;
  else if (s.k_len > p.kcap) s.k_len = p.kcap;
  return s;
}
/** The sequence has more keys than the host bound max_seqlen_k: its rows are NaN (out and lse). */
__device__ __forceinline__ bool item_poisoned(const Params& p, int b) {
  return p.vl.cu_q != nullptr && seq_info(p.vl, b).k_len > p.max_k;
}
/** TMA coordinates (key, block) of the sequence's keys [key0, key0 + n) (one box: never crosses a page). */
__device__ __forceinline__ KvCoord item_coord(const Params& p, const SeqInfo& s, int b, int key0) {
  if (p.vl.cu_q == nullptr) {
    KvCoord c;
    c.key = key0; c.blk = b;
    return c;
  }
  return kv_coord(p.vl, s, b, key0);
}
/** Border B_r of packed row r of the item (§2.1): valid keys are [0, B_r); 0 for padding rows. */
__device__ __forceinline__ int row_border(const Params& p, const SeqInfo& s, int r) {
  if (r >= s.q_len * p.ratio) return 0;
  return seq_border(s, r / p.ratio, p.vl.causal);
}
#if DECODE_BLACKWELL
// ------------------------------------------------------------------------------------------------ PDL
//: Every decode grid is launched with programmatic stream serialization (sm_100a build): it may start while the
//: previous grid in the stream runs. Its CTAs read and write NO global memory before griddepcontrol.wait (which
//: returns once that grid has completed and its writes are visible), then release their own dependents at once
//: (whose griddepcontrol.wait in turn waits for this grid's completion). Schedule only: no bit depends on it.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_release() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
template <typename Kern, typename... Args>
void launch_pdl(Kern kern, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, args...));
}

// ------------------------------------------------------------------------------------------------ hybrid plan
//: A large decode grid (more items than the SMs serve as clusters) lasts as long as its longest item: a lone
//: 3328-key item takes 50 us in the leaf, while the whole call's bytes need about 20. The hybrid launch serves the
//: few long items in the split leaf (C = 4, about 2.4x shorter) and the rest in the leaf, as two grids that run
//: at once: the split grid is a programmatic dependent of the leaf grid, which releases it on entry, and takes the
//: SMs the leaf's short items leave. Every CTA of both grids derives the same plan from the lengths (integer
//: arithmetic, so all agree):
//:   tiles(s) = key tiles of sequence s, total = sum over s;  T0 = max(16, ceil(alpha * total * Hkv / (2 SMs)))
//:   (a sequence above T0 has a leaf latency, ~1.5 us a tile with a second CTA on its SM, above alpha times the
//:   call's throughput time, ~0.75 SM-us a tile);  T = the smallest T' >= T0 with at most cap / Hkv sequences
//:   above it (the split clusters fit the SMs at once);  long(s) = tiles(s) > T;  off when none is long.
//: alpha = 1.2: a long item the leaf grid starts late ends after the rest even below twice the throughput time
//: (e2e lengths, 1024 leaf items: alpha 2.0 left a 3200-key sequence in the leaf at 1.23x the call's native time).
//: Ownership only: an item's bits are the leaf's on either grid.
constexpr int kHybMinTiles = 16;
constexpr int kHybOff = 0x7fffffff;

/** Key tiles of sequence s's longest row (key tile 64, head dim 256): the leaf's nt for its item (one segment). */
__device__ __forceinline__ int hyb_tiles(const Params& p, int s) {
  const SeqInfo si = item_seq(p, s);
  if (si.q_len <= 0) return 0;
  return (seq_border(si, si.q_len - 1, p.vl.causal) + 63) / 64;
}
/** Sum over the CTA's NT threads, returned to every thread (red: NT / 32 ints of shared memory). */
template <int NT>
__device__ __forceinline__ int cta_sum(int v, int* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  int t = 0;
#pragma unroll
  for (int i = 0; i < NT / 32; ++i) t += red[i];
  return t;
}
/** Sequences above T (t0: tiles of sequence threadIdx.x, 0 past nseq; the rest are read again). */
template <int NT>
__device__ __forceinline__ int hyb_count(const Params& p, int t0, int T, int* red) {
  int n = t0 > T;
  for (int s = threadIdx.x + NT; s < p.nseq; s += NT) n += hyb_tiles(p, s) > T;
  return cta_sum<NT>(n, red);
}
/** The plan's T (kHybOff: plan off). Every thread of the CTA calls it; red: 2 NT / 32 + 1 ints. */
template <int NT>
__device__ int hybrid_threshold(const Params& p, int t0, int* red) {
  constexpr int NW = NT / 32;
  int tot = t0, mx = t0;
  for (int s = threadIdx.x + NT; s < p.nseq; s += NT) {
    const int t = hyb_tiles(p, s);
    tot += t;
    mx = max(mx, t);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    tot += __shfl_xor_sync(0xffffffffu, tot, o);
    mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  }
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = tot, red[NW + (threadIdx.x >> 5)] = mx;
  __syncthreads();
  tot = 0, mx = 0;
#pragma unroll
  for (int i = 0; i < NW; ++i) tot += red[i], mx = max(mx, red[NW + i]);
  const int64_t num = int64_t(p.hyb_alpha10) * tot * p.Hkv, den = int64_t(20) * p.hyb_sms;
  const int T0 = max(kHybMinTiles, int((num + den - 1) / den)), K = p.hyb_cap / p.Hkv;
  if (mx <= T0 || K <= 0) return kHybOff;
  // smallest T >= T0 with hyb_count(T) <= K (non-increasing in T, 0 at mx)
  int lo = T0, hi = mx;
  if (hyb_count<NT>(p, t0, T0, red) <= K) hi = T0;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (hyb_count<NT>(p, t0, mid, red) <= K) hi = mid;
    else lo = mid + 1;
  }
  return lo < mx ? lo : kHybOff;
}
/** Sequence of the k-th long sequence (ascending index) of the plan T, or -1. red: 2 NT / 32 + 1 ints. */
template <int NT>
__device__ int hybrid_pick(const Params& p, int t0, int T, int k, int* red) {
  constexpr int NW = NT / 32;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  int base = 0;
  for (int r0 = 0; r0 < p.nseq; r0 += NT) {
    const int s = r0 + threadIdx.x;
    const int t = r0 == 0 ? t0 : (s < p.nseq ? hyb_tiles(p, s) : 0);
    const bool f = t > T;
    const unsigned bal = __ballot_sync(0xffffffffu, f);
    __syncthreads();
    if (lane == 0) red[w] = __popc(bal);
    if (threadIdx.x == 0 && r0 == 0) red[2 * NW] = -1;
    __syncthreads();
    int before = base + __popc(bal & ((1u << lane) - 1u)), all = 0;
#pragma unroll
    for (int i = 0; i < NW; ++i) {
      if (i < w) before += red[i];
      all += red[i];
    }
    if (f && before == k) red[2 * NW] = s;
    base += all;
  }
  __syncthreads();
  return red[2 * NW];
}
#endif  // DECODE_BLACKWELL

__device__ __forceinline__ int64_t lse_index(const Params& p, const SeqInfo& s, int b, int i, int h) {
  if (p.vl.cu_q == nullptr) return (int64_t(b) * p.Hq + h) * p.Sq + i;
  return (int64_t(s.q0) + i) * p.Hq + h;
}

// ------------------------------------------------------------------------------------------------ PTX helpers

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred P;\n"
      "WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t"
      "@!P bra WAIT_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
/** Named barrier over the 128 threads of one warpgroup (id 1 + wg; id 0 is __syncthreads). */
__device__ __forceinline__ void wg_sync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(1 + wg) : "memory");
}
/** TMA tile load of a 4-D box (d0, d1, d2, d3) from tensor map `map` to shared `dst`, completion on `bar`. */
__device__ __forceinline__ void tma_load_4d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, int c3,
                                            uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], "
      "[%6];\n" ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(bar)
      : "memory");
}
/** Byte offset of 16-byte chunk c (0..D/8-1) of key row r in a K/V slot of D/64 128-byte-swizzled [KEYS][64] boxes. */
template <int KEYS>
__device__ __forceinline__ uint32_t kv_off(int r, int c) {
  return uint32_t((c >> 3) * (KEYS * 128) + r * 128 + (((c & 7) ^ (r & 7)) << 4));
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// ------------------------------------------------------------------------------------------------ leaf

template <int V, int D, int NWG, int DEEP>
__global__ void __launch_bounds__(Cfg<D, NWG, DEEP>::kThreads, Cfg<D, NWG, DEEP>::kCtasPerSm)
    decode_leaf_kernel(const __grid_constant__ Params p, const __grid_constant__ CUtensorMap kmap,
                       const __grid_constant__ CUtensorMap vmap) {
  using C = Cfg<D, NWG, DEEP>;
  constexpr int kSlots = C::kSlots;
  constexpr int kT = Geo<D>::kT, kPs = Geo<D>::kPs, kPb = Geo<D>::kPb;
  constexpr int kQk = D / 16;   // K16 steps of S = Q K^T
  constexpr int kPv = kT / 16;  // K16 steps of O += P V
  constexpr int kJw = kT / 32;  // n8 column blocks of S per warp
  constexpr int kNw = D / 32;   // n8 feature blocks of O per warp
  constexpr int kR = kQk / kPv; // S steps issued per PV step in the interleaved phase
  static_assert(kQk % kPv == 0, "interleave");

#if DECODE_BLACKWELL
  // PDL: the previous grid has completed past this wait. The release lets the next grid start; with the hybrid
  // launch that is the split grid, which serves the plan's long sequences on the SMs this grid leaves free.
  pdl_wait();
  pdl_release();
#endif

  // ---- work item (CTA-uniform; everything about its lengths is read here, on the device)
  const int ks = blockIdx.x, hkv = blockIdx.y / p.nrb, b = blockIdx.z;
  const SeqInfo si = item_seq(p, b);
  const bool dead = item_poisoned(p, b);
  const int rows = si.q_len * p.ratio;               // packed rows of the item
  const int rb0 = (blockIdx.y % p.nrb) * 16 * NWG;   // this CTA's packed rows [rb0, rb0 + 16 NWG)
  if (rb0 >= rows) return;                           // no row of the sequence here
  // Segment ks: tiles [t0, t1] (global key tiles), clipped to the longest border among the CTA's rows.
  const int bmax = row_border(p, si, min(rows - 1, rb0 + 16 * NWG - 1));
  const int t0 = ks * p.seg_tiles;
  const int t1 = min(t0 + p.seg_tiles, (bmax + kT - 1) / kT) - 1;
  const int nt = t1 - t0 + 1;  // CTA-uniform; <= 0 when no row of the CTA has a key in segment ks
#if DECODE_BLACKWELL
  if (p.hybrid > 0 && nt > kHybMinTiles) {  // CTA-uniform; a long sequence is served by the split grid
    __shared__ int hyb_red[2 * (C::kThreads / 32) + 1];
    const int mine = int(threadIdx.x) < p.nseq ? hyb_tiles(p, threadIdx.x) : 0;
    if (nt > hybrid_threshold<C::kThreads>(p, mine, hyb_red)) return;
  }
#endif
  if (nt <= 0 && ks > 0) return;  // nothing to compute and nothing to write (rows without keys: the ks == 0 item)

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));

  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;
  const int warp = wtid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3;
  uint8_t* wg_s = smem + C::kKvBytes + size_t(wg) * C::kWgBytes;
  uint16_t* pb_s = reinterpret_cast<uint16_t*>(wg_s);                     // [16][kPb] bf16 P
  float* ps_s = reinterpret_cast<float*>(wg_s + 16 * kPb * 2);            // [16][kPs] fp32 p
  float* red_s = ps_s + 16 * kPs;                                         // [4 warps][16] partial maxima
  float* alpha_s = red_s + 4 * 16;                                        // [16]
  float* l_s = alpha_s + 16;                                              // [16]
  const uint32_t full_a = smem_u32(smem + C::kKvBytes + NWG * C::kWgBytes);  // [kSlots] mbarriers
  const uint32_t empty_a = full_a + 8 * kSlots;                              // [kSlots] mbarriers (count NWG)

  const int row0 = rb0 + 16 * wg;  // this warpgroup's packed rows [row0, row0 + 16)

  // Chunk c of the segment = K (c even) or V (c odd) of tile t0 + c/2, in ring slot c % kSlots, the (c / kSlots)-th
  // use of that slot (mbarrier parity). The producer warp (lane 0) issues the tile's D/64 TMA boxes from the 4-D map
  // (d, kv head, key in page, block) at the coordinates hetero_varlen.cuh gives for the sequence's tile. Before
  // reusing a slot it waits for every warpgroup's release of the slot's previous chunk (empty barrier).
  const uint32_t kv_a = smem_u32(smem);
  auto slot_addr = [&](int c) { return kv_a + uint32_t((c % kSlots) * kSlotBytes); };
  auto issue_chunk = [&](int c) {  // producer lane only
    if (c >= kSlots) mbar_wait(empty_a + 8 * (c % kSlots), uint32_t(((c / kSlots) - 1) & 1));
    const int t = t0 + (c >> 1);
    const KvCoord kc = item_coord(p, si, b, t * kT);
    const CUtensorMap* map = (c & 1) ? &vmap : &kmap;
    const uint32_t dst = slot_addr(c), bar = full_a + 8 * (c % kSlots);
    mbar_expect_tx(bar, uint32_t(kSlotBytes));
#pragma unroll
    for (int x = 0; x < D / 64; ++x) tma_load_4d(dst + x * (kT * 128), map, 64 * x, hkv, kc.key, kc.blk, bar);
  };
  auto wait_chunk = [&](int c) { mbar_wait(full_a + 8 * (c % kSlots), uint32_t((c / kSlots) & 1)); };
  auto release_chunk = [&](int c) {  // after a warpgroup barrier that follows the WG's last read of chunk c
    if (wtid == 0 && c >= 0 && c < 2 * nt) mbar_arrive(empty_a + 8 * (c % kSlots));
  };

  if (tid == 0) {
    for (int i = 0; i < kSlots; ++i) {
      mbar_init(full_a + 8 * i, 1);
      mbar_init(empty_a + 8 * i, NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
#if DECODE_BLACKWELL
  if (wg == NWG) {  // ---- producer warp(s): walk the chunk sequence, gated by the empty barriers; no compute
    // kProducers == 2: warp 0 issues the K chunks (even c), warp 1 the V chunks (odd c); with an even slot count a
    // slot only ever holds one kind, so each warp waits on its own slots' empty barriers only.
    const int pw = warp;  // producer warp index (tid - 128 NWG) / 32
    if (lane == 0 && nt > 0) {
      asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(pw == 0 ? &kmap : &vmap)) : "memory");
      if constexpr (C::kProducers == 1)
        asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&vmap)) : "memory");
      for (int c = pw; c < 2 * nt; c += C::kProducers) issue_chunk(c);
    }
    return;
  }
#else
  if (wg == NWG) {  // ---- producer warp: walks the chunk sequence, gated by the empty barriers; no compute
    if (lane == 0 && nt > 0) {
      asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&kmap)) : "memory");
      asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&vmap)) : "memory");
      for (int c = 0; c < 2 * nt; ++c) issue_chunk(c);
    }
    return;
  }
#endif

  // Q A-fragments in registers: rows g, g+8 of the warpgroup; features 16 kk + 2 qd (+8). Padding rows -> 0.
  uint32_t qreg[kQk][4];
#pragma unroll
  for (int h2 = 0; h2 < 2; ++h2) {
    const int r = row0 + g + 8 * h2;
    const uint16_t* qrow = nullptr;
    if (r < rows) qrow = p.q + ((int64_t(si.q0) + r / p.ratio) * p.Hq + hkv * p.ratio + r % p.ratio) * D;
#pragma unroll
    for (int kk = 0; kk < kQk; ++kk) {
      qreg[kk][h2] = qrow ? *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 2 * qd) : 0u;
      qreg[kk][2 + h2] = qrow ? *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 8 + 2 * qd) : 0u;
    }
  }

  // Per-thread row bookkeeping (quad layout rows g, g+8 of the warpgroup).
  int bor[2] = {row_border(p, si, row0 + g), row_border(p, si, row0 + g + 8)};
  RowState st[2];
  st[0].init();
  st[1].init();
  float lsum = 0.0f;  // L of row wtid / 8, held by the row's 8 stream threads
  float o[kNw][4];    // [n8 block kNw warp + nn][fragment]
  float alpha[2];

  if (nt > 0) {
    const uint32_t pb_a = smem_u32(pb_s);
    auto k_slot = [&](int it) { return slot_addr(2 * it); };
    auto v_slot = [&](int it) { return slot_addr(2 * it + 1); };

    // Fragments of one K16 step kk. ldmatrix and mma are `asm volatile` (kept in program order), so the loops
    // below double-buffer them by hand: step kk+1's fragments are fetched before step kk's mma are issued.
    struct QkFrag { uint32_t bk[kJw][2]; };  // S = Q K^T, columns [T/4 warp, T/4 (warp + 1))
    struct PvFrag { uint32_t bv[kNw][2]; uint32_t pa[4]; };  // O += P V, features [D/4 warp, D/4 (warp + 1))
    auto load_qk = [&](QkFrag& f, uint32_t k_a, int kk) {
#pragma unroll
      for (int jp = 0; jp < kJw / 2; ++jp) {
        const int m = lane >> 3;
        const int key = 8 * (kJw * warp + 2 * jp + (m >> 1)) + (lane & 7);
        ldsm_x4(k_a + kv_off<kT>(key, 2 * kk + (m & 1)), f.bk[2 * jp][0], f.bk[2 * jp][1], f.bk[2 * jp + 1][0],
                f.bk[2 * jp + 1][1]);
      }
    };
    auto mma_qk = [&](const QkFrag& f, int kk, float (&s)[kJw][4]) {
#pragma unroll
      for (int jj = 0; jj < kJw; ++jj) mma16816(s[jj], qreg[kk], f.bk[jj][0], f.bk[jj][1]);
    };
    auto load_pv = [&](PvFrag& f, uint32_t v_a, int kk) {
#pragma unroll
      for (int np = 0; np < kNw / 2; ++np) {
        const int m = lane >> 3;
        const int key = 16 * kk + (lane & 7) + 8 * (m & 1);
        ldsm_x4_t(v_a + kv_off<kT>(key, kNw * warp + 2 * np + (m >> 1)), f.bv[2 * np][0], f.bv[2 * np][1],
                  f.bv[2 * np + 1][0], f.bv[2 * np + 1][1]);
      }
      const int row = (lane & 7) + 8 * ((lane >> 3) & 1);
      ldsm_x4(pb_a + uint32_t(row * kPb * 2 + (16 * kk + 8 * (lane >> 4)) * 2), f.pa[0], f.pa[1], f.pa[2], f.pa[3]);
    };
    auto mma_pv = [&](const PvFrag& f) {
#pragma unroll
      for (int nn = 0; nn < kNw; ++nn) mma16816(o[nn], f.pa, f.bv[nn][0], f.bv[nn][1]);
    };
    // Mask (§2.1: replacement by -inf before the max) + partial row max over this warp's T/4 columns -> red_s.
    auto mask_and_max = [&](float (&s)[kJw][4], int t) {
      float ma = -CUDART_INF_F, mb = -CUDART_INF_F;
#pragma unroll
      for (int jj = 0; jj < kJw; ++jj)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = t * kT + 8 * (kJw * warp + jj) + 2 * qd + e;
          if (!(key < bor[0])) s[jj][e] = -CUDART_INF_F;
          if (!(key < bor[1])) s[jj][2 + e] = -CUDART_INF_F;
          ma = max_f32(ma, s[jj][e]);
          mb = max_f32(mb, s[jj][2 + e]);
        }
      ma = max_f32(ma, __shfl_xor_sync(0xffffffffu, ma, 1));
      ma = max_f32(ma, __shfl_xor_sync(0xffffffffu, ma, 2));
      mb = max_f32(mb, __shfl_xor_sync(0xffffffffu, mb, 1));
      mb = max_f32(mb, __shfl_xor_sync(0xffffffffu, mb, 2));
      if (qd == 0) {
        red_s[warp * 16 + g] = ma;
        red_s[warp * 16 + g + 8] = mb;
      }
    };
    auto zero_s = [&](float (&s)[kJw][4]) {
#pragma unroll
      for (int jj = 0; jj < kJw; ++jj) s[jj][0] = s[jj][1] = s[jj][2] = s[jj][3] = 0.0f;
    };

    // Software pipeline: S(it+1) = Q K(it+1)^T is issued interleaved with O += P(it) V(it) (independent mma
    // chains): per tile one "softmax" phase and one "tensor" phase between two warpgroup barriers.
    float s[kJw][4];
    zero_s(s);
    wait_chunk(0);  // K of the first tile
    {
      QkFrag fq[2];
      load_qk(fq[0], k_slot(0), 0);
#pragma unroll
      for (int kk = 0; kk < kQk; ++kk) {
        if (kk + 1 < kQk) load_qk(fq[(kk + 1) & 1], k_slot(0), kk + 1);
        mma_qk(fq[kk & 1], kk, s);
      }
    }
    mask_and_max(s, t0);
    wg_sync(wg);  // barrier 1(0)

    for (int it = 0; it < nt; ++it) {
      // K(it) and V(it-1) are dead for this warpgroup (both last read before barrier 1(it)): release (the producer warp refills).
      release_chunk(2 * it);
      release_chunk(2 * it - 1);

      // ---- B: lazy max (identical in every warp of the WG), p and P for this warp's columns.
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        const int r = g + 8 * h2;
        const float mx = max_f32(max_f32(red_s[r], red_s[16 + r]), max_f32(red_s[32 + r], red_s[48 + r]));
        const TileStep ts = lazy_step(st[h2], mx, p.scale_log2);
        alpha[h2] = ts.alpha;
        if (warp == 0 && qd == 0) alpha_s[r] = ts.alpha;
#pragma unroll
        for (int jj = 0; jj < kJw; ++jj) {
          const int j = kJw * warp + jj;
          const float p0 = exp_col<V>(8 * j, affine(s[jj][2 * h2], p.scale_log2, ts.bias));
          const float p1 = exp_col<V>(8 * j, affine(s[jj][2 * h2 + 1], p.scale_log2, ts.bias));
          *reinterpret_cast<float2*>(ps_s + r * kPs + 8 * j + 2 * qd) = make_float2(p0, p1);
          *reinterpret_cast<uint32_t*>(pb_s + r * kPb + 8 * j + 2 * qd) = pack_bf16x2(p0, p1);
        }
      }
      wg_sync(wg);  // barrier 2(it): p, P, alpha visible; red_s consumed

      // ---- C1: row sums. Thread (row wtid / 8, stream k = wtid % 8): s_k left to right over j, then sum_tree8
      //          ((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7)) by xor 1, 2, 4 (commutative pairs: all 8 lanes agree).
      {
        const float* pr = ps_s + (wtid >> 3) * kPs + (wtid & 7);
        float sk = pr[0];
#pragma unroll
        for (int j = 1; j < kT / 8; ++j) sk = add_ftz(sk, pr[8 * j]);
        sk = add_ftz(sk, __shfl_xor_sync(0xffffffffu, sk, 1));
        sk = add_ftz(sk, __shfl_xor_sync(0xffffffffu, sk, 2));
        sk = add_ftz(sk, __shfl_xor_sync(0xffffffffu, sk, 4));
        lsum = add_ftz(mul_ftz(lsum, alpha_s[wtid >> 3]), sk);
      }
      // ---- C2: O[:, D/4 warp ...] rescale (or +0 seed at the segment's first tile), O += P V, interleaved with
      //          S(it+1). On the last tile S(it+1) reads a dead slot and is discarded.
#pragma unroll
      for (int nn = 0; nn < kNw; ++nn) {
        if (it == 0) {
          o[nn][0] = o[nn][1] = o[nn][2] = o[nn][3] = 0.0f;
        } else {
          o[nn][0] = rescale_o(o[nn][0], alpha[0]);
          o[nn][1] = rescale_o(o[nn][1], alpha[0]);
          o[nn][2] = rescale_o(o[nn][2], alpha[1]);
          o[nn][3] = rescale_o(o[nn][3], alpha[1]);
        }
      }
      const uint32_t v_a = v_slot(it), kn_a = k_slot(it + 1);
      wait_chunk(2 * it + 1);                   // V(it)
      if (it + 1 < nt) wait_chunk(2 * it + 2);  // K(it+1)
      zero_s(s);
      {
        PvFrag fv[2];
        QkFrag fq[2];
        load_pv(fv[0], v_a, 0);
        load_qk(fq[0], kn_a, 0);
#pragma unroll
        for (int kv = 0; kv < kPv; ++kv) {  // PV step kv, S steps kR kv .. kR kv + kR - 1 (each chain ascending)
          const int kq0 = kR * kv;
          if (kv + 1 < kPv) load_pv(fv[(kv + 1) & 1], v_a, kv + 1);
          if (kq0 + 1 < kQk) load_qk(fq[(kq0 + 1) & 1], kn_a, kq0 + 1);
          mma_pv(fv[kv & 1]);
          mma_qk(fq[kq0 & 1], kq0, s);
#pragma unroll
          for (int x = 1; x < kR; ++x) {
            const int kq = kq0 + x;
            if (kq + 1 < kQk) load_qk(fq[(kq + 1) & 1], kn_a, kq + 1);
            mma_qk(fq[kq & 1], kq, s);
          }
        }
      }
      mask_and_max(s, t0 + it + 1);
      wg_sync(wg);  // barrier 1(it+1): partial maxima visible; K(it+1), V(it) dead
    }
  }

  // ---- Epilogue: L to smem, then publish the leaf or (n_r == 1) finalize per §2.4.
  if ((wtid & 7) == 0) l_s[wtid >> 3] = lsum;
  wg_sync(wg);
#pragma unroll
  for (int h2 = 0; h2 < 2; ++h2) {
    const int r = g + 8 * h2, rg = row0 + r;
    if (rg >= rows) continue;
    const int border = bor[h2];
    const int i = rg / p.ratio, h = hkv * p.ratio + rg % p.ratio;
    const int64_t orow = (int64_t(si.q0) + i) * p.Hq + h;  // packed out / workspace row (token, head)
    const int n_r = border <= 0 ? 0 : (border - 1) / kT / p.seg_tiles + 1;
    if (n_r == 0) {  // no valid key (§2.2): +0 / -inf, written by the k = 0 item
      if (ks == 0) {
#pragma unroll
        for (int nn = 0; nn < kNw; ++nn)
          *reinterpret_cast<uint32_t*>(p.out + orow * D + 8 * (kNw * warp + nn) + 2 * qd) =
              dead ? 0x7FC07FC0u : 0u;  // poisoned sequence: bf16 NaN pair
        if (warp == 0 && qd == 0)
          p.lse[lse_index(p, si, b, i, h)] = dead ? __uint_as_float(0x7FC00000u) : -CUDART_INF_F;
      }
      continue;
    }
    if (ks >= n_r) continue;  // this segment holds none of the row's keys
    const float L = l_s[r], M = st[h2].M;
    if (n_r == 1) {  // root = leaf (ks == 0): §2.4
      const float inv = finalize_inv(L);
#pragma unroll
      for (int nn = 0; nn < kNw; ++nn)
        *reinterpret_cast<uint32_t*>(p.out + orow * D + 8 * (kNw * warp + nn) + 2 * qd) =
            finalize_out2(o[nn][2 * h2], o[nn][2 * h2 + 1], inv);
      if (warp == 0 && qd == 0) p.lse[lse_index(p, si, b, i, h)] = finalize_lse(M, L, p.scale_log2);
    } else {
      const int64_t slot = orow * p.nseg + ks;
#pragma unroll
      for (int nn = 0; nn < kNw; ++nn)
        *reinterpret_cast<float2*>(p.part_o + slot * D + 8 * (kNw * warp + nn) + 2 * qd) =
            make_float2(o[nn][2 * h2], o[nn][2 * h2 + 1]);
      if (warp == 0 && qd == 0) *reinterpret_cast<float2*>(p.part_ml + slot * 2) = make_float2(M, L);
    }
  }
}

// ------------------------------------------------------------------------------------------------ leaf, row-owner warps

//: Row-owner layout (17..64 packed rows; chosen when (items / IPC) >= 3/4 of the SMs, else the warpgroup leaf
//: serves -- per item it has the longer per-tile latency, so small grids prefer the 8-warp layout). A CTA serves
//: IPC work items (sequences b .. b + IPC - 1, kv head, segment[, row block]); an item has NW compute warps and one
//: producer warp. Compute warp w of an item owns 16 packed rows [row0 + 16 w, row0 + 16 w + 16) and ALL T columns /
//: D features of them, so a row's whole per-tile softmax lives in one quad (hetero_softmax.cuh quad layout, the same
//: 8-stream sum): no shared-memory p, no named barriers in the tile loop, P goes from the S accumulator straight into
//: the PV A-fragments. Compute warps take the CTA's first NW IPC warp ids, so with NW IPC == 4 each SM sub-partition
//: runs one of them (its tensor pipe is the busy unit). The item's warps share one ring of SLOTS half-tile (T/2-key)
//: slots fed by TMA, consumed as a FIFO in "phases": the prologue reads K(0) halves a, b (S(0) by key halves); phase
//: (it, h) reads V(it) half h (O += P V for the half's K16 steps) and K(it+1) half h (S(it+1) columns of the half,
//: all D/16 K16 steps) and releases both at its end. Per output the mma order is unchanged: S and O both see their
//: K16 updates in ascending order. At D = 256 the Q A-fragments are read from shared memory (the item's Q rows are
//: staged there once) instead of being held in registers.
template <int D, int NW, int SLOTS, int IPC>
struct RCfg {
  static constexpr int kThreads = (32 * NW + 32) * IPC;  // + one producer warp (TMA issue) per item
  static constexpr size_t kItemBytes = size_t(SLOTS) * kHalfBytes;        // one item's ring (1024-byte aligned)
  static constexpr int kQs = D + 8;                                       // staged Q row stride (bf16 elements)
  static constexpr size_t kQBytes = D == 128 ? 0 : size_t(NW) * 16 * kQs * 2;  // one item's staged Q rows
  static constexpr size_t kSmem = IPC * (kItemBytes + 16 * SLOTS + kQBytes) + 1024;  // rings, mbarriers, Q
};

template <int V, int D, int NW, int SLOTS, int IPC>
__global__ void __launch_bounds__(RCfg<D, NW, SLOTS, IPC>::kThreads, 1)
    decode_rows_kernel(const __grid_constant__ Params p, const __grid_constant__ CUtensorMap kmap,
                       const __grid_constant__ CUtensorMap vmap) {
  using C = RCfg<D, NW, SLOTS, IPC>;
  constexpr int kT = Geo<D>::kT, kHk = kT / 2;  // keys per half-tile slot
  constexpr int kQk = D / 16;    // K16 steps of S
  constexpr int kNph = kHk / 16; // n8 column pairs of S per key half
  constexpr int kPvh = kHk / 16; // K16 steps of O += P V per key half
  constexpr int kNp = D / 16;    // n8 feature pairs of O
  constexpr int kNj = kT / 8, kNn = D / 8;
  constexpr int kSteps = 32;
  constexpr bool kQreg = D == 128;
  static_assert(kQk * kNph == kSteps && kPvh * kNp == kSteps, "phase steps");
#if DECODE_BLACKWELL
  pdl_wait();  // PDL (see pdl_wait)
  pdl_release();
#endif
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem_base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));

  // Warps [0, NW IPC) compute (item w / NW, warp w % NW); warp NW IPC + item is item's producer.
  const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, qd = lane & 3;
  const bool producer = (tid >> 5) >= NW * IPC;
  const int item = producer ? (tid >> 5) - NW * IPC : (tid >> 5) / NW;
  const int warp = producer ? NW : (tid >> 5) % NW;
  const uint32_t kv_a = smem_u32(smem_base + size_t(item) * C::kItemBytes);
  const uint32_t full_a = smem_u32(smem_base + IPC * C::kItemBytes + size_t(item) * 16 * SLOTS);  // [SLOTS]
  const uint32_t empty_a = full_a + 8 * SLOTS;  // [SLOTS] mbarriers (count NW)

  // ---- work item (item-uniform: an item's warps share no barrier with the other items of the CTA)
  const int ks = blockIdx.x, hkv = blockIdx.y / p.nrb, b = blockIdx.z * IPC + item;
  if (b >= p.nseq) return;
  const SeqInfo si = item_seq(p, b);
  const bool dead = item_poisoned(p, b);
  const int rows = si.q_len * p.ratio;
  const int rb0 = (blockIdx.y % p.nrb) * 16 * NW;  // the item's packed rows [rb0, rb0 + 16 NW)
  if (rb0 >= rows) return;
  const int row0 = rb0 + 16 * warp;                 // this warp's packed rows [row0, row0 + 16)

  // Segment ks: tiles [t0, t1] (global key tiles), clipped to the longest border among the item's rows.
  const int bmax = row_border(p, si, min(rows - 1, rb0 + 16 * NW - 1));
  const int t0 = ks * p.seg_tiles;
  const int t1 = min(t0 + p.seg_tiles, (bmax + kT - 1) / kT) - 1;
  const int nt = t1 - t0 + 1;  // item-uniform; <= 0 when no row of the item has a key in segment ks
  if (nt <= 0 && ks > 0) return;

  // Half-chunk sequence: c = 0, 1: K(0) halves a, b; then per tile it, c = 2 + 4 it + {V(it)a, K(it+1)a, V(it)b,
  // K(it+1)b} -- the last tile has no K(it+1): c = 2 + 4 it + {V a, V b}. 4 nt chunks; ring slot c % SLOTS.
  const int nchunks = 4 * nt;
  auto v_chunk = [&](int it, int h) { return 2 + 4 * it + (it + 1 < nt ? 2 * h : h); };
  auto k_chunk = [&](int it, int h) { return 2 + 4 * it + 2 * h + 1; };  // K(it+1) half h, it + 1 < nt
  auto slot_addr = [&](int c) { return kv_a + uint32_t((c % SLOTS) * kHalfBytes); };
  auto issue_chunk = [&](int c) {  // producer lane only
    if (c >= SLOTS) mbar_wait(empty_a + 8 * (c % SLOTS), uint32_t(((c / SLOTS) - 1) & 1));
    int t, h, is_v;
    if (c < 2) {
      t = 0; h = c; is_v = 0;
    } else {
      const int it = (c - 2) >> 2, x = (c - 2) & 3;
      if (it + 1 < nt) { h = x >> 1; is_v = !(x & 1); t = it + (x & 1); }
      else { h = x; is_v = 1; t = it; }
    }
    const CUtensorMap* map = is_v ? &vmap : &kmap;
    const uint32_t dst = slot_addr(c), bar = full_a + 8 * (c % SLOTS);
    const KvCoord kc = item_coord(p, si, b, (t0 + t) * kT + kHk * h);
    mbar_expect_tx(bar, uint32_t(kHalfBytes));
#pragma unroll
    for (int x = 0; x < D / 64; ++x) tma_load_4d(dst + x * (kHk * 128), map, 64 * x, hkv, kc.key, kc.blk, bar);
  };
  auto wait_chunk = [&](int c) { mbar_wait(full_a + 8 * (c % SLOTS), uint32_t((c / SLOTS) & 1)); };
  auto release_chunk = [&](int c) {  // after the warp's last read of chunk c
    __syncwarp();
    if (lane == 0) mbar_arrive(empty_a + 8 * (c % SLOTS));
  };

  if (producer && lane == 0) {  // the item's barriers, initialised by its producer before any TMA
    for (int i = 0; i < SLOTS; ++i) {
      mbar_init(full_a + 8 * i, 1);
      mbar_init(empty_a + 8 * i, NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // Item barrier (named, id 1 + item, the item's NW + 1 warps): orders the init before any wait.
  asm volatile("bar.sync %0, %1;\n" ::"r"(1 + item), "r"(32 * NW + 32) : "memory");
  if (producer) {
    if (lane == 0 && nt > 0) {
      asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&kmap)) : "memory");
      asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&vmap)) : "memory");
      for (int c = 0; c < nchunks; ++c) issue_chunk(c);
    }
    return;
  }

  // Q A-fragments: rows g, g+8 of the warp; features 16 kk + 2 qd (+8). Padding rows -> 0.
  // D = 128: in registers. D = 256: the warp's 16 Q rows staged in shared memory, read per K16 step by ldmatrix.
  uint32_t qreg[kQreg ? kQk : 1][4];
  uint32_t qf[2][4];
  uint32_t q_a = 0;
  if constexpr (kQreg) {
#pragma unroll
    for (int h2 = 0; h2 < 2; ++h2) {
      const int r = row0 + g + 8 * h2;
      const uint16_t* qrow = nullptr;
      if (r < rows) qrow = p.q + ((int64_t(si.q0) + r / p.ratio) * p.Hq + hkv * p.ratio + r % p.ratio) * D;
#pragma unroll
      for (int kk = 0; kk < kQk; ++kk) {
        qreg[kk][h2] = qrow ? *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 2 * qd) : 0u;
        qreg[kk][2 + h2] = qrow ? *reinterpret_cast<const uint32_t*>(qrow + 16 * kk + 8 + 2 * qd) : 0u;
      }
    }
  } else {
    uint16_t* qs = reinterpret_cast<uint16_t*>(smem_base + IPC * (C::kItemBytes + 16 * SLOTS) +
                                               size_t(item) * C::kQBytes + size_t(warp) * 16 * C::kQs * 2);
    q_a = smem_u32(qs);
    for (int x = 0; x < 16 * (D / 8) / 32; ++x) {  // 16 rows x D/8 16-byte chunks, 32 lanes
      const int idx = x * 32 + lane, rl = idx / (D / 8), c8 = (idx % (D / 8)) * 8;
      const int r = row0 + rl;
      uint4 val = make_uint4(0, 0, 0, 0);
      if (r < rows) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(
            p.q + ((int64_t(si.q0) + r / p.ratio) * p.Hq + hkv * p.ratio + r % p.ratio) * D + c8);
        val = make_uint4(src[0], src[1], src[2], src[3]);
      }
      *reinterpret_cast<uint4*>(qs + rl * C::kQs + c8) = val;
    }
    __syncwarp();
  }
  auto ld_q = [&](int kk) {  // D = 256: the A fragment of K16 step kk into buffer kk & 1
    if constexpr (!kQreg) {
      const int row = (lane & 7) + 8 * ((lane >> 3) & 1);
      ldsm_x4(q_a + uint32_t(row * C::kQs * 2 + (16 * kk + 8 * (lane >> 4)) * 2), qf[kk & 1][0], qf[kk & 1][1],
              qf[kk & 1][2], qf[kk & 1][3]);
    }
  };
  auto qa = [&](int kk) -> const uint32_t (&)[4] {
    if constexpr (kQreg) return qreg[kk];
    else return qf[kk & 1];
  };

  const int bor[2] = {row_border(p, si, row0 + g), row_border(p, si, row0 + g + 8)};
  RowState st[2];
  st[0].init();
  st[1].init();
  float o[kNn][4];  // O[rows g, g+8][features 8 nn + 2 qd + {0,1}]
  float s[kNj][4];  // S[rows g, g+8][columns 8 j + 2 qd + {0,1}]

  if (nt > 0) {
    // S step i (0..31) of key half h: K16 step kk = i / kNph, n8 pair jp = kNph h + i % kNph.
    // B = K[key 8 n + g][dims 16 kk + 2 qd (+8)] by ldmatrix from the half slot (key local to the half).
    auto ld_k = [&](uint32_t k_a, int i, uint32_t (&f)[4]) {
      const int kk = i / kNph, jl = i % kNph, m = lane >> 3;
      ldsm_x4(k_a + kv_off<kHk>(8 * (2 * jl + (m >> 1)) + (lane & 7), 2 * kk + (m & 1)), f[0], f[1], f[2], f[3]);
    };
    auto mma_s = [&](const uint32_t (&f)[4], int h, int i) {
      const int kk = i / kNph, jp = kNph * h + (i % kNph);
      mma16816(s[2 * jp], qa(kk), f[0], f[1]);
      mma16816(s[2 * jp + 1], qa(kk), f[2], f[3]);
    };
    auto next_q = [&](int i) {  // before S step i's mma: fetch step i + 1's Q fragment when its K16 step changes
      if (i + 1 < kSteps && (i + 1) % kNph == 0) ld_q((i + 1) / kNph);
    };
    // PV step i (0..31) of key half h: K16 step kk = kPvh h + i / kNp, feature pair np = i % kNp.
    // B = V[keys 16 kk + 2 qd (+8)][features 8 n + g] by ldmatrix.trans (key local to the half).
    auto ld_v = [&](uint32_t v_a, int i, uint32_t (&f)[4]) {
      const int kl = i / kNp, np = i % kNp, m = lane >> 3;
      ldsm_x4_t(v_a + kv_off<kHk>(16 * kl + (lane & 7) + 8 * (m & 1), 2 * np + (m >> 1)), f[0], f[1], f[2], f[3]);
    };
    auto zero_s = [&]() {
#pragma unroll
      for (int j = 0; j < kNj; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
    };

    // Prologue: S(0) = D/16 ascending K16 updates per output from +0, by key halves.
    zero_s();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      wait_chunk(h);
      const uint32_t k_a = slot_addr(h);
      uint32_t fk[2][4];
      ld_k(k_a, 0, fk[0]);
      ld_q(0);
#pragma unroll
      for (int i = 0; i < kSteps; ++i) {
        if (i + 1 < kSteps) ld_k(k_a, i + 1, fk[(i + 1) & 1]);
        next_q(i);
        mma_s(fk[i & 1], h, i);
      }
      release_chunk(h);
    }

    for (int it = 0; it < nt; ++it) {
      // ---- softmax of tile it (§2.3), rows g (h2 = 0) and g + 8 (h2 = 1), all in the quad.
      float mx[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
      for (int j = 0; j < kNj; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {  // mask (§2.1: replacement by -inf before the max)
          const int key = (t0 + it) * kT + 8 * j + 2 * qd + e;
          if (!(key < bor[0])) s[j][e] = -CUDART_INF_F;
          if (!(key < bor[1])) s[j][2 + e] = -CUDART_INF_F;
          mx[0] = max_f32(mx[0], s[j][e]);
          mx[1] = max_f32(mx[1], s[j][2 + e]);
        }
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        mx[h2] = max_f32(mx[h2], __shfl_xor_sync(0xffffffffu, mx[h2], 1));
        mx[h2] = max_f32(mx[h2], __shfl_xor_sync(0xffffffffu, mx[h2], 2));
      }
      uint32_t pa[kT / 16][4];  // P as PV A-fragments [K16 step][a0..a3]
      float alpha[2];
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        const TileStep ts = lazy_step(st[h2], mx[h2], p.scale_log2);
        alpha[h2] = ts.alpha;
        float s0 = 0.0f, s1 = 0.0f;  // streams 2 qd, 2 qd + 1 (column mod 8), left to right over j
#pragma unroll
        for (int j = 0; j < kNj; ++j) {
          const float p0 = exp_col<V>(8 * j, affine(s[j][2 * h2], p.scale_log2, ts.bias));
          const float p1 = exp_col<V>(8 * j, affine(s[j][2 * h2 + 1], p.scale_log2, ts.bias));
          if (j == 0) {
            s0 = p0;
            s1 = p1;
          } else {
            s0 = add_ftz(s0, p0);
            s1 = add_ftz(s1, p1);
          }
          // A fragment of K16 step j / 2: a0 / a1 = rows g / g+8 at keys 16 kk + 2 qd, a2 / a3 the same at + 8.
          pa[j >> 1][2 * (j & 1) + h2] = pack_bf16x2(p0, p1);
        }
        // sum_tree8 ((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7)): u = s_2q + s_2q+1, then xor 1, xor 2 (commutative pairs).
        float u = add_ftz(s0, s1);
        u = add_ftz(u, __shfl_xor_sync(0xffffffffu, u, 1));
        u = add_ftz(u, __shfl_xor_sync(0xffffffffu, u, 2));
        st[h2].L = add_ftz(mul_ftz(st[h2].L, ts.alpha), u);
      }
#pragma unroll
      for (int nn = 0; nn < kNn; ++nn) {  // O rescale, or the +0 seed at the segment's first tile
        if (it == 0) {
          o[nn][0] = o[nn][1] = o[nn][2] = o[nn][3] = 0.0f;
        } else {
          o[nn][0] = rescale_o(o[nn][0], alpha[0]);
          o[nn][1] = rescale_o(o[nn][1], alpha[0]);
          o[nn][2] = rescale_o(o[nn][2], alpha[1]);
          o[nn][3] = rescale_o(o[nn][3], alpha[1]);
        }
      }
      zero_s();

      // ---- phases h = 0, 1: O += P V(it) half h interleaved with S(it+1) half h (skipped on the last tile).
      const bool more = it + 1 < nt;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int vc = v_chunk(it, h);
        const uint32_t v_a = slot_addr(vc);
        wait_chunk(vc);
        if (more) {
          const int kc = k_chunk(it, h);
          const uint32_t k_a = slot_addr(kc);
          wait_chunk(kc);
          uint32_t fv[2][4], fk[2][4];
          ld_v(v_a, 0, fv[0]);
          ld_k(k_a, 0, fk[0]);
          ld_q(0);
#pragma unroll
          for (int i = 0; i < kSteps; ++i) {
            if (i + 1 < kSteps) {
              ld_v(v_a, i + 1, fv[(i + 1) & 1]);
              ld_k(k_a, i + 1, fk[(i + 1) & 1]);
            }
            next_q(i);
            const int kk = kPvh * h + (i / kNp), np = i % kNp;
            mma16816(o[2 * np], pa[kk], fv[i & 1][0], fv[i & 1][1]);
            mma16816(o[2 * np + 1], pa[kk], fv[i & 1][2], fv[i & 1][3]);
            mma_s(fk[i & 1], h, i);
          }
          release_chunk(kc);
        } else {
          uint32_t fv[2][4];
          ld_v(v_a, 0, fv[0]);
#pragma unroll
          for (int i = 0; i < kSteps; ++i) {
            if (i + 1 < kSteps) ld_v(v_a, i + 1, fv[(i + 1) & 1]);
            const int kk = kPvh * h + (i / kNp), np = i % kNp;
            mma16816(o[2 * np], pa[kk], fv[i & 1][0], fv[i & 1][1]);
            mma16816(o[2 * np + 1], pa[kk], fv[i & 1][2], fv[i & 1][3]);
          }
        }
        release_chunk(vc);
      }
    }
  }

  // ---- Epilogue: publish the leaf or (n_r == 1) finalize per §2.4 (every quad lane holds the row's M, L).
#pragma unroll
  for (int h2 = 0; h2 < 2; ++h2) {
    const int rg = row0 + g + 8 * h2;
    if (rg >= rows) continue;
    const int border = bor[h2];
    const int i = rg / p.ratio, h = hkv * p.ratio + rg % p.ratio;
    const int64_t orow = (int64_t(si.q0) + i) * p.Hq + h;  // packed out / workspace row (token, head)
    const int n_r = border <= 0 ? 0 : (border - 1) / kT / p.seg_tiles + 1;
    if (n_r == 0) {  // no valid key (§2.2): +0 / -inf, written by the k = 0 item
      if (ks == 0) {
#pragma unroll
        for (int nn = 0; nn < kNn; ++nn)
          *reinterpret_cast<uint32_t*>(p.out + orow * D + 8 * nn + 2 * qd) = dead ? 0x7FC07FC0u : 0u;
        if (qd == 0) p.lse[lse_index(p, si, b, i, h)] = dead ? __uint_as_float(0x7FC00000u) : -CUDART_INF_F;
      }
      continue;
    }
    if (ks >= n_r) continue;  // this segment holds none of the row's keys
    const float L = st[h2].L, M = st[h2].M;
    if (n_r == 1) {  // root = leaf (ks == 0): §2.4
      const float inv = finalize_inv(L);
#pragma unroll
      for (int nn = 0; nn < kNn; ++nn)
        *reinterpret_cast<uint32_t*>(p.out + orow * D + 8 * nn + 2 * qd) =
            finalize_out2(o[nn][2 * h2], o[nn][2 * h2 + 1], inv);
      if (qd == 0) p.lse[lse_index(p, si, b, i, h)] = finalize_lse(M, L, p.scale_log2);
    } else {
      const int64_t slot = orow * p.nseg + ks;
#pragma unroll
      for (int nn = 0; nn < kNn; ++nn)
        *reinterpret_cast<float2*>(p.part_o + slot * D + 8 * nn + 2 * qd) =
            make_float2(o[nn][2 * h2], o[nn][2 * h2 + 1]);
      if (qd == 0) *reinterpret_cast<float2*>(p.part_ml + slot * 2) = make_float2(M, L);
    }
  }
}

// ------------------------------------------------------------------------------------------------ combine

template <int D>
struct LaneNode {
  float M, L;
  float o[D / 32];
};

//: grid (ceil(max_seqlen_q * Hq / 4), nseq): warp = one row (query token i, head h) of sequence blockIdx.y; the
//: row's border (hence its segment count) is read on the device.
template <int D>
__global__ void __launch_bounds__(128) decode_combine_kernel(const Params p) {
  constexpr int kT = Geo<D>::kT, kF = D / 32;
#if DECODE_BLACKWELL
  pdl_wait();  // PDL (see pdl_wait): the leaf grid's nodes are visible past this wait
  pdl_release();
#endif
  const int b = blockIdx.y, rr = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const SeqInfo si = item_seq(p, b);
  const int i = rr / p.Hq, h = rr % p.Hq;
  if (i >= si.q_len) return;
  const int border = seq_border(si, i, p.vl.causal);
  int n_r = border <= 0 ? 0 : (border - 1) / kT / p.seg_tiles + 1;
  if (n_r <= 1) return;  // written by the leaf
  if (n_r > p.nseg) n_r = p.nseg;  // unreachable (item_seq serves such a sequence without keys); memory safety
  const float scale_log2 = p.scale_log2;
  auto merge = [scale_log2](LaneNode<D>& a, const LaneNode<D>& c) {
    const MergeScales s = merge_scales(a.M, c.M, scale_log2);
#pragma unroll
    for (int e = 0; e < kF; ++e) a.o[e] = merge_o(a.o[e], c.o[e], s);
    a.L = merge_l(a.L, c.L, s);
    a.M = s.M;
  };
  const int64_t orow = (int64_t(si.q0) + i) * p.Hq + h;
  const int64_t base = orow * p.nseg;
  SegTreeCounter<LaneNode<D>> ctr;
  ctr.init();
#if DECODE_BLACKWELL
  // sm_100a: leaves in batches of kBatch: the batch's loads are all in flight before its first merge (the leaves are
  // independent reads; one batch costs one memory latency instead of kBatch).
  constexpr int kBatch = 8;
  for (int k0 = 0; k0 < n_r; k0 += kBatch) {
    float4 ov[kBatch][kF / 4];
    float2 ml[kBatch];
#pragma unroll
    for (int j = 0; j < kBatch; ++j) {
      if (k0 + j < n_r) {
#pragma unroll
        for (int e = 0; e < kF / 4; ++e)
          ov[j][e] = *reinterpret_cast<const float4*>(p.part_o + (base + k0 + j) * D + kF * lane + 4 * e);
        ml[j] = *reinterpret_cast<const float2*>(p.part_ml + (base + k0 + j) * 2);
      }
    }
#pragma unroll
    for (int j = 0; j < kBatch; ++j) {
      if (k0 + j < n_r) {
        LaneNode<D> leaf;
        leaf.M = ml[j].x; leaf.L = ml[j].y;
#pragma unroll
        for (int e = 0; e < kF / 4; ++e) {
          leaf.o[4 * e] = ov[j][e].x; leaf.o[4 * e + 1] = ov[j][e].y;
          leaf.o[4 * e + 2] = ov[j][e].z; leaf.o[4 * e + 3] = ov[j][e].w;
        }
        ctr.push(leaf, merge);  // ascending segment order: the canonical tree (hetero_segtree.cuh)
      }
    }
  }
#else
  float4 ov[kF / 4];
#pragma unroll
  for (int e = 0; e < kF / 4; ++e) ov[e] = *reinterpret_cast<const float4*>(p.part_o + base * D + kF * lane + 4 * e);
  float2 ml = *reinterpret_cast<const float2*>(p.part_ml + base * 2);
  for (int kseg = 0; kseg < n_r; ++kseg) {
    LaneNode<D> leaf;
    leaf.M = ml.x; leaf.L = ml.y;
#pragma unroll
    for (int e = 0; e < kF / 4; ++e) {
      leaf.o[4 * e] = ov[e].x; leaf.o[4 * e + 1] = ov[e].y; leaf.o[4 * e + 2] = ov[e].z; leaf.o[4 * e + 3] = ov[e].w;
    }
    if (kseg + 1 < n_r) {  // prefetch the next leaf before merging this one
#pragma unroll
      for (int e = 0; e < kF / 4; ++e)
        ov[e] = *reinterpret_cast<const float4*>(p.part_o + (base + kseg + 1) * D + kF * lane + 4 * e);
      ml = *reinterpret_cast<const float2*>(p.part_ml + (base + kseg + 1) * 2);
    }
    ctr.push(leaf, merge);
  }
#endif
  const LaneNode<D>& r = ctr.finish(merge);
  const float inv = finalize_inv(r.L);
#pragma unroll
  for (int e = 0; e < kF / 4; ++e) {
    uint2 w;
    w.x = finalize_out2(r.o[4 * e], r.o[4 * e + 1], inv);
    w.y = finalize_out2(r.o[4 * e + 2], r.o[4 * e + 3], inv);
    *reinterpret_cast<uint2*>(p.out + orow * D + kF * lane + 4 * e) = w;
  }
  if (lane == 0) p.lse[lse_index(p, si, b, i, h)] = finalize_lse(r.M, r.L, scale_log2);
}

// ------------------------------------------------------------------------------------------------ split leaf (sm_100a)

#if DECODE_BLACKWELL
#include "split.cuh"
#endif

// ------------------------------------------------------------------------------------------------ host

PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult status{};
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &status) == cudaSuccess &&
                    ptr,
                "decode attention: cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}

//: A K or V tensor as the 4-D TMA view (d, kv head, key in page, block): extents and BYTE strides of the three
//: outer axes. Paged cache [blocks, page, Hkv, D]: as is (any view one descriptor can express). Packed [Tk, Hkv, D]:
//: one page of Tk keys. Dense [B, Sk, Hkv, D]: block = batch index, page = Sk.
struct KvView {
  const void* base = nullptr;
  uint64_t dims[4] = {0, 0, 0, 0};
  uint64_t strides[3] = {0, 0, 0};
  bool empty = true;
};

KvView kv_view(const torch::Tensor& t, bool has_block_axis, const char* name) {
  const int nd = t.dim();
  const int64_t D = t.size(nd - 1), Hkv = t.size(nd - 2), ntok = t.size(nd - 3), nblk = has_block_axis ? t.size(0) : 1;
  KvView w;
  w.base = t.data_ptr();
  w.dims[0] = D; w.dims[1] = Hkv; w.dims[2] = ntok; w.dims[3] = nblk;
  w.empty = t.numel() == 0;
  if (w.empty) return w;
  TORCH_CHECK(t.stride(nd - 1) == 1, name, ": the head dim must be contiguous");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(w.base) % 16 == 0, name, " must be 16-byte aligned");
  // a size-1 axis has no stride of its own: give it the span of the axes inside it
  const int64_t s_head = Hkv > 1 ? t.stride(nd - 2) : D;
  const int64_t s_tok = ntok > 1 ? t.stride(nd - 3) : s_head * Hkv;
  const int64_t s_blk = nblk > 1 ? t.stride(0) : s_tok * ntok;
  TORCH_CHECK(s_head >= D && s_tok >= s_head * Hkv && s_blk >= s_tok * ntok && (s_head * 2) % 16 == 0 &&
                  s_tok % s_head == 0 && s_blk % s_tok == 0,
              name, ": this view (strides head ", s_head, ", token ", s_tok, ", block ", s_blk,
              " elements) is not one TMA descriptor over (feature, kv head, token, block): token-major pages with "
              "nested strides are required");
  w.strides[0] = uint64_t(s_head) * 2; w.strides[1] = uint64_t(s_tok) * 2; w.strides[2] = uint64_t(s_blk) * 2;
  return w;
}

//: The tensor map of a view with boxes (box_dims dims, 1 head, box_keys keys, 1 block), swizzle = the box row (128,
//: 64 or 32 bytes); out of bounds -> +0. Host-cached by (pointer, extents, strides, box).
CUtensorMap make_kv_map(const KvView& w, int box_keys, int box_dims = 64) {
  CUtensorMap map{};
  if (w.empty) return map;  // never used: no sequence can have a key
  struct Key {
    uint64_t v[10];
    bool operator==(const Key& o) const { return std::memcmp(v, o.v, sizeof v) == 0; }
  };
  struct Hash {
    size_t operator()(const Key& k) const {
      uint64_t h = 1469598103934665603ull;
      for (uint64_t x : k.v) h = (h ^ x) * 1099511628211ull;
      return size_t(h);
    }
  };
  static std::unordered_map<Key, CUtensorMap, Hash> cache;
  static std::mutex mu;
  const Key key{{uint64_t(reinterpret_cast<uintptr_t>(w.base)), w.dims[0], w.dims[1], w.dims[2], w.dims[3], w.strides[0],
                 w.strides[1], w.strides[2], uint64_t(box_keys), uint64_t(box_dims)}};
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
  }
  const uint32_t box[4] = {uint32_t(box_dims), 1, uint32_t(box_keys), 1};
  const CUtensorMapSwizzle swz = box_dims == 64 ? CU_TENSOR_MAP_SWIZZLE_128B
                                 : box_dims == 32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B;
  const uint32_t es[4] = {1, 1, 1, 1};
  CUresult rc = encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<void*>(w.base), w.dims, w.strides, box,
                            es, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(rc == CUDA_SUCCESS, "decode attention: tensor map rejected (", int(rc), ")");
  std::lock_guard<std::mutex> lock(mu);
  if (cache.size() >= 4096) cache.clear();
  cache.emplace(key, map);
  return map;
}

template <int V, int D, int NWG, int DEEP>
void launch_leaf(const Params& p, const CUtensorMap& km, const CUtensorMap& vm, dim3 grid, cudaStream_t stream) {
  auto kern = decode_leaf_kernel<V, D, NWG, DEEP>;
  constexpr size_t smem = Cfg<D, NWG, DEEP>::kSmem;
  static_assert(smem <= 232448 && (Cfg<D, NWG, DEEP>::kCtasPerSm == 1 || 2 * (smem + 1024) <= 233472), "leaf shared memory");
  static int attr_device = -1;  // per instantiation; one device per process in practice
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  if (attr_device != dev) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    attr_device = dev;
  }
#if DECODE_BLACKWELL
  launch_pdl(kern, grid, dim3(Cfg<D, NWG, DEEP>::kThreads), smem, stream, p, km, vm);
#else
  kern<<<grid, Cfg<D, NWG, DEEP>::kThreads, smem, stream>>>(p, km, vm);
#endif
}

template <int V, int D, int NW, int SLOTS, int IPC>
void launch_rows(const Params& p, const CUtensorMap& km, const CUtensorMap& vm, dim3 grid, cudaStream_t stream) {
  using C = RCfg<D, NW, SLOTS, IPC>;
  auto kern = decode_rows_kernel<V, D, NW, SLOTS, IPC>;
  grid.z = (grid.z + IPC - 1) / IPC;
  constexpr size_t smem = C::kSmem;
  static_assert(smem <= 232448, "row-owner leaf shared memory");
  static int attr_device = -1;
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  if (attr_device != dev) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    attr_device = dev;
  }
#if DECODE_BLACKWELL
  launch_pdl(kern, grid, dim3(C::kThreads), smem, stream, p, km, vm);
#else
  kern<<<grid, C::kThreads, smem, stream>>>(p, km, vm);
#endif
}

#if DECODE_BLACKWELL
template <int V, int C, bool HYB = false>
void launch_split(const Params& p, const CUtensorMap& km, const CUtensorMap& vm, dim3 grid, cudaStream_t stream) {
  auto kern = split::decode_split_kernel<V, C, HYB>;
  constexpr size_t smem = split::SCfg<C>::kSmem;
  static int attr_device = -1;
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  if (attr_device != dev) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    if (C > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    attr_device = dev;
  }
  grid.x *= C;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(split::kThreads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = C;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;  // PDL; hybrid: starts while the leaf grid runs
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, p, km, vm));
}

//: Clusters of C CTAs of the split leaf that can be resident at once (0: none), per device.
template <int V, int C>
int split_capacity(int device) {
  static int cap[64];
  static bool done[64] = {false};
  if (!done[device]) {
    auto kern = split::decode_split_kernel<V, C, false>;
    constexpr size_t smem = split::SCfg<C>::kSmem;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    if (C > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(C, 1, 1);
    cfg.blockDim = dim3(split::kThreads);
    cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = C;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int n = 0;
    if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) {
      (void)cudaGetLastError();
      n = 0;
    }
    cap[device] = n;
    done[device] = true;
  }
  return cap[device];
}

//: Split leaf (head dim 256, sm_100a): -1 never, 0 (default) when a call has fewer work items than the SMs could
//: serve as clusters (largest C whose clusters are all resident at once), 2 / 4 / 8 / 16 always with that cluster
//: size. Ownership only (bits never depend on it).
int g_split = 0;
//: 1 (default): hybrid launch for large grids with one segment and <= 16 rows per item (hybrid_threshold); 0: leaf only.
//: Ownership only (bits never depend on it).
int g_hybrid = 1;
//: Plan constants: alpha x10 and the most split clusters (cap / Hkv long sequences; 32 clusters of 4 CTAs fit the
//: SMs at once, so the split grid releases the leaf grid as soon as it starts).
int g_hyb_alpha10 = 12, g_hyb_cap = 32;

int cc_major(int device) {
  static int major[64] = {0};
  if (!major[device]) cudaDeviceGetAttribute(&major[device], cudaDevAttrComputeCapabilityMajor, device);
  return major[device];
}
#endif  // DECODE_BLACKWELL

//: 0 (default): leaf layout chosen by rows and grid size; 1: always the warpgroup leaf (decode_leaf_kernel);
//: 2: always the row-owner leaf (decode_rows_kernel). Ownership only (bits never depend on it).
int g_layout = 0;

//: 0 (default): warpgroups per CTA = 1 (<= 16 rows) or 2 (more; > 32 rows -> 32-row blocks over CTAs: NWG = 4
//: would be 544 threads and spill at the resulting 96-register cap).
//: 1: one warpgroup per CTA, the rows split into 16-row blocks over CTAs. Ownership only (bits never depend on it).
int g_force_wg1 = 0;
//: 0 (default): NWG == 1 ring chosen by grid size; 1: always 3 slots / two CTAs per SM; 2: always 6 slots / one.
int g_force_ring = 0;

int sm_count(int device) {
  static int counts[64] = {0};
  if (!counts[device]) cudaDeviceGetAttribute(&counts[device], cudaDevAttrMultiProcessorCount, device);
  return counts[device];
}

//: Leaf (+ combine) launches of one call. Everything here is a function of host shapes and BOUNDS (p.nseq,
//: rows_max = max query tokens per sequence x ratio, p.nseg from max keys per sequence): no length is read, so the
//: launch sequence is the same inside and outside a CUDA-graph capture.
template <int V, int D>
void run(Params p, const KvView& kw, const KvView& vw, int rows_max, int max_q, int device, cudaStream_t stream) {
  constexpr int kT = Geo<D>::kT;
#if DECODE_BLACKWELL
  if constexpr (D == 256) {
    // Split leaf: a cluster of C CTAs per work item (sequence, kv head, segment, 16 rows) when the items alone would
    // leave SMs idle. C = the largest cluster size whose clusters all fit at once.
    if (g_split >= 0 && cc_major(device) >= 10 && g_layout == 0 && !g_force_wg1 && g_force_ring == 0) {
      const int nrb = (rows_max + 15) / 16;
      const int64_t items = int64_t(p.nseg) * p.Hkv * nrb * p.nseq;
      int c = g_split;
      if (c == 0) {
        if (items <= split_capacity<V, 16>(device)) c = 16;
        else if (items <= split_capacity<V, 8>(device)) c = 8;
        else if (items <= split_capacity<V, 4>(device)) c = 4;
        else if (2 * items <= sm_count(device)) c = 2;
      }
      if (c == 0 && g_hybrid > 0 && p.nseg == 1 && rows_max <= 16) {  // hybrid: plan's long items in the split leaf
        p.hybrid = 1;
        p.hyb_alpha10 = g_hyb_alpha10;
        p.hyb_cap = g_hyb_cap;
        p.hyb_sms = sm_count(device);
      }
      if (c > 0) {
        p.nrb = nrb;
        const dim3 grid(p.nseg, p.Hkv * p.nrb, p.nseq);
        const CUtensorMap km = make_kv_map(kw, kT);
        const int fs = D / c;
        const CUtensorMap vm = make_kv_map(vw, kT, fs >= 64 ? 64 : fs);
        switch (c) {
          case 2: launch_split<V, 2>(p, km, vm, grid, stream); break;
          case 4: launch_split<V, 4>(p, km, vm, grid, stream); break;
          case 8: launch_split<V, 8>(p, km, vm, grid, stream); break;
          default: launch_split<V, 16>(p, km, vm, grid, stream); break;
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (p.nseg > 1) {
          const dim3 cgrid((int64_t(max_q) * p.Hq + 3) / 4, p.nseq);
          launch_pdl(decode_combine_kernel<D>, cgrid, dim3(128), 0, stream, p);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        return;
      }
    }
  }
#endif
  // Row-owner leaf (17..64 rows: two 16-row warps per work item, two work items per CTA) when its grid fills the
  // SMs; small grids keep the warpgroup leaf (8 warps per 32 rows: shorter per-tile latency). Ownership only.
  constexpr int kRowsNW = 2, kRowsSlots = 4, kRowsIpc = 2;
  const int nrb_rows = (rows_max + 16 * kRowsNW - 1) / (16 * kRowsNW);
  const int64_t items = int64_t(p.nseg) * p.Hkv * nrb_rows * p.nseq;
  const int64_t rows_ctas = (items + kRowsIpc - 1) / kRowsIpc;
  const bool use_rows = g_layout == 2 || (g_layout == 0 && !g_force_wg1 && rows_max > 16 &&
                                          4 * rows_ctas >= 3 * int64_t(sm_count(device)));
  if (use_rows) {
    p.nrb = nrb_rows;
    const CUtensorMap km = make_kv_map(kw, kT / 2), vm = make_kv_map(vw, kT / 2);
    const dim3 grid(p.nseg, p.Hkv * p.nrb, p.nseq);
    launch_rows<V, D, kRowsNW, kRowsSlots, kRowsIpc>(p, km, vm, grid, stream);
  } else {
    // Warpgroups per CTA (ownership only): every 16 packed rows get a warpgroup, all sharing the CTA's K/V stream.
#if DECODE_BLACKWELL
    // sm_100a: 17..64 rows also get one warpgroup per CTA (16-row blocks over CTAs) when those CTAs all fit on the
    // SMs at once (spec decode, 48 rows, 96 one-warpgroup CTAs: 1.4x faster than 64 CTAs of two warpgroups).
    const int64_t wg1_ctas = int64_t(p.nseg) * p.Hkv * ((rows_max + 15) / 16) * p.nseq;
    const int NWG = g_force_wg1 || rows_max <= 16 || (g_layout == 0 && wg1_ctas <= sm_count(device)) ? 1 : 2;
#else
    const int NWG = g_force_wg1 ? 1 : (rows_max <= 16 ? 1 : 2);
#endif
    p.nrb = (rows_max + 16 * NWG - 1) / (16 * NWG);
    const dim3 grid(p.nseg, p.Hkv * p.nrb, p.nseq);
    const CUtensorMap km = make_kv_map(kw, kT), vm = make_kv_map(vw, kT);
    // NWG == 1: deep ring (one CTA per SM) when the grid fits on the SMs at one CTA each, else two CTAs per SM.
    const int64_t ctas = int64_t(grid.x) * grid.y * grid.z;
    const bool deep = g_force_ring == 2 || (g_force_ring == 0 && ctas <= sm_count(device));
    if (NWG == 1) {
      deep ? launch_leaf<V, D, 1, 1>(p, km, vm, grid, stream) : launch_leaf<V, D, 1, 0>(p, km, vm, grid, stream);
#if DECODE_BLACKWELL
      if constexpr (D == 256) {
        if (p.hybrid > 0) {  // the plan's long sequences: split grid, cluster z = the z-th long sequence
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          const dim3 sgrid(1, p.Hkv * p.nrb, (p.hyb_cap + p.Hkv - 1) / p.Hkv);
          launch_split<V, 4, true>(p, make_kv_map(kw, kT), make_kv_map(vw, kT, 64), sgrid, stream);
        }
      }
#endif
    } else {
      launch_leaf<V, D, 2, 0>(p, km, vm, grid, stream);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (p.nseg > 1) {
    const dim3 grid((int64_t(max_q) * p.Hq + 3) / 4, p.nseq);
#if DECODE_BLACKWELL
    launch_pdl(decode_combine_kernel<D>, grid, dim3(128), 0, stream, p);
#else
    decode_combine_kernel<D><<<grid, 128, 0, stream>>>(p);
#endif
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

void dispatch(const Params& p, const KvView& kw, const KvView& vw, int D, int64_t variant, int rows_max, int max_q,
              int device, cudaStream_t stream) {
  if (D == 128) {
    if (variant == kMufu) run<kMufu, 128>(p, kw, vw, rows_max, max_q, device, stream);
    else run<kEmu25, 128>(p, kw, vw, rows_max, max_q, device, stream);
  } else {
    if (variant == kMufu) run<kMufu, 256>(p, kw, vw, rows_max, max_q, device, stream);
    else run<kEmu25, 256>(p, kw, vw, rows_max, max_q, device, stream);
  }
}

/** Workspace of a call whose longest possible row has more than one segment (host bound). */
void alloc_workspace(Params& p, const torch::Tensor& q, int64_t out_rows, int D, torch::Tensor& part_o,
                     torch::Tensor& part_ml) {
  p.part_o = nullptr;
  p.part_ml = nullptr;
  if (p.nseg <= 1) return;
  part_o = torch::empty({out_rows * p.nseg * D}, q.options().dtype(torch::kFloat));
  part_ml = torch::empty({out_rows * p.nseg * 2}, q.options().dtype(torch::kFloat));
  p.part_o = part_o.data_ptr<float>();
  p.part_ml = part_ml.data_ptr<float>();
}

}  // namespace

void set_one_warpgroup(bool on) { g_force_wg1 = on ? 1 : 0; }
void set_layout(int64_t mode) {
  TORCH_CHECK(mode >= 0 && mode <= 2, "layout: 0 auto, 1 warpgroup leaf, 2 row-owner leaf");
  g_layout = int(mode);
}
#if DECODE_BLACKWELL
void set_split(int64_t c) {
  TORCH_CHECK(c == -1 || c == 0 || c == 2 || c == 4 || c == 8 || c == 16, "split: -1 never, 0 auto, 2 / 4 / 8 / 16 cluster size");
  g_split = int(c);
}
void set_hybrid(int64_t on, int64_t alpha10, int64_t cap) {
  g_hybrid = int(on);
  g_hyb_alpha10 = int(alpha10);
  g_hyb_cap = int(cap);
}
#endif
void set_ring(int64_t mode) {
  TORCH_CHECK(mode >= 0 && mode <= 2, "ring mode: 0 auto, 1 shallow (2 CTAs/SM), 2 deep (1 CTA/SM)");
  g_force_ring = int(mode);
}

void hetero_attn_fwd_varlen(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out, torch::Tensor lse,
                            torch::Tensor cu_seqlens_q, torch::Tensor seq_k, std::optional<torch::Tensor> block_table,
                            bool causal, int64_t scale_log2_bits, int64_t variant, int64_t seg_keys,
                            int64_t max_seqlen_q, int64_t max_seqlen_k) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.is_contiguous() && q.dim() == 3,
              "q must be contiguous bf16 [T, Hq, D]");
  const int64_t Tq = q.size(0);
  const int Hq = q.size(1), D = q.size(2);
  TORCH_CHECK(D == 128 || D == 256, "head dim must be 128 or 256 (got ", D, ")");
  const int tile = D == 128 ? 128 : 64;
  const bool paged = block_table.has_value();
  TORCH_CHECK(k.is_cuda() && v.is_cuda() && k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16 &&
                  k.dim() == (paged ? 4 : 3) && k.sizes() == v.sizes() && k.size(-1) == D,
              "k, v must be bf16 [blocks, page, Hkv, D] with a block table, or [Tk, Hkv, D] without");
  const int Hkv = k.size(-2);
  TORCH_CHECK(Hkv > 0 && Hq % Hkv == 0, "Hq must be a multiple of Hkv");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.sizes() == q.sizes(),
              "out must be contiguous bf16 shaped like q");
  TORCH_CHECK(lse.scalar_type() == at::kFloat && lse.is_contiguous() && lse.dim() == 2 && lse.size(0) == Tq &&
                  lse.size(1) == Hq, "lse must be contiguous fp32 [T, Hq]");
  auto meta_ok = [&](const torch::Tensor& t) { return t.is_cuda() && t.device() == q.device() && t.scalar_type() == at::kInt; };
  TORCH_CHECK(meta_ok(cu_seqlens_q) && cu_seqlens_q.dim() == 1 && cu_seqlens_q.is_contiguous() &&
                  cu_seqlens_q.size(0) >= 1, "cu_seqlens_q must be contiguous int32 [nseq + 1] on q's device");
  const int64_t nseq = cu_seqlens_q.size(0) - 1;
  TORCH_CHECK(meta_ok(seq_k) && seq_k.dim() == 1 && seq_k.is_contiguous() && seq_k.size(0) == nseq + (paged ? 0 : 1),
              "seq_k must be contiguous int32 on q's device: [nseq] keys per sequence (paged) or [nseq + 1] "
              "cumulative key offsets (packed)");
  TORCH_CHECK(seg_keys >= 0 && seg_keys % tile == 0, "seg_keys must be 0 or a positive multiple of the key tile (", tile, ")");
  TORCH_CHECK(variant == kMufu || variant == kEmu25, "variant must be 0 (mufu) or 1 (emu25)");
  TORCH_CHECK(max_seqlen_q >= 0 && max_seqlen_k >= 0, "max_seqlen_q / max_seqlen_k are non-negative upper bounds");
  const int ratio = Hq / Hkv;
  TORCH_CHECK(max_seqlen_q * ratio <= kMaxRows, "decode: max_seqlen_q * Hq / Hkv must be <= ", kMaxRows, " (got ",
              max_seqlen_q * ratio, ")");
  TORCH_CHECK(nseq <= 65535, "decode: at most 65535 sequences per call");
  Params p{};
  p.vl.cu_q = cu_seqlens_q.data_ptr<int>();
  p.vl.seq_k = seq_k.data_ptr<int>();
  p.vl.nseq = int(nseq);
  p.vl.causal = causal ? 1 : 0;
  p.kcap = std::numeric_limits<int>::max();
  p.max_k = int(std::min<int64_t>(max_seqlen_k, std::numeric_limits<int>::max()));
  if (paged) {
    const torch::Tensor& bt = *block_table;
    TORCH_CHECK(meta_ok(bt) && bt.dim() == 2 && bt.size(0) == nseq && (bt.size(1) <= 1 || bt.stride(1) == 1),
                "block_table must be int32 [nseq, nb] on q's device with contiguous rows");
    TORCH_CHECK(k.size(1) > 0 && k.size(1) % tile == 0, "decode: the page (", k.size(1),
                " keys) must be a multiple of the key tile (", tile, ")");
    p.vl.table = bt.data_ptr<int>();
    p.vl.table_stride = nseq > 1 ? int(bt.stride(0)) : int(bt.size(1));
    p.vl.page = int(k.size(1));
    p.kcap = int(std::min<int64_t>(bt.size(1) * k.size(1), std::numeric_limits<int>::max()));
  }
  const KvView kw = kv_view(k, paged, "k"), vw = kv_view(v, paged, "v");
  if (kw.empty) p.kcap = 0;
  if (nseq == 0 || Tq == 0 || max_seqlen_q == 0) return;
  const c10::cuda::CUDAGuard guard(q.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  uint32_t bits = uint32_t(scale_log2_bits);
  p.q = reinterpret_cast<const uint16_t*>(q.data_ptr());
  p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  p.lse = lse.data_ptr<float>();
  p.nseq = int(nseq); p.Hq = Hq; p.Hkv = Hkv; p.ratio = ratio;
  p.seg_tiles = seg_keys == 0 ? (1 << 30) : int(seg_keys / tile);
  const int64_t ntiles = (max_seqlen_k + tile - 1) / tile;
  const int64_t nseg = ntiles <= 0 ? 1 : (ntiles - 1) / p.seg_tiles + 1;  // segments of the longest possible row
  TORCH_CHECK(nseg <= 65535, "decode: max_seqlen_k / seg_keys too large");
  p.nseg = int(nseg);
  memcpy(&p.scale_log2, &bits, 4);
  torch::Tensor part_o, part_ml;
  alloc_workspace(p, q, Tq * Hq, D, part_o, part_ml);
  dispatch(p, kw, vw, D, variant, int(max_seqlen_q) * ratio, int(max_seqlen_q), q.get_device(), stream);
}

void hetero_attn_fwd_seg(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out, torch::Tensor lse,
                         bool causal, int64_t scale_log2_bits, int64_t variant, int64_t seg_keys) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.is_contiguous() && q.dim() == 4);
  TORCH_CHECK(k.scalar_type() == at::kBFloat16 && k.is_contiguous() && v.is_contiguous() && k.dim() == 4);
  TORCH_CHECK(out.is_contiguous() && lse.is_contiguous() && lse.scalar_type() == at::kFloat);
  const int B = q.size(0), Sq = q.size(1), Hq = q.size(2), Sk = k.size(1), Hkv = k.size(2), D = q.size(3);
  TORCH_CHECK(D == 128 || D == 256, "head dim must be 128 or 256");
  const int tile = D == 128 ? 128 : 64;
  TORCH_CHECK(k.size(3) == D && v.size(3) == D && Hkv > 0 && Hq % Hkv == 0);
  TORCH_CHECK(v.sizes() == k.sizes() && out.sizes() == q.sizes() && k.size(0) == B);
  TORCH_CHECK(lse.dim() == 3 && lse.size(0) == B && lse.size(1) == Hq && lse.size(2) == Sq);
  TORCH_CHECK(seg_keys >= 0 && seg_keys % tile == 0, "seg_keys must be 0 or a positive multiple of the key tile (", tile, ")");
  TORCH_CHECK(variant == kMufu || variant == kEmu25, "variant must be 0 (mufu) or 1 (emu25)");
  const int ratio = Hq / Hkv, rows = ratio * Sq;
  TORCH_CHECK(rows <= kMaxRows, "decode: Sq * Hq / Hkv must be <= ", kMaxRows, " (got ", rows, ")");
  TORCH_CHECK(B <= 65535, "decode: at most 65535 sequences per call");
  if (B == 0 || Sq == 0) return;
  const c10::cuda::CUDAGuard guard(q.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  if (Sk == 0) {  // no row has a key
    out.zero_();
    lse.fill_(-std::numeric_limits<float>::infinity());
    return;
  }
  uint32_t bits = uint32_t(scale_log2_bits);
  Params p{};
  p.q = reinterpret_cast<const uint16_t*>(q.data_ptr());
  p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  p.lse = lse.data_ptr<float>();
  p.vl.nseq = B; p.vl.causal = causal ? 1 : 0;  // vl.cu_q == nullptr: dense
  p.Sq = Sq; p.Sk = Sk; p.kcap = Sk; p.max_k = std::numeric_limits<int>::max();
  p.nseq = B; p.Hq = Hq; p.Hkv = Hkv; p.ratio = ratio;
  p.seg_tiles = seg_keys == 0 ? (1 << 30) : int(seg_keys / tile);
  const int ntiles = (Sk + tile - 1) / tile;
  p.nseg = (ntiles - 1) / p.seg_tiles + 1;  // segments of the longest row (border Sk)
  memcpy(&p.scale_log2, &bits, 4);
  torch::Tensor part_o, part_ml;
  alloc_workspace(p, q, int64_t(B) * Sq * Hq, D, part_o, part_ml);
  const KvView kw = kv_view(k, true, "k"), vw = kv_view(v, true, "v");
  dispatch(p, kw, vw, D, variant, rows, Sq, q.get_device(), stream);
}

void hetero_attn_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out, torch::Tensor lse,
                     bool causal, int64_t scale_log2_bits, int64_t variant) {
  hetero_attn_fwd_seg(q, k, v, out, lse, causal, scale_log2_bits, variant, 0);
}

}  // namespace hetero_attn_decode

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hetero_attn_fwd_varlen", &hetero_attn_decode::hetero_attn_fwd_varlen,
        "variable-length decode forward: (q, k, v, out, lse, cu_seqlens_q, seq_k, block_table | None, causal, "
        "scale_log2_bits, variant, seg_keys, max_seqlen_q, max_seqlen_k)");
  m.def("hetero_attn_fwd", &hetero_attn_decode::hetero_attn_fwd,
        "hetero_attn_v1 decode forward (seg_keys = 0): (q, k, v, out, lse, causal, scale_log2_bits, variant)");
  m.def("set_one_warpgroup", &hetero_attn_decode::set_one_warpgroup,
        "ownership switch for the relations: True = one warpgroup (16 rows) per CTA, rows split over CTAs");
  m.def("set_ring", &hetero_attn_decode::set_ring,
        "ownership switch for the relations: 0 auto, 1 = 3-slot ring two CTAs/SM, 2 = 6-slot ring one CTA/SM");
  m.def("set_layout", &hetero_attn_decode::set_layout,
        "ownership switch for the relations: 0 auto, 1 = warpgroup leaf, 2 = row-owner leaf (any rows)");
#if DECODE_BLACKWELL
  m.def("set_hybrid", &hetero_attn_decode::set_hybrid, "hybrid launch on/off, plan alpha x10, cluster cap (ownership only)",
        pybind11::arg("on"), pybind11::arg("alpha10") = 12, pybind11::arg("cap") = 32);
  m.def("set_split", &hetero_attn_decode::set_split,
        "ownership switch for the relations (head dim 256, sm_100a): -1 never, 0 auto, 2 / 4 / 8 / 16 = a cluster of that\n"
        "many CTAs per work item (split leaf) on every call");
#endif
#if DECODE_BLACKWELL && defined(HETERO_SPLIT_STRESS)
  m.def("set_split_stress", [](int64_t mask, int64_t seed) {  // test builds: split.cuh SPLIT_DELAY roles, seed
    const unsigned v[2] = {unsigned(mask), unsigned(seed)};
    C10_CUDA_CHECK(cudaMemcpyToSymbol(hetero_attn_decode::split::g_split_stress, v, sizeof(v)));
  });
#endif
#if DECODE_BLACKWELL && defined(HETERO_SPLIT_PROF)
  m.def("split_prof", []() {
    auto t = torch::empty({12, 16, 256}, torch::dtype(torch::kInt64));
    C10_CUDA_CHECK(cudaMemcpyFromSymbol(t.data_ptr(), hetero_attn_decode::split::g_split_prof, sizeof(long long) * 12 * 16 * 256));
    return t;
  });
#endif
  m.def("hetero_attn_fwd_seg", &hetero_attn_decode::hetero_attn_fwd_seg,
        "hetero_attn_segtree_v1 decode forward: (q, k, v, out, lse, causal, scale_log2_bits, variant, seg_keys)");
}
