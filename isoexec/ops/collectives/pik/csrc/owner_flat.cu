// Owner tree all-reduce / reduce-scatter, Lamport protocol, flat element ownership ("flat" kernel).
//
// ARITHMETIC (identical to owner_allreduce.cu's `reduce_vec` and owner_lamport.cu's `reduce8`; nothing here chooses
// a rounding): every output element e is
//     root[e] = round_root( tree(op[0], ..., op[W*C-1]) ),   op[r*C + j] = float(plane j of rank r at e)
// the balanced binary tree over the W*C operands in ascending index order, LEFT operand = lower indices, every add
// an fp32 __fadd_rn (pik.plan.combine_order / schedule_policy rule 3's adjacent tree over the shard roots), and
// round_root = identity (fp32 root) or one RNE fp32 -> bf16 conversion (bf16 root).
//
// SCHEDULE (moves no bit): the flat [n] element range is cut into 8-element UNITS. Two roles run concurrently on
// disjoint blocks of one co-resident grid: PUSHERS (one item per (peer, unit)) store this rank's wire units into the
// receivers' areas and, in two-shot, then gather the owners' roots; REDUCERS (one item per unit) evaluate the tree
// as the peers' units land. Pushers never wait, so the NVLink stream overlaps the reduction.
//   mode 1 ONE-SHOT   every rank pushes all its units to every peer (or ONE multimem.st to the NVLS multicast
//                     address of the wire area); every rank reduces every unit.
//   mode 2 TWO-SHOT   rank r owns the contiguous unit range [r*cu, (r+1)*cu): ranks push the owner's units to it,
//                     the owner reduces and pushes the finished root unit to every rank (or ONE multimem.st to the
//                     multicast address of the root area: the switch replicates the bytes), and every rank gathers
//                     the other owners' roots.
//   mode 4 REDUCE-SCATTER  as two-shot, without the root broadcast: rank r's output is its own range only
//                     (SP keeps rank r's equal row slice; a tile cuts every owner's range at the same offsets).
//
// PROTOCOL (Lamport, as owner_lamport.cu): receive areas pre-filled with the all-ones SENTINEL (bf16 0xFFFF, fp32
// 0xFFFFFFFF, both NaNs); a consumer polls each 16-byte vector until no element is the sentinel. A wire element
// equal to the sentinel is sent as the canonical NaN (exact: every operand passes through an __fadd_rn, W*C >= 2,
// and an fp32 add with a NaN operand returns the canonical NaN whatever the payload). Roots are results of
// __fadd_rn / RNE conversion, never the sentinel. Three rotating generations; call k receives into k%3. A consumer
// re-arms every receive vector with the sentinel right after reading it, with st.volatile (= st.relaxed.sys: morally
// strong with the peer's push, so read-write coherence orders it after the value consumed; a weak store there would
// be a data race, PTX ISA 8.7.1; the line is still in L2): a peer writes that
// generation again only in call k+3, after this rank's call k+2 pushes, which follow this kernel's completion. The
// generation counter lives in device memory, advanced by the kernel's last block (graph-replay safe, rank-uniform).
// A host loop may cut one large reduction into several calls (row tiles); each is a call.
//
// The whole grid must be co-resident (a thread spins on data peers' threads push): the host caps the grid.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace pik_flat {

constexpr int kMaxWorld = 16;
constexpr int kGens = 3;

struct Args {
  const char* in;           // this rank's LOCAL wire planes (plane j at + j*plane_stride elements)
  char* recv1[kMaxWorld];   // rank r's wire receive area (3 generations of gen1 bytes)
  char* recv2[kMaxWorld];   // rank r's root receive area (3 generations of gen2 bytes)
  char* mc1;                // multicast address of the wire receive area (one-shot; 0: unicast pushes)
  char* mc2;                // multicast address of the root receive area (two-shot; 0: unicast pushes)
  unsigned long long* ctl;  // LOCAL: [0] generation counter, [1] retired blocks, [2..4] ext1, [5..7] ext2
  char* out;                // root [n] (modes 1, 2) or this rank's range [cu*8] (mode 4)
  int64_t units;            // units of this call (a tile): mode 1/2 the tile's units, mode 4 cu * W
  int64_t cu;               // units per owner in this call (modes 2, 4)
  int64_t base;             // first unit of this call: mode 1/2 in [n], mode 4 inside each owner's range
  int64_t ostride;          // mode 4: units between owners' ranges (the full slice); mode 2: cu
  int64_t plane_stride;     // elements
  int64_t gen1, gen2;
  int rank, mode, early, pblocks;
  unsigned backoff;         // ns between polls of a pending vector (0: spin)
};

__device__ __forceinline__ uint4 ld_volatile16(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_volatile16(void* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void mc_st16(void* p, uint4 v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}

template <bool BF16>
__device__ __forceinline__ bool pending(uint4 v) {
  if constexpr (BF16) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    bool p = false;
#pragma unroll
    for (int i = 0; i < 4; ++i) p |= ((w[i] & 0xFFFFu) == 0xFFFFu) | ((w[i] >> 16) == 0xFFFFu);
    return p;
  } else {
    return (v.x == 0xFFFFFFFFu) | (v.y == 0xFFFFFFFFu) | (v.z == 0xFFFFFFFFu) | (v.w == 0xFFFFFFFFu);
  }
}

template <bool BF16>
__device__ __forceinline__ uint4 desentinel(uint4 v) {
  if constexpr (BF16) {
    uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t lo = w[i] & 0xFFFFu, hi = w[i] >> 16;
      lo = lo == 0xFFFFu ? 0x7FFFu : lo;
      hi = hi == 0xFFFFu ? 0x7FFFu : hi;
      w[i] = lo | (hi << 16);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
  } else {
    v.x = v.x == 0xFFFFFFFFu ? 0x7FFFFFFFu : v.x;
    v.y = v.y == 0xFFFFFFFFu ? 0x7FFFFFFFu : v.y;
    v.z = v.z == 0xFFFFFFFFu ? 0x7FFFFFFFu : v.z;
    v.w = v.w == 0xFFFFFFFFu ? 0x7FFFFFFFu : v.w;
    return v;
  }
}

template <typename T>
__device__ __forceinline__ void widen8(float (&f)[8], const uint4* u);
template <>
__device__ __forceinline__ void widen8<__nv_bfloat16>(float (&f)[8], const uint4* u) {
  const uint32_t w[4] = {u[0].x, u[0].y, u[0].z, u[0].w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
  }
}
template <>
__device__ __forceinline__ void widen8<float>(float (&f)[8], const uint4* u) {
  f[0] = __uint_as_float(u[0].x); f[1] = __uint_as_float(u[0].y); f[2] = __uint_as_float(u[0].z);
  f[3] = __uint_as_float(u[0].w); f[4] = __uint_as_float(u[1].x); f[5] = __uint_as_float(u[1].y);
  f[6] = __uint_as_float(u[1].z); f[7] = __uint_as_float(u[1].w);
}

__device__ __forceinline__ uint32_t rn_pair(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}

template <typename T>
__device__ __forceinline__ void pack8(uint4* u, const float (&f)[8]);
template <>
__device__ __forceinline__ void pack8<__nv_bfloat16>(uint4* u, const float (&f)[8]) {
  u[0] = make_uint4(rn_pair(f[0], f[1]), rn_pair(f[2], f[3]), rn_pair(f[4], f[5]), rn_pair(f[6], f[7]));
}
template <>
__device__ __forceinline__ void pack8<float>(uint4* u, const float (&f)[8]) {
  u[0] = make_uint4(__float_as_uint(f[0]), __float_as_uint(f[1]), __float_as_uint(f[2]), __float_as_uint(f[3]));
  u[1] = make_uint4(__float_as_uint(f[4]), __float_as_uint(f[5]), __float_as_uint(f[6]), __float_as_uint(f[7]));
}

// The fixed tree: balanced, ascending, left operand = lower indices (codegen._emit, owner_allreduce.cu `tree`).
template <int LO, int HI, int N>
__device__ __forceinline__ float tree(const float (&v)[N]) {
  if constexpr (HI - LO == 1) {
    return v[LO];
  } else {
    constexpr int MID = (LO + HI) / 2;
    return __fadd_rn(tree<LO, MID, N>(v), tree<MID, HI, N>(v));
  }
}

template <int W, int C, typename Tin, typename Tout, int MODE, bool MC>
__global__ void __launch_bounds__(512) flat_kernel(const __grid_constant__ Args a) {
  constexpr int NOP = W * C;
  constexpr int UIN = int(sizeof(Tin)) / 2;   // 16-byte vectors per 8 wire elements
  constexpr int UOUT = int(sizeof(Tout)) / 2; // 16-byte vectors per 8 root elements
  constexpr bool IN_BF16 = sizeof(Tin) == 2;
  constexpr bool OUT_BF16 = sizeof(Tout) == 2;
  constexpr int64_t UB = 16 * UIN;            // bytes of one wire unit (one plane)

  pdl_wait();
  const unsigned long long call = __ldcg(a.ctl);
  const int gen = int(call % kGens);
  // Two roles (the whole grid is co-resident): PUSH this rank's wire units (then gather the owners' roots) and
  // REDUCE as the peers' units land. Split (pblocks < grid): blocks [0, pblocks) push, the others reduce,
  // concurrently. Unified (pblocks == grid, chosen when the work exceeds the block cap, where a split starves one
  // role): every block pushes its share, then reduces its share, then gathers. Pushes never wait, so no thread
  // waits on a push that a waiting thread still owes: no deadlock in either layout.
  const bool unified = a.pblocks >= int(gridDim.x);
  const bool pusher = unified || int(blockIdx.x) < a.pblocks;
  const bool reducer = unified || !pusher;
  const int64_t tid = (unified || pusher) ? int64_t(blockIdx.x) * blockDim.x + threadIdx.x
                                          : int64_t(blockIdx.x - a.pblocks) * blockDim.x + threadIdx.x;
  const int64_t nth = unified ? int64_t(gridDim.x) * blockDim.x
                              : int64_t(pusher ? a.pblocks : gridDim.x - a.pblocks) * blockDim.x;
  const int64_t span = MODE == 1 ? a.units : a.cu;            // units per sender slot
  const int64_t slot = span * C * UB;                          // bytes per sender slot
  char* rx = a.recv1[a.rank] + gen * a.gen1;
  const Tin* in = reinterpret_cast<const Tin*>(a.in);

  // 2. Push: one-shot every unit to every peer (or ONE multimem.st to the multicast address of the wire area: the
  //    switch replicates it into every rank's slot of this sender); two-shot / RS each owner's units to the owner.
  if (!pusher) {
  } else if constexpr (MODE == 1 && MC) {
    for (int64_t i = tid; i < span; i += nth) {
      char* dst = a.mc1 + gen * a.gen1 + a.rank * slot;
#pragma unroll
      for (int j = 0; j < C; ++j) {
        const uint4* src = reinterpret_cast<const uint4*>(in + j * a.plane_stride + (a.base + i) * 8);
#pragma unroll
        for (int q = 0; q < UIN; ++q) mc_st16(dst + ((j * UIN + q) * span + i) * 16, desentinel<IN_BF16>(src[q]));
      }
    }
  } else {
    // One work item per (peer, unit): consecutive threads take consecutive units of one peer (coalesced), and a
    // small reduction still spreads over (W - 1) x as many threads.
    const int64_t items = span * (W - 1);
    for (int64_t t = tid; t < items; t += nth) {
      const int pp = 1 + int(t / span);
      const int64_t i = t - int64_t(pp - 1) * span;
      const int p = (a.rank + pp) % W;  // staggered so the ranks do not all hit one peer at once
      const int64_t rel = MODE == 1 ? i : int64_t(p) * a.cu + i;
      if (MODE != 4 && rel >= a.units) continue;
      const int64_t u = MODE == 4 ? a.base + int64_t(p) * a.ostride + i : a.base + rel;
      char* dst = a.recv1[p] + gen * a.gen1 + a.rank * slot;
#pragma unroll
      for (int j = 0; j < C; ++j) {
        const uint4* src = reinterpret_cast<const uint4*>(in + j * a.plane_stride + u * 8);
#pragma unroll
        for (int q = 0; q < UIN; ++q) st_volatile16(dst + ((j * UIN + q) * span + i) * 16, desentinel<IN_BF16>(src[q]));
      }
    }
  }

  if (a.early) pdl_trigger();

  // 3. Reduce: one-shot every unit, two-shot / RS the own range; two-shot pushes the root unit to every rank.
  char* r2 = a.recv2[a.rank] + gen * a.gen2;
  if (reducer)
  for (int64_t i = tid; i < span; i += nth) {
    const int64_t rel = MODE == 1 ? i : int64_t(a.rank) * a.cu + i;
    if (MODE != 4 && rel >= a.units) continue;
    const int64_t u = MODE == 4 ? a.base + int64_t(a.rank) * a.ostride + i : a.base + rel;
    // A one-shot multimem.st lands in EVERY rank's wire area, the sender's own slot included: there the own operand
    // is read from that slot like a peer's (waited for, then re-armed below), so no slot is left holding bytes that
    // a later call of another layout on this generation would take for a peer's arrival.
    constexpr bool OWN_SLOT = MODE == 1 && MC;
    uint4 v[NOP][UIN];
#pragma unroll
    for (int r = 0; r < W; ++r) {
#pragma unroll
      for (int j = 0; j < C; ++j) {
        if (!OWN_SLOT && r == a.rank) {
          const uint4* src = reinterpret_cast<const uint4*>(in + j * a.plane_stride + u * 8);
#pragma unroll
          for (int q = 0; q < UIN; ++q) v[r * C + j][q] = src[q];
        } else {
#pragma unroll
          for (int q = 0; q < UIN; ++q) v[r * C + j][q] = ld_volatile16(rx + r * slot + ((j * UIN + q) * span + i) * 16);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < W; ++r) {
      if (!OWN_SLOT && r == a.rank) continue;
#pragma unroll
      for (int j = 0; j < C; ++j) {
#pragma unroll
        for (int q = 0; q < UIN; ++q)
          while (pending<IN_BF16>(v[r * C + j][q])) {
            if (a.backoff) __nanosleep(a.backoff);
            v[r * C + j][q] = ld_volatile16(rx + r * slot + ((j * UIN + q) * span + i) * 16);
          }
      }
    }
    // Consumed: re-arm these receive vectors with the sentinel (a peer writes this generation again only in
    // call k+3, after this rank's call k+2 pushes, which follow this kernel's completion).
#pragma unroll
    for (int r = 0; r < W; ++r) {
      if (!OWN_SLOT && r == a.rank) continue;
#pragma unroll
      for (int j = 0; j < C; ++j) {
#pragma unroll
        for (int q = 0; q < UIN; ++q)
          st_volatile16(rx + r * slot + ((j * UIN + q) * span + i) * 16, make_uint4(~0u, ~0u, ~0u, ~0u));
      }
    }
    float f[NOP][8];
#pragma unroll
    for (int k = 0; k < NOP; ++k) widen8<Tin>(f[k], v[k]);
    float root[8];
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      float t[NOP];
#pragma unroll
      for (int k = 0; k < NOP; ++k) t[k] = f[k][l];
      root[l] = tree<0, NOP, NOP>(t);
    }
    uint4 res[UOUT];
    pack8<Tout>(res, root);
    uint4* o = reinterpret_cast<uint4*>(a.out) + (MODE == 4 ? a.base + i : u) * UOUT;
#pragma unroll
    for (int q = 0; q < UOUT; ++q) o[q] = res[q];
    if constexpr (MODE == 2) {
      if constexpr (MC) {
#pragma unroll
        for (int q = 0; q < UOUT; ++q) mc_st16(a.mc2 + gen * a.gen2 + (q * a.units + rel) * 16, res[q]);
      } else {
#pragma unroll
        for (int pp = 1; pp < W; ++pp) {
          const int p = (a.rank + pp) % W;
#pragma unroll
          for (int q = 0; q < UOUT; ++q) st_volatile16(a.recv2[p] + gen * a.gen2 + (q * a.units + rel) * 16, res[q]);
        }
      }
    }
  }

  // 4. Two-shot: gather the other owners' roots.
  if (MODE == 2 && pusher) {
    constexpr int P0 = MC ? 0 : 1;  // multicast also lands this rank's own roots here: wait for and re-arm them
    const int64_t items = a.cu * (W - P0);  // one work item per (owner, unit)
    for (int64_t t = tid; t < items; t += nth) {
      const int pp = P0 + int(t / a.cu);
      const int64_t i = t - int64_t(pp - P0) * a.cu;
      const int p = (a.rank + pp) % W;
      const int64_t rel = int64_t(p) * a.cu + i;
      if (rel >= a.units) continue;
      uint4 g[UOUT];
#pragma unroll
      for (int q = 0; q < UOUT; ++q) g[q] = ld_volatile16(r2 + (q * a.units + rel) * 16);
#pragma unroll
      for (int q = 0; q < UOUT; ++q) {
        while (pending<OUT_BF16>(g[q])) {
          if (a.backoff) __nanosleep(a.backoff);
          g[q] = ld_volatile16(r2 + (q * a.units + rel) * 16);
        }
        if (pp != 0) reinterpret_cast<uint4*>(a.out)[(a.base + rel) * UOUT + q] = g[q];
        st_volatile16(r2 + (q * a.units + rel) * 16, make_uint4(~0u, ~0u, ~0u, ~0u));
      }
    }
  }

  pdl_trigger();
  __syncthreads();
  if (threadIdx.x == 0) {
    // Every thread of this block read ctl[0] (above, before the __syncthreads); the last block to arrive advances it.
    // acq_rel: each block's arrival releases its reads of ctl[0] (ordered before it by the __syncthreads), the last
    // block's arrival acquires them all, so its stores below happen after every read (PTX ISA 8.8 release sequence).
    unsigned long long done;
    asm volatile("atom.add.acq_rel.gpu.global.u64 %0, [%1], 1;" : "=l"(done) : "l"(a.ctl + 1) : "memory");
    if (done == gridDim.x - 1) {
      a.ctl[1] = 0ull;
      a.ctl[0] = call + 1ull;
    }
  }
}

template <int W, int C, typename Tin, typename Tout, int MODE, bool MC>
void launch(const Args& a, int blocks, int threads, bool pdl, cudaStream_t s) {
  cudaLaunchConfig_t cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.gridDim = dim3(blocks);
  cfg.blockDim = dim3(threads);
  cfg.stream = s;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, flat_kernel<W, C, Tin, Tout, MODE, MC>, a));
}

template <int W, int C, typename Tin, typename Tout>
void by_mode(const Args& a, int mode, bool mc, int blocks, int threads, bool pdl, cudaStream_t s) {
  if (mode == 1) {
    if (mc) return launch<W, C, Tin, Tout, 1, true>(a, blocks, threads, pdl, s);
    return launch<W, C, Tin, Tout, 1, false>(a, blocks, threads, pdl, s);
  }
  if (mode == 4) return launch<W, C, Tin, Tout, 4, false>(a, blocks, threads, pdl, s);
  if (mc) return launch<W, C, Tin, Tout, 2, true>(a, blocks, threads, pdl, s);
  return launch<W, C, Tin, Tout, 2, false>(a, blocks, threads, pdl, s);
}

template <int W>
void by_types(const Args& a, int C, bool in_bf16, bool out_bf16, int mode, bool mc, int blocks, int threads, bool pdl,
              cudaStream_t s) {
  if (!in_bf16) {
    TORCH_CHECK(C == 1, "pik flat: fp32 operands are internal nodes, one plane per rank");
    if (out_bf16) return by_mode<W, 1, float, __nv_bfloat16>(a, mode, mc, blocks, threads, pdl, s);
    return by_mode<W, 1, float, float>(a, mode, mc, blocks, threads, pdl, s);
  }
  if (C == 1) {
    if (out_bf16) return by_mode<W, 1, __nv_bfloat16, __nv_bfloat16>(a, mode, mc, blocks, threads, pdl, s);
    return by_mode<W, 1, __nv_bfloat16, float>(a, mode, mc, blocks, threads, pdl, s);
  }
  if constexpr (W <= 4) {
    if (C == 2) {
      if (out_bf16) return by_mode<W, 2, __nv_bfloat16, __nv_bfloat16>(a, mode, mc, blocks, threads, pdl, s);
      return by_mode<W, 2, __nv_bfloat16, float>(a, mode, mc, blocks, threads, pdl, s);
    }
  }
  TORCH_CHECK(false, "pik flat: unsupported (world, planes) = (", W, ", ", C, ")");
}

void flat_allreduce(int64_t in_ptr, std::vector<int64_t> recv1, std::vector<int64_t> recv2, int64_t mc1, int64_t mc2,
                    torch::Tensor ctl, torch::Tensor out, int64_t n, int64_t cu, int64_t base, int64_t ostride,
                    int64_t plane_stride, int64_t gen1,
                    int64_t gen2, int64_t rank, int64_t mode, int64_t planes, bool in_bf16, int64_t blocks,
                    int64_t threads, bool pdl, bool early, int64_t pblocks, int64_t backoff) {
  const int W = int(recv1.size());
  TORCH_CHECK(W >= 2 && W <= kMaxWorld && (W & (W - 1)) == 0 && int(recv2.size()) == W, "pik flat: world");
  TORCH_CHECK(mode == 1 || mode == 2 || mode == 4, "pik flat: mode must be 1, 2 or 4");
  TORCH_CHECK(n > 0 && n % 8 == 0 && plane_stride % 8 == 0, "pik flat: n and the plane stride must be multiples of 8");
  TORCH_CHECK(in_ptr % 16 == 0, "pik flat: operand planes must be 16-byte aligned");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.data_ptr() != nullptr &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "pik flat: out must be contiguous, aligned");
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 || out.scalar_type() == torch::kFloat32, "root dtype");
  TORCH_CHECK(ctl.is_cuda() && ctl.numel() >= 8 && ctl.element_size() == 8, "ctl");
  TORCH_CHECK(rank >= 0 && rank < W, "rank out of range");
  TORCH_CHECK(blocks >= 1 && threads >= 32 && threads <= 512 && threads % 32 == 0, "bad launch geometry");
  const int64_t units = n / 8;
  const int64_t elt = in_bf16 ? 2 : 4;
  const int64_t span = mode == 1 ? units : cu;
  // n: elements of this call. Bounds of `in` / `out` (the whole reduction) are the caller's (pik.owner).
  if (mode == 4) TORCH_CHECK(cu * W == units && base >= 0 && base + cu <= ostride, "pik flat: RS tile");
  if (mode == 2) TORCH_CHECK(cu == (units + W - 1) / W, "pik flat: cu");
  TORCH_CHECK(W * span * planes * 8 * elt <= gen1, "pik flat: wire exceeds generation");
  TORCH_CHECK(mode != 2 || n * int64_t(out.element_size()) <= gen2, "pik flat: roots exceed generation");
  Args a;
  std::memset(&a, 0, sizeof(a));
  a.in = reinterpret_cast<const char*>(in_ptr);
  for (int r = 0; r < W; ++r) {
    a.recv1[r] = reinterpret_cast<char*>(recv1[r]);
    a.recv2[r] = reinterpret_cast<char*>(recv2[r]);
  }
  a.mc1 = reinterpret_cast<char*>(mc1);
  a.mc2 = reinterpret_cast<char*>(mc2);
  a.ctl = reinterpret_cast<unsigned long long*>(ctl.data_ptr());
  a.out = reinterpret_cast<char*>(out.data_ptr());
  a.units = units;
  a.cu = cu;
  a.base = base;
  a.ostride = ostride;
  a.plane_stride = plane_stride;
  a.gen1 = gen1;
  a.gen2 = gen2;
  a.rank = int(rank);
  a.mode = int(mode);
  a.early = early ? 1 : 0;
  TORCH_CHECK(pblocks >= 1 && pblocks <= blocks, "pik flat: pusher blocks (== blocks: unified roles)");
  a.pblocks = int(pblocks);
  a.backoff = unsigned(backoff);
  const at::cuda::OptionalCUDAGuard guard(out.device());
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const bool out_bf16 = out.scalar_type() == torch::kBFloat16;
  const bool mc = (mc2 != 0 && mode == 2) || (mc1 != 0 && mode == 1);
  const int C = int(planes);
  switch (W) {
    case 2: by_types<2>(a, C, in_bf16, out_bf16, int(mode), mc, int(blocks), int(threads), pdl, s); break;
    case 4: by_types<4>(a, C, in_bf16, out_bf16, int(mode), mc, int(blocks), int(threads), pdl, s); break;
    case 8: by_types<8>(a, C, in_bf16, out_bf16, int(mode), mc, int(blocks), int(threads), pdl, s); break;
    case 16: by_types<16>(a, C, in_bf16, out_bf16, int(mode), mc, int(blocks), int(threads), pdl, s); break;
    default: TORCH_CHECK(false, "pik flat: world");
  }
}

}  // namespace pik_flat

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("flat_allreduce", &pik_flat::flat_allreduce, "pik owner tree all-reduce / reduce-scatter, flat Lamport",
        py::arg("in_ptr"), py::arg("recv1"), py::arg("recv2"), py::arg("mc1"), py::arg("mc2"), py::arg("ctl"), py::arg("out"),
        py::arg("n"), py::arg("cu"), py::arg("base"), py::arg("ostride"), py::arg("plane_stride"), py::arg("gen1"), py::arg("gen2"), py::arg("rank"),
        py::arg("mode"), py::arg("planes"), py::arg("in_bf16"), py::arg("blocks"), py::arg("threads"),
        py::arg("pdl"), py::arg("early"), py::arg("pblocks"), py::arg("backoff"));
}
