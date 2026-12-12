// Row-parallel region at large M: the producer GEMM of token chunk i+1 overlaps the cross-rank reduction of chunk
// i, which runs on COPY ENGINES (no SMs) plus one short owner fold:
//
//   main stream  GEMM(chunk i) -> S[slot]            fp32 rank NODE (the policy tree's level log2(8/W); unchanged)
//   rs stream    for each owner p != me: S[slot][rows of p] -> p's R[slot][me]        (cudaMemcpyAsync P2P, fp32)
//   comm stream  barrier 0 (every rank's pushes landed) ; owner_fold over the W slots of my rows
//                (adjacent-pair tree in rank order, __fadd_rn, one RNE -> bf16 = pik.plan.combine_order) written to
//                my output rows and to my broadcast block T[slot] ; barrier 1 (every owner's root is in T)
//   ag stream    for each owner p != me: p's T[slot][rows of p] -> my output rows        (cudaMemcpyAsync P2P, bf16)
//
// Owner of a row: row block p of the chunk (ceil(rows / W) rows each, rank-uniform, M-independent per chunk).
// Slot reuse (NS staging slots): S[slot] is rewritten after fold(i - NS) (it reads my own block in place);
// R[slot] at an owner after that owner passed barrier 1 of chunk i - NS; T[slot] after every peer pulled it
// (my comm stream waits for my pulls of i - NS before barrier 0 of chunk i, so a peer's chunk-i fold, which
// writes T[slot] after barrier 0 of chunk i, follows every rank's pulls of chunk i - NS).
// The barrier: thread p < W stores the epoch (st.release.sys) into peer p's flag slot [me] and polls its own
// slot [p] (ld.acquire.sys) until it reaches the epoch; the epoch comes from a device counter per channel, so the
// sequence is graph-capturable. Copy-engine writes complete before a later kernel of the same stream starts.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace isoexec_mm_sm90 {

struct FoldPlanes {
  const float* p[8];
};

// out = bf16_rne(tree over the W planes): the balanced adjacent-pair tree, left operand the lower rank.
template <int W>
__global__ void rp_owner_fold(FoldPlanes P, __nv_bfloat16* __restrict__ o1, __nv_bfloat16* __restrict__ o2,
                              int64_t n4) {
  for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; e < n4;
       e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float4 v[W];
#pragma unroll
    for (int s = 0; s < W; ++s) v[s] = __ldcs(reinterpret_cast<const float4*>(P.p[s]) + e);
#pragma unroll
    for (int st = 1; st < W; st *= 2) {
#pragma unroll
      for (int i = 0; i < W; i += 2 * st) {
        v[i].x = __fadd_rn(v[i].x, v[i + st].x);
        v[i].y = __fadd_rn(v[i].y, v[i + st].y);
        v[i].z = __fadd_rn(v[i].z, v[i + st].z);
        v[i].w = __fadd_rn(v[i].w, v[i + st].w);
      }
    }
    __nv_bfloat162 a = __floats2bfloat162_rn(v[0].x, v[0].y);
    __nv_bfloat162 b = __floats2bfloat162_rn(v[0].z, v[0].w);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&a);
    u.y = *reinterpret_cast<uint32_t*>(&b);
    reinterpret_cast<uint2*>(o1)[e] = u;
    reinterpret_cast<uint2*>(o2)[e] = u;
  }
}

struct FlagPtrs {
  unsigned* f[8];
};

__global__ void rp_flag_barrier(FlagPtrs F, unsigned* ctr, int W, int me, int ch) {
  __shared__ unsigned ep;
  if (threadIdx.x == 0) {
    ep = ctr[ch] + 1;
    ctr[ch] = ep;
  }
  __syncthreads();
  const int p = threadIdx.x;
  if (p < W) {
    unsigned* dst = F.f[p] + ch * 8 + me;
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(dst), "r"(ep) : "memory");
    unsigned* mine = F.f[me] + ch * 8 + p;
    unsigned v;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(mine) : "memory");
    } while (static_cast<int>(v - ep) < 0);
  }
  __syncthreads();
}

class RpEvents {
 public:
  cudaEvent_t get(int k) {
    while (static_cast<int>(pool_.size()) <= k) {
      cudaEvent_t e;
      cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
      pool_.push_back(e);
    }
    return pool_[k];
  }

 private:
  std::vector<cudaEvent_t> pool_;
};

struct RpOverlap {
  int W, me, NS;
  int64_t rows_c, blk, N;
  float* S;                         // local staging [NS][rows_c][N]
  float* R_own;                     // my receive area [NS][W][blk][N] (symmetric)
  std::vector<float*> R_peer;       // every rank's receive area, mapped
  __nv_bfloat16* T_own;             // my broadcast area [NS][rows_c][N] (symmetric)
  std::vector<__nv_bfloat16*> T_peer;
  std::vector<unsigned*> flags;     // every rank's flag array [2][8]
  int fold_blocks;                  // grid of the owner fold (0: enough for the block); with SMs withheld from
                                    // the GEMM it runs on those, concurrently with the next chunk's GEMM
  unsigned* ctr;                    // my epoch counters [2]
  cudaStream_t main, comm, rs, ag;
};

// Drive every chunk. `gemm(i, r0, rows, dst)` launches the producer of rows [r0, r0 + rows) into dst on `main`.
// `bounds`: chunk start rows, ascending, ending with M; every chunk has at most rows_c rows.
template <class Gemm>
void rp_overlap_run(RpOverlap const& o, std::vector<int64_t> const& bounds, __nv_bfloat16* out, Gemm&& gemm) {
  static RpEvents ev;
  auto G = [&](int i) { return ev.get(4 * (i % 64) + 0); };
  auto Fe = [&](int i) { return ev.get(4 * (i % 64) + 1); };
  auto A = [&](int i) { return ev.get(4 * (i % 64) + 2); };
  auto Rs = [&](int i) { return ev.get(4 * (i % 64) + 3); };
  const int64_t slotS = o.rows_c * o.N, slotR = static_cast<int64_t>(o.W) * o.blk * o.N;
  FlagPtrs F;
  for (int p = 0; p < o.W; ++p) F.f[p] = o.flags[p];
  int nchunks = 0;
  for (size_t c = 0; c + 1 < bounds.size(); ++c, ++nchunks) {
    const int i = nchunks, s = i % o.NS;
    const int64_t r0 = bounds[c], rows = bounds[c + 1] - r0, b = (rows + o.W - 1) / o.W;
    auto blk_rows = [&](int p) { return std::max<int64_t>(0, std::min(rows, (p + 1) * b) - p * b); };
    float* Ss = o.S + s * slotS;
    if (i >= o.NS) cudaStreamWaitEvent(o.main, Fe(i - o.NS), 0);
    gemm(i, r0, rows, Ss);
    cudaEventRecord(G(i), o.main);
    cudaStreamWaitEvent(o.rs, G(i), 0);
    if (i >= o.NS) cudaStreamWaitEvent(o.rs, Fe(i - o.NS), 0);
    for (int q = 1; q < o.W; ++q) {
      const int p = (o.me + q) % o.W;
      const int64_t n = blk_rows(p);
      if (n)
        cudaMemcpyAsync(o.R_peer[p] + s * slotR + o.me * o.blk * o.N, Ss + p * b * o.N, n * o.N * sizeof(float),
                        cudaMemcpyDeviceToDevice, o.rs);
    }
    cudaEventRecord(Rs(i), o.rs);
    cudaStreamWaitEvent(o.comm, Rs(i), 0);
    if (i >= o.NS) cudaStreamWaitEvent(o.comm, A(i - o.NS), 0);
    rp_flag_barrier<<<1, 32, 0, o.comm>>>(F, o.ctr, o.W, o.me, 0);
    const int64_t n = blk_rows(o.me);
    if (n) {
      FoldPlanes P;
      for (int p = 0; p < o.W; ++p)
        P.p[p] = p == o.me ? Ss + o.me * b * o.N : o.R_own + s * slotR + p * o.blk * o.N;
      const int64_t n4 = n * o.N / 4;
      const int th = 256;
      const int64_t bl = std::min<int64_t>((n4 + th - 1) / th, o.fold_blocks > 0 ? o.fold_blocks : 132 * 8);
      __nv_bfloat16* o1 = out + (r0 + o.me * b) * o.N;
      __nv_bfloat16* o2 = o.T_own + s * slotS + o.me * b * o.N;
      switch (o.W) {
        case 2: rp_owner_fold<2><<<bl, th, 0, o.comm>>>(P, o1, o2, n4); break;
        case 4: rp_owner_fold<4><<<bl, th, 0, o.comm>>>(P, o1, o2, n4); break;
        case 8: rp_owner_fold<8><<<bl, th, 0, o.comm>>>(P, o1, o2, n4); break;
        default: break;
      }
    }
    rp_flag_barrier<<<1, 32, 0, o.comm>>>(F, o.ctr, o.W, o.me, 1);
    cudaEventRecord(Fe(i), o.comm);
    cudaStreamWaitEvent(o.ag, Fe(i), 0);
    for (int q = 1; q < o.W; ++q) {
      const int p = (o.me + q) % o.W;
      const int64_t n2 = blk_rows(p);
      if (n2)
        cudaMemcpyAsync(out + (r0 + p * b) * o.N, o.T_peer[p] + s * slotS + p * b * o.N,
                        n2 * o.N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, o.ag);
    }
    cudaEventRecord(A(i), o.ag);
  }
  if (nchunks) {
    cudaStreamWaitEvent(o.main, A(nchunks - 1), 0);
    cudaStreamWaitEvent(o.main, Fe(nchunks - 1), 0);
  }
}

}  // namespace isoexec_mm_sm90
