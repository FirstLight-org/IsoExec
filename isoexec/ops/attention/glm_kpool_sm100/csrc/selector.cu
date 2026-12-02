// SPDX-License-Identifier: MIT
// glm_kpool_sm100 selector, recipe `sm100_glm_kpool_select_v2` (README section 2).
//
// Three kernels, no atomics of any kind, every reduction in the order the numerical-schedule policy (7.4) generates:
//   1. pool   : per (row, complete pool, channel) GLM's pooling recipe with the probability cast to
//               the key dtype BEFORE the multiply-sum (bf16 products, fp32 left fold, one bf16 round).
//   2. score  : per (query, pool) sum_h w_h * relu(dot_h * Didx^-0.5), w_h = weight_h * Hidx^-0.5;
//               dot_h is one mma.sync m16n8k16 chain over Didx (8 k-steps ascending from +0); the head sum is
//               the policy's default for a 32-term reduction with 8 accumulators: ONE segment of 32 heads on
//               8 interleaved lanes (lane l = heads l, l + 8, l + 16, l + 24, a chain from +0), the lanes
//               folded by the adjacent tree ((u0+u1)+(u2+u3))+((u4+u5)+(u6+u7)), then + 0.
//               (v1 of the recipe ran two 16-head segments; that program is gone.)
//   3. topk   : per query, the top index_topk/P complete visible pools by the composite total order
//               (score descending with -0 == +0 and NaN highest, then pool index ascending), radix
//               select over warp-private histograms (match_any, no atomics) + ordered compaction,
//               bitonic sort of the selected composite keys, expansion to token ids in fixed slots,
//               the incomplete causal tail in slots [topk, topk+P-1), -1 elsewhere.
#include <torch/extension.h>
#include <unordered_map>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include "common.cuh"

namespace glm_kpool {

constexpr int DI = 128;      // index_head_dim (GLM-5.3-Flash)
constexpr int HI = 32;       // index_n_heads
constexpr int PTILE = 64;    // pools per score tile (execution only: per-(query,pool) values do not depend on it)
constexpr int MAXP = 8;      // largest pool size the pool kernel unrolls for
constexpr int SORTN = 512;   // largest index_topk / P the top-k kernel serves (GLM: 2048 / 4 = 512)

// Paging (engine caches): token t of row b lives at cache row bt[b][t / page] * page + t % page; pooled key j at
// bt[b][j / (page / P)] * (page / P) + j % (page / P) (the pooled cache's page holds the token page's pools). Address
// translation only: the same values reach the same arithmetic, so paged == contiguous bit for bit.
struct Paging {
    const int* bt = nullptr;
    int64_t stride = 0;
    int page = 0;
    int64_t token_pitch = 0, pooled_pitch = 0;
};
__device__ __forceinline__ int64_t tok_row(const Paging& pg, int b, int Tk, int t) {
    return pg.bt ? static_cast<int64_t>(pg.bt[b * pg.stride + t / pg.page]) * pg.token_pitch + t % pg.page
                 : static_cast<int64_t>(b) * Tk + t;
}
__device__ __forceinline__ int64_t pool_row(const Paging& pg, int b, int NP, int P, int j) {
    if (!pg.bt) return static_cast<int64_t>(b) * NP + j;
    const int ppp = pg.page / P;
    return static_cast<int64_t>(pg.bt[b * pg.stride + j / ppp]) * pg.pooled_pitch + j % ppp;
}

// ------------------------------------------------------------------------------------------------
// 1. pool
// ------------------------------------------------------------------------------------------------
constexpr int POOL_THREADS = 128;
constexpr int POOLS_PER_BLOCK = POOL_THREADS / (DI / 8);   // 8

__global__ void __launch_bounds__(POOL_THREADS) pool_kernel(const __nv_bfloat16* __restrict__ k,
                                                            const __nv_bfloat16* __restrict__ gate,
                                                            const float* __restrict__ ape,
                                                            const int* __restrict__ first, const int* __restrict__ count,
                                                            const int* __restrict__ pool_from,
                                                            __nv_bfloat16* __restrict__ pk, int Tk, int P, int NP,
                                                            Paging pg) {
    const int b = blockIdx.y;
    const int lane_pool = blockIdx.x * POOLS_PER_BLOCK + threadIdx.x / (DI / 8);
    const int d0 = (threadIdx.x % (DI / 8)) * 8;
    const int npool = count[b] / P;
    // Only execution ownership changes: each complete pool retains exactly
    // the same scalar arithmetic and unique destination. Device metadata
    // bounds incremental work without a host read or context-size grid.
    const int begin = pool_from == nullptr ? 0 : max(0, pool_from[b]);
    for (int j = begin + lane_pool; j < npool; j += gridDim.x * POOLS_PER_BLOCK) {
    const int t0 = first[b] + j * P;
    float l[MAXP][8];
    float m[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) m[c] = -INFINITY;
#pragma unroll
    for (int sl = 0; sl < MAXP; ++sl) {
        if (sl < P) {
            const uint4 g4 = *reinterpret_cast<const uint4*>(gate + tok_row(pg, b, Tk, t0 + sl) * DI + d0);
            const uint16_t* gh = reinterpret_cast<const uint16_t*>(&g4);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                l[sl][c] = bf16_to_f(gh[c]) + ape[sl * DI + d0 + c];
                m[c] = fmaxf(m[c], l[sl][c]);
            }
        }
    }
    float sum[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) sum[c] = 0.f;
#pragma unroll
    for (int sl = 0; sl < MAXP; ++sl) {
        if (sl < P) {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                l[sl][c] = expf(l[sl][c] - m[c]);
                sum[c] = sum[c] + l[sl][c];
            }
        }
    }
    float acc[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] = 0.f;
#pragma unroll
    for (int sl = 0; sl < MAXP; ++sl) {
        if (sl < P) {
            const uint4 k4 = *reinterpret_cast<const uint4*>(k + tok_row(pg, b, Tk, t0 + sl) * DI + d0);
            const uint16_t* kh = reinterpret_cast<const uint16_t*>(&k4);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float p = bf16_round(l[sl][c] / sum[c]);              // probability -> key dtype
                acc[c] = acc[c] + bf16_round(p * bf16_to_f(kh[c]));        // bf16 product, fp32 left fold
            }
        }
    }
    uint4 o4;
    o4.x = pack_bf16(acc[0], acc[1]);
    o4.y = pack_bf16(acc[2], acc[3]);
    o4.z = pack_bf16(acc[4], acc[5]);
    o4.w = pack_bf16(acc[6], acc[7]);
    *reinterpret_cast<uint4*>(pk + pool_row(pg, b, NP, P, j) * DI + d0) = o4;
    }
}

// ------------------------------------------------------------------------------------------------
// 2. score
// ------------------------------------------------------------------------------------------------
template <int QPC, int G>
struct ScoreCfg {
    static constexpr int NWARPS = QPC * G;                     // warp = (query, pool group), all 32 heads
    static constexpr int NTHREADS = NWARPS * 32;
    static constexpr int TILE_BYTES = PTILE * DI * 2;          // 16 KB
    static constexpr int SMEM = 2 * G * TILE_BYTES;
};

// kvlen (optional, device int32 [B]): the row's key count in place of the host Tk (CUDA-graph decode over a capacity
// buffer); the same position arithmetic, so kvlen[b] == Tk gives the same bits.
__device__ __forceinline__ void query_extent(int b, int i, int Tq, int Tk, int P, const int* first,
                                             const int* count, int& pos, int& f, int& nc, bool& valid,
                                             const int* kvlen = nullptr) {
    f = first[b];
    const int c = count[b];
    pos = (kvlen ? kvlen[b] : Tk) - Tq + i;
    valid = i < Tq && c > 0 && pos >= f && pos < f + c;
    nc = valid ? (pos - f + 1) / P : 0;
}

// One warp owns one query and all 32 heads as two m-tiles (heads 0..15, 16..31) sharing every pooled
// key fragment. Per (query, pool): v_h = (fp32(w_h) * Hscale) * relu(dot_h * Dscale); the head sum is one
// 32-head segment on 8 interleaved lanes (see the file header).
__device__ __forceinline__ float score_w(float v) { return v; }
__device__ __forceinline__ float score_w(__nv_bfloat16 v) { return __bfloat162float(v); }   // exact widening

template <int QPC, int G, typename WT = float>
__global__ void __launch_bounds__(ScoreCfg<QPC, G>::NTHREADS)
score_kernel(const __nv_bfloat16* __restrict__ q, const WT* __restrict__ w,
             const __nv_bfloat16* __restrict__ pk, const int* __restrict__ first,
             const int* __restrict__ count, float* __restrict__ scores, int Tq, int Tk, int P, int NP,
             float dscale, float hscale, const int* __restrict__ kvlen, Paging pg) {
    using C = ScoreCfg<QPC, G>;
    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int lr = lane >> 2, lc = lane & 3;
    const int b = blockIdx.y, i0 = blockIdx.x * QPC;
    const int g = warp % G, qi = warp / G;

    int pos, f, nc;
    bool valid;
    query_extent(b, i0 + qi, Tq, Tk, P, first, count, pos, f, nc, valid, kvlen);
    int ncmax = 0;
    for (int u = 0; u < QPC; ++u) {
        int pu, fu, ncu;
        bool vu;
        query_extent(b, i0 + u, Tq, Tk, P, first, count, pu, fu, ncu, vu, kvlen);
        ncmax = max(ncmax, ncu);
    }
    const int ntiles = (ncmax + PTILE - 1) / PTILE;
    const int rounds = (ntiles + G - 1) / G;
    const int npool = count[b] / P;
    if (rounds == 0) return;

    uint32_t qa[2][DI / 16][4];
    float wv[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
    if (valid) {
        const int64_t qrow = (static_cast<int64_t>(b) * Tq + i0 + qi) * HI;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const __nv_bfloat16* q0 = q + (qrow + mt * 16 + lr) * DI;
            const __nv_bfloat16* q1 = q0 + 8 * DI;
#pragma unroll
            for (int ks = 0; ks < DI / 16; ++ks) {
                const int c = ks * 16 + 2 * lc;
                qa[mt][ks][0] = *reinterpret_cast<const uint32_t*>(q0 + c);
                qa[mt][ks][1] = *reinterpret_cast<const uint32_t*>(q1 + c);
                qa[mt][ks][2] = *reinterpret_cast<const uint32_t*>(q0 + c + 8);
                qa[mt][ks][3] = *reinterpret_cast<const uint32_t*>(q1 + c + 8);
            }
            wv[mt][0] = score_w(w[qrow + mt * 16 + lr]) * hscale;
            wv[mt][1] = score_w(w[qrow + mt * 16 + lr + 8]) * hscale;
        }
    }

    auto load_round = [&](int r, int stage) {
        for (int c = tid; c < G * PTILE * (DI / 8); c += C::NTHREADS) {
            const int gg = c / (PTILE * (DI / 8));
            const int rem = c % (PTILE * (DI / 8));
            const int row = rem / (DI / 8), ch = rem % (DI / 8);
            const int pool = (r * G + gg) * PTILE + row;
            if (pool < npool) {
                const uint32_t dst = smem_u32(smem + (stage * G + gg) * C::TILE_BYTES) + swz<DI / 8>(row, ch);
                cp_async16(dst, pk + pool_row(pg, b, NP, P, pool) * DI + ch * 8);
            }
        }
        cp_async_commit();
    };

    float* out = scores + (static_cast<int64_t>(b) * Tq + i0 + qi) * NP;
    load_round(0, 0);
    for (int r = 0; r < rounds; ++r) {
        const int stage = r & 1;
        if (r + 1 < rounds) {
            load_round(r + 1, stage ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        const int tile = r * G + g;
        if (valid && tile * PTILE < nc) {
            const uint32_t base = smem_u32(smem + (stage * G + g) * C::TILE_BYTES);
#pragma unroll
            for (int half = 0; half < 2; ++half) {     // 32 pools at a time keeps 2 x 16 accumulators live
                float s[2][4][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int n = 0; n < 4; ++n) s[mt][n][0] = s[mt][n][1] = s[mt][n][2] = s[mt][n][3] = 0.f;
#pragma unroll
                for (int ks = 0; ks < DI / 16; ++ks) {
#pragma unroll
                    for (int np = 0; np < 2; ++np) {
                        uint32_t b0, b1, b2, b3;
                        const int row = half * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                        const int ch = ks * 2 + ((lane >> 3) & 1);
                        ldsm_x4(base + swz<DI / 8>(row, ch), b0, b1, b2, b3);
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            mma16816(s[mt][2 * np], qa[mt][ks][0], qa[mt][ks][1], qa[mt][ks][2], qa[mt][ks][3], b0, b1);
                            mma16816(s[mt][2 * np + 1], qa[mt][ks][0], qa[mt][ks][1], qa[mt][ks][2], qa[mt][ks][3], b2,
                                     b3);
                        }
                    }
                }
                float tot[4][2];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        // One segment of 32 heads, 8 lanes: this thread's fragment rows are heads lr, lr + 8 (m-tile 0)
                        // and 16 + lr, 24 + lr (m-tile 1) = lane lr's four terms in ascending order; the lane is a
                        // chain from +0. Then the adjacent tree over the 8 lanes (lr bit 0, 1, 2 = lane xor 4, 8, 16).
                        float u = 0.f;
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            float r0 = s[mt][n][e] * dscale, r1 = s[mt][n][2 + e] * dscale;
                            r0 = (r0 < 0.f) ? 0.f : r0;                       // relu keeps NaN (torch)
                            r1 = (r1 < 0.f) ? 0.f : r1;
                            u = u + (wv[mt][0] * r0);
                            u = u + (wv[mt][1] * r1);
                        }
                        u = u + __shfl_xor_sync(0xffffffffu, u, 4);
                        u = u + __shfl_xor_sync(0xffffffffu, u, 8);
                        u = u + __shfl_xor_sync(0xffffffffu, u, 16);
                        tot[n][e] = u + 0.f;                                  // -0 -> +0
                    }
                }
                // lane (lr, lc): lr < 4 writes n-tile lr's two pools (every lane holds the column sums)
                if (lr < 4) {
                    float v0 = 0.f, v1 = 0.f;
#pragma unroll
                    for (int n = 0; n < 4; ++n)
                        if (n == lr) {
                            v0 = tot[n][0];
                            v1 = tot[n][1];
                        }
                    const int p0 = tile * PTILE + half * 32 + lr * 8 + 2 * lc;
                    if (p0 < nc) out[p0] = v0;
                    if (p0 + 1 < nc) out[p0 + 1] = v1;
                }
            }
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------------
// 3. top-k + table
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t mono_key(float x) {
    const uint32_t u = __float_as_uint(x + 0.f);    // -0 -> +0: the two zeros tie
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0xffffffffu;   // NaN ranks highest (torch.topk)
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ uint64_t compose(uint32_t key, int j) {
    return (static_cast<uint64_t>(key) << 32) | static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(j));
}

constexpr int TK_THREADS = 512;
constexpr int TK_WARPS = TK_THREADS / 32;

// STAGE: the row's monotone keys are staged once in dynamic shared memory (rows up to TK_STAGE_MAX
// pools), else every radix / compaction pass re-reads the scores from global memory. Same keys, same
// passes: execution only.
constexpr int TK_STAGE_MAX = 12288;
template <bool STAGE>
__global__ void __launch_bounds__(TK_THREADS)
topk_kernel(const float* __restrict__ scores, const int* __restrict__ first, const int* __restrict__ count,
            int* __restrict__ table, int Tq, int Tk, int P, int NP, int topk, int* __restrict__ lists, int64_t lstride,
            int KCAP, const int* __restrict__ kvlen, Paging pg) {
    __shared__ int whist[TK_WARPS][256];
    __shared__ int hist[256];
    __shared__ uint64_t skey[SORTN];
    __shared__ int wcnt[2][TK_WARPS];
    __shared__ int sel_bin, sel_above;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int64_t row = blockIdx.x;
    const int b = static_cast<int>(row / Tq), i = static_cast<int>(row % Tq);
    const int S = topk + P - 1;
    int* out = table + row * S;
    int pos, f, nc;
    bool valid;
    query_extent(b, i, Tq, Tk, P, first, count, pos, f, nc, valid, kvlen);
    // ABS lists (optional): the row's members ascending as global latent rows b * lstride + position, -1
    // padded to KCAP == absorb.cu canon(table, b * lstride, first, >= pos + 1): the selected pools in
    // ascending pool index (the compaction below runs in index order), each expanded to its P positions,
    // then the tail (the newest positions, above every complete pool).
    int* lout = lists ? lists + row * KCAP : nullptr;
    const int lbase = static_cast<int>(b * lstride);
    // a list entry: the cache row of logical position pos (paged) or b * lstride + pos
    auto phys = [&](int pos) -> int {
        return pg.bt ? pg.bt[b * pg.stride + pos / pg.page] * pg.page + pos % pg.page : lbase + pos;
    };
    if (!valid) {
        for (int s = tid; s < S; s += TK_THREADS) out[s] = -1;
        if (lout)
            for (int s = tid; s < KCAP; s += TK_THREADS) lout[s] = -1;
        return;
    }
    const int kp = topk / P;
    const float* sc = scores + row * NP;
    const int selected = min(nc, kp);
    extern __shared__ uint32_t staged[];
    if (STAGE) {
        for (int j = tid; j < nc; j += TK_THREADS) staged[j] = mono_key(sc[j]);
        __syncthreads();
    }
    auto key_of = [&](int j) -> uint32_t { return STAGE ? staged[j] : mono_key(sc[j]); };
    if (nc <= kp) {
        for (int j = tid; j < SORTN; j += TK_THREADS) skey[j] = j < nc ? compose(key_of(j), j) : 0ull;
        if (lout)
            for (int s = tid; s < nc * P; s += TK_THREADS) lout[s] = phys(f + s);
    } else {
        uint32_t prefix = 0, pmask = 0;
        int remaining = kp;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int c = tid; c < TK_WARPS * 256; c += TK_THREADS) (&whist[0][0])[c] = 0;
            __syncthreads();
            for (int base = 0; base < nc; base += TK_THREADS) {
                const int j = base + tid;
                const uint32_t key = j < nc ? key_of(j) : 0u;
                const bool act = j < nc && (key & pmask) == prefix;
                const uint32_t bin = act ? ((key >> shift) & 255u) : 256u;
                const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                if (act && lane == __ffs(peers) - 1) whist[warp][bin] += __popc(peers);
            }
            __syncthreads();
            if (tid < 256) {
                int h = 0;
                for (int ww = 0; ww < TK_WARPS; ++ww) h += whist[ww][tid];
                hist[tid] = h;
            }
            __syncthreads();
            if (warp == 0) {
                // order index o = 255 - bin (o = 0 is the highest bin); lane owns o in [8 lane, 8 lane + 8)
                int v[8], loc = 0;
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    v[kk] = hist[255 - (8 * lane + kk)];
                    loc += v[kk];
                }
                int incl = loc;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int y = __shfl_up_sync(0xffffffffu, incl, off);
                    if (lane >= off) incl += y;
                }
                int cum = incl - loc;
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    if (cum < remaining && remaining <= cum + v[kk]) {
                        sel_bin = 255 - (8 * lane + kk);
                        sel_above = cum;
                    }
                    cum += v[kk];
                }
            }
            __syncthreads();
            prefix |= static_cast<uint32_t>(sel_bin) << shift;
            pmask |= 255u << shift;
            remaining -= sel_above;
            __syncthreads();
        }
        const uint32_t tau = prefix;
        const int r_eq = remaining, c_gt = kp - remaining;
        int gt_base = 0, eq_base = 0, sel_base = 0;
        const uint32_t lt = (1u << lane) - 1u;
        for (int base = 0; base < nc; base += TK_THREADS) {
            const int j = base + tid;
            const uint32_t key = j < nc ? key_of(j) : 0u;
            const bool gt = j < nc && key > tau, eq = j < nc && key == tau;
            const uint32_t bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) {
                wcnt[0][warp] = __popc(bg);
                wcnt[1][warp] = __popc(be);
            }
            __syncthreads();
            int og = 0, oe = 0, tg = 0, te = 0, os = 0, ts = 0;
            for (int ww = 0; ww < TK_WARPS; ++ww) {
                const int g = wcnt[0][ww], e = wcnt[1][ww];
                const int es = min(max(r_eq - (eq_base + te), 0), e);     // this warp's selected ties
                if (ww < warp) {
                    og += g;
                    oe += e;
                    os += g + es;
                }
                tg += g;
                te += e;
                ts += g + es;
            }
            if (gt) skey[gt_base + og + __popc(bg & lt)] = compose(key, j);
            bool sel = gt;
            if (eq) {
                const int rank = eq_base + oe + __popc(be & lt);
                if (rank < r_eq) skey[c_gt + rank] = compose(key, j);
                sel = rank < r_eq;
            }
            if (lout) {
                const uint32_t bs = __ballot_sync(0xffffffffu, sel);
                if (sel) {
                    const int asc = sel_base + os + __popc(bs & lt);
                    for (int o = 0; o < P; ++o) lout[asc * P + o] = phys(f + j * P + o);
                }
            }
            gt_base += tg;
            eq_base += te;
            sel_base += ts;
            __syncthreads();
        }
        for (int j = kp + tid; j < SORTN; j += TK_THREADS) skey[j] = 0ull;
    }
    __syncthreads();
    // bitonic sort, descending composite key (score desc, pool index asc)
    for (int kk = 2; kk <= SORTN; kk <<= 1) {
        for (int jj = kk >> 1; jj > 0; jj >>= 1) {
            for (int t = tid; t < SORTN; t += TK_THREADS) {
                const int ixj = t ^ jj;
                if (ixj > t) {
                    const uint64_t a = skey[t], c = skey[ixj];
                    const bool swap = ((t & kk) == 0) ? (a < c) : (a > c);
                    if (swap) {
                        skey[t] = c;
                        skey[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int s = tid; s < kp * P; s += TK_THREADS) {
        const int rank = s / P, o = s % P;
        int v = -1;
        if (rank < selected) {
            const int j = static_cast<int>(0xffffffffu - static_cast<uint32_t>(skey[rank] & 0xffffffffull));
            v = f + j * P + o;
        }
        out[s] = v;
    }
    if (tid < P - 1) {
        const int nvis = pos - f + 1, ntail = nvis % P;
        out[kp * P + tid] = tid < ntail ? f + nc * P + tid : -1;
    }
    if (lout) {
        const int n0 = selected * P, ntail = (pos - f + 1) % P;
        for (int s = n0 + tid; s < KCAP; s += TK_THREADS)
            lout[s] = s - n0 < ntail ? phys(f + nc * P + (s - n0)) : -1;
    }
}

// ------------------------------------------------------------------------------------------------
// host
// ------------------------------------------------------------------------------------------------
static void check_cuda(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

// Compact rows within each page; BLHNC may interleave other layer views between pages.
static int64_t pool_page_pitch(const torch::Tensor& t, int64_t rows) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16 && t.dim() == 3 &&
                t.size(1) == rows && t.size(2) == DI && t.stride(2) == 1 && t.stride(1) == DI &&
                t.stride(0) >= rows * DI && t.stride(0) % DI == 0,
                "sparse cache needs compact BF16 page rows and a whole-row block pitch");
    return t.stride(0) / DI;
}

static Paging make_paging(const c10::optional<torch::Tensor>& bt, int64_t page, int64_t P, int64_t rows) {
    Paging pg;
    if (!bt) return pg;
    TORCH_CHECK(bt->is_cuda() && bt->scalar_type() == torch::kInt32 && bt->dim() == 2 && bt->stride(1) == 1 && bt->size(0) == rows,
                "block_table: device int32 [rows, max_blocks]");
    TORCH_CHECK(page > 0 && page % P == 0, "page must be a positive multiple of the pool size");
    pg.bt = bt->data_ptr<int>();
    pg.stride = bt->stride(0);
    pg.page = int(page);
    pg.token_pitch = page;
    pg.pooled_pitch = page / P;
    return pg;
}

// When every pool fits, ABS visits each visible token in ascending *logical* position, after
// which page translation gives the stored row. The score-ordered public top-k table remains separate.
__global__ void causal_members_kernel(const int* positions, Paging pg, int width, int bound, int* members) {
    const int tiles = (width + blockDim.x - 1) / blockDim.x;
    const int row = blockIdx.x / tiles;
    const int slot = (blockIdx.x % tiles) * blockDim.x + threadIdx.x;
    if (slot < width) {
        const int phys = slot <= positions[row] && slot < bound ? int(tok_row(pg, row, bound, slot)) : -1;
        members[int64_t(row) * width + slot] = phys;
    }
}

// ``token_pitch``: latent rows between consecutive physical blocks (page for compact pages, more when other layers'
// pages interleave). The members are then the stored rows the absorbed leaf reads.
torch::Tensor causal_members(torch::Tensor positions, torch::Tensor block_table, int64_t page,
                             int64_t topk, int64_t width, int64_t token_pitch) {
    TORCH_CHECK(positions.dim() == 1 && positions.is_cuda() && positions.is_contiguous() &&
                positions.scalar_type() == torch::kInt32 && positions.device() == block_table.device(),
                "positions: contiguous device int32 [rows], on the page-table device");
    const int64_t rows = positions.numel();
    c10::cuda::CUDAGuard guard(positions.device());
    Paging pg = make_paging(block_table, page, 1, rows);
    TORCH_CHECK(token_pitch == -1 || token_pitch >= page, "causal members: a block pitch of at least one page");
    if (token_pitch != -1) pg.token_pitch = token_pitch;
    const int64_t bound = block_table.size(1) * page;
    TORCH_CHECK(bound > 0 && bound <= topk && width >= topk && width <= INT_MAX && rows * ((width + 255) / 256) <= INT_MAX,
                "causal ABS members require one page through topk tokens of capacity and a full output row");
    auto result = torch::empty({rows, width}, positions.options());
    if (rows) {
        const int grid = int(rows * ((width + 255) / 256));
        causal_members_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            positions.data_ptr<int>(), pg, int(width), int(bound), result.data_ptr<int>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return result;
}

// Occupancy is execution-only metadata. Cache it on the warmup thread, before
// capture; never query the driver for an uncached device during graph capture.
static int pool_resident_grid(int device) {
    static thread_local std::unordered_map<int, int> cache;
    const auto found = cache.find(device);
    if (found != cache.end()) return found->second;
    cudaStreamCaptureStatus status;
    C10_CUDA_CHECK(cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(), &status));
    TORCH_CHECK(status == cudaStreamCaptureStatusNone,
                "pool occupancy must be initialized by eager warmup before capture");
    int active = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, pool_kernel, POOL_THREADS, 0));
    const int sms = at::cuda::getDeviceProperties(device)->multiProcessorCount;
    TORCH_CHECK(active > 0 && sms > 0, "invalid pool kernel occupancy");
    const int resident = active * sms;
    cache.emplace(device, resident);
    return resident;
}

static void launch_pool(const torch::Tensor& k, const torch::Tensor& gate, const torch::Tensor& ape,
                        const torch::Tensor& first, const torch::Tensor& count, const int* pool_from, torch::Tensor& pk,
                        int64_t P, Paging pg = Paging{}, int B_paged = 0, int Tk_paged = 0) {
    if (!pg.bt) {
        check_cuda(k, "k");
        check_cuda(gate, "gate");
    }
    check_cuda(ape, "ape");
    TORCH_CHECK(k.scalar_type() == torch::kBFloat16 && gate.scalar_type() == torch::kBFloat16,
                "pool: K and gate must be bf16 (the key dtype the probabilities are cast to)");
    TORCH_CHECK(ape.scalar_type() == torch::kFloat32, "pool: position bias is passed as fp32 (exact upcast)");
    TORCH_CHECK(k.dim() == 3 && k.size(2) == DI && gate.sizes() == k.sizes(), "pool: K/gate must be [B,T,128]");
    TORCH_CHECK(P >= 1 && P <= MAXP && ape.size(0) == P && ape.size(1) == DI, "pool: ape must be [P,128], P<=8");
    const bool paged = pg.bt != nullptr;
    const int B = paged ? B_paged : k.size(0), Tk = paged ? Tk_paged : k.size(1), NP = paged ? Tk_paged / P : pk.size(1);
    if (paged) {   // caches: k / gate [blocks, page, 128], pooled [blocks, page / P, 128]
        pg.token_pitch = pool_page_pitch(k, pg.page);
        pg.pooled_pitch = pool_page_pitch(pk, pg.page / P);
        TORCH_CHECK(pool_page_pitch(gate, pg.page) == pg.token_pitch && pk.size(0) == k.size(0),
                    "K and gate must share a page pitch and a block table with the pool");
    } else {
        TORCH_CHECK(pk.dim() == 3 && pk.size(0) == B && NP >= Tk / P && pk.size(2) == DI && pk.is_contiguous() &&
                    pk.scalar_type() == torch::kBFloat16, "pooled keys: bf16 [B, >= Tk/P, 128]");
    }
    if (Tk / P > 0 && B > 0) {
        const int full_grid = (Tk / P + POOLS_PER_BLOCK - 1) / POOLS_PER_BLOCK;
        const int grid = pool_from == nullptr ? full_grid
            : std::min(full_grid, (pool_resident_grid(k.get_device()) + B - 1) / B);
        pool_kernel<<<dim3(grid, B), POOL_THREADS, 0,
                      at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
            ape.data_ptr<float>(), first.data_ptr<int>(), count.data_ptr<int>(), pool_from,
            reinterpret_cast<__nv_bfloat16*>(pk.data_ptr()), Tk, int(P), NP, pg);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

torch::Tensor pool(torch::Tensor k, torch::Tensor gate, torch::Tensor ape, torch::Tensor first,
                   torch::Tensor count, int64_t P) {
    c10::cuda::CUDAGuard guard(k.device());
    auto pk = torch::empty({k.size(0), std::max<int64_t>(k.size(1) / P, 1), DI}, k.options());
    launch_pool(k, gate, ape, first, count, nullptr, pk, P);
    return pk;
}

// Incremental pooled-key cache: compute pools [pool_from[b], count[b] / P) into `pk` in place; every
// pool is the same per-pool program as `pool`, so incremental == full bit for bit.
void pool_update(torch::Tensor pk, torch::Tensor k, torch::Tensor gate, torch::Tensor ape, torch::Tensor first,
                 torch::Tensor count, torch::Tensor pool_from, int64_t P) {
    c10::cuda::CUDAGuard guard(k.device());
    TORCH_CHECK(pool_from.scalar_type() == torch::kInt32 && pool_from.is_contiguous() && pool_from.numel() == k.size(0));
    launch_pool(k, gate, ape, first, count, pool_from.data_ptr<int>(), pk, P);
}

// Paged pooled-key cache: compute pools [pool_from[r], count[r] / P) of row r (its block-table row) from the paged
// token caches into the paged pooled cache; the same per-pool program (paged == contiguous, test-forced).
void pool_paged(torch::Tensor pk, torch::Tensor k, torch::Tensor gate, torch::Tensor ape, torch::Tensor first,
                torch::Tensor count, torch::Tensor pool_from, int64_t P, torch::Tensor block_table, int64_t page) {
    c10::cuda::CUDAGuard guard(k.device());
    const int rows = block_table.size(0);
    TORCH_CHECK(pool_from.scalar_type() == torch::kInt32 && pool_from.is_contiguous() && pool_from.numel() == rows);
    Paging pg = make_paging(block_table, page, P, rows);
    launch_pool(k, gate, ape, first, count, pool_from.data_ptr<int>(), pk, P, pg, rows, int(block_table.size(1) * page));
}

template <int QPC, int G>
static void launch_score(const torch::Tensor& q, const torch::Tensor& w, const torch::Tensor& pk,
                         const torch::Tensor& first, const torch::Tensor& count, torch::Tensor& scores,
                         int Tk, int P, double dscale, double hscale, const int* kvlen = nullptr,
                         Paging pg = Paging{}, int NP_paged = 0) {
    using C = ScoreCfg<QPC, G>;
    const int B = q.size(0), Tq = q.size(1), NP = pg.bt ? NP_paged : pk.size(1);
    dim3 grid((Tq + QPC - 1) / QPC, B);
    if (w.scalar_type() == torch::kBFloat16) {   // bf16 index weights read directly (exact widening in-kernel)
        auto kern = score_kernel<QPC, G, __nv_bfloat16>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
        kern<<<grid, C::NTHREADS, C::SMEM, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(pk.data_ptr()), first.data_ptr<int>(), count.data_ptr<int>(),
            scores.data_ptr<float>(), Tq, Tk, P, NP, float(dscale), float(hscale), kvlen, pg);
    } else {
        auto kern = score_kernel<QPC, G>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
        kern<<<grid, C::NTHREADS, C::SMEM, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), w.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(pk.data_ptr()), first.data_ptr<int>(), count.data_ptr<int>(),
            scores.data_ptr<float>(), Tq, Tk, P, NP, float(dscale), float(hscale), kvlen, pg);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static const int* kvlen_ptr(const c10::optional<torch::Tensor>& kv_len, int64_t B) {
    if (!kv_len) return nullptr;
    TORCH_CHECK(kv_len->is_cuda() && kv_len->scalar_type() == torch::kInt32 && kv_len->is_contiguous() && kv_len->numel() == B,
                "kv_len: device int32 [B]");
    return kv_len->data_ptr<int>();
}

torch::Tensor score(torch::Tensor q, torch::Tensor w, torch::Tensor pk, torch::Tensor first, torch::Tensor count,
                    int64_t Tk, int64_t P, double dscale, double hscale, const c10::optional<torch::Tensor>& kv_len,
                    const c10::optional<torch::Tensor>& block_table, int64_t page) {
    check_cuda(q, "q");
    check_cuda(w, "weights");
    if (!block_table) check_cuda(pk, "pooled keys");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && q.dim() == 4 && q.size(2) == HI && q.size(3) == DI,
                "score: Q must be bf16 [B,Tq,32,128]");
    TORCH_CHECK((w.scalar_type() == torch::kFloat32 || w.scalar_type() == torch::kBFloat16) && w.dim() == 3 &&
                    w.size(2) == HI && w.is_contiguous(), "score: weights fp32 or bf16 [B,Tq,32], contiguous");
    c10::cuda::CUDAGuard guard(q.device());
    const int B = q.size(0), Tq = q.size(1);
    Paging pg = make_paging(block_table, page, P, B);
    if (pg.bt) {
        pg.pooled_pitch = pool_page_pitch(pk, page / P);
    }
    const int NP = pg.bt ? int(block_table->size(1) * page / P) : int(pk.size(1));
    auto scores = torch::empty({B, Tq, NP}, q.options().dtype(torch::kFloat32));
    if (B == 0 || Tq == 0) return scores;
    const int* kl = kvlen_ptr(kv_len, B);
    if (Tq >= 8)
        launch_score<8, 1>(q, w, pk, first, count, scores, int(Tk), int(P), dscale, hscale, kl, pg, NP);
    else
        launch_score<1, 4>(q, w, pk, first, count, scores, int(Tk), int(P), dscale, hscale, kl, pg, NP);
    return scores;
}

torch::Tensor score_cfg(torch::Tensor q, torch::Tensor w, torch::Tensor pk, torch::Tensor first,
                        torch::Tensor count, int64_t Tk, int64_t P, double dscale, double hscale, int64_t cfg) {
    // Execution override for the relations: every configuration must give identical bits.
    const int B = q.size(0), Tq = q.size(1), NP = pk.size(1);
    c10::cuda::CUDAGuard guard(q.device());
    auto scores = torch::empty({B, Tq, NP}, q.options().dtype(torch::kFloat32));
    if (B == 0 || Tq == 0) return scores;
    switch (cfg) {
        case 0: launch_score<8, 1>(q, w, pk, first, count, scores, int(Tk), int(P), dscale, hscale); break;
        case 1: launch_score<1, 4>(q, w, pk, first, count, scores, int(Tk), int(P), dscale, hscale); break;
        case 2: launch_score<2, 2>(q, w, pk, first, count, scores, int(Tk), int(P), dscale, hscale); break;
        case 3: launch_score<16, 1>(q, w, pk, first, count, scores, int(Tk), int(P), dscale, hscale); break;
        default: TORCH_CHECK(false, "unknown score configuration");
    }
    return scores;
}

// lists (optional, int32 [B, Tq, KCAP]): also emit the ABS program's canonical lists (see topk_kernel).
torch::Tensor topk_table(torch::Tensor scores, torch::Tensor first, torch::Tensor count, int64_t Tk, int64_t P,
                         int64_t topk, const c10::optional<torch::Tensor>& lists, int64_t lstride,
                         const c10::optional<torch::Tensor>& kv_len, const c10::optional<torch::Tensor>& block_table,
                         int64_t page) {
    check_cuda(scores, "scores");
    TORCH_CHECK(topk > 0 && topk % P == 0 && topk / P <= SORTN, "topk must be a positive multiple of P with topk/P <= 512");
    c10::cuda::CUDAGuard guard(scores.device());
    const int B = scores.size(0), Tq = scores.size(1), NP = scores.size(2);
    auto table = torch::empty({B, Tq, topk + P - 1}, scores.options().dtype(torch::kInt32));
    int* lp = nullptr;
    int kcap = 0;
    if (lists) {
        TORCH_CHECK(lists->is_cuda() && lists->scalar_type() == torch::kInt32 && lists->is_contiguous() && lists->dim() == 3 &&
                    lists->size(0) == B && lists->size(1) == Tq && lists->size(2) >= topk + P - 1, "lists: int32 [B, Tq, KCAP]");
        TORCH_CHECK(int64_t(B) * lstride < (int64_t(1) << 31), "latent rows must fit int32");
        lp = lists->data_ptr<int>();
        kcap = lists->size(2);
    }
    if (B * Tq == 0) return table;
    // block_table (lists only): one row per request b; list entries are then paged cache rows
    Paging pg = make_paging(block_table, page, P, B);
    if (pg.bt) {
        TORCH_CHECK(lp != nullptr, "block_table translates the ABS lists: pass lists");
    }
    if (NP <= TK_STAGE_MAX) {
        const int smem = NP * 4;   // + ~22 KB static: always raise the opt-in limit to the dynamic size
        C10_CUDA_CHECK(cudaFuncSetAttribute(topk_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        topk_kernel<true><<<B * Tq, TK_THREADS, smem, at::cuda::getCurrentCUDAStream()>>>(
            scores.data_ptr<float>(), first.data_ptr<int>(), count.data_ptr<int>(), table.data_ptr<int>(), Tq,
            int(Tk), int(P), NP, int(topk), lp, lstride, kcap, kvlen_ptr(kv_len, B), pg);
    } else {
        topk_kernel<false><<<B * Tq, TK_THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
            scores.data_ptr<float>(), first.data_ptr<int>(), count.data_ptr<int>(), table.data_ptr<int>(), Tq,
            int(Tk), int(P), NP, int(topk), lp, lstride, kcap, kvlen_ptr(kv_len, B), pg);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return table;
}

}  // namespace glm_kpool

namespace glm_kpool {

// ---- decode cache append: the per-token copies of one step in one launch (pure copies) ---------------------------
// Block t copies token t's latent (LAT bf16), indexer key and gate (DI bf16 each) to cache row rows[t].
__global__ void __launch_bounds__(128) write_rows_kernel(const int64_t* __restrict__ rows, const uint4* __restrict__ lat,
                                                         const uint4* __restrict__ k, const uint4* __restrict__ gate,
                                                         uint4* __restrict__ c_lat, uint4* __restrict__ c_k,
                                                         uint4* __restrict__ c_gate, int lat_v, int di_v) {
    const int64_t t = blockIdx.x, r = rows[t];
    for (int i = threadIdx.x; i < lat_v; i += blockDim.x) c_lat[r * lat_v + i] = lat[t * lat_v + i];
    for (int i = threadIdx.x; i < di_v; i += blockDim.x) {
        c_k[r * di_v + i] = k[t * di_v + i];
        c_gate[r * di_v + i] = gate[t * di_v + i];
    }
}

// The same per-token copies addressed through the block table: token t goes to offset positions[t] % page of
// block bt[t][positions[t] / page] in each of the three caches, whose blocks may sit at any whole-row pitch.
template <typename Pos>
__global__ void __launch_bounds__(128) write_paged_kernel(const int* __restrict__ bt, int64_t bt_stride,
                                                          const Pos* __restrict__ positions, int page,
                                                          const uint4* __restrict__ lat, const uint4* __restrict__ k,
                                                          const uint4* __restrict__ gate, uint4* __restrict__ c_lat,
                                                          uint4* __restrict__ c_k, uint4* __restrict__ c_gate,
                                                          int64_t lat_pitch, int64_t di_pitch, int lat_v, int di_v) {
    const int64_t t = blockIdx.x, pos = positions[t];
    const int64_t block = bt[t * bt_stride + pos / page], offset = pos % page;
    uint4* dl = c_lat + block * lat_pitch + offset * lat_v;
    uint4* dk = c_k + block * di_pitch + offset * di_v;
    uint4* dg = c_gate + block * di_pitch + offset * di_v;
    for (int i = threadIdx.x; i < lat_v; i += blockDim.x) dl[i] = lat[t * lat_v + i];
    for (int i = threadIdx.x; i < di_v; i += blockDim.x) {
        dk[i] = k[t * di_v + i];
        dg[i] = gate[t * di_v + i];
    }
}

void write_paged(torch::Tensor c_lat, torch::Tensor c_k, torch::Tensor c_gate, torch::Tensor block_table,
                 torch::Tensor positions, torch::Tensor lat, torch::Tensor k, torch::Tensor gate, int64_t page) {
    const int64_t T = positions.numel();
    TORCH_CHECK(positions.is_cuda() && positions.dim() == 1 && positions.is_contiguous() &&
                (positions.scalar_type() == torch::kInt32 || positions.scalar_type() == torch::kInt64),
                "write_paged: int32 or int64 device positions [T]");
    TORCH_CHECK(block_table.is_cuda() && block_table.scalar_type() == torch::kInt32 && block_table.dim() == 2 &&
                block_table.stride(1) == 1 && block_table.size(0) == T, "write_paged: device int32 block table [T, blocks]");
    for (auto* t : {&lat, &k, &gate})
        TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kBFloat16 && t->is_contiguous() && t->dim() == 2 &&
                    t->size(0) == T && t->size(1) % 8 == 0, "write_paged: contiguous bf16 token operands [T, width % 8 == 0]");
    for (auto* c : {&c_lat, &c_k, &c_gate})
        TORCH_CHECK(c->is_cuda() && c->scalar_type() == torch::kBFloat16 && c->dim() == 3 && c->size(1) == page &&
                    c->stride(2) == 1 && c->stride(1) == c->size(2) && c->stride(0) % 8 == 0 &&
                    reinterpret_cast<uintptr_t>(c->data_ptr()) % 16 == 0 && c->size(0) == c_lat.size(0),
                    "write_paged: bf16 caches [blocks, page, width] with compact pages and a 16-byte block pitch");
    TORCH_CHECK(lat.size(1) == c_lat.size(2) && k.size(1) == c_k.size(2) && gate.size(1) == c_gate.size(2) &&
                c_k.size(2) == c_gate.size(2) && c_k.stride(0) == c_gate.stride(0),
                "write_paged: token widths match the caches; key and gate share a block pitch");
    if (T == 0) return;
    c10::cuda::CUDAGuard guard(positions.device());
    auto launch = [&](auto* pos) {
        write_paged_kernel<<<unsigned(T), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            block_table.data_ptr<int>(), block_table.stride(0), pos, int(page),
            reinterpret_cast<const uint4*>(lat.data_ptr()), reinterpret_cast<const uint4*>(k.data_ptr()),
            reinterpret_cast<const uint4*>(gate.data_ptr()), reinterpret_cast<uint4*>(c_lat.data_ptr()),
            reinterpret_cast<uint4*>(c_k.data_ptr()), reinterpret_cast<uint4*>(c_gate.data_ptr()),
            c_lat.stride(0) / 8, c_k.stride(0) / 8, int(lat.size(1) / 8), int(k.size(1) / 8));
    };
    if (positions.scalar_type() == torch::kInt32) launch(positions.data_ptr<int>());
    else launch(positions.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void write_rows(torch::Tensor c_lat, torch::Tensor c_k, torch::Tensor c_gate, torch::Tensor rows, torch::Tensor lat,
                torch::Tensor k, torch::Tensor gate) {
    const int64_t T = rows.numel();
    TORCH_CHECK(rows.is_cuda() && rows.scalar_type() == torch::kInt64 && rows.is_contiguous(), "rows: int64 device vector");
    for (auto* t : {&lat, &k, &gate, &c_lat, &c_k, &c_gate})
        TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kBFloat16 && t->is_contiguous() && t->dim() == 2 &&
                        t->size(1) % 8 == 0, "write_rows: contiguous bf16 [rows, width % 8 == 0] operands");
    TORCH_CHECK(lat.size(0) == T && k.size(0) == T && gate.size(0) == T && lat.size(1) == c_lat.size(1) &&
                    k.size(1) == c_k.size(1) && gate.size(1) == c_gate.size(1) && k.size(1) == gate.size(1) &&
                    c_k.size(0) == c_lat.size(0) && c_gate.size(0) == c_lat.size(0),
                "write_rows: token operands [T, width] matching the caches' rows");
    if (T == 0) return;
    c10::cuda::CUDAGuard guard(rows.device());
    write_rows_kernel<<<unsigned(T), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        rows.data_ptr<int64_t>(), reinterpret_cast<const uint4*>(lat.data_ptr()), reinterpret_cast<const uint4*>(k.data_ptr()),
        reinterpret_cast<const uint4*>(gate.data_ptr()), reinterpret_cast<uint4*>(c_lat.data_ptr()),
        reinterpret_cast<uint4*>(c_k.data_ptr()), reinterpret_cast<uint4*>(c_gate.data_ptr()),
        int(lat.size(1) / 8), int(k.size(1) / 8));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace glm_kpool

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pool", &glm_kpool::pool);
    m.def("pool_update", &glm_kpool::pool_update);
    m.def("pool_paged", &glm_kpool::pool_paged);
    m.def("score", &glm_kpool::score);
    m.def("score_cfg", &glm_kpool::score_cfg);
    m.def("causal_members", &glm_kpool::causal_members, pybind11::arg("positions"), pybind11::arg("block_table"),
          pybind11::arg("page"), pybind11::arg("topk"), pybind11::arg("width"), pybind11::arg("token_pitch") = -1);
    m.def("topk_table", &glm_kpool::topk_table);
    m.def("write_rows", &glm_kpool::write_rows);
    m.def("write_paged", &glm_kpool::write_paged);
}
