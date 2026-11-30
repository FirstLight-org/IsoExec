// SPDX-License-Identifier: MIT
// glm_kpool_sm100: the tcgen05 schedule of head_gemm -- an EXECUTION variant (same bits as the mma.sync
// head_gemm_kernel; tests/test_absorbed_gpu.py forces both and requires identical bytes).
//
// Why the bits are the same: each output element is C = +0 (the TMEM accumulator is zero-filled, every
// UMMA accumulates) followed by the ascending K16 steps over k, and one tcgen05 kind::f16 K16 step equals
// one mma.sync m16n8k16 step bit for bit (tests/test_mma_facts_gpu.py); then one RN bf16 cast.
//
// Epilogue: eight warps (lane quadrant, column half) stage 32 x 32 bf16 chunks in SMEM (SW64) and TMA-store them.
// Schedule (free; the tile order never touches an element's chain): persistent CTAs (one per SM) walk
// tiles of one head x 128 rows x 256 output columns. K in 64-wide chunks through a 4-stage TMA ring
// (X chunk: 128 x 64 K-major SW128, rows >= R zero-filled by TMA; W chunk: KN -> 64 k-rows x 256 n
// MN-major, NK -> 256 n-rows x 64 k K-major; four 64 x 64 boxes). Warp 4: TMA, warp 5: UMMA (4 per chunk),
// warps 0-3: epilogue, with two TMEM accumulators (2 x 256 columns) so a tile's epilogue (load, cast,
// store, re-zero) overlaps the next tile's MMAs.
#pragma once

#include <cuda.h>
#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cutlass/arch/barrier.h>

namespace glm_kpool {
namespace hgtc {

using namespace cute;
using bfx = cutlass::bfloat16_t;
using Bar = cutlass::arch::ClusterBarrier;

constexpr int MR = 128, KC = 64;
constexpr int EPI_WARPS = 8, WP_TMA = 8, WP_MMA = 9, NT_P = 10 * 32;   // warps 0-7: epilogue (quadrant w % 4, column half w / 4)

// One instantiation per output-column tile NC (64 / 128 / 256): the tiling never touches an element's chain, so
// the host picks it per shape (wave balance) without changing a bit (tests force every NC).
template <int NC_>
struct HG {
    static constexpr int NC = NC_;
    static constexpr int NSP = NC == 256 ? 4 : (NC == 128 ? 6 : 8);   // TMA ring stages: 192 KB in every case
    using LayA = decltype(tile_to_shape(UMMA::Layout_K_SW128_Atom<bfx>{}, Shape<Int<MR>, Int<KC>>{}));
    using LayBK = decltype(tile_to_shape(UMMA::Layout_K_SW128_Atom<bfx>{}, Shape<Int<NC>, Int<KC>>{}));      // NK
    using LayBMb = decltype(tile_to_shape(UMMA::Layout_K_SW128_Atom<bfx>{}, Shape<Int<KC>, Int<NC>>{}));     // KN storage
    using LayBM = decltype(composition(LayBMb{}, make_layout(Shape<Int<NC>, Int<KC>>{}, GenRowMajor{})));
    using MmaK = decltype(make_tiled_mma(SM100_MMA_F16BF16_SS<bfx, bfx, float, MR, NC, UMMA::Major::K, UMMA::Major::K>{}));
    using MmaM = decltype(make_tiled_mma(SM100_MMA_F16BF16_SS<bfx, bfx, float, MR, NC, UMMA::Major::K, UMMA::Major::MN>{}));
    struct alignas(1024) SmemP {
        cute::array_aligned<bfx, NSP * MR * KC, 1024> x;
        cute::array_aligned<bfx, NSP * NC * KC, 1024> w;
        alignas(1024) uint8_t ystage[EPI_WARPS][2][32 * 64];   // per epilogue warp: two 32 x 32 bf16 chunks (SW64)
        uint64_t full[NSP], empty[NSP], acc_full[2], acc_empty[2];
        uint32_t tmem;
    };
    static constexpr int SMEM_BYTES = sizeof(SmemP) + 1024;
};

template <int R>
__device__ __forceinline__ uint32_t kmaj(int row, int c) {
    return static_cast<uint32_t>((c >> 3) * R * 128 + row * 128 + (((c & 7) ^ (row & 7)) << 4));
}

__device__ __forceinline__ void umma(uint32_t tmem_d, uint64_t da, uint64_t db, uint32_t idesc) {
    asm volatile(
        "{\n\t.reg .pred lead;\n\t"
        "elect.sync _|lead, -1;\n\t"
        "@lead tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, 1;\n\t}\n"
        :: "r"(tmem_d), "l"(da), "l"(db), "r"(idesc) : "memory");
}

struct Maps {
    CUtensorMap x;   // 3-D (k, head, row) bf16, box (64, 1, 128), SW128
    CUtensorMap w;   // 2-D (col, row) bf16, box (64, 64), SW128
    CUtensorMap y;   // 3-D (n, head, row) bf16, box (32, 1, 32), SW64 (the epilogue's TMA store)
};

__device__ __forceinline__ void expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma2(const CUtensorMap* map, uint64_t* bar, uint32_t dst, int c0, int c1) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
        ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void tma3(const CUtensorMap* map, uint64_t* bar, uint32_t dst, int c0, int c1, int c2) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
        ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void tmem_zero32(uint32_t taddr) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,"
        "%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1,%1};\n" :: "r"(taddr), "r"(0u) : "memory");
}

// Persistent: CTA c runs tiles c, c + gridDim.x, ... (tile = row tile fastest, then column tile, then head).
template <bool NK, int NC_T>
__global__ void __launch_bounds__(NT_P, 1) head_gemm_tc_kernel(const __grid_constant__ Maps maps, int hs, int roff,
                                                               __nv_bfloat16* __restrict__ Y, int64_t syr, int64_t syh,
                                                               int R, int K, int nrt, int nnt, int ntiles) {
    using C = HG<NC_T>;
    constexpr int NC = C::NC, NSP = C::NSP;
    using SmemP = typename C::SmemP;
    using LayA = typename C::LayA;
    using LayBK = typename C::LayBK;
    using LayBMb = typename C::LayBMb;
    using LayBM = typename C::LayBM;
    using MmaK = typename C::MmaK;
    using MmaM = typename C::MmaM;
    extern __shared__ uint8_t raw[];
    SmemP& s = *reinterpret_cast<SmemP*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~uintptr_t(1023));
    const int tid = threadIdx.x, warp = tid >> 5;
    const int nk = K / KC;
    if (tid == 0) {
        for (int i = 0; i < NSP; ++i) {
            Bar::init(&s.full[i], 1);
            Bar::init(&s.empty[i], 1);
        }
        for (int i = 0; i < 2; ++i) {
            Bar::init(&s.acc_full[i], 1);
            Bar::init(&s.acc_empty[i], EPI_WARPS * 32);
        }
        cutlass::arch::fence_barrier_init();
    }
    cute::TMEM::Allocator1Sm alloc;
    if (warp == 0) alloc.allocate(2 * NC, &s.tmem);
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tmem = s.tmem;
    const uint32_t xb = smem_u32(s.x.data()), wb = smem_u32(s.w.data());

    if (warp == WP_TMA) {
        if (cute::elect_one_sync()) {
            int c = 0;
            for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
                const int r0 = (t % nrt) * MR, n0 = ((t / nrt) % nnt) * NC, h = t / (nrt * nnt);
                for (int kt = 0; kt < nk; ++kt, ++c) {
                    const int st = c % NSP, k0 = kt * KC;
                    if (c >= NSP) Bar::wait(&s.empty[st], ((c / NSP) - 1) & 1);
                    expect_tx(&s.full[st], (MR + NC) * KC * 2);
                    const uint32_t xd = xb + st * (MR * KC * 2), wd = wb + st * (NC * KC * 2);
                    tma3(&maps.x, &s.full[st], xd, k0, h, r0);
#pragma unroll
                    for (int j = 0; j < NC / 64; ++j) {
                        if (NK)   // W[(h*hs + roff + n) * ld + k]: NC n-rows x 64 k, K-major, 64-row boxes
                            tma2(&maps.w, &s.full[st], wd + j * (64 * 128), k0, h * hs + roff + n0 + 64 * j);
                        else      // W[(h*hs + roff + k) * ld + n]: 64 k-rows x NC n, MN-major, one atom column per box
                            tma2(&maps.w, &s.full[st], wd + j * (64 * 128), n0 + 64 * j, h * hs + roff + k0);
                    }
                }
            }
        }
        __syncwarp();
    } else if (warp == WP_MMA) {
        uint64_t dA[NSP], dB[NSP];
        {
            MmaK mk;
            MmaM mm;
            auto tk = mk.get_slice(0);
            auto tm = mm.get_slice(0);
#pragma unroll
            for (int st = 0; st < NSP; ++st) {
                Tensor sa = make_tensor(make_smem_ptr(s.x.data() + st * MR * KC), LayA{});
                dA[st] = uint64_t(tk.partition_fragment_A(sa).data().desc_);
                if (NK) {
                    Tensor sb = make_tensor(make_smem_ptr(s.w.data() + st * NC * KC), LayBK{});
                    dB[st] = uint64_t(tk.partition_fragment_B(sb).data().desc_);
                } else {
                    Tensor sbb = make_tensor(make_smem_ptr(s.w.data() + st * NC * KC), LayBMb{});
                    Tensor sb = make_tensor(sbb.data(), LayBM{});
                    dB[st] = uint64_t(tm.partition_fragment_B(sb).data().desc_);
                }
            }
        }
        const uint32_t idesc = NK ? uint32_t(UMMA::make_instr_desc<bfx, bfx, float, MR, NC, UMMA::Major::K, UMMA::Major::K>())
                                  : uint32_t(UMMA::make_instr_desc<bfx, bfx, float, MR, NC, UMMA::Major::K, UMMA::Major::MN>());
        int c = 0, j = 0;
        for (int t = blockIdx.x; t < ntiles; t += gridDim.x, ++j) {
            const int buf = j & 1;
            Bar::wait(&s.acc_empty[buf], (j >> 1) & 1);           // zero-filled by the epilogue
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            for (int kt = 0; kt < nk; ++kt, ++c) {
                const int st = c % NSP;
                Bar::wait(&s.full[st], (c / NSP) & 1);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                uint64_t da = dA[0], db = dB[0];
#pragma unroll
                for (int i = 1; i < NSP; ++i)
                    if (st == i) {
                        da = dA[i];
                        db = dB[i];
                    }
#pragma unroll
                for (int kk = 0; kk < KC / 16; ++kk)
                    umma(tmem + buf * NC, da + uint64_t(kk * 2), db + uint64_t(NK ? kk * 2 : kk * 128), idesc);
                cutlass::arch::umma_arrive(&s.empty[st]);
            }
            cutlass::arch::umma_arrive(&s.acc_full[buf]);
        }
    } else if (warp < EPI_WARPS) {
        // epilogue: TMEM lane quadrant = warp % 4 (rows), column half = warp / 4; C = +0 for both buffers first
        const int quad = warp & 3, half = warp >> 2;
        constexpr int CH = NC / 64;                       // 32-column chunks per warp
        const uint32_t lanebase = tmem + (static_cast<uint32_t>(quad * 32) << 16);
        const int lane_id = tid & 31;
        int ystage_slot = 0;
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
            for (int c = 0; c < CH; ++c) tmem_zero32(lanebase + b * NC + (half * CH + c) * 32);
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        Bar::arrive(&s.acc_empty[0]);
        Bar::arrive(&s.acc_empty[1]);
        int j = 0;
        for (int t = blockIdx.x; t < ntiles; t += gridDim.x, ++j) {
            const int buf = j & 1;
            const int r0 = (t % nrt) * MR, n0 = ((t / nrt) % nnt) * NC, h = t / (nrt * nnt);
            Bar::wait(&s.acc_full[buf], (j >> 1) & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll 1
            for (int cc = 0; cc < CH; ++cc) {
                const int c = half * CH + cc;
                const uint32_t ta = lanebase + buf * NC + c * 32;
                uint32_t v[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                    : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]),
                      "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]),
                      "=r"(v[16]), "=r"(v[17]), "=r"(v[18]), "=r"(v[19]), "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]),
                      "=r"(v[24]), "=r"(v[25]), "=r"(v[26]), "=r"(v[27]), "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31])
                    : "r"(ta));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                tmem_zero32(ta);                                    // C = +0 for this buffer's next tile
                // stage the warp's 32 x 32 chunk (row = lane, 64 B, 16 B units swizzled by SW64), then one TMA store
                const int sb = ystage_slot;
                ystage_slot ^= 1;
                if (lane_id == 0) asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");   // the slot's last store read it
                __syncwarp();
                const uint32_t yb = smem_u32(s.ystage[warp][sb]);
                const int l = tid & 31;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t a = yb + l * 64 + ((q ^ ((l >> 1) & 3)) << 4);
                    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(a),
                                 "r"(pack_bf16(__uint_as_float(v[8 * q + 0]), __uint_as_float(v[8 * q + 1]))),
                                 "r"(pack_bf16(__uint_as_float(v[8 * q + 2]), __uint_as_float(v[8 * q + 3]))),
                                 "r"(pack_bf16(__uint_as_float(v[8 * q + 4]), __uint_as_float(v[8 * q + 5]))),
                                 "r"(pack_bf16(__uint_as_float(v[8 * q + 6]), __uint_as_float(v[8 * q + 7]))) : "memory");
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane_id == 0) {
                    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%1, %2, %3}], [%4];"
                                 :: "l"(&maps.y), "r"(n0 + c * 32), "r"(h), "r"(r0 + quad * 32), "r"(yb) : "memory");
                    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                }
            }
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            Bar::arrive(&s.acc_empty[buf]);
        }
    }
    if (warp < EPI_WARPS && (tid & 31) == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        alloc.release_allocation_lock();
        alloc.free(tmem, 2 * NC);
    }
}

}  // namespace hgtc
}  // namespace glm_kpool
