/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 * Derived from flash-attention/hopper/epilogue_fwd.hpp (BSD-3-Clause, see LICENSE).
 * hetero_attn_v1: the caller passes O already finalized and converted to BF16 (RECIPE §2.4,
 * hetero_sm90::RowPair::pack_out) and the per-row LSE. Kept: smem staging + TMA store of O, LSE
 * store, zero/-inf store for fully masked query blocks. Removed: varlen, split, FP8.
 * PackGQA (Pack = true): block rows are packed (token, head) rows p = token * G + g of kv head bidh (see
 * mainloop_fwd_sm90.hpp); O leaves by a 5-D TMA store per 64-column half, LSE / zero stores index (token, head).
 * IsoExec, variable-length entry (Varlen = true; ownership only): O [T, Hq, D] / LSE [T, Hq] are token-packed and
 * a block's rows past its sequence belong to the NEXT sequence, so nothing may be stored there. A block whose
 * rows all belong to the sequence leaves by TMA exactly as the dense kernel's (raw 5-D boxes at the packed row);
 * the last block of a sequence goes registers -> smem (unchanged) -> registers -> per-row global stores clipped
 * to the sequence (FA3's varlen store). The sequence (q0, q_len, k_len) comes with the work tile.
 ******************************************************************************/

#pragma once

#include <cutlass/cutlass.h>
#include <cutlass/fast_math.h>  // For FastDivMod
#include "cute/tensor.hpp"

#include "cutlass/gemm/collective/builders/sm90_common.inl"
#include "cutlass/epilogue/collective/builders/sm90_common.inl"

#include "named_barrier.hpp"
#include "utils.h"
#include "hetero_varlen.cuh"
#include "../hetero_sm90_pack.cuh"
#include "tile_scheduler.hpp"   // VarlenWork

namespace flash {

using namespace cute;

template <class TileShape_MNK_PV_, class ClusterShape_, class Element_, int NumEpilogueThreads_, bool Pack_ = false,
          class PackDesc_ = int, bool Varlen_ = false>
struct CollectiveEpilogueHeteroSm90 {
    static constexpr bool Pack = Pack_;
    static constexpr bool Varlen = Varlen_;
    using PackDesc = PackDesc_;  // cute::TmaDescriptor when Pack

    using TileShape_MNK_PV = TileShape_MNK_PV_;
    using ClusterShape = ClusterShape_;
    using Element = Element_;
    static constexpr int NumEpilogueThreads = NumEpilogueThreads_;
    static constexpr bool Use_TMA_O = !Varlen_;

    static constexpr int kBlockM = get<0>(TileShape_MNK_PV{});
    static constexpr int kHeadDimV = get<1>(TileShape_MNK_PV{});

    using GmemTiledCopyOTMA = cute::SM90_TMA_STORE;

    // For storing zeros without TMA (fully masked query blocks)
    static constexpr int kGmemElemsPerStore = sizeof(cute::uint128_t) / sizeof(Element);
    static_assert(kHeadDimV % kGmemElemsPerStore == 0, "Headdim must be a multiple of kGmemElemsPerStore");
    static constexpr int kBytePerRow = kHeadDimV * sizeof(Element);
    static constexpr int kBlockKGmem = (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
    static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerStore;
    static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0);
    static_assert(NumEpilogueThreads % kGmemThreadsPerRow == 0, "NumEpilogueThreads must be a multiple of kGmemThreadsPerRow");
    using GmemLayoutAtom = Layout<Shape <Int<NumEpilogueThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                  Stride<Int<kGmemThreadsPerRow>, _1>>;
    static_assert(kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0, "kBlockM must be a multiple of NumEpilogueThreads / kGmemThreadsPerRow");
    using GmemTiledCopyO = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerStore>>>{}));  // Val layout, 8 or 16 vals per store

    using SmemLayoutAtomOTMA = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<0>(TileShape_MNK_PV{})), decltype(cute::get<1>(TileShape_MNK_PV{}))>());
    using SmemLayoutO = decltype(tile_to_shape(SmemLayoutAtomOTMA{}, select<0, 1>(TileShape_MNK_PV{})));

    using ShapeO = cute::Shape<int32_t, int32_t, int32_t, int32_t>;  // (seqlen_q, d, head, batch)
    using StrideO = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using ShapeLSE = cute::Shape<int32_t, int32_t, int32_t>;  // (seqlen_q, head, batch)
    using StrideLSE = cute::Stride<_1, int64_t, int64_t>;

    using EpilogueTile_MN = decltype(select<0, 1>(TileShape_MNK_PV{}));
    // cute::SM90_U32x4_STSM_N for 2-byte elements
    using CopyOpR2S = decltype(cutlass::epilogue::collective::detail::sm90_get_smem_store_op_for_accumulator<StrideO, Element, EpilogueTile_MN>());
    using SmemCopyAtomO = Copy_Atom<CopyOpR2S, Element>;

    struct TensorStorage : cute::aligned_struct<128> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutO>> smem_o;
    };

    using TMA_O = decltype(make_tma_copy(
        GmemTiledCopyOTMA{},
        make_tensor(make_gmem_ptr(static_cast<Element*>(nullptr)), ShapeO{}, StrideO{}),
        SmemLayoutO{},
        select<0, 1>(TileShape_MNK_PV{}),
        _1{}));  // no mcast for O

    struct Arguments {
        Element* ptr_O;
        ShapeO const shape_O;
        StrideO const stride_O;
        float* ptr_LSE;
        StrideLSE const stride_LSE;
        int const pack_log2g = 0;     // Pack only
        PackDesc const tma_o_pack{};  // Pack only (built by the mainloop's make_pack_desc on the O tensor)
        int const varlen_tma_full = 1;  // Varlen only: 1 = TMA store for blocks fully inside a sequence, 0 = always clipped
        int const pack_g = 1;           // Varlen only: G of the tile row map (hetero_sm90_pack.cuh), 1 unpacked
    };                                  // (Varlen: shape_O = (T, d, Hq, 1), LSE = [T, Hq], tma_o_pack = the O descriptor)

    struct VarlenStore { int tma_full; int pack_g; };
    using VarlenP = std::conditional_t<Varlen_, VarlenStore, int>;
    using TmaO = std::conditional_t<Varlen_, int, TMA_O>;

    struct Params {
        Element* ptr_O;
        ShapeO const shape_O;
        StrideO const stride_O;
        float* ptr_LSE;
        ShapeLSE const shape_LSE;
        StrideLSE const stride_LSE;
        TmaO tma_store_O;
        int const pack_log2g;
        PackDesc tma_o_pack;
        VarlenP varlen;
    };

    static Params
    to_underlying_arguments(Arguments const& args) {
        if constexpr (Varlen) {
            return {args.ptr_O, args.shape_O, args.stride_O,
                    args.ptr_LSE, select<0, 2, 3>(args.shape_O), args.stride_LSE,
                    0, 0, args.tma_o_pack, VarlenStore{args.varlen_tma_full, args.pack_g}};
        } else {
        Tensor mO = make_tensor(make_gmem_ptr(args.ptr_O), args.shape_O, args.stride_O);
        TMA_O tma_store_O = make_tma_copy(GmemTiledCopyOTMA{}, mO, SmemLayoutO{}, select<0, 1>(TileShape_MNK_PV{}), _1{}); // no mcast
        return {args.ptr_O, args.shape_O, args.stride_O,
                args.ptr_LSE, select<0, 2, 3>(args.shape_O), args.stride_LSE,
                tma_store_O, args.pack_log2g, args.tma_o_pack, 0};
        }
    }

    CUTLASS_DEVICE
    static void prefetch_tma_descriptors(Params const& params) {
        if constexpr (Varlen) { cute::prefetch_tma_descriptor(&params.tma_o_pack); }
        else if constexpr (Pack) { cute::prefetch_tma_descriptor(&params.tma_o_pack); }
        else { cute::prefetch_tma_descriptor(params.tma_store_O.get_tma_descriptor()); }
    }

    // ------------------------------------------------------------------------------------------- Varlen
    // Block row r (0..kBlockM-1) of work tile (m_block, bidh) is (token map.token(m_block, r) of the sequence, head
    // map.head(bidh, r)) by the tile row map (hetero_sm90_pack.cuh; G = 1 when unpacked); a padding row's token
    // index is beyond every sequence, so it is never stored.
    static constexpr int kThreadsPerRow = NumEpilogueThreads / kBlockM;        // 2
    static constexpr int kElemsPerThread = kHeadDimV / kThreadsPerRow;         // 64 elements = 128 B
    static constexpr int kStoresPerThread = kElemsPerThread / kGmemElemsPerStore;  // 16-byte stores
    static constexpr int kDChunks = kHeadDimV / 64;                            // 64-column TMA boxes per O tile

    template <typename SharedStorage, typename FrgTensorOut, typename TiledMma>
    CUTLASS_DEVICE void
    store_varlen(Params const& params,
                 FrgTensorOut const& tOrO_out,
                 float const (&lse)[2],
                 SharedStorage& shared_storage,
                 TiledMma tiled_mma,
                 int thread_idx,
                 cute::tuple<int32_t, int32_t, int32_t, int32_t> const& block_coord,
                 hetero_attn::SeqInfo const& s
                 ) {
        static_assert(NumEpilogueThreads % kBlockM == 0 && kHeadDimV % kThreadsPerRow == 0 && kElemsPerThread % 64 == 0);
        auto [m_block, bidh, bidb, split_idx] = block_coord;
        hetero_sm90::PackMap const map(params.varlen.pack_g, kBlockM);
        int const tok0 = m_block * map.tpb;  // first token of the block
        // Every row of the block belongs to the sequence -> the whole tile can leave by TMA (as the dense kernel's);
        // otherwise the rows past the sequence are the NEXT sequence's and the store is clipped per row.
        bool const full = params.varlen.tma_full && tok0 + map.tpb <= s.q_len;
        Tensor sO = make_tensor(make_smem_ptr(shared_storage.tensors.epilogue.smem_o.data()), SmemLayoutO{});

        // Make sure all WGs have finished reading V
        flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);

        // Step 1: Write O from rmem -> smem
        auto smem_tiled_copy_O = make_tiled_copy_C(SmemCopyAtomO{}, tiled_mma);
        auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(thread_idx);
        Tensor taccOrO = smem_thr_copy_O.retile_S(tOrO_out);        // ((Atom,AtomNum), MMA_M, MMA_N)
        Tensor taccOsO = smem_thr_copy_O.partition_D(sO);     // ((Atom,AtomNum),PIPE_M,PIPE_N)
        cute::copy(smem_tiled_copy_O, taccOrO, taccOsO);
        if (full) {
            cutlass::arch::fence_view_async_shared(); // ensure smem writes are visible to TMA
            cutlass::arch::NamedBarrier::arrive(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
                                                cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
        } else {
            flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
        }

        // Step 2: Write LSE from rmem -> gmem (quad lane 0 of each row), rows of this sequence only
        auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
        Tensor taccOcO = thread_mma.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
        static_assert(decltype(size<0, 0>(taccOcO))::value == 2);
        static_assert(decltype(size<0, 1>(taccOcO))::value == 2);
        Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
        Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
        static_assert(decltype(size(taccOcO_row))::value == 2);
        int const num_heads = get<2>(params.shape_O);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int const tok = map.token(m_block, get<0>(taccOcO_row(mi)));
            int const head = map.head(bidh, get<0>(taccOcO_row(mi)));
            if (get<1>(taccOcO_row(_0{})) == 0 && tok < s.q_len) {
                params.ptr_LSE[int64_t(s.q0 + tok) * num_heads + head] = lse[mi];
            }
        }

        // Step 3: Write O from smem -> gmem
        int const warp_idx_sync = __shfl_sync(0xffffffff, thread_idx / cutlass::NumThreadsPerWarp, 0);
        bool const last_warp = warp_idx_sync == NumEpilogueThreads / cutlass::NumThreadsPerWarp - 1;
        if (full) {
            // kDChunks 5-D TMA stores (the Q descriptor's layout on O: (d, g, token, head group, 1))
            if (last_warp) {
                cutlass::arch::NamedBarrier::sync(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
                                                  cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (int kh = 0; kh < kDChunks; ++kh) {
                        SM90_TMA_STORE_5D::copy(&params.tma_o_pack, shared_storage.tensors.epilogue.smem_o.data() + kh * kBlockM * 64,
                                                kh * 64, 0, s.q0 + tok0, bidh, 0);
                    }
                    tma_store_arrive();
                    tma_store_wait<0>();
                    shared_storage.pipelines.barrier_O.arrive();
                }
            }
        } else {
            // smem -> registers (thread t: row t / kThreadsPerRow, kElemsPerThread columns), release smem_o (= smem_v)
            // to the producer once every thread has read its part, then global stores for the rows of this sequence.
            int const r = thread_idx / kThreadsPerRow;
            int const c0 = (thread_idx % kThreadsPerRow) * kElemsPerThread;
            uint4 buf[kStoresPerThread];
            #pragma unroll
            for (int j = 0; j < kStoresPerThread; ++j) {
                buf[j] = *reinterpret_cast<uint4 const*>(&sO(r, c0 + j * kGmemElemsPerStore));
            }
            cutlass::arch::fence_view_async_shared();  // smem reads are done before the next TMA to smem_v
            cutlass::arch::NamedBarrier::arrive(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
                                                cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
            if (last_warp) {
                cutlass::arch::NamedBarrier::sync(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
                                                  cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
                if (cute::elect_one_sync()) { shared_storage.pipelines.barrier_O.arrive(); }
            }
            int const tok = map.token(m_block, r);
            int const head = map.head(bidh, r);
            if (tok < s.q_len) {
                Element* o = params.ptr_O + int64_t(s.q0 + tok) * get<0>(params.stride_O) + head * get<2>(params.stride_O) + c0;
                #pragma unroll
                for (int j = 0; j < kStoresPerThread; ++j) { reinterpret_cast<uint4*>(o)[j] = buf[j]; }
            }
        }
    }

    // Varlen: the rows of THIS sequence in a block none of whose rows has a key: +0 to O and -inf to LSE (RECIPE
    // §2.2), or NaN to both when the sequence is poisoned (k_len beyond the host bound max_seqlen_k: fail loudly).
    CUTLASS_DEVICE void
    store_zero_varlen(Params const& params, int thread_idx,
                      cute::tuple<int32_t, int32_t, int32_t, int32_t> const& block_coord,
                      hetero_attn::SeqInfo const& s) {
        auto [m_block, bidh, bidb, split_idx] = block_coord;
        hetero_sm90::PackMap const map(params.varlen.pack_g, kBlockM);
        int const c0 = (thread_idx % kThreadsPerRow) * kElemsPerThread;
        int const tok = map.token(m_block, thread_idx / kThreadsPerRow);
        int const head = map.head(bidh, thread_idx / kThreadsPerRow);
        bool const poisoned = s.k_len < 0;
        static_assert(sizeof(Element) == 2, "the NaN pattern below is bf16");
        uint32_t const w = poisoned ? 0x7FC07FC0u : 0u;
        if (tok < s.q_len) {
            if (c0 == 0) {
                params.ptr_LSE[int64_t(s.q0 + tok) * get<2>(params.shape_O) + head] = poisoned ? __uint_as_float(0x7FC00000u) : -INFINITY;
            }
            Element* o = params.ptr_O + int64_t(s.q0 + tok) * get<0>(params.stride_O) + head * get<2>(params.stride_O) + c0;
            #pragma unroll
            for (int j = 0; j < kStoresPerThread; ++j) { reinterpret_cast<uint4*>(o)[j] = make_uint4(w, w, w, w); }
        }
    }

    template <typename SharedStorage, typename FrgTensorOut, typename TiledMma>
    CUTLASS_DEVICE void
    store(Params const& params,
          FrgTensorOut const& tOrO_out,   // BF16, accumulator-shaped, already finalized
          float const (&lse)[2],         // rows (row0, row0 + 8) of this thread
          SharedStorage& shared_storage,
          TiledMma tiled_mma,
          int thread_idx,
          cute::tuple<int32_t, int32_t, int32_t, int32_t> const& block_coord,
          VarlenWork const& vwork = {}   // Varlen only
          ) {

        if constexpr (Varlen) {
            store_varlen(params, tOrO_out, lse, shared_storage, tiled_mma, thread_idx, block_coord, vwork.seq);
            return;
        } else {
        auto [m_block, bidh, bidb, split_idx] = block_coord;
        Tensor sO = make_tensor(make_smem_ptr(shared_storage.tensors.epilogue.smem_o.data()), SmemLayoutO{});

        // Make sure all WGs have finished reading V
        flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);

        // Step 1: Write O from rmem -> smem
        auto smem_tiled_copy_O = make_tiled_copy_C(SmemCopyAtomO{}, tiled_mma);
        auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(thread_idx);
        Tensor taccOrO = smem_thr_copy_O.retile_S(tOrO_out);        // ((Atom,AtomNum), MMA_M, MMA_N)
        Tensor taccOsO = smem_thr_copy_O.partition_D(sO);     // ((Atom,AtomNum),PIPE_M,PIPE_N)
        cute::copy(smem_tiled_copy_O, taccOrO, taccOsO);
        cutlass::arch::fence_view_async_shared(); // ensure smem writes are visible to TMA
        cutlass::arch::NamedBarrier::arrive(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
                                            cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);

        int const seqlen_o = get<0>(params.shape_O);

        // Step 2: Write LSE from rmem -> gmem (quad lane 0 of each row)
        auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
        Tensor taccOcO = thread_mma.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
        static_assert(decltype(size<0, 0>(taccOcO))::value == 2);
        static_assert(decltype(size<0, 1>(taccOcO))::value == 2);
        Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
        Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
        static_assert(decltype(size(taccOcO_row))::value == 2);

        if constexpr (Pack) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int const p = m_block * kBlockM + get<0>(taccOcO_row(mi));
                int const tok = p >> params.pack_log2g;
                int const head = (bidh << params.pack_log2g) + (p & ((1 << params.pack_log2g) - 1));
                if (get<1>(taccOcO_row(_0{})) == 0 && tok < seqlen_o) {
                    params.ptr_LSE[bidb * get<2>(params.stride_LSE) + head * get<1>(params.stride_LSE) + tok] = lse[mi];
                }
            }
        } else {
        Tensor mLSE = make_tensor(make_gmem_ptr(params.ptr_LSE), params.shape_LSE, params.stride_LSE)(_, bidh, bidb);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int const row = m_block * kBlockM + get<0>(taccOcO_row(mi));
            if (get<1>(taccOcO_row(_0{})) == 0 && row < seqlen_o) { mLSE(row) = lse[mi]; }
        }
        }

        // Step 3: Write O from smem -> gmem (TMA clips rows >= seqlen_q)
        Tensor mO = params.tma_store_O.get_tma_tensor(params.shape_O)(_, _, bidh, bidb);
        Tensor gO = local_tile(mO, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));  // (M, K)
        auto block_tma_O = params.tma_store_O.get_slice(_0{});
        Tensor tOgO = block_tma_O.partition_D(gO);  // (TMA, TMA_M, TMA_K)
        Tensor tOsO = block_tma_O.partition_S(sO); // (TMA, TMA_M, TMA_K)
        int warp_idx_sync = __shfl_sync(0xffffffff, thread_idx / cutlass::NumThreadsPerWarp, 0);
        if (warp_idx_sync == NumEpilogueThreads / cutlass::NumThreadsPerWarp - 1) {
            cutlass::arch::NamedBarrier::sync(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
                                              cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
            if (cute::elect_one_sync()) {
                if constexpr (Pack) {
                    int const t0 = m_block * (kBlockM >> params.pack_log2g);
                    #pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        SM90_TMA_STORE_5D::copy(&params.tma_o_pack, shared_storage.tensors.epilogue.smem_o.data() + kh * kBlockM * 64,
                                                kh * 64, 0, t0, bidh, bidb);
                    }
                } else {
                cute::copy(params.tma_store_O, tOsO, tOgO);
                }
                tma_store_arrive();
                tma_store_wait<0>();
                #pragma unroll
                for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
                    shared_storage.pipelines.barrier_O.arrive(cta_id);
                }
            }
        }
        }
    }

    CUTLASS_DEVICE void
    store_tail() {
        // Don't need to do tma_store_wait<0>() here since we already did in @store
    }

    // Write +0 to O and -inf to LSE (RECIPE §2.2: rows with no valid key)
    CUTLASS_DEVICE void
    store_zero(
         Params const& params,
         int thread_idx,
         cute::tuple<int32_t, int32_t, int32_t, int32_t> const& block_coord,
         VarlenWork const& vwork = {}   // Varlen only
         ) {
        if constexpr (Varlen) {
            store_zero_varlen(params, thread_idx, block_coord, vwork.seq);
            return;
        }
        auto [m_block, bidh, bidb, split_idx] = block_coord;
        int const seqlen_o = get<0>(params.shape_O);
        if constexpr (Pack) {
            // row p = thread_idx / 2 (128 rows), each thread half a row (64 columns = 8 x 16 B)
            static_assert(NumEpilogueThreads == 2 * kBlockM);
            int const p = m_block * kBlockM + thread_idx / 2;
            int const tok = p >> params.pack_log2g;
            int const head = (bidh << params.pack_log2g) + (p & ((1 << params.pack_log2g) - 1));
            if (tok < seqlen_o) {
                if (thread_idx % 2 == 0) {
                    params.ptr_LSE[bidb * get<2>(params.stride_LSE) + head * get<1>(params.stride_LSE) + tok] = -INFINITY;
                }
                Element* o = params.ptr_O + bidb * get<3>(params.stride_O) + head * get<2>(params.stride_O)
                             + int64_t(tok) * get<0>(params.stride_O) + (thread_idx % 2) * 64;
                #pragma unroll
                for (int c = 0; c < 8; ++c) { reinterpret_cast<uint4*>(o)[c] = make_uint4(0, 0, 0, 0); }
            }
            return;
        }
        Tensor mLSE = make_tensor(make_gmem_ptr(params.ptr_LSE), params.shape_LSE, params.stride_LSE)(_, bidh, bidb);

        static_assert(kBlockM <= NumEpilogueThreads);
        if (thread_idx < kBlockM) {
            const int row = m_block * kBlockM + thread_idx;
            if (row < seqlen_o) { mLSE(row) = -INFINITY; }
        }

        Tensor mO = make_tensor(make_gmem_ptr(params.ptr_O), params.shape_O, params.stride_O)(_, _, bidh, bidb);
        GmemTiledCopyO gmem_tiled_copy_O;
        auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
        Tensor tOcO = gmem_thr_copy_O.partition_D(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
        Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOcO)));
        #pragma unroll
        for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < get<1>(params.shape_O); }
        Tensor gO = local_tile(mO, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));  // (M, K)
        Tensor tOgO = gmem_thr_copy_O.partition_D(gO);
        Tensor tOrO = make_fragment_like(tOgO);
        cute::clear(tOrO);
        flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
            gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, seqlen_o - m_block * kBlockM
        );
    }

};

} // namespace flash
