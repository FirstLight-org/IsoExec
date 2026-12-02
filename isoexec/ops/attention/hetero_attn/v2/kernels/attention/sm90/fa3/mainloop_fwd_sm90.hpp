/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 * Derived from flash-attention/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp (BSD-3-Clause, see LICENSE).
 *
 * hetero_attn_v1 changes (kernels/RECIPE.md §2), everything else is FA3's machinery unchanged
 * (TMA Q/K/V, optional 2-CTA cluster multicast of K/V, producer warp + 2 consumer warpgroups,
 * warp-scheduler barrier ping-pong, intra-warpgroup overlap of QK(n) / PV(n-1) / softmax(n),
 * P kept in registers as the RS-wgmma A operand):
 *   - kBlockN fixed to 128 (the tile width is numerical, §2.2); hdim 128 only, BF16 only.
 *   - KV tiles in ASCENDING order 0..n_max-1 (FA3 iterates descending); masking now applies to tile 0
 *     (always, it is cheap) and to the trailing tiles [n_mask, n_max).
 *   - softmax = hetero_sm90::RowPair (§2.3 steps 2-7: lazy max with threshold 8, fma.rn.ftz affine,
 *     MUFU / poly exp2 per column group, 8-stream row sum + quad tree, L update every tile).
 *   - P -> BF16 with explicit cvt.rn.bf16x2.f32.
 *   - first PV of every work tile issued with wgmma scale-d = 0 (accumulate off, §2.3 step 8);
 *   - O rescale mul.rn.f32 (non-FTZ), skipped when alpha == 1 for every row of the warp.
 *   - no paged KV, varlen, split, AppendKV, Qv, rotary, softcap, local, FP8, PackGQA.
 * hetero_attn_segtree_v1 (RECIPE §2.6), Seg = true instantiations only: at every segment boundary
 *   (tile n_block = k * SEG/128) the row state restarts fresh (M = -inf, L = 0) for softmax(n_block) and the
 *   next PV is issued with scale-d = 0; the completed leaf (O after PV(n_block - 1), the saved M/L) is folded
 *   in-CTA by hetero_sm90::SegFold (hetero_sm90_segfold.cuh); the root replaces (O, M, L) before §2.4.
 *   Seg = false is the v1 code path, unchanged.
 * PackGQA (Pack = true instantiations only; ownership only, RECIPE §2.5): a work tile is kBlockM packed rows
 *   p = token * G + g of ONE kv head (G = Hq / Hkv, a power of two dividing kBlockM; head = h_kv * G + g).
 *   Q arrives by a 5-D TMA box (d 64, g G, token kBlockM / G, 1, 1) per 64-column half, i.e. smem row r =
 *   (token r / G, head g = r % G) in the unchanged swizzled layout. Every row runs the same program as
 *   unpacked: mask / SegFold take the row's own token index, the block's tile range is that of its tokens.
 *   Pack = false is the unpacked code path, unchanged.
 * IsoExec, variable-length entry (Varlen = true instantiations only; ownership only, RECIPE §2.5 / §2.7 --
 *   attention/common/hetero_varlen.cuh): a work tile is (m block, head, sequence b). The sequence's lengths
 *   (q_len, k_len), its packed query offset and the address of every K/V tile are read ON THE DEVICE, so the
 *   host plans nothing and a launch can be replayed from a CUDA graph over other lengths.
 *     - Q: raw 5-D TMA boxes (the PackGQA descriptor, G = 1 when unpacked) from the token-packed [T, Hq, D]
 *       tensor at row cu_q[b] + first token of the block. Rows of the last block past the sequence hold the
 *       next sequence's queries (or +0 past the tensor): computed, never stored.
 *     - K/V: raw 4-D TMA boxes (64 d, 1 kv head, kBlockN keys, 1 block) per 64-column chunk straight from the
 *       paged cache [blocks, page, Hkv, D] (page % kBlockN == 0: a tile never crosses a page) or the packed
 *       [Tk, Hkv, D] tensor, into the same swizzled shared-memory image CuTe's K / V copies produce.
 *     - mask, tile range and SegFold take the sequence's own (q_len, k_len); a row's program is the dense one.
 *     - split path (Varlen && Seg, runtime; ../hetero_sm90_split.cuh): a work item is one SEGMENT of a work tile.
 *       It runs the tiles of that segment from a fresh state exactly as the fold path runs them and parks the leaf
 *       (O, M, L) in a workspace node instead of folding; the combine pass folds / finalizes / stores.
 *   Varlen = false is the dense code path, unchanged.
 ******************************************************************************/

#pragma once

#include <cutlass/cutlass.h>
#include "hetero_sm90_trace.cuh"
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include "cutlass/pipeline/pipeline.hpp"

#include "cute/tensor.hpp"

#include "cutlass/gemm/collective/builders/sm90_common.inl"

#include "named_barrier.hpp"
#include "utils.h"
#include "sm90_pipeline_no_cluster.hpp"
#include "../hetero_sm90_softmax.cuh"
#include "../hetero_sm90_segfold.cuh"
#include "../hetero_sm90_pack.cuh"
#include "hetero_varlen.cuh"
#include "tile_scheduler.hpp"   // VarlenWork

namespace flash {

using namespace cute;

template <int Stages, class ClusterShape_, int kBlockM_, bool Is_causal_, int Variant_, bool SkipUnitRescale_ = true,
          bool Seg_ = false, bool Pack_ = false, bool Varlen_ = false, int HeadDim_ = 128,
          int KeyTile_ = (HeadDim_ == 128 ? 128 : 64)>
struct CollectiveMainloopHeteroSm90 {

    static constexpr int kStages = Stages;
    using ClusterShape = ClusterShape_;
    static constexpr int kBlockM = kBlockM_;
    // RECIPE §2.2 (v2 for head dim 256): the key tile is NUMERICAL, do not tune -- 128 keys at head dim 128,
    // 64 keys at head dim 256 (Q tile + 2 K stages + 2 V stages = 192 KiB of the 227 KiB; FA3's own 80 is not a
    // tcgen05 pair width and does not divide a 128-key page).
    static_assert(HeadDim_ == 128 || HeadDim_ == 256, "head dim 128 or 256");
    static_assert(KeyTile_ % 8 == 0 && (HeadDim_ != 128 || KeyTile_ == 128));
    static constexpr int kBlockN = KeyTile_;  // (a value other than 128 / 64 is a timing-only diagnostic build)
    static constexpr int kHeadDim = HeadDim_;
    static constexpr int kHeadDimV = HeadDim_;
    static constexpr int kNJ = kBlockN / 8;     // 8-column blocks of the S / P fragment
    static constexpr int kND = kHeadDimV / 8;   // 8-column blocks of the O fragment
    using TileShape_MNK = Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    using TileShape_MNK_PV = Shape<Int<kBlockM>, Int<kHeadDimV>, Int<kBlockN>>;
    using Element = cutlass::bfloat16_t;
    using ElementAccum = float;
    using ArchTag = cutlass::arch::Sm90;
    static constexpr bool Is_causal = Is_causal_;
    static constexpr int Variant = Variant_;
    static constexpr bool SkipUnitRescale = SkipUnitRescale_;
    static constexpr bool Seg = Seg_;   // hetero_attn_segtree_v1 (RECIPE §2.6) segment reset + in-CTA fold
    static constexpr bool Pack = Pack_; // PackGQA: (token, q head) rows of one kv head per tile (ownership only)
    static constexpr bool Varlen = Varlen_;  // variable-length entry (lengths / K,V addresses read on the device)
    static_assert(!Varlen_ || CUTE_STATIC_V(size(ClusterShape_{})) == 1, "Varlen: no cluster multicast");
    static constexpr int kDChunks = kHeadDim / 64;  // 64-column TMA boxes per Q / K / V tile (SW128 rows)
    using Softmax = hetero_sm90::RowPair<Variant, kNJ>;
    using Fold = hetero_sm90::SegFoldT<kND, kBlockN>;

    static constexpr cute::GMMA::Major MmaMajorV = GMMA::Major::MN;
    static constexpr cute::GMMA::Major TmaMajorV = GMMA::Major::MN;

    static_assert(kBlockM % 64 == 0);
    using AtomLayoutQK = Layout<Shape<Int<kBlockM / 64>, _1, _1>>;
    using TiledMmaQK = decltype(cute::make_tiled_mma(
        cute::GMMA::ss_op_selector<Element, Element, ElementAccum, TileShape_MNK>(), AtomLayoutQK{}));
    // P from registers (RS), V from smem (MN-major)
    using TiledMmaPV = decltype(cute::make_tiled_mma(
        cute::GMMA::rs_op_selector<Element, Element, ElementAccum, TileShape_MNK_PV, GMMA::Major::K, MmaMajorV>(),
        AtomLayoutQK{}));

    static constexpr int NumMmaThreadsQK = size(TiledMmaQK{});
    static constexpr int NumMmaThreads = size(TiledMmaPV{});
    static constexpr int NumProducerThreads = cutlass::NumThreadsPerWarp;  // TMA for Q, K, V
    static constexpr int NumMmaWarpGroups = NumMmaThreads / cutlass::NumThreadsPerWarpGroup;
    static_assert(NumMmaWarpGroups == 2, "this port keeps FA3's 2-consumer-warpgroup ping-pong only");

    using SmemLayoutAtomQ = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<0>(TileShape_MNK{})), decltype(cute::get<2>(TileShape_MNK{}))>());
    using SmemLayoutQ = decltype(tile_to_shape(SmemLayoutAtomQ{}, select<0, 2>(TileShape_MNK{})));

    using SmemLayoutAtomK = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<1>(TileShape_MNK{})), decltype(cute::get<2>(TileShape_MNK{}))>());
    using SmemLayoutK = decltype(tile_to_shape(
        SmemLayoutAtomK{},
        make_shape(shape<1>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages>{})));

    using SmemLayoutAtomVt = decltype(cutlass::gemm::collective::detail::ss_smem_selector<TmaMajorV, Element,
                                      Int<kHeadDimV>, decltype(cute::get<2>(TileShape_MNK_PV{}))>());
    using SmemLayoutVt = decltype(tile_to_shape(
        SmemLayoutAtomVt{},
        make_shape(Int<kHeadDimV>{}, shape<2>(TileShape_MNK_PV{}), Int<kStages>{}),
        cute::Step<_2, _1, _3>{}));
    using SmemLayoutVtMma = SmemLayoutVt;  // MmaMajorV == TmaMajorV

    using GmemTiledCopyQ = cute::SM90_TMA_LOAD;
    using GmemTiledCopyKV = decltype(cutlass::gemm::collective::detail::sm90_cluster_shape_to_tma_atom(shape<0>(ClusterShape{})));

    using ShapeQKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;  // (seqlen, d, head, batch)
    using StrideQK = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using StrideV = StrideQK;

    using TMA_Q = decltype(make_tma_copy_A_sm90(
        GmemTiledCopyQ{},
        make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, StrideQK{}),
        SmemLayoutQ{},
        TileShape_MNK{},
        ClusterShape{}));

    using TMA_K = decltype(make_tma_copy_B_sm90(
        GmemTiledCopyKV{},
        make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, StrideQK{}),
        take<0, 2>(SmemLayoutK{}),
        TileShape_MNK{},
        ClusterShape{})); // mcast along M mode for this N load, if any

    using TMA_V = decltype(make_tma_copy(
        GmemTiledCopyKV{},
        make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, select<1, 0, 2, 3>(StrideV{})),
        take<0, 2>(SmemLayoutVt{}),
        select<1, 2>(TileShape_MNK_PV{}),
        size<0>(ClusterShape{}))); // mcast along M mode for this N load, if any

    static constexpr uint32_t TmaTransactionBytesQ = static_cast<uint32_t>(size(SmemLayoutQ{}) * cutlass::sizeof_bits_v<Element> / 8);
    static constexpr uint32_t TmaTransactionBytesK = static_cast<uint32_t>(size(take<0, 2>(SmemLayoutK{})) * cutlass::sizeof_bits_v<Element> / 8);
    static constexpr uint32_t TmaTransactionBytesV = static_cast<uint32_t>(size(take<0, 2>(SmemLayoutVt{})) * cutlass::sizeof_bits_v<Element> / 8);
    static_assert(TmaTransactionBytesK == TmaTransactionBytesV);

    using PipelineTmaAsync = std::conditional_t<CUTE_STATIC_V(size(ClusterShape{})) == 1, typename cutlass::PipelineTmaAsyncNoCluster<kStages>, typename cutlass::PipelineTmaAsync<kStages>>;
    using MainloopPipelineK = PipelineTmaAsync;
    using MainloopPipelineV = PipelineTmaAsync;
    using PipelineState = cutlass::PipelineState<kStages>;

    static constexpr size_t SmemAlignmentQ = 128;
    static constexpr size_t SmemAlignmentK = 128;
    static constexpr size_t SmemAlignmentVt = cutlass::detail::alignment_for_swizzle(SmemLayoutVt{});
    static_assert(SmemAlignmentVt >= 128, "Require at least 128B alignment");

    struct TensorStorage : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentVt), _0> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVt> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
    };

    // FA3: IntraWGOverlap && 2 consumer WGs && hdim <= 128 -> warp scheduler barrier on.
    static constexpr bool UseSchedulerBarrier = NumMmaWarpGroups >= 2 && kHeadDim <= 128;

    // Host side kernel arguments
    struct Arguments {
        Element const* const ptr_Q;
        ShapeQKV const shape_Q;
        StrideQK const stride_Q;
        Element const* const ptr_K;
        ShapeQKV const shape_K;
        StrideQK const stride_K;
        Element const* const ptr_V;
        StrideV const stride_V;
        float const scale_log2;   // RECIPE §2: fp32(softmax_scale) * fp32(log2 e), computed on the host
        // Seg only: SEG / 128 tiles per segment, SegFold workspace (gridDim.x CTAs x seg_nslots nodes)
        int const seg_tiles = 0;
        int const seg_nslots = 0;
        float4* const seg_ws = nullptr;
        // Pack only (dense entries): log2(G), G = Hq / Hkv (power of two dividing kBlockM)
        int const pack_log2g = 0;
        // Varlen: G of the tile row map (hetero_sm90_pack.cuh): Hq / Hkv when packed (ANY ratio), 1 unpacked
        int const pack_g = 1;
        // Varlen only. shape_Q = (T, d, Hq, 1); shape_K = (keys per page | Tk, d, Hkv, blocks | 1) and
        // stride_K / stride_V = (key, 1, head, block) element strides of the cache view.
        hetero_attn::VarlenDesc const varlen{};
        // Varlen && Seg, split path: leaf nodes per tile (0 = fold path), the leaf workspace and the tile table
        int const split = 0;
        float4* const split_ws = nullptr;
        int4* const split_tiles = nullptr;
    };

    // Pack = false keeps the v1 Params layout (no descriptor member). Varlen loads Q by the same raw
    // descriptor (G = 1 when unpacked).
    using PackDesc = std::conditional_t<Pack_ || Varlen_, cute::TmaDescriptor, int>;

    // Varlen only: what the device needs beyond the dense Params.
    struct VarlenParams {
        hetero_attn::VarlenDesc d;  // the producer reads the block table through it (kv_coord)
        cute::TmaDescriptor tma_k;  // 4-D (d, kv head, key, block), box (64, 1, kBlockN, 1), SW128
        cute::TmaDescriptor tma_v;
        int split;            // 0: fold path; > 0: split path with `split` leaf nodes per tile
        float4* split_ws;     // [tiles * split] SegFold-layout leaf nodes
        int4* split_tiles;    // [tiles * 2] (m_block, head, sequence, state), (q0, q_len, k_len, k0)
    };
    using VarlenP = std::conditional_t<Varlen_, VarlenParams, int>;
    // Varlen does not use CuTe's 2-D copies (their descriptors would describe a tensor that does not exist).
    using TmaQ = std::conditional_t<Varlen_, int, TMA_Q>;
    using TmaK = std::conditional_t<Varlen_, int, TMA_K>;
    using TmaV = std::conditional_t<Varlen_, int, TMA_V>;

    // Device side kernel params
    struct Params {
        ShapeQKV const shape_Q;
        ShapeQKV const shape_K;
        cutlass::FastDivmod qhead_per_khead_divmod;
        TmaQ tma_load_Q;
        TmaK tma_load_K;
        TmaV tma_load_V;
        float const scale_log2;
        int const seg_tiles;
        int const seg_nslots;
        float4* const seg_ws;
        int const pack_log2g;
        PackDesc tma_q_pack;  // Pack / Varlen: 5-D (d, g, token, h_kv, b), box (64, G, kBlockM / G, 1, 1)
        VarlenP varlen;       // Varlen only
        int const pack_g = 1; // Varlen only
    };

    // Varlen: the tile row map (G = 1 when unpacked).
    CUTLASS_DEVICE static hetero_sm90::PackMap pack_map(Params const& params) { return {params.pack_g, kBlockM}; }

    static PackDesc make_q_pack(Arguments const& args) {
        if constexpr (Varlen) {
            // [T, Hq, D]: tokens of all sequences, heads (Hq / G groups of G), one "batch".
            int const T = get<0>(args.shape_Q);
            return make_pack_desc_g(args.ptr_Q, args.pack_g, T, get<2>(args.shape_Q) / args.pack_g, 1,
                                    get<0>(args.stride_Q), get<2>(args.stride_Q), get<0>(args.stride_Q) * int64_t(T > 0 ? T : 1));
        } else if constexpr (Pack) {
            return make_pack_desc(args.ptr_Q, args.pack_log2g, get<0>(args.shape_Q), get<2>(args.shape_K),
                                  get<3>(args.shape_Q), get<0>(args.stride_Q), get<2>(args.stride_Q), get<3>(args.stride_Q));
        } else {
            return 0;
        }
    }

    // PackGQA: 5-D TMA descriptor over a [B, S, Hkv * G, 128] bf16 tensor (element strides row/head/batch) whose
    // box is one 64-column half of a kBlockM-row packed tile, 128B-swizzled exactly like a 2-D (64, kBlockM) box.
    static cute::TmaDescriptor make_pack_desc(void const* ptr, int log2g, int S, int Hkv, int B,
                                              int64_t s_row, int64_t s_head, int64_t s_batch) {
        return make_pack_desc_g(ptr, 1 << log2g, S, Hkv, B, s_row, s_head, s_batch);
    }
    // The same for any G <= kBlockM: the box holds kBlockM / G whole tokens (hetero_sm90_pack.cuh).
    static cute::TmaDescriptor make_pack_desc_g(void const* ptr, int G, int S, int Hkv, int B,
                                                int64_t s_row, int64_t s_head, int64_t s_batch) {
        cute::TmaDescriptor d{};
        cuuint64_t dims[5] = {cuuint64_t(kHeadDim), cuuint64_t(G), cuuint64_t(S), cuuint64_t(Hkv), cuuint64_t(B)};
        cuuint64_t strides[4] = {cuuint64_t(s_head * 2), cuuint64_t(s_row * 2), cuuint64_t(s_head * 2 * G),
                                 cuuint64_t(s_batch * 2)};
        cuuint32_t box[5] = {64, cuuint32_t(G), cuuint32_t(kBlockM / G), 1, 1};
        cuuint32_t estr[5] = {1, 1, 1, 1, 1};
        CUresult r = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
            &d, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 5, const_cast<void*>(ptr), dims, strides, box, estr,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (r != CUDA_SUCCESS) { printf("hetero sm90 PackGQA: cuTensorMapEncodeTiled failed (%d)\n", int(r)); }
        return d;
    }

    // Varlen: 4-D TMA descriptor over a K or V cache view (element strides key / head / block) whose box is one
    // 64-column chunk of a kBlockN-key tile of one kv head inside one block, 128B-swizzled like a 2-D (64, kBlockN) box.
    static cute::TmaDescriptor make_kv_desc(void const* ptr, int keys, int Hkv, int blocks,
                                            int64_t s_key, int64_t s_head, int64_t s_block) {
        cute::TmaDescriptor d{};
        cuuint64_t dims[4] = {cuuint64_t(kHeadDim), cuuint64_t(Hkv), cuuint64_t(keys), cuuint64_t(blocks)};
        cuuint64_t strides[3] = {cuuint64_t(s_head * 2), cuuint64_t(s_key * 2), cuuint64_t(s_block * 2)};
        cuuint32_t box[4] = {64, 1, cuuint32_t(kBlockN), 1};
        cuuint32_t estr[4] = {1, 1, 1, 1};
        CUresult r = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
            &d, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<void*>(ptr), dims, strides, box, estr,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (r != CUDA_SUCCESS) { printf("hetero sm90 varlen: cuTensorMapEncodeTiled(K/V) failed (%d)\n", int(r)); }
        return d;
    }

    static Params
    to_underlying_arguments(Arguments const& args) {
        if constexpr (Varlen) {
            return {args.shape_Q, args.shape_K,
                    cutlass::FastDivmod(cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K))),
                    0, 0, 0,
                    args.scale_log2, args.seg_tiles, args.seg_nslots, args.seg_ws, 0,
                    make_q_pack(args),
                    VarlenParams{args.varlen,
                                 make_kv_desc(args.ptr_K, get<0>(args.shape_K), get<2>(args.shape_K), get<3>(args.shape_K),
                                              get<0>(args.stride_K), get<2>(args.stride_K), get<3>(args.stride_K)),
                                 make_kv_desc(args.ptr_V, get<0>(args.shape_K), get<2>(args.shape_K), get<3>(args.shape_K),
                                              get<0>(args.stride_V), get<2>(args.stride_V), get<3>(args.stride_V)),
                                 Seg ? args.split : 0, args.split_ws, args.split_tiles},
                    args.pack_g};
        } else {
        Tensor mQ = make_tensor(make_gmem_ptr(args.ptr_Q), args.shape_Q, args.stride_Q);
        TMA_Q tma_load_Q = make_tma_copy_A_sm90(
            GmemTiledCopyQ{},
            mQ,
            SmemLayoutQ{},
            TileShape_MNK{},
            ClusterShape{}); // no mcast for Q
        Tensor mK = make_tensor(make_gmem_ptr(args.ptr_K), args.shape_K, args.stride_K);
        TMA_K tma_load_K = make_tma_copy_B_sm90(
            GmemTiledCopyKV{},
            mK,
            take<0, 2>(SmemLayoutK{}),
            TileShape_MNK{},
            ClusterShape{}); // mcast along M mode for this N load, if any
        Tensor mV = make_tensor(make_gmem_ptr(args.ptr_V),
                                make_shape(int32_t(kHeadDimV), get<0>(args.shape_K), get<2>(args.shape_K), get<3>(args.shape_K)),
                                select<1, 0, 2, 3>(args.stride_V));
        TMA_V tma_load_V = make_tma_copy(
            GmemTiledCopyKV{},
            mV,
            take<0, 2>(SmemLayoutVt{}),
            select<1, 2>(TileShape_MNK_PV{}),
            size<0>(ClusterShape{})); // mcast along M mode for this N load, if any
        return {args.shape_Q, args.shape_K,
                cutlass::FastDivmod(cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K))),
                tma_load_Q, tma_load_K, tma_load_V,
                args.scale_log2, args.seg_tiles, args.seg_nslots, args.seg_ws, args.pack_log2g,
                make_q_pack(args), 0};
        }
    }

    /// Issue Tma Descriptor Prefetch -- ideally from a single thread for best performance
    CUTLASS_DEVICE
    static void prefetch_tma_descriptors(Params const& params) {
        if constexpr (Varlen) {
            cute::prefetch_tma_descriptor(&params.tma_q_pack);
            cute::prefetch_tma_descriptor(&params.varlen.tma_k);
            cute::prefetch_tma_descriptor(&params.varlen.tma_v);
        } else {
        cute::prefetch_tma_descriptor(params.tma_load_Q.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_load_K.get_tma_descriptor());
        cute::prefetch_tma_descriptor(params.tma_load_V.get_tma_descriptor());
        if constexpr (Pack) { cute::prefetch_tma_descriptor(&params.tma_q_pack); }
        }
    }

    // Varlen: tile range of m block `m_block` of a sequence. The sequence comes with
    // the work tile (tile_scheduler.hpp); k_len = -1 (poisoned: beyond the host bound) gives an empty range.
    CUTLASS_DEVICE
    static hetero_sm90::TileRange tile_range_seq(Params const& params, int m_block, hetero_attn::SeqInfo const& s) {
        int const tpb = pack_map(params).tpb;
        return hetero_sm90::tile_range(m_block * tpb, tpb, s.q_len, s.k_len, Is_causal, kBlockN);
    }

    // Split path on? (Varlen && Seg instantiations, chosen per launch.)
    CUTLASS_DEVICE
    static bool is_split(Params const& params) {
        if constexpr (Varlen && Seg) { return params.varlen.split > 0; } else { return false; }
    }

    // The key tiles [n0, n1) a work item processes: the whole range of the tile, or (split path) the tiles of
    // segment `split_k`. n1 <= n0: nothing to process.
    struct ItemRange { int n0, n1; };
    CUTLASS_DEVICE
    static ItemRange item_range(Params const& params, int n_block_max, int split_k) {
        if constexpr (Varlen && Seg) {
            if (params.varlen.split > 0) {
                int const n0 = split_k * params.seg_tiles;
                int const n1 = n0 + params.seg_tiles;
                return {n0, n1 < n_block_max ? n1 : n_block_max};
            }
        }
        return {0, n_block_max};
    }

    // Split path: park this thread's part of the leaf (the SegFold node layout) and announce the tile.
    template <typename SharedStorage, typename FrgTensorO>
    CUTLASS_DEVICE void
    store_leaf(Params const& params, FrgTensorO& tOrO, Softmax const& softmax, int const thread_idx,
               cute::tuple<int32_t, int32_t, int32_t, int32_t> const& block_coord, VarlenWork const& work,
               SharedStorage& shared_storage) {
        if constexpr (Varlen && Seg) {
            int const split_k = get<3>(block_coord);
            Fold node;
            node.ws = params.varlen.split_ws + (size_t(work.tile_ord) * size_t(params.varlen.split) + size_t(split_k)) * Fold::kNodeF4 + thread_idx;
            node.store(0, frag_f32(tOrO), softmax.M, softmax.L, true, true);
            if (thread_idx == 0) {
                if (split_k == 0) {
                    int4* e = params.varlen.split_tiles + 2 * size_t(work.tile_ord);
                    e[1] = make_int4(work.seq.q0, work.seq.q_len, work.seq.k_len, work.seq.k0);
                    e[0] = make_int4(get<0>(block_coord), get<1>(block_coord), get<2>(block_coord), 1);
                }
                // smem_o is not used: V of the next item may be loaded at once
                shared_storage.pipelines.barrier_O.arrive();
            }
        }
    }

    CUTLASS_DEVICE
    static hetero_sm90::TileRange tile_range(Params const& params, int m_block) {
        if constexpr (Pack) {  // the block's tokens: [m_block * kBlockM / G, + kBlockM / G)
            int const tpb = kBlockM >> params.pack_log2g;
            return hetero_sm90::tile_range(m_block * tpb, tpb, get<0>(params.shape_Q), get<0>(params.shape_K), Is_causal, kBlockN);
        }
        return hetero_sm90::tile_range(m_block * kBlockM, kBlockM, get<0>(params.shape_Q), get<0>(params.shape_K), Is_causal, kBlockN);
    }

    template <typename SchedulerPrefetch, typename SharedStorage>
    CUTLASS_DEVICE void
    load(Params const& params,
         MainloopPipelineK pipeline_k,
         MainloopPipelineV pipeline_v,
         PipelineState& smem_pipe_write,
         SharedStorage &shared_storage,
         SchedulerPrefetch const& scheduler_prefetch,
         cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
         int &work_idx,
         VarlenWork const& vwork = {}   // Varlen only
         ) {

        if constexpr (Varlen) {
            load_varlen(params, pipeline_k, pipeline_v, smem_pipe_write, shared_storage, scheduler_prefetch, block_coord, work_idx, vwork.seq);
            return;
        } else {
        int const m_block = get<0>(block_coord);
        int const bidh = get<1>(block_coord);
        int const bidb = get<2>(block_coord);
        int const n_block_max = tile_range(params, m_block).n_max;
        // It's possible to have n_block_max <= 0 (causal, Sq > Sk). Loading K can cause illegal memory access.
        if constexpr (Is_causal) {
            if (n_block_max <= 0) {
                scheduler_prefetch();
                return;
            }
        }

        Tensor sQ = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
        Tensor sVt = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVt{});

        // Pack: the scheduler's head index is the kv head.
        int const bidh_kv = Pack ? bidh : params.qhead_per_khead_divmod.divide(bidh);

        // Prepare the TMA loads
        uint32_t block_rank_in_cluster = cute::block_rank_in_cluster();
        constexpr uint32_t cluster_shape_x = get<0>(ClusterShape());
        uint2 cluster_local_block_id = {block_rank_in_cluster % cluster_shape_x, block_rank_in_cluster / cluster_shape_x};

        Tensor mQ = params.tma_load_Q.get_tma_tensor(params.shape_Q)(_, _, bidh, bidb);
        Tensor mK_TMA = params.tma_load_K.get_tma_tensor(params.shape_K)(_, _, bidh_kv, _);
        auto shape_V = make_shape(int32_t(kHeadDimV), get<0>(params.shape_K), get<2>(params.shape_K), get<3>(params.shape_K));
        Tensor mVt_TMA = params.tma_load_V.get_tma_tensor(shape_V)(_, _, bidh_kv, _);

        Tensor gQ = local_tile(mQ, select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));  // (M, K)
        Tensor gK_TMA = local_tile(mK_TMA, select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}, _));  // (N, K, _, _)
        Tensor gVt_TMA = local_tile(mVt_TMA, select<1, 2>(TileShape_MNK_PV{}), make_coord(_0{}, _, _));  // (K, N, _, _)

        auto block_tma_Q = params.tma_load_Q.get_slice(_0{});
        Tensor tQgQ = group_modes<0, 3>(block_tma_Q.partition_S(gQ));  // (TMA)
        Tensor tQsQ = group_modes<0, 3>(block_tma_Q.partition_D(sQ));  // (TMA)
        int const thread_idx = threadIdx.x % NumProducerThreads;
        if constexpr (!Pack) { if (thread_idx == 0) { prefetch(params.tma_load_Q, tQgQ); } }
        auto block_tma_K = params.tma_load_K.get_slice(cluster_local_block_id.x);
        Tensor tKgK_TMA = group_modes<0, 3>(block_tma_K.partition_S(gK_TMA));  // (TMA, k, batch)
        Tensor tKsK_TMA = group_modes<0, 3>(block_tma_K.partition_D(sK));  // (TMA, PIPE)
        auto block_tma_V = params.tma_load_V.get_slice(cluster_local_block_id.x);
        Tensor tVgVt_TMA = group_modes<0, 3>(block_tma_V.partition_S(gVt_TMA));  // (TMA, k, batch)
        Tensor tVsVt_TMA = group_modes<0, 3>(block_tma_V.partition_D(sVt));  // (TMA, PIPE)

        uint16_t mcast_mask_kv = 0;
        if constexpr (cute::is_same_v<GmemTiledCopyKV, SM90_TMA_LOAD_MULTICAST>) {
            auto block_layout = Layout<ClusterShape>{}; // (m,n) -> block_id
            for (int m = 0; m < size<0>(block_layout); ++m) {
                mcast_mask_kv |= (uint16_t(1) << block_layout(m, cluster_local_block_id.y, _0{}));
            }
        }

        auto load_K = [&] (int const n_block, auto const& smem_pipe_write) {
            pipeline_k.producer_acquire(smem_pipe_write);
            copy(params.tma_load_K.with(*pipeline_k.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_LAST),
                tKgK_TMA(_, n_block, bidb), tKsK_TMA(_, smem_pipe_write.index()));
        };

        auto load_V = [&] (int const n_block, auto const& smem_pipe_write) {
            pipeline_v.producer_acquire(smem_pipe_write);
            copy(params.tma_load_V.with(*pipeline_v.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_LAST),
                tVgVt_TMA(_, n_block, bidb), tVsVt_TMA(_, smem_pipe_write.index()));
        };

        // RECIPE §2.2: ascending tile order.
        int n_block = 0;
        bool should_load_KV = cute::elect_one_sync();

        if (should_load_KV) { load_K(n_block, smem_pipe_write); }

        // Wait for the MMA warpgroups to signal that smem_q is ready
        cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK + cutlass::NumThreadsPerWarp, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty) /*id*/);

        if (cute::elect_one_sync()) {
            shared_storage.pipelines.barrier_Q.arrive_and_expect_tx(TmaTransactionBytesQ);
            if constexpr (Pack) {
                // two 64-column halves (SmemLayoutQ: column half kh at element offset kh * kBlockM * 64)
                int const t0 = m_block * (kBlockM >> params.pack_log2g);
                auto* mbar = reinterpret_cast<uint64_t*>(&shared_storage.pipelines.barrier_Q);
                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    SM90_TMA_LOAD_5D::copy(&params.tma_q_pack, mbar, static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_FIRST),
                                           shared_storage.tensors.mainloop.smem_q.data() + kh * kBlockM * 64,
                                           kh * 64, 0, t0, bidh, bidb);
                }
            } else {
            copy(params.tma_load_Q.with(reinterpret_cast<typename cutlass::arch::ClusterTransactionBarrier::ValueType&>(shared_storage.pipelines.barrier_Q), 0 /*mcast_mask*/, TMA::CacheHintSm90::EVICT_FIRST),
                tQgQ, tQsQ);
            }
        }

        // Wait for the MMA WGs to signal that smem_v are ready and V can be copied from gmem
        // Need ClusterBarrier, not just NamedBarrier. Otherwise we might have CTA 0 finishing the
        // TMA store on O first, call TMA multicast load on V, before CTA 1 can finishing TMA store on O.
        shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);

        int n_block_prev = n_block;
        ++n_block;
        #pragma unroll 2
        for (; n_block < n_block_max; ++n_block) {
            PipelineState smem_pipe_write_v = smem_pipe_write; // copy the state, write_v is always 1 step behind
            ++smem_pipe_write;
            if (should_load_KV) {
                load_K(n_block, smem_pipe_write);
                load_V(n_block_prev, smem_pipe_write_v);
            }
            n_block_prev = n_block;
        }
        scheduler_prefetch();
        if (should_load_KV) { load_V(n_block_prev, smem_pipe_write); }
        ++smem_pipe_write;
        // At the end, all threads have the correct smem_pipe_write.
        ++work_idx;
        }
    }

    // Varlen producer: the dense load() with the sequence's tile range and raw TMA boxes (same pipeline protocol,
    // same transaction bytes, same shared-memory image).
    template <typename SchedulerPrefetch, typename SharedStorage>
    CUTLASS_DEVICE void
    load_varlen(Params const& params,
                MainloopPipelineK pipeline_k,
                MainloopPipelineV pipeline_v,
                PipelineState& smem_pipe_write,
                SharedStorage &shared_storage,
                SchedulerPrefetch const& scheduler_prefetch,
                cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
                int &work_idx,
                hetero_attn::SeqInfo const& s
                ) {
        int const m_block = get<0>(block_coord);
        int const bidh = get<1>(block_coord);
        int const bidb = get<2>(block_coord);
        ItemRange const item = item_range(params, tile_range_seq(params, m_block, s).n_max, get<3>(block_coord));
        int const n_block_max = item.n1;
        // No row of the block has a key (causal q_len > k_len, or k_len == 0), or (split path) the tile has no such
        // segment: nothing to load.
        if (n_block_max <= item.n0) {
            scheduler_prefetch();
            return;
        }
        // Pack: the scheduler's head index is the kv head.
        int const bidh_kv = Pack ? bidh : params.qhead_per_khead_divmod.divide(bidh);
        Element* const smem_k = shared_storage.tensors.mainloop.smem_k.data();
        Element* const smem_v = shared_storage.tensors.mainloop.smem_v.data();
        static_assert(cute::cosize_v<SmemLayoutK> == kStages * kBlockN * kHeadDim);
        static_assert(cute::cosize_v<SmemLayoutVt> == kStages * kBlockN * kHeadDimV);

        // One tile = kDChunks boxes [kBlockN keys][64 d] (SmemLayoutK / SmemLayoutVt: chunk c of stage st at element
        // offset st * kBlockN * kHeadDim + c * kBlockN * 64).
        auto issue = [&] (cute::TmaDescriptor const& desc, uint64_t* mbar, Element* dst, hetero_attn::KvCoord const& c) {
            #pragma unroll
            for (int kh = 0; kh < kDChunks; ++kh) {
                SM90_TMA_LOAD_4D::copy(&desc, mbar, static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_LAST),
                                       dst + kh * kBlockN * 64, kh * 64, bidh_kv, c.key, c.blk);
            }
        };
        hetero_attn::KvCoord coord_prev{0, 0};  // tile n_block_prev (its V follows its K by one step)
        auto load_K = [&] (int const n_block, auto const& smem_pipe_write) {
            // the block-table read goes first: it overlaps the wait for a free stage
            coord_prev = hetero_attn::kv_coord(params.varlen.d, s, bidb, n_block * kBlockN);
            pipeline_k.producer_acquire(smem_pipe_write);
            issue(params.varlen.tma_k, reinterpret_cast<uint64_t*>(pipeline_k.producer_get_barrier(smem_pipe_write)),
                  smem_k + smem_pipe_write.index() * (kBlockN * kHeadDim), coord_prev);
        };
        auto load_V = [&] (hetero_attn::KvCoord const& c, auto const& smem_pipe_write) {
            pipeline_v.producer_acquire(smem_pipe_write);
            issue(params.varlen.tma_v, reinterpret_cast<uint64_t*>(pipeline_v.producer_get_barrier(smem_pipe_write)),
                  smem_v + smem_pipe_write.index() * (kBlockN * kHeadDimV), c);
        };

        // RECIPE §2.2: ascending tile order.
        int n_block = item.n0;
        bool should_load_KV = cute::elect_one_sync();

        if (should_load_KV) { load_K(n_block, smem_pipe_write); }

        // Wait for the MMA warpgroups to signal that smem_q is ready
        cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK + cutlass::NumThreadsPerWarp, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty) /*id*/);

        if (cute::elect_one_sync()) {
            // kDChunks 64-column chunks (SmemLayoutQ: chunk kh at element offset kh * kBlockM * 64); packed row
            // r = (token r / G, head r % G), G = 1 when unpacked; the box is the map's rows (hetero_sm90_pack.cuh).
            hetero_sm90::PackMap const map = pack_map(params);
            shared_storage.pipelines.barrier_Q.arrive_and_expect_tx(uint32_t(map.rows() * kHeadDim * sizeof(Element)));
            int const t0 = s.q0 + m_block * map.tpb;
            auto* mbar = reinterpret_cast<uint64_t*>(&shared_storage.pipelines.barrier_Q);
            #pragma unroll
            for (int kh = 0; kh < kDChunks; ++kh) {
                SM90_TMA_LOAD_5D::copy(&params.tma_q_pack, mbar, static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_FIRST),
                                       shared_storage.tensors.mainloop.smem_q.data() + kh * kBlockM * 64,
                                       kh * 64, 0, t0, bidh, 0);
            }
        }

        // Wait for the MMA WGs to signal that smem_v are ready and V can be copied from gmem
        shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);

        ++n_block;
        #pragma unroll 2
        for (; n_block < n_block_max; ++n_block) {
            PipelineState smem_pipe_write_v = smem_pipe_write; // copy the state, write_v is always 1 step behind
            ++smem_pipe_write;
            if (should_load_KV) {
                hetero_attn::KvCoord const c_v = coord_prev;
                load_K(n_block, smem_pipe_write);
                load_V(c_v, smem_pipe_write_v);
            }
        }
        scheduler_prefetch();
        if (should_load_KV) { load_V(coord_prev, smem_pipe_write); }
        ++smem_pipe_write;
        // At the end, all threads have the correct smem_pipe_write.
        ++work_idx;
    }

    template <typename SharedStorage>
    CUTLASS_DEVICE void
    load_tail(MainloopPipelineK pipeline_k, MainloopPipelineV pipeline_v,
              PipelineState& smem_pipe_write, SharedStorage &shared_storage, int const work_idx) {
        // If we don't wait for barrier_O here, when using Cluster, CTA0 might exit early and CTA1 will
        // try to arrive on barrier_O of CTA0, causing "unspecified launch failure".
        shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);
        if (cute::elect_one_sync()) {
            pipeline_k.producer_tail(smem_pipe_write);
            pipeline_v.producer_tail(smem_pipe_write);
        }
    }

    CUTLASS_DEVICE void
    warp_scheduler_barrier_sync() {
        if constexpr (UseSchedulerBarrier) {
            cutlass::arch::NamedBarrier::sync(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) - 1 + flash::canonical_warp_group_idx_nosync() /*id*/);
        }
    }

    CUTLASS_DEVICE void
    warp_scheduler_barrier_arrive() {
        if constexpr (UseSchedulerBarrier) {
            int const cur_WG = flash::canonical_warp_group_idx_nosync() - 1;
            int const next_WG = 1 - cur_WG;
            cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) + next_WG /*id*/);
        }
    }

    CUTLASS_DEVICE void
    mma_init() {
        int warp_group_idx = flash::canonical_warp_group_idx_nosync();
        // Tell producers that smem_q is ready
        cutlass::arch::NamedBarrier::arrive(NumMmaThreadsQK + cutlass::NumThreadsPerWarp, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty) /*id*/);
        if constexpr (UseSchedulerBarrier) {
            // WG1 needs the very first signal to start
            if (warp_group_idx == 1) {
                cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) /*id*/);
            }
        }
    }

    // Raw register views of an accumulator fragment in the hetero_sm90 fragment convention.
    template <class FragC>
    CUTLASS_DEVICE static auto& frag_f32(FragC& t) {
        // ((2,2,J),1,1) with strides ((1,2,4),_,_): register k <-> (e, h, j) = (k%2, (k/2)%2, k/4); J = columns / 8
        // (16 for a 128-column fragment, 8 for the 64-key S tile, 32 for the 256-column O).
        using L = decltype(t.layout());
        static_assert(decltype(rank<0>(L{}))::value == 3);
        static_assert(decltype(size<0, 0>(L{}))::value == 2 && decltype(stride<0, 0>(L{}))::value == 1);
        static_assert(decltype(size<0, 1>(L{}))::value == 2 && decltype(stride<0, 1>(L{}))::value == 2);
        static_assert(decltype(stride<0, 2>(L{}))::value == 4);
        // (A width without its own wgmma atom -- the 80-key timing diagnostic -- is N-tiled 16-column atoms, atom-major:
        // the same k <-> (e, h, j = k / 4) map.)
        static_assert(decltype(size<1>(L{}))::value == 1);
        static_assert(decltype(size<2>(L{}))::value == 1 || decltype(stride<2>(L{}))::value == 4 * decltype(size<0, 2>(L{}))::value);
        static constexpr int kRegs = decltype(cosize(L{}))::value;
        static_assert(kRegs == 4 * decltype(size<0, 2>(L{}))::value * decltype(size<2>(L{}))::value);
        return *reinterpret_cast<float(*)[kRegs]>(raw_pointer_cast(t.data()));
    }

    template <typename SharedStorage, typename FrgTensorO>
    CUTLASS_DEVICE int
    mma(Params const& params,
        MainloopPipelineK pipeline_k,
        MainloopPipelineV pipeline_v,
        PipelineState& smem_pipe_read,
        FrgTensorO& tOrO,
        Softmax& softmax,
        int const thread_idx,
        int &work_idx,
        cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
        SharedStorage& shared_storage,
        VarlenWork const& vwork = {}   // Varlen only: the work tile's sequence
        ) {
        hetero_attn::SeqInfo const& vseq = vwork.seq;
        static_assert(is_rmem<FrgTensorO>::value, "O tensor must be rmem resident.");

        int const m_block = get<0>(block_coord);
        // Varlen: the sequence's own lengths; everything below is the dense program on them.
        hetero_sm90::TileRange const range = Varlen ? tile_range_seq(params, m_block, vseq) : tile_range(params, m_block);
        // The item's tiles [n_first, n_block_max): the whole tile, or one segment of it (split path).
        bool const split = is_split(params);
        ItemRange const item = item_range(params, range.n_max, get<3>(block_coord));
        int const n_first = item.n0;
        int const n_block_max = item.n1;
        // It's possible to have n_block_max <= 0. We don't want to load Q or change any barrier
        if constexpr (Is_causal || Varlen) {
            // no key at all: one item of the tile stores the +0 / -inf rows; a missing segment: nothing
            if (range.n_max <= 0) { return (split && get<3>(block_coord) != 0) ? -1 : 0; }
            if (n_block_max <= n_first) { return -1; }
        }
        int const n_mask = range.n_mask;
        int const seqlen_q = Varlen ? vseq.q_len : get<0>(params.shape_Q);
        int const seqlen_k = Varlen ? vseq.k_len : get<0>(params.shape_K);

        Tensor sQ = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
        Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVtMma{});

        static_assert(stride<0>(typename TiledMmaQK::ALayout{}) == 0 and
                      stride<0>(typename TiledMmaQK::BLayout{}) == 0 and
                      size<0>(typename TiledMmaQK::ALayout{}) == cutlass::NumThreadsPerWarpGroup and
                      size<0>(typename TiledMmaQK::BLayout{}) == cutlass::NumThreadsPerWarpGroup,
            "Stride of the first mode must be 0 and the size of the mode must be NumThreadsPerWarpGroup");
        Layout warp_group_thread_layout = make_layout(make_shape(Int<NumMmaWarpGroups>{}),
                                                      make_stride(Int<cutlass::NumThreadsPerWarpGroup>{}));

        int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);
        TiledMmaQK tiled_mma_qk;
        TiledMmaPV tiled_mma_pv;
        auto wg_mma_qk = tiled_mma_qk.get_slice(warp_group_thread_layout(warp_group_idx));
        auto wg_mma_pv = tiled_mma_pv.get_slice(warp_group_thread_layout(warp_group_idx));

        // Allocate "fragments/descriptors"
        Tensor tSrQ = wg_mma_qk.partition_fragment_A(sQ);
        Tensor tSrK = wg_mma_qk.partition_fragment_B(sK);
        Tensor tOrV = wg_mma_pv.partition_fragment_B(sV);

        auto consumer_wait = [](auto& pipeline, auto& smem_pipe_read) {
            auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
            pipeline.consumer_wait(smem_pipe_read, barrier_token);
        };

        // Fragment coordinates (RECIPE layout note in hetero_sm90_softmax.cuh): consumer thread t owns rows
        // 64*(t/128) + 16*((t%128)/32) + (t%32)/4 + {0, 8} of the block and key columns 8j + 2*(t%4) + e.
        int const row0 = m_block * kBlockM + (thread_idx / 128) * 64 + ((thread_idx % 128) / 32) * 16 + (thread_idx % 32) / 4;
        int const colq = 2 * (thread_idx % 4);
        // Pack: packed row p = token * G + g -> the query index of the thread's rows is p >> log2(G); Varlen: any
        // G through the tile row map (a padding row has a token index beyond every sequence).
        int tok0 = row0, tok1 = row0 + 8;
        if constexpr (Pack && Varlen) {
            hetero_sm90::PackMap const map = pack_map(params);
            tok0 = map.token(m_block, row0 - m_block * kBlockM);
            tok1 = map.token(m_block, row0 - m_block * kBlockM + 8);
        } else if constexpr (Pack) {
            tok0 = row0 >> params.pack_log2g;
            tok1 = (row0 + 8) >> params.pack_log2g;
        }
        auto apply_mask = [&](auto& tSrS, int const n_block) {
            if constexpr (Pack) {
                hetero_sm90::mask_tile_rows<Is_causal, kNJ>(frag_f32(tSrS), tok0, tok1, n_block * kBlockN + colq, seqlen_q, seqlen_k);
            } else {
                hetero_sm90::mask_tile<Is_causal, kNJ>(frag_f32(tSrS), row0, n_block * kBlockN + colq, seqlen_q, seqlen_k);
            }
        };

        auto &barrier_Q = shared_storage.pipelines.barrier_Q;
        barrier_Q.wait(work_idx % 2);
        HETERO_TRACE_X(thread_idx, work_idx, 2, n_block_max);

        float alpha[2];
        // ---- tile 0: S = QK^T, mask, softmax; P stays in registers until PV(0) is issued next step
        Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
        consumer_wait(pipeline_k, smem_pipe_read);
        flash::gemm</*zero_init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
        warpgroup_wait<0>();
        HETERO_TRACE(thread_idx, work_idx, 3);
        pipeline_k.consumer_release(smem_pipe_read);
        apply_mask(tSrS, n_first);
        softmax.tile(frag_f32(tSrS), alpha);   // alpha of tile 0 is never applied: O starts from the zero seed
        Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMmaPV>(tSrS.layout()));
        Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
        static_assert(decltype(cosize(tOrP.layout()))::value == 4 * kNJ);
        // FA3 converts with identical register layouts on both sides, i.e. P register k = bf16(S register k).
        auto& tOrP_u32 = *reinterpret_cast<uint32_t(*)[2 * kNJ]>(raw_pointer_cast(tOrP.data()));
        Softmax::pack_p(frag_f32(tSrS), tOrP_u32);

        // RECIPE §2.3 step 8: the first PV of the row is issued with accumulate off (wgmma scale-d = 0).
        // flash::gemm<zero_init=false> uses the current accumulate_ for its first K16 step. (The clear is
        // hygiene only: with scale-d = 0 the old accumulator is not read.)
        tiled_mma_pv.accumulate_ = GMMA::ScaleOut::Zero;
        clear(tOrO);

        // RECIPE §2.6 (Seg only): segment leaves are folded per row in-CTA. seg_next = first tile of the next
        // segment; seg_k = index of the segment being accumulated.
        Fold fold;
        int seg_next = 0, seg_k = 0;
        if constexpr (Seg) {
            if (!split) {
            if constexpr (Pack) {
                fold.init_rows(params.seg_ws, blockIdx.x, params.seg_nslots, thread_idx, params.seg_tiles, n_block_max,
                               tok0, tok1, seqlen_q, seqlen_k, Is_causal, params.scale_log2);
            } else {
                fold.init(params.seg_ws, blockIdx.x, params.seg_nslots, thread_idx, params.seg_tiles, n_block_max,
                          row0, seqlen_q, seqlen_k, Is_causal, params.scale_log2);
            }
            }
            // split path: the item ends where the next segment would begin (no boundary inside an item)
            seg_next = n_first + params.seg_tiles;
        }

        // Each step does gemm0 for tile n_block, gemm1 for tile n_block - 1, and softmax for tile n_block.
        auto fwd_step = [&](int const n_block, auto mask_type) {
            static constexpr bool Mask = decltype(mask_type)::value;
            PipelineState smem_pipe_read_v(smem_pipe_read.index(), smem_pipe_read.phase(), smem_pipe_read.count());
            ++smem_pipe_read;
            Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
            if (!UseSchedulerBarrier || warp_group_idx == 0) { consumer_wait(pipeline_k, smem_pipe_read); }
            warp_scheduler_barrier_sync();
            flash::gemm</*zero_init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
            if (!UseSchedulerBarrier || warp_group_idx == 0) { consumer_wait(pipeline_v, smem_pipe_read_v); }
            flash::gemm</*zero_init=*/false, /*wg_wait=*/-1>(tiled_mma_pv, tOrP, tOrV(_, _, _, smem_pipe_read_v.index()), tOrO);
            warp_scheduler_barrier_arrive();
            warpgroup_wait<1>();
            pipeline_k.consumer_release(smem_pipe_read);  // release K
            if constexpr (Mask) { apply_mask(tSrS, n_block); }
            // §2.6.2: tile n_block opens a new segment -> the finished leaf keeps (M, L); fresh state from here.
            bool const seg_boundary = Seg && n_block == seg_next;
            float leaf_M[2], leaf_L[2];
            if (seg_boundary) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    leaf_M[h] = softmax.M[h]; leaf_L[h] = softmax.L[h];
                    softmax.M[h] = -__int_as_float(0x7f800000); softmax.L[h] = 0.0f;
                }
            }
            softmax.tile(frag_f32(tSrS), alpha);
            warpgroup_wait<0>();
            pipeline_v.consumer_release(smem_pipe_read_v);  // release V
            Softmax::pack_p(frag_f32(tSrS), tOrP_u32);
            if constexpr (Seg) {
                if (seg_boundary) {
                    // O = leaf seg_k (PV(n_block - 1) has landed). Fold it, then PV(n_block) starts the next leaf
                    // with accumulate off (wgmma scale-d = 0); no rescale.
                    fold.leaf(seg_k, frag_f32(tOrO), leaf_M, leaf_L);
                    tiled_mma_pv.accumulate_ = GMMA::ScaleOut::Zero;
                    ++seg_k;
                    seg_next += params.seg_tiles;
                    return;
                }
            }
            // O (tiles < n_block) *= alpha(n_block); PV(n_block) is added next step.
            if constexpr (SkipUnitRescale) {
                // alpha == 1 is an exact no-op of mul.rn.f32, so skipping is legal (RECIPE §2.3 step 8).
                if (__any_sync(0xffffffffu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
                    Softmax::template rescale_o<kND>(frag_f32(tOrO), alpha);
                }
            } else {
                Softmax::template rescale_o<kND>(frag_f32(tOrO), alpha);
            }
        };

        int n_block = n_first + 1;
        int const n_nomask = n_mask < n_block_max ? n_mask : n_block_max;
        #pragma unroll 1
        for (; n_block < n_nomask; ++n_block) {
            fwd_step(n_block, cute::false_type{});
        }
        #pragma unroll 1
        for (; n_block < n_block_max; ++n_block) {
            fwd_step(n_block, cute::true_type{});
        }

        // Tell producers that smem_q is ready
        cutlass::arch::NamedBarrier::arrive(NumMmaThreadsQK + cutlass::NumThreadsPerWarp, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty) /*id*/);
        consumer_wait(pipeline_v, smem_pipe_read);
        flash::gemm</*zero_init=*/false, /*wg_wait=*/-1>(tiled_mma_pv, tOrP, tOrV(_, _, _, smem_pipe_read.index()), tOrO);
        warpgroup_wait<0>();
        pipeline_v.consumer_release(smem_pipe_read);  // release V, otherwise producers will hang
        ++smem_pipe_read;
        HETERO_TRACE(thread_idx, work_idx, 4);
        ++work_idx;
        // §2.6.3-4: O = leaf of the block's last segment; fold it with the pending nodes -> tree root per row.
        if constexpr (Seg) { if (!split) { fold.finish(frag_f32(tOrO), softmax.M, softmax.L); } }
        return 1;
    }

};

} // namespace flash
