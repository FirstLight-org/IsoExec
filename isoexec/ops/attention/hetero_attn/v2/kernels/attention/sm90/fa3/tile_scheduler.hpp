/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 * Derived from flash-attention/hopper/tile_scheduler.hpp (BSD-3-Clause, see LICENSE).
 * Kept: StaticPersistentTileScheduler (non-causal) and DynamicPersistentTileScheduler (causal, LPT
 * + L2 swizzle), without Split / PackGQA / Varlen. Scheduling is ownership only (RECIPE §2.5).
 * IsoExec (variable-length entry): VarlenPersistentTileScheduler, derived from FA3's
 * VarlenDynamicPersistentTileScheduler (no Split, no prepare pass): the tile list of a call is the
 * concatenation over sequences of (m blocks of the sequence) x (heads), found on the device from
 * cu_seqlens_q, so no tile is empty and the host never reads a length.
 ******************************************************************************/

#pragma once

#include "cutlass/fast_math.h"
#include "cutlass/arch/barrier.h"

#include "named_barrier.hpp"
#include "utils.h"
#include "hetero_varlen.cuh"

namespace flash {

struct TileSchedulerArguments {
    int const num_blocks, num_head, num_batch;
    int const qhead_per_khead;
    int const seqlen_k, headdim, headdim_v, element_size;  // Used to calculate L2 swizzling
    int* const tile_count_semaphore = nullptr;
};

class StaticPersistentTileScheduler {

public:

    using SharedStorage = int;
    using Arguments = TileSchedulerArguments;

    struct Params {
        int total_blocks;
        cutlass::FastDivmod m_block_divmod, head_divmod;
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        return {args.num_blocks * args.num_head * args.num_batch,
                cutlass::FastDivmod(args.num_blocks), cutlass::FastDivmod(args.num_head)};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        return {uint32_t(num_sm)};
    }

    struct WorkTileInfo {
        int tile_idx;

        CUTLASS_DEVICE
        bool
        is_valid(Params const& params) const {
            return tile_idx < params.total_blocks;
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& params) const {
            int block, bidh, bidb;
            bidb = params.head_divmod.divmod(bidh, params.m_block_divmod.divmod(block, tile_idx));
            return {block, bidh, bidb, 0};
        }

    };

    CUTLASS_DEVICE
    StaticPersistentTileScheduler(SharedStorage* const smem_scheduler) {};

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        return {int(blockIdx.x)};
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {}

    CUTLASS_DEVICE
    void
    prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& params, WorkTileInfo const& current_work) const {
        return {current_work.tile_idx + int(gridDim.x)};
    }

};

template<int NumMmaThreads=2 * cutlass::NumThreadsPerWarpGroup, int NumProducerThreads=cutlass::NumThreadsPerWarp>
class DynamicPersistentTileScheduler {

    // Longest-processing-time-first over m blocks, in L2-sized sections of (head, batch).
    // SMs claim the next tile by incrementing a semaphore (zeroed before every launch).
    static constexpr int NumThreads = NumMmaThreads + NumProducerThreads;

public:
    using SharedStorage = int;
    using Arguments = TileSchedulerArguments;

protected:
    SharedStorage* const tile_count_smem;

public:

    struct Params {
        int const total_blocks;
        cutlass::FastDivmod const m_block_divmod, head_divmod;
        cutlass::FastDivmod const l2_minor_divmod, l2_major_divmod;
        cutlass::FastDivmod const l2_minor_residual_divmod;
        int const num_hb_quotient;
        int* const tile_count_semaphore;
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        long long const size_one_kv_head = long(args.seqlen_k) * long(args.headdim + args.headdim_v) * long(args.element_size);
        int const size_l2 = 32 * 1024 * 1024;  // 32 MB for K & V
        auto find_log2_floor = [&](int n) { return 31 - cutlass::clz(n); };
        int const swizzle = (size_l2 < size_one_kv_head ? 1 : (1 << find_log2_floor(size_l2 / size_one_kv_head))) * args.qhead_per_khead;
        int const num_hb_remainder = (args.num_head * args.num_batch) % swizzle;
        int const num_split_blocks = args.num_blocks;
        assert(args.tile_count_semaphore != nullptr);
        return {num_split_blocks * args.num_head * args.num_batch,
                cutlass::FastDivmod(args.num_blocks), cutlass::FastDivmod(args.num_head),
                cutlass::FastDivmod(swizzle), cutlass::FastDivmod(swizzle * num_split_blocks),
                // don't divide by 0
                cutlass::FastDivmod(num_hb_remainder > 0 ? num_hb_remainder : 1),
                (args.num_head * args.num_batch) / swizzle,
                args.tile_count_semaphore};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        return {uint32_t(num_sm)};
    }

    struct WorkTileInfo {
        int tile_idx;

        CUTLASS_DEVICE
        bool
        is_valid(Params const& params) const {
            return tile_idx < params.total_blocks;
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& params) const {
            int block, bidh, bidb;
            int l2_mod, bidhb, bidhb_residual;
            bidhb = params.l2_major_divmod.divmod(l2_mod, tile_idx);
            if (bidhb < params.num_hb_quotient) {
                block = params.l2_minor_divmod.divmod(bidhb_residual, l2_mod);
            } else {
                block = params.l2_minor_residual_divmod.divmod(bidhb_residual, l2_mod);
            }
            bidb = params.head_divmod.divmod(bidh, bidhb * params.l2_minor_divmod.divisor + bidhb_residual);
            // Longest-processing-time-first
            block = params.m_block_divmod.divisor - 1 - block;
            return {block, bidh, bidb, 0};
        }

    };

    CUTLASS_DEVICE
    DynamicPersistentTileScheduler(SharedStorage* const smem_scheduler) : tile_count_smem(smem_scheduler) {};

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        return {int(blockIdx.x)};
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {
        flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
    }

    CUTLASS_DEVICE
    void
    prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {
        if (threadIdx.x % NumProducerThreads == 0) {
            current_work.tile_idx = atomicAdd(params.tile_count_semaphore, 1) + int(gridDim.x);
        }
    }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& params, WorkTileInfo const& current_work) const {
        if constexpr (IsProducerWarp) {
            // thread 0 already has the right tile_idx, just need to broadcast to the rest of warp 0
            int new_tile_idx = __shfl_sync(0xffffffff, current_work.tile_idx, 0 /*lane*/);
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
            if (threadIdx.x % NumProducerThreads == 0) {
                *tile_count_smem = current_work.tile_idx;
            }
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // TileCountSmemFull
            return {new_tile_idx};
        } else {
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // TileCountSmemFull
            int tile_idx = *tile_count_smem;
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
            return {tile_idx};
        }
    }

};

// ---------------------------------------------------------------------------------------------------------
// Variable-length calls (IsoExec; ownership only). Tile index space: sequence-major; inside sequence b the
// ceil(q_len_b / rows) * num_head tiles are laid out in sections of `group` heads (the q heads of one kv head
// when unpacked, so consecutive tiles share K/V in L2), block-major inside a section, longest block first when
// LPT (causal). CTAs claim indices from a semaphore (zeroed before every launch); the producer warp maps an
// index to (block, head, sequence) by scanning cu_seqlens_q 31 sequences at a time from its previous sequence
// (indices claimed by one CTA only grow), and hands the work tile to the consumers through shared memory
// TOGETHER WITH the sequence's (q0, q_len, k_len, k0): the producer warp is the only reader of the length
// tensors, the 256 consumer threads take them from shared memory.
// A sequence whose k_len exceeds the host bound `max_seqlen_k` (which chose the kernel and sized the SegFold
// workspace) is POISONED: k_len = -1, no key is loaded and the epilogue writes NaN to its rows (loud, memory safe).
struct VarlenSchedulerArguments {
    int const num_head;       // heads of the tile grid (Hq unpacked, Hkv packed)
    int const num_batch;      // sequences
    int const group;          // heads per L2 section (Hq / Hkv unpacked, 1 packed)
    int const rows;           // query tokens per m block (kBlockM unpacked, kBlockM / G packed)
    hetero_attn::VarlenDesc const varlen;  // device memory: cu_q [num_batch + 1], seq_k, block table
    int const max_seqlen_k;
    int* const tile_count_semaphore;
    // Split path (hetero_sm90_split.cuh): nsplit > 1 = one work item per (tile, segment k < nsplit), item index =
    // tile index * nsplit + k; split_cap = tile slots of the leaf workspace (a tile beyond it is poisoned).
    int const nsplit = 1;
    int const split_cap = 0;
};

// What the kernel hands to the mainloop / epilogue with a variable-length work tile.
struct VarlenWork {
    hetero_attn::SeqInfo seq{};  // k_len = -1: poisoned
    int tile_ord = 0;            // compact index of the work tile in the call (split path: its workspace slot)
};

template<int NumMmaThreads=2 * cutlass::NumThreadsPerWarpGroup, int NumProducerThreads=cutlass::NumThreadsPerWarp, bool LPT=false>
class VarlenPersistentTileScheduler {

    static constexpr int NumThreads = NumMmaThreads + NumProducerThreads;
    static_assert(NumProducerThreads == cutlass::NumThreadsPerWarp, "the scan uses one full warp");

public:
    struct SharedStorage { int4 tile; int4 seq; int4 ext; };
    using Arguments = VarlenSchedulerArguments;

protected:
    SharedStorage* const work_info_smem;

public:

    struct Params {
        int const num_head, num_batch, group, rows;
        hetero_attn::VarlenDesc const varlen;
        int const max_seqlen_k;
        int const* const cu_q;
        int* const tile_count_semaphore;
        int const nsplit, split_cap;
    };

    static Params
    to_underlying_arguments(VarlenSchedulerArguments const& args) {
        assert(args.tile_count_semaphore != nullptr);
        return {args.num_head, args.num_batch, args.group, args.rows, args.varlen, args.max_seqlen_k,
                args.varlen.cu_q, args.tile_count_semaphore, args.nsplit > 1 ? args.nsplit : 1, args.split_cap};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        return {uint32_t(num_sm)};
    }

    struct WorkTileInfo {
        int tile_idx;   // first tile index of sequence bidb
        int block, bidh, bidb;
        hetero_attn::SeqInfo seq{};  // sequence bidb (k_len = -1: poisoned, see above)
        int split = 0;     // split path: the item's segment k
        int tile_ord = 0;  // the tile's index in the call's tile list
        int claim = 0;     // producer lane 0 only: the next claimed item index (prefetch_next_work)

        CUTLASS_DEVICE
        bool
        is_valid(Params const& params) const {
            return bidb < params.num_batch;
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& params) const {
            return {block, bidh, bidb, split};
        }

        CUTLASS_DEVICE VarlenWork work() const { return {seq, tile_ord}; }
    };

    CUTLASS_DEVICE
    VarlenPersistentTileScheduler(SharedStorage* const smem_scheduler) : work_info_smem(smem_scheduler) {};

    template <class T>
    CUTLASS_DEVICE static T warp_prefix_sum(T val) {
        int const lane = threadIdx.x % cutlass::NumThreadsPerWarp;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 1; i < cutlass::NumThreadsPerWarp; i <<= 1) {
            T partial_sum = __shfl_up_sync(0xffffffff, val, i);
            if (lane >= i) { val += partial_sum; }
        }
        return val;
    }

    // All 32 lanes of the producer warp. `current` = a work tile of this CTA whose tile index is <= the item's.
    CUTLASS_DEVICE
    WorkTileInfo
    tile_idx_to_work_tile(Params const& params, int next_item_idx, WorkTileInfo const& current) const {
        int const lane = threadIdx.x % cutlass::NumThreadsPerWarp;
        int const next_tile_idx = params.nsplit == 1 ? next_item_idx : next_item_idx / params.nsplit;
        int const split = next_item_idx - next_tile_idx * params.nsplit;
        // lane l < 31: m blocks of sequence bidb_start + l; lane 31: 0 (its prefix sum is the group total)
        auto get_num_m_blocks = [&] (int bidb_start) {
            int const batch_idx = lane + bidb_start;
            int const cur = batch_idx <= params.num_batch ? params.cu_q[batch_idx] : 0;
            int const next = __shfl_down_sync(0xffffffff, cur, 1);
            int const seqlen = next - cur;
            return batch_idx < params.num_batch && lane < cutlass::NumThreadsPerWarp - 1 && seqlen > 0
                ? (seqlen + params.rows - 1) / params.rows : 0;
        };
        int num_m_blocks = get_num_m_blocks(current.bidb);
        int num_m_blocks_cumulative = warp_prefix_sum(num_m_blocks);
        int m_blocks_in_group = __shfl_sync(0xffffffff, num_m_blocks_cumulative, cutlass::NumThreadsPerWarp - 1);
        int group_end_tile = current.tile_idx + m_blocks_in_group * params.num_head;  // same for all lanes
        int bidb = current.bidb;
        while (group_end_tile <= next_tile_idx) {
            bidb += cutlass::NumThreadsPerWarp - 1;
            if (bidb >= params.num_batch) {
                return {next_tile_idx, 0, 0, params.num_batch, hetero_attn::SeqInfo{0, 0, 0, 0}};
            }
            num_m_blocks = get_num_m_blocks(bidb);
            num_m_blocks_cumulative = warp_prefix_sum(num_m_blocks);
            m_blocks_in_group = __shfl_sync(0xffffffff, num_m_blocks_cumulative, cutlass::NumThreadsPerWarp - 1);
            group_end_tile += m_blocks_in_group * params.num_head;
        }
        int group_start_tile = group_end_tile - m_blocks_in_group * params.num_head;
        // the sequence holding the tile = the first one whose end is beyond it
        int const batch_idx_in_group = __popc(__ballot_sync(0xffffffff, group_start_tile + num_m_blocks_cumulative * params.num_head <= next_tile_idx));
        bidb += batch_idx_in_group;
        num_m_blocks = __shfl_sync(0xffffffff, num_m_blocks, batch_idx_in_group);
        group_start_tile += (batch_idx_in_group == 0 ? 0 : __shfl_sync(0xffffffff, num_m_blocks_cumulative, batch_idx_in_group - 1)) * params.num_head;
        int const mh_block = next_tile_idx - group_start_tile;
        // sections of `group` heads, block-major inside a section (num_head % group == 0)
        int const mh_in_section = params.group * num_m_blocks;
        int const section_idx = mh_block / mh_in_section;
        int const l2_mod = mh_block - section_idx * mh_in_section;
        int block = l2_mod / params.group;
        int const bidh = section_idx * params.group + (l2_mod - block * params.group);
        if constexpr (LPT) { block = num_m_blocks - 1 - block; }
        hetero_attn::SeqInfo seq = hetero_attn::seq_info(params.varlen, bidb);
        if (seq.k_len > params.max_seqlen_k) { seq.k_len = -1; }
        // split path: a tile without a workspace slot (the host bound max_seqlen_q was understated) cannot be served
        if (params.nsplit > 1 && next_tile_idx >= params.split_cap) { seq.k_len = -1; }
        return {group_start_tile, block, bidh, bidb, seq, split, next_tile_idx};
    }

    CUTLASS_DEVICE static SharedStorage pack_info(WorkTileInfo const& w) {
        return {make_int4(w.tile_idx, w.block, w.bidh, w.bidb), make_int4(w.seq.q0, w.seq.q_len, w.seq.k_len, w.seq.k0),
                make_int4(w.split, w.tile_ord, 0, 0)};
    }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        if constexpr (IsProducerWarp) {
            WorkTileInfo work_info = tile_idx_to_work_tile(params, int(blockIdx.x), {0, 0, 0, 0});
            if (threadIdx.x % cutlass::NumThreadsPerWarp == 0) {
                *work_info_smem = pack_info(work_info);
            }
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // WorkInfoFull
            return work_info;
        } else {
            return get_next_work<false>(params, {0, 0, 0, 0});
        }
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {}  // the consumers' first read is get_initial_work

    CUTLASS_DEVICE
    void
    prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {
        if (threadIdx.x % NumProducerThreads == 0) {
            current_work.claim = atomicAdd(params.tile_count_semaphore, 1) + int(gridDim.x);
        }
    }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& params, WorkTileInfo const& current_work) const {
        if constexpr (IsProducerWarp) {
            // lane 0 holds the claimed index
            int const new_tile_idx = __shfl_sync(0xffffffff, current_work.claim, 0 /*lane*/);
            WorkTileInfo work_info = tile_idx_to_work_tile(params, new_tile_idx, current_work);
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // WorkInfoEmpty
            if (threadIdx.x % cutlass::NumThreadsPerWarp == 0) {
                *work_info_smem = pack_info(work_info);
            }
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // WorkInfoFull
            return work_info;
        } else {
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // WorkInfoFull
            SharedStorage const w = *work_info_smem;
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // WorkInfoEmpty
            return WorkTileInfo{w.tile.x, w.tile.y, w.tile.z, w.tile.w, hetero_attn::SeqInfo{w.seq.x, w.seq.y, w.seq.z, w.seq.w},
                                w.ext.x, w.ext.y};
        }
    }

};

} // namespace flash
