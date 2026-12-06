"""BF16 input gradients from original named expert weights in the stable receive-row order."""
import torch
import triton
import triton.language as tl


@triton.jit
def _input_grad(DY, PTRS, Tiles, DX, K: tl.constexpr, N: tl.constexpr, FIELDS: tl.constexpr,
                DY_ROW: tl.constexpr, DY_COL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                EXPERTS: tl.constexpr = 0, FORWARD_TILE: tl.constexpr = 0):
    tile = tl.program_id(0)
    if FORWARD_TILE:
        grouped = tile // (FORWARD_TILE // BM)
        expert = tl.load(Tiles + 3 * grouped)
        start = tl.load(Tiles + 3 * grouped + 1) + tile % (FORWARD_TILE // BM) * BM
        end = tl.load(Tiles + 3 * grouped + 2)
        if start >= end:
            return
    elif EXPERTS:
        # The forward route plan already owns the offsets. Look up this projection's BM-row
        # block directly instead of copying a second (expert, first row, end row) table.
        e = tl.arange(0, triton.next_power_of_2(EXPERTS))
        lo = tl.load(Tiles + e, e < EXPERTS, other=0)
        hi = tl.load(Tiles + e + 1, e < EXPERTS, other=0)
        blocks = tl.cdiv(hi - lo, BM)
        prefix = tl.cumsum(blocks) - blocks
        match = (prefix <= tile) & (tile < prefix + blocks)
        expert = tl.sum(tl.where(match, e, 0))
        start = tl.sum(tl.where(match, lo + (tile - prefix) * BM, 0))
        end = tl.sum(tl.where(match, hi, 0))
    else:
        expert = tl.load(Tiles + 3 * tile)
        start = tl.load(Tiles + 3 * tile + 1)
        end = tl.load(Tiles + 3 * tile + 2)
    m = start + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    # Swapping the operands places output features on the wide matrix-instruction axis.
    combined = tl.full((BN, BM), 0., tl.float32)
    for field in tl.static_range(FIELDS):
        if EXPERTS:
            address = PTRS[field].to(tl.uint64)
            for e in tl.static_range(1, EXPERTS):
                address = tl.where(expert == e, PTRS[FIELDS * e + field].to(tl.uint64), address)
            weight = address.to(tl.pointer_type(tl.bfloat16))
        else:
            weight = tl.load(PTRS + FIELDS * expert + field).to(tl.pointer_type(tl.bfloat16))
        acc = tl.full((BN, BM), 0., tl.float32)
        for step in range(tl.cdiv(K, BK)):
            k = step * BK + tl.arange(0, BK)
            wt = tl.load(weight + n[:, None] + k[None, :] * N, (n < N)[:, None] & (k < K)[None, :], other=0.)
            grad = tl.load(DY + (field * K + k[:, None]) * DY_COL + m[None, :] * DY_ROW,
                           (k < K)[:, None] & (m < end)[None, :], other=0.)
            acc = tl.dot(wt, grad, acc)
        part = acc.to(tl.bfloat16).to(tl.float32)
        if field == 0:
            combined = part
        else:
            combined = combined + part
    tl.store(DX + m[None, :] * N + n[:, None], combined, (m < end)[None, :] & (n < N)[:, None])


@triton.jit
def _tma_input_grad(DY, WS, Offsets, DX, K: tl.constexpr, N: tl.constexpr, FIELDS: tl.constexpr,
                    EXPERTS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0)
    e = tl.arange(0, triton.next_power_of_2(EXPERTS))
    lo = tl.load(Offsets + e, e < EXPERTS, other=0)
    hi = tl.load(Offsets + e + 1, e < EXPERTS, other=0)
    blocks = tl.cdiv(hi - lo, BM)
    first = tl.cumsum(blocks) - blocks
    match = (first <= tile) & (tile < first + blocks)
    expert = tl.sum(tl.where(match, e, 0))
    start = tl.sum(tl.where(match, lo + (tile - first) * BM, 0))
    end = tl.sum(tl.where(match, hi, 0))
    col = tl.program_id(1) * BN
    combined = tl.full((BN, BM), 0., tl.float32)
    for field in tl.static_range(FIELDS):
        desc = WS[field]
        for i in tl.static_range(1, EXPERTS):
            if expert == i:
                desc = WS[i * FIELDS + field]
        acc = tl.full((BN, BM), 0., tl.float32)
        for step in range(tl.cdiv(K, BK)):
            # TMA consumes each named BF16 parameter in its checkpoint [out,in] layout.
            # Out-of-expert token columns have no path to the masked output rows.
            w = desc.load([step * BK, col])
            d = DY.load([start, field * K + step * BK])
            acc = tl.dot(tl.trans(w), tl.trans(d), acc)
        part = acc.to(tl.bfloat16).to(tl.float32)
        if field == 0:
            combined = part
        else:
            combined = combined + part
    n = col + tl.arange(0, BN)
    m = start + tl.arange(0, BM)
    tl.store(DX + n[:, None] + m[None, :] * N, combined, (m < end)[None, :] & (n < N)[:, None])


def _tma(dy, weights, bounds, offsets, fields, width, out, block_m, block_n, block_k, map_record):
    from triton.tools.tensor_descriptor import TensorDescriptor

    experts = len(bounds) - 1
    if bounds[-1] == bounds[0]:
        return out
    grad = TensorDescriptor.from_tensor(dy, [block_m, block_k])
    descriptors = None if map_record is None else map_record.input_gradient
    if descriptors is None:
        descriptors = tuple(TensorDescriptor.from_tensor(w.detach(), [block_k, block_n]) for w in weights)
        if map_record is not None:
            map_record.input_gradient = descriptors
    # Each field uses one inline CUtensorMap per expert. Balance the batches to
    # avoid launching a final mostly empty group of maps. Device offsets remain
    # absolute, so the separate grids write disjoint token rows without a gather.
    cohort_size = triton.cdiv(experts, triton.cdiv(experts, 16))
    for first in range(0, experts, cohort_size):
        end = min(first + cohort_size, experts)
        blocks = sum(triton.cdiv(b - a, block_m) for a,b in zip(bounds[first:end], bounds[first + 1:end + 1]))
        if blocks:
            _tma_input_grad[(blocks, triton.cdiv(out.size(1), block_n))](
                grad, descriptors[first * fields:end * fields], offsets[first:end + 1], out, width,
                out.size(1), fields, end - first, block_m, block_n, block_k, num_warps=4,
                num_stages=4, enable_fp_fusion=False)
    return out


def input_grad(dy, weights, bounds, fields, width, *, offsets=None, use_tma=False, map_record=None, route_tiles=None):
    if (any(w.stride() != (w.size(1), 1) for w in weights) or
            dy.shape[1] != fields * width or any(w.shape != weights[0].shape for w in weights)):
        return None
    block_m, block_n, block_k = 32, 128, 64
    out = dy.new_empty((dy.size(0), weights[0].size(1)))
    experts = len(bounds) - 1
    # Large owners otherwise load every weight with scalar global instructions. Pay for
    # a new descriptor cohort only when it can supply at least one full SM wave.
    if experts > 16 and fields == 2 and dy.is_cuda:
        sms = torch.cuda.get_device_properties(dy.device).multi_processor_count
        cohorts = triton.cdiv(experts, 16)
        ctas = sum(triton.cdiv(b-a, block_m) for a,b in zip(bounds, bounds[1:])) * triton.cdiv(out.size(1), block_n)
        use_tma = use_tma or ctas >= cohorts * sms
    if (use_tma and fields == 2 and offsets is not None and experts > 0 and dy.stride(1) == 1
            and dy.stride(0) % 8 == 0 and dy.data_ptr() % 16 == 0
            and all(w.data_ptr() % 16 == 0 for w in weights)):
        return _tma(dy, weights, bounds, offsets, fields, width, out, block_m, block_n, block_k, map_record)
    if offsets is not None and 1 <= experts <= 16:
        blocks = sum(triton.cdiv(hi - lo, block_m) for lo, hi in zip(bounds, bounds[1:]))
        if blocks:
            _input_grad[(blocks, triton.cdiv(out.size(1), block_n))](
                dy, tuple(weights), offsets, out, width, out.size(1), fields, dy.stride(0), dy.stride(1),
                block_m, block_n, block_k, experts, num_warps=4, num_stages=4, enable_fp_fusion=False)
        return out
    if route_tiles is not None:
        from .ops import BLOCK_M

        source_tiles = sum(triton.cdiv(hi - lo, BLOCK_M) for lo, hi in zip(bounds, bounds[1:]))
        if source_tiles:
            pointers = None if map_record is None else map_record.weight_pointers
            if pointers is None:
                pointers = torch.tensor([w.data_ptr() for w in weights], device=dy.device, dtype=torch.int64)
                if map_record is not None:
                    map_record.weight_pointers = pointers
            _input_grad[(source_tiles * (BLOCK_M // block_m), triton.cdiv(out.size(1), block_n))](
                dy, pointers, route_tiles, out, width, out.size(1), fields, dy.stride(0), dy.stride(1),
                block_m, block_n, block_k, 0, BLOCK_M, num_warps=4, num_stages=4, enable_fp_fusion=False)
        return out
    tiles = [(e, start, hi) for e, (lo, hi) in enumerate(zip(bounds, bounds[1:]))
             for start in range(lo, hi, block_m)]
    if not tiles:
        return out
    t = torch.tensor(tiles, dtype=torch.int32, device=dy.device)
    ptrs = torch.tensor([w.data_ptr() for w in weights], dtype=torch.int64, device=dy.device)
    _input_grad[(len(tiles), triton.cdiv(out.size(1), block_n))](
        dy, ptrs, t, out, width, out.size(1), fields, dy.stride(0), dy.stride(1), block_m, block_n, block_k,
        num_warps=4, num_stages=4, enable_fp_fusion=False)
    return out
