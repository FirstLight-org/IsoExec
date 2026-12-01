"""BF16 input gradients from original named expert weights in the stable receive-row order."""
import torch
import triton
import triton.language as tl


@triton.jit
def _input_grad(DY, PTRS, Tiles, DX, K: tl.constexpr, N: tl.constexpr, FIELDS: tl.constexpr,
                DY_ROW: tl.constexpr, DY_COL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                EXPERTS: tl.constexpr = 0):
    tile = tl.program_id(0)
    if EXPERTS:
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


def input_grad(dy, weights, bounds, fields, width, *, offsets=None):
    if (any(w.stride() != (w.size(1), 1) for w in weights) or
            dy.shape[1] != fields * width or any(w.shape != weights[0].shape for w in weights)):
        return None
    block_m, block_n, block_k = 32, 128, 64
    out = dy.new_empty((dy.size(0), weights[0].size(1)))
    experts = len(bounds) - 1
    if offsets is not None and 1 <= experts <= 16:
        blocks = sum(triton.cdiv(hi - lo, block_m) for lo, hi in zip(bounds, bounds[1:]))
        if blocks:
            _input_grad[(blocks, triton.cdiv(out.size(1), block_n))](
                dy, tuple(weights), offsets, out, width, out.size(1), fields, dy.stride(0), dy.stride(1),
                block_m, block_n, block_k, experts, num_warps=4, num_stages=4, enable_fp_fusion=False)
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
