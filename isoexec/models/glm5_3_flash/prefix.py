"""KDA records and convolution windows in the physical 64-token blocks vLLM hashes.

A completed block is immutable. Its successor inherits its end state before the first
new token. A chunk crossing several block boundaries publishes each intermediate state.
The sparse layer already writes all four of its caches by physical block and token offset.
"""

from __future__ import annotations

import torch


def page_rounds(cu, starts, block_size):
    """Order by logical page so same-dispatch prefix hits see their producer's completed state."""
    rounds = {}
    for req, (begin, end, pos) in enumerate(zip(cu, cu[1:], starts)):
        while begin < end:
            length = min(end - begin, block_size - pos % block_size)
            rounds.setdefault(pos // block_size, []).append((req, begin, length, pos))
            begin += length
            pos += length
    return [rounds[page] for page in sorted(rounds)]


def bind_pages(cache, heads):
    from isoexec.ops.kda.glm_sm100 import engine as kda

    conv_shape, rec_shape = kda.KdaStatePool.state_shapes(1, heads)
    n = cache.shape[0]
    raw = cache.view(torch.uint8).view(n, -1)
    record_bytes = rec_shape[0] * rec_shape[1]
    width = record_bytes + 2 * conv_shape[0] * conv_shape[1]
    if raw.shape[1] < width or raw.stride(1) != 1:
        raise ValueError(f"KDA page has {raw.shape[1]} bytes, requires {width} with contiguous rows")
    rec = raw[:, :record_bytes].view(n, *rec_shape)
    conv = raw[:, record_bytes:width].view(torch.bfloat16).view(n, *conv_shape)
    pool = kda.KdaStatePool(n, heads, device=cache.device, records=rec, conv=conv)
    pool.raw = raw[:, :width]
    pool.zero_page = torch.zeros(width, dtype=torch.uint8, device=cache.device)
    # A fixed number of same-sized tiles per page allows exactly the same captured
    # launch on a block transition and an ordinary decode token (all sizes zero).
    tile = 32768
    pool.tile_offsets = torch.arange(0, width, tile, device=cache.device, dtype=torch.int64)
    pool.tile_sizes = (width - pool.tile_offsets).clamp(max=tile).to(torch.int32)
    return pool


def move(pool, table, req, pos, block_size, valid=None):
    """Copy the previous immutable page on a boundary, or zero a fresh sequence's first page."""
    from vllm.v1.worker.mamba_utils import batch_memcpy

    col = pos.long() // block_size
    column_valid = (pos >= 0) & (col < table.shape[1])
    col = col.clamp(0, table.shape[1] - 1)
    dst = table[req, col].long()
    src = table[req, (col - 1).clamp(min=0)].long()
    dst_valid = column_valid & (dst > 0) & (dst < pool.raw.shape[0])
    src_valid = (src > 0) & (src < pool.raw.shape[0])
    active = (pos % block_size == 0) & dst_valid & ((pos == 0) | src_valid)
    if valid is not None:
        active = active & valid
    dst = torch.where(dst_valid, dst, 0)
    src = torch.where(src_valid, src, 0)
    stride = pool.raw.stride(0)
    dst_ptr = pool.raw.data_ptr() + dst * stride
    src_ptr = torch.where(pos == 0, pool.zero_page.data_ptr(), pool.raw.data_ptr() + src * stride)
    dst_ptrs = dst_ptr[:, None] + pool.tile_offsets
    src_ptrs = src_ptr[:, None] + pool.tile_offsets
    sizes = torch.where(active[:, None], pool.tile_sizes, 0)
    batch_memcpy(src_ptrs.flatten(), dst_ptrs.flatten(), sizes.flatten())
    return dst.to(torch.int32)


def attention(attn, pool, x, step, block_size):
    table = step.kda_table
    if step.graph:
        from isoexec.ops.kda.slot_reset_sm100 import transition_decode_pages

        slots = transition_decode_pages(pool.raw, table, step.pos, step.valid, block_size)
        return attn.engine_step(pool, x, step.cu, slots, None, decode=True, null_slot=0)
    if step.page_rounds is None:
        step.page_rounds = page_rounds(step.cu.tolist(), step.before.tolist(), block_size)
    out = None
    for spans in step.page_rounds:
        req, begin, length, pos = map(list, zip(*spans))
        ids = torch.tensor([j for i, n in zip(begin, length) for j in range(i, i + n)], device=x.device)
        req = torch.tensor(req, device=x.device)
        pos = torch.tensor(pos, device=x.device)
        slots = (
            move(pool, table, req, pos, block_size)
            if any(p % block_size == 0 for *_, p in spans)
            else table[req, pos // block_size]
        )
        cu = torch.tensor([0, *length], dtype=torch.int32, device=x.device).cumsum(0, dtype=torch.int32)
        values = attn.engine_step(pool, x.index_select(0, ids), cu, slots, pos > 0, decode=False, null_slot=0)
        if out is None:
            out = values.new_empty((len(x), values.shape[1]))
        out.index_copy_(0, ids, values)
    if out is None:
        return x.new_empty(x.shape)
    return out
