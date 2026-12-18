"""Pack two expert-ordered BF16 operands into DeepGEMM's same padded K-group layout."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(X, DY, Meta, Offsets, Layout, PX, PDY, K: tl.constexpr, N: tl.constexpr,
          X_ROW, X_COL, D_ROW, D_COL, BM: tl.constexpr, BN: tl.constexpr, EXPERTS: tl.constexpr):
    row_block = tl.program_id(0)
    tile = row_block // (128 // BM)
    if EXPERTS:
        # The forward block table is in the same expert-major order and uses 128 rows per
        # tile. Its final block per active expert also identifies the psum write for DeepGEMM.
        expert = tl.load(Meta + 3 * tile)
        source = tl.load(Meta + 3 * tile + 1)
        left = tl.load(Meta + 3 * tile + 2) - source
        valid = tl.minimum(left, 128)
        if (left <= 128) & (row_block % (128 // BM) == 0) & (tl.program_id(1) == 0):
            e = tl.arange(0, triton.next_power_of_2(EXPERTS))
            lo = tl.load(Offsets + e, e < expert, other=0)
            hi = tl.load(Offsets + e + 1, e < expert, other=0)
            group = tl.sum((hi > lo).to(tl.int32))
            tl.store(Layout + group, tile * 128 + valid)
    else:
        source = tl.load(Meta + 2 * tile)
        valid = tl.load(Meta + 2 * tile + 1)
    idx = row_block % (128 // BM) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    m = source + idx
    output = row_block * BM + tl.arange(0, BM)
    a = tl.load(X + m[:, None] * X_ROW + col[None, :] * X_COL,
                (idx < valid)[:, None] & (col < K)[None, :], other=0)
    b = tl.load(DY + m[:, None] * D_ROW + col[None, :] * D_COL,
                (idx < valid)[:, None] & (col < N)[None, :], other=0)
    tl.store(PX + output[:, None] * K + col[None, :], a, (col < K)[None, :])
    tl.store(PDY + output[:, None] * N + col[None, :], b, (col < N)[None, :])


def pack(rows, dy, bounds, active, *, offsets=None, route_tiles=None):
    """Preserve stable row ordering and write exact positive zero for every padding element."""
    experts = len(bounds) - 1
    occupied = [e for e, (lo, hi) in enumerate(zip(bounds, bounds[1:])) if lo < hi]
    if route_tiles is not None and offsets is not None and experts <= 16 and list(active) == occupied:
        blocks = sum(triton.cdiv(bounds[e+1] - bounds[e], 128) for e in active)
        capacity = blocks * 128
        meta = route_tiles
        layout = torch.empty(len(active), device=rows.device, dtype=torch.int32)
    else:
        tiles, ends = [], []
        for expert in active:
            lo, hi = bounds[expert:expert + 2]
            ends.append(len(tiles) // 2 * 128 + hi - lo)
            for origin in range(lo, hi, 128):
                tiles.extend((origin, min(128, hi - origin)))
        meta = torch.tensor([*tiles, *ends], device=rows.device, dtype=torch.int32)
        capacity = len(tiles) // 2 * 128
        layout = meta[len(tiles):]
        experts = 0
    k, n = rows.size(1), dy.size(1)
    packed_x = rows.new_empty((capacity, k))
    packed_dy = dy.new_empty((capacity, n))
    bm, bn = 8, 256
    _pack[(capacity // bm, triton.cdiv(max(k, n), bn))](
        rows, dy, meta, offsets, layout, packed_x, packed_dy, k, n, *rows.stride(), *dy.stride(), bm, bn, experts,
    )
    return packed_dy, packed_x, layout
