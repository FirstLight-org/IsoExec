"""Lay out only owned routes and run the GLM checkpoint GEMMs with their declared FP8 chains."""
import torch
import triton
import triton.language as tl

from . import ue8m0 as single


def tile_weight(codes):
    """Pack FP8 codes as consecutive 128x128 TMA tiles without changing any code or scale."""
    groups, n, k = codes.shape
    if n % 128 or k % 128:
        raise ValueError("the block-major layout requires complete 128x128 weight tiles")
    return codes.view(groups, n // 128, 128, k // 128, 128).transpose(2, 3).contiguous()


@triton.jit
def _route_group(Ids, Owners, Local, i, n, rank, K: tl.constexpr, WORLD: tl.constexpr,
                 GROUPS: tl.constexpr, PEER_GROUPS: tl.constexpr):
    tok, slot = i // (K + 1), i % (K + 1)
    expert = tl.load(Ids + tok * K + slot, mask=(i < n) & (slot < K), other=0)
    if WORLD == 1:
        owner = tl.full(i.shape, 0, tl.int32)
        group = tl.where(slot < K, expert, GROUPS - 1)
    else:
        owner = tl.where(slot < K, tl.load(Owners + expert).to(tl.int32), tok % WORLD)
        group = tl.where(slot < K, tl.load(Local + expert).to(tl.int32), GROUPS - 1)
    if PEER_GROUPS:
        sentinel: tl.constexpr = WORLD * PEER_GROUPS
        group = owner * PEER_GROUPS + tl.where(slot < K, group, PEER_GROUPS - 1)
        group = tl.where(i < n, group, sentinel)
    else:
        sentinel: tl.constexpr = GROUPS
        group = tl.where((i < n) & (owner == rank), group, sentinel)
    return group.to(tl.int32), owner


@triton.jit
def _layout(Ids, Owners, Local, Layout, Source, Dest, Rows, n, rank, K: tl.constexpr, WORLD: tl.constexpr,
            GROUPS: tl.constexpr, ALIGN: tl.constexpr, BINS: tl.constexpr, BLOCK: tl.constexpr,
            PEER_GROUPS: tl.constexpr, PEER_SPAN: tl.constexpr):
    i = tl.arange(0, BLOCK)
    group, owner = _route_group(Ids, Owners, Local, i, n, rank, K, WORLD, GROUPS, PEER_GROUPS)
    sentinel: tl.constexpr = WORLD * PEER_GROUPS if PEER_GROUPS else GROUPS
    counts = tl.histogram(group.to(tl.int32), BINS)
    padded = tl.cdiv(counts, ALIGN) * ALIGN
    start = tl.cumsum(padded) - padded
    compact = tl.cumsum(counts) - counts
    bins = tl.arange(0, BINS)
    if PEER_GROUPS:
        # Each rank uses packed local expert IDs. Map uneven shards' last physical expert to the shared slot.
        first = rank * PEER_GROUPS
        mine = first + tl.where(bins == GROUPS - 1, PEER_GROUPS - 1, bins)
        ends = tl.gather(start + counts, tl.minimum(mine, BINS - 1), axis=0)
        ends -= tl.sum(tl.where(bins == first, start, 0), 0)
    else:
        ends = start + counts
    tl.store(Layout + bins, ends, mask=bins < GROUPS)
    # Sorted keys provide the original slot and its stable ordinal within the local expert.
    keys = tl.sort(group * BLOCK + i, descending=False)
    group, original = keys // BLOCK, keys % BLOCK
    dest = tl.gather(start - compact, group, axis=0) + i
    if PEER_GROUPS:
        peer = group // PEER_GROUPS
        dest -= tl.gather(start, tl.minimum(peer * PEER_GROUPS, BINS - 1), axis=0)
        live = (group < sentinel) & (peer == rank)
        tl.store(Rows + original, peer * PEER_SPAN + dest, mask=original < n)
    else:
        live = group < GROUPS
        tl.store(Rows + i, owner * n + i, mask=i < n)
    tl.store(Dest + original, tl.where(live, dest, -1), mask=original < n)
    tl.store(Source + dest, original // (K + 1), mask=live)


@triton.jit
def _tile_counts(Ids, Owners, Local, Counts, Meta, Rows, n, rank, K: tl.constexpr, WORLD: tl.constexpr,
                 GROUPS: tl.constexpr, PEER_GROUPS: tl.constexpr, BINS: tl.constexpr, TILE: tl.constexpr):
    tile = tl.program_id(0)
    lane = tl.arange(0, TILE)
    base = tile * TILE
    i = base + lane
    group, owner = _route_group(Ids, Owners, Local, i, n, rank, K, WORLD, GROUPS, PEER_GROUPS)
    counts = tl.histogram(group, BINS)
    tl.store(Counts + tile * BINS + tl.arange(0, BINS), counts)
    keys = tl.sort(group * TILE + lane, descending=False)
    g, original = keys // TILE, keys % TILE
    ordinal = lane - tl.gather(tl.cumsum(counts) - counts, g, axis=0)
    tl.store(Meta + base + original, g * TILE + ordinal, mask=base + original < n)
    if not PEER_GROUPS:
        tl.store(Rows + i, owner * n + i, mask=i < n)


@triton.jit
def _tile_starts(Counts, Offsets, Layout, tiles, rank, GROUPS: tl.constexpr, PEER_GROUPS: tl.constexpr,
                 ALIGN: tl.constexpr, BINS: tl.constexpr):
    group = tl.arange(0, BINS)
    count = tl.full((BINS,), 0, tl.int32)
    for t in range(tiles):
        count += tl.load(Counts + t * BINS + group)
    padded = tl.cdiv(count, ALIGN) * ALIGN
    start = tl.cumsum(padded) - padded
    if PEER_GROUPS:
        first_bin = group // PEER_GROUPS * PEER_GROUPS
        start -= tl.gather(start, first_bin, axis=0)
        mine = rank * PEER_GROUPS + tl.where(group == GROUPS - 1, PEER_GROUPS - 1, group)
        ends = tl.gather(start + count, tl.minimum(mine, BINS - 1), axis=0)
    else:
        ends = start + count
    tl.store(Layout + group, ends, mask=group < GROUPS)
    for t in range(tiles):
        tl.store(Offsets + t * BINS + group, start)
        start += tl.load(Counts + t * BINS + group)


@triton.jit
def _scatter_tile(Meta, Offsets, Dest, Source, Rows, n, rank, K: tl.constexpr, GROUPS: tl.constexpr,
                  PEER_GROUPS: tl.constexpr, SPAN: tl.constexpr, BINS: tl.constexpr, TILE: tl.constexpr):
    tile = tl.program_id(0)
    i = tile * TILE + tl.arange(0, TILE)
    meta = tl.load(Meta + i, mask=i < n, other=0)
    group, ordinal = meta // TILE, meta % TILE
    dest = tl.load(Offsets + tile * BINS + group) + ordinal
    if PEER_GROUPS:
        peer = group // PEER_GROUPS
        live = peer == rank
        tl.store(Rows + i, peer * SPAN + dest, mask=i < n)
    else:
        live = group < GROUPS
    tl.store(Dest + i, tl.where(live, dest, -1), mask=i < n)
    tl.store(Source + dest, i // (K + 1), mask=live & (i < n))


def row_capacity(n, groups, alignment):
    return triton.cdiv(n + min(n, groups) * (alignment - 1), alignment) * alignment


def layout(ids, owners, local, rank, world, groups, alignment, *, peer_groups=0, tiled=None):
    tokens, k = ids.shape
    n = tokens * (k + 1)
    capacity = row_capacity(n, groups, alignment)
    bins = world * peer_groups if peer_groups else groups
    span = row_capacity(n, peer_groups, alignment) if peer_groups else 0
    device = ids.device
    ends = torch.empty(groups, dtype=torch.int32, device=device)
    source = torch.full((capacity,), -1, dtype=torch.int32, device=device)
    dest = torch.empty(n, dtype=torch.int32, device=device)
    rows = torch.empty((tokens, k + 1), dtype=torch.int32, device=device)
    buckets = triton.next_power_of_2(bins + 1)
    ids = ids.contiguous()
    if tiled is None:
        # Keep the bitonic sort in a CTA bounded on prefill. All tiles give the same stable expert rows.
        tiled = n >= 1024
    if tiled:
        tile = 128
        tiles = triton.cdiv(n, tile)
        counts = torch.empty((tiles, buckets), dtype=torch.int32, device=device)
        offsets = torch.empty_like(counts)
        meta = torch.empty_like(dest)
        _tile_counts[(tiles,)](ids, owners, local, counts, meta, rows, n, rank, k, world, groups, peer_groups,
                               buckets, tile)
        _tile_starts[(1,)](counts, offsets, ends, tiles, rank, groups, peer_groups, alignment, buckets)
        _scatter_tile[(tiles,)](meta, offsets, dest, source, rows, n, rank, k, groups, peer_groups, span, buckets, tile)
    else:
        _layout[(1,)](ids, owners, local, ends, source, dest, rows, n, rank, k, world,
                      groups, alignment, buckets, triton.next_power_of_2(n), peer_groups, span)
    return ends, source, dest, rows


@triton.jit
def _active_swiglu(GU, Codes, Scales, Dest, I: tl.constexpr, SF_STRIDE):
    row = tl.load(Dest + tl.program_id(0)).to(tl.int64)
    if row >= 0:
        single._quantize_swiglu_row(GU, Codes, Scales, I, SF_STRIDE, row, tl.program_id(1))


def swiglu(gu, dest):
    capacity, inter = gu.shape[0], gu.shape[1] // 2
    codes = torch.zeros((capacity, inter), dtype=torch.float8_e4m3fn, device=gu.device)
    sf = single.mm.packed_scales(capacity, inter, gu.device)
    _active_swiglu[(dest.numel(), triton.cdiv(inter, 512))](gu, codes, sf, dest, inter, sf.stride(1),
                                                            num_warps=1, enable_fp_fusion=False)
    return codes, sf


DEFAULT_LAUNCH = (0, 0, False)


def grouped_launches(tokens, groups, hidden, inter):
    """B200 row-major gate/up and down choices (cluster width, stage count, indexed expert lookup)."""
    default = DEFAULT_LAUNCH
    if (groups, hidden, inter) != (289, 4096, 2048):
        return default, default
    # Two independent routes per size on GLM-5.3-Flash layer 3. The small cases skip empty experts.
    if tokens == 1:
        return (1, 7, True), (2, 0, True)
    if tokens == 2:
        return (1, 0, True), (1, 0, True)
    if tokens == 4:
        return (1, 7, True), (1, 7, True)
    if 24 <= tokens <= 256:
        return (1, 7, False), (1, 7, False) if tokens >= 46 else default
    return default, default


def experts(x, ids, packed, owner, local, rank, world, *, alignment=16, sparse_activation=True,
            peer_groups=0, symmetric_output=None, tuned=False):
    from isoexec.ops.mm.deepgemm_sm100 import jit_warm
    mm = single.mm
    dg = mm._dg()
    groups, inter = packed.count, packed.down.k
    ends, source, dest, rows = layout(ids, owner, local, rank, world, groups, alignment, peer_groups=peer_groups)
    capacity = source.numel()
    gate_segments, down_segments = packed.segments
    default = DEFAULT_LAUNCH
    gate, down = grouped_launches(x.shape[0], groups, x.shape[1], inter) if tuned else (default, default)
    launch = dict(gate_launch=gate, down_launch=down) if (gate, down) != (default, default) else {}
    jit_warm.note("glm_fp8_moe", groups=groups, hidden=x.shape[1], inter=inter, gate_segments=gate_segments,
                  down_segments=down_segments, zero_padding=False, **launch)
    a, scales = mm.quantize(x, rows=source)
    gu = torch.empty((capacity, 2 * inter), dtype=torch.float32, device=x.device)
    args = dict(grouped_layout=ends, m_alignment=alignment, ensure_zero_padding=False)
    dg.fp8_ue8m0_gemm_nt(a, scales, packed.gate_up.codes, packed.gate_up.scales, gu,
                         num_segments=gate_segments, cluster_ctas=gate[0], pipeline_stages=gate[1], indexed_groups=gate[2], **args)
    if sparse_activation:
        codes, sf = swiglu(gu, dest)
    else:
        codes, sf = dg.glm_fp8_swiglu_quantize(gu)
    if symmetric_output is None:
        roots = gu.new_empty((capacity, x.shape[1]))
    else:
        buffer, handle = symmetric_output
        # All previous readers must be finished before the down projection reuses these root rows.
        handle.barrier(channel=0)
        roots = buffer[:capacity]
    dg.fp8_ue8m0_gemm_nt(codes, sf, packed.down.codes, packed.down.scales, roots,
                         num_segments=down_segments, cluster_ctas=down[0], pipeline_stages=down[1], indexed_groups=down[2], **args)
    return roots, dest, rows
