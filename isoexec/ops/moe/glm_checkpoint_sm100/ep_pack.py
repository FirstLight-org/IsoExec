"""Stable GLM EP route packing. Only integer indices and BF16 copies are computed here."""
import torch
import triton
import triton.language as tl


@triton.jit
def _counts(Ids, Owners, Counts, n, tiles, BLOCK: tl.constexpr):
    tile, peer = tl.program_id(0), tl.program_id(1)
    i = tile * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(Ids + i, mask=i < n, other=0)
    owner = tl.load(Owners + expert)
    count = tl.sum(((i < n) & (owner == peer)).to(tl.int32), 0)
    tl.store(Counts + peer * tiles + tile, count)


@triton.jit
def _route_slots(Ids, Owners, Prefix, Ends, Order, Home, n, tiles, capacity, slots,
                 TOP_K: tl.constexpr, FIXED: tl.constexpr, MULTI: tl.constexpr, BLOCK: tl.constexpr):
    tile, peer = tl.program_id(0), tl.program_id(1)
    i = tile * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(Ids + i, mask=i < n, other=0)
    owned = (i < n) & (tl.load(Owners + expert) == peer)
    if FIXED:
        offset = peer * capacity
    else:
        offset = tl.load(Ends + peer - 1, mask=peer > 0, other=0)
    if MULTI:
        offset += tl.load(Prefix + peer * tiles + tile - 1, mask=tile > 0, other=0)
    slot = offset + tl.cumsum(owned.to(tl.int32)) - 1
    tl.store(Order + slot, i, mask=owned)
    token = i // TOP_K
    tl.store(Home + i + token, slot, mask=owned)
    # The owner of the first routed slot also records the shared root's disjoint return-table slot.
    tl.store(Home + token * (TOP_K + 1) + TOP_K, slots + token, mask=owned & (i % TOP_K == 0))


@triton.jit
def _pack_wire(X, Ids, Local, Order, Rows, Lids, width, stride_row, stride_col,
               TOP_K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    route = tl.load(Order + row)
    live = route >= 0
    if tl.program_id(1) == 0:
        expert = tl.load(Ids + route, mask=live, other=0)
        lid = tl.load(Local + expert, mask=live, other=0)
        tl.store(Lids + row, lid)
    token = route.to(tl.int64) // TOP_K
    value = tl.load(X + token * stride_row + col * stride_col, mask=live & (col < width), other=0)
    tl.store(Rows + row.to(tl.int64) * width + col, value, mask=col < width)


def pack(x, ids, owners, local, comm, capacity=None):
    """Return wire buffers, peer splits and inverse route map for dynamic or fixed-capacity EP."""
    ids = ids.contiguous()
    n = ids.numel()
    peers, width = comm.size, x.shape[1]
    block = min(256, triton.next_power_of_2(max(1, n)))
    tiles = max(1, triton.cdiv(n, block))
    fixed = capacity is not None
    prefix = ends = ids  # unused kernel arguments for a single fixed-capacity tile
    if not fixed or tiles > 1:
        counts = torch.empty((peers, tiles), dtype=torch.int32, device=x.device)
        _counts[(tiles, peers)](ids, owners, counts, n, tiles, BLOCK=block)
        prefix = counts.cumsum(1, dtype=torch.int32) if tiles > 1 else counts
    if fixed:
        slots = peers * capacity
        order = torch.full((slots,), -1, dtype=torch.int32, device=x.device)
        send = recv = [capacity] * peers
    else:
        counts = prefix[:, -1].contiguous()
        ends = counts.cumsum(0, dtype=torch.int32)
        # Keep compatibility with peers using the existing int64 count collective.
        send_counts = counts.long()
        recv_counts = comm.counts_device(send_counts)
        splits = torch.stack((send_counts, recv_counts))
        slots = n
        order = torch.empty(n, dtype=torch.int32, device=x.device)
    home = torch.empty((ids.shape[0], ids.shape[1] + 1), dtype=torch.int32, device=x.device)
    if n:
        _route_slots[(tiles, peers)](ids, owners, prefix, ends, order, home, n, tiles, capacity or 0, slots,
                                     TOP_K=ids.shape[1], FIXED=fixed, MULTI=tiles > 1, BLOCK=block)
    rows = x.new_empty((slots, width))
    lids = torch.empty(slots, dtype=torch.int64, device=x.device)
    if slots:
        _pack_wire[(slots, triton.cdiv(width, 512))](x, ids, local, order, rows, lids, width, *x.stride(),
                                                    TOP_K=ids.shape[1], BLOCK=512)
    if not fixed:
        send, recv = splits.tolist()
    return rows, lids, send, recv, home
