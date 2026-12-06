"""Transport unweighted GLM FP32 expert roots for batches already replicated across TP=EP."""
import torch
import torch.distributed as dist
import triton
import triton.language as tl

from . import compact
from . import ue8m0 as single

MAX_TOKENS = 256


@triton.jit
def _pack_roots(Roots, Dest, Wire, n, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    src = tl.load(Dest + row, mask=row < n, other=-1)
    value = tl.load(Roots + src.to(tl.int64) * width + col, mask=(src >= 0) & (col < width), other=0.)
    tl.store(Wire + row * width + col, value, mask=col < width)


def pack_roots(roots, dest, out=None):
    n, width = dest.numel(), roots.shape[1]
    if out is None:
        out = roots.new_empty((n, width))
    _pack_roots[(out.shape[0], triton.cdiv(width, 512))](roots, dest, out, n, width, 512)
    return out


def _peer_region(ep, width, top_k, device, peer_groups=0):
    """Allocate once before capture. Ranks on different hosts use the NCCL implementation."""
    from isoexec.ops.collectives.node_local import symmetric_admission
    from isoexec.ops.moe import symm_rendezvous

    if ep.size == 1:
        return None
    regions = ep.comm.__dict__.setdefault("_glm_fp32_regions", {})
    key = (width, top_k, device, peer_groups)
    if key in regions:
        return regions[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    group = ep.comm.group
    region = None
    if symmetric_admission(group).symmetric and not symm_rendezvous.skewed(group):
        import torch.distributed._symmetric_memory as symm
        n = MAX_TOKENS * (top_k + 1)
        capacity = compact.row_capacity(n, peer_groups, 16) if peer_groups else n
        buf = symm.empty((capacity, width), dtype=torch.float32, device=device)
        try:
            handle = symm_rendezvous.rendezvous(buf, group, site="moe.glm_fp32_roots")
        except symm_rendezvous.RendezvousSkewError:
            pass
        else:
            ptrs = torch.tensor(handle.buffer_ptrs, dtype=torch.int64, device=device)
            region = buf, handle, ptrs
    regions[key] = region
    return region


def peer_combine(ptrs, rows, scores, width, span=0):
    tokens, slots = rows.shape
    out = torch.empty((tokens, width), device=scores.device, dtype=torch.bfloat16)
    single._combine[(tokens, triton.cdiv(width, 256))](ptrs, rows, scores, out, width, scores.shape[1],
                                                        slots, 256, True, span, enable_fp_fusion=False)
    return out


@triton.jit
def _return_indices(Rows, Home, first, count, n, span, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    original = tl.load(Rows + first + i, mask=i < count, other=0)
    tl.store(Home + i, original // n * span + i, mask=i < count)


def _ragged_return(roots, dest, rows, world, rank, group, per_home, first, stop):
    """Send exactly one FP32 root per active route across the group. One host read sizes the eager NCCL splits."""
    n, slots = dest.numel(), rows.shape[1]
    owner = rows.flatten().long() // n
    slot = torch.arange(n, device=rows.device)
    home = slot // (per_home * slots)
    counts = torch.zeros(world * world, device=rows.device, dtype=torch.int32)
    counts.scatter_add_(0, owner * world + home, torch.ones_like(slot, dtype=torch.int32))
    matrix = counts.view(world, world)
    send_splits, recv_splits = torch.stack((matrix[rank], matrix[:, rank])).tolist()
    # Packing in original slot order already groups sends by token home. The receiver gets owner-major rows.
    send_order = torch.argsort((dest < 0).int(), stable=True)[:sum(send_splits)]
    send = roots.index_select(0, dest.index_select(0, send_order))
    received = roots.new_empty((sum(recv_splits), roots.shape[1]))
    dist.all_to_all_single(received, send, recv_splits, send_splits, group=group)
    home_owners = owner[first * slots:stop * slots]
    receive_order = torch.argsort(home_owners, stable=True)
    home_rows = torch.empty_like(receive_order, dtype=torch.int32)
    home_rows.scatter_(0, receive_order, torch.arange(receive_order.numel(), dtype=torch.int32, device=rows.device))
    return received, home_rows.view(stop - first, slots)


def nccl_combine(roots, dest, rows, scores, group, world, rank, *, glue="native", ragged=False):
    """On any topology transfer FP32 roots to contiguous token homes, then replicate completed BF16 rows."""
    tokens, slots = rows.shape
    width = roots.shape[1]
    n = dest.numel()
    if tokens < world and not ragged:
        # One root table is smaller than the fully padded peer exchange of sub-world batches.
        wire = pack_roots(roots, dest)
        table = wire.new_empty((world * n, width))
        dist.all_gather_into_tensor(table, wire, group=group)
        return single.combine(table, rows, scores, width, glue=glue)
    per_home = triton.cdiv(tokens, world)
    first = min(rank * per_home, tokens)
    stop = min(first + per_home, tokens)
    if ragged:
        received, home = _ragged_return(roots, dest, rows, world, rank, group, per_home, first, stop)
    else:
        span = per_home * slots
        send = roots.new_empty((world * span, width))
        pack_roots(roots, dest, out=send)
        received = torch.empty_like(send)
        dist.all_to_all_single(received, send, group=group)
        home = rows.new_empty((stop - first, slots))
        if home.numel():
            _return_indices[(triton.cdiv(home.numel(), 256),)](rows, home, first * slots, home.numel(), n, span, 256)
    values = single.combine(received, home, scores[first:stop], width, glue=glue)
    if values.shape[0] < per_home:
        values = torch.nn.functional.pad(values, (0, 0, 0, per_home - values.shape[0]))
    out = values.new_empty((world * per_home, width))
    dist.all_gather_into_tensor(out, values.contiguous(), group=group)
    return out[:tokens]


def forward_routed(x, ids, scores, packed, ep=None, *, use_peers=True, direct=False, prefill=False):
    if ep is None:
        roots, dest, _ = compact.experts(x, ids, packed, ids, ids, 0, 1, tuned=direct)
        return single.combine(roots, dest.view(x.shape[0], -1), scores, x.shape[1])
    owner, local = ep.emap.tables(ep.rank, x.device)
    # EpGroup owns contiguous, evenly partitioned routed experts and one shared expert per rank.
    peer_groups = (triton.cdiv(ep.emap.E, ep.size) + 1) if direct else 0
    region = _peer_region(ep, x.shape[1], scores.shape[1], x.device, peer_groups) if use_peers else None
    if direct and region is not None:
        buf, handle, ptrs = region
        _, dest, rows = compact.experts(x, ids, packed, owner, local, ep.rank, ep.size, peer_groups=peer_groups,
                                        symmetric_output=(buf, handle))
        handle.barrier(channel=1)
        return peer_combine(ptrs, rows, scores, x.shape[1], compact.row_capacity(dest.numel(), peer_groups, 16))
    roots, dest, rows = compact.experts(x, ids, packed, owner, local, ep.rank, ep.size)
    return finish_roots(roots, dest, rows, scores, ep, region, prefill=prefill)


def finish_roots(roots, dest, rows, scores, ep, region, *, prefill=False, glue="native"):
    """Return unweighted expert rows in FP32 and fold in original slot order on replicated TP inputs."""
    if region is not None:
        buf, handle, ptrs = region
        # A graph can replay the same region on every iteration. Wait for all previous readers before reuse.
        handle.barrier(channel=0)
        pack_roots(roots, dest, out=buf[:dest.numel()])
        handle.barrier(channel=1)
        return peer_combine(ptrs, rows, scores, roots.shape[1])
    ragged = False
    if prefill and not torch.cuda.is_current_stream_capturing():
        from isoexec.ops.collectives.node_local import one_host
        ragged = not one_host(ep.comm.group)
    return nccl_combine(roots.float(), dest, rows, scores, ep.comm.group, ep.size, ep.rank, glue=glue, ragged=ragged)
