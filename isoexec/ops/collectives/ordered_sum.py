"""Rank-ordered gradient sums; transport never performs floating-point arithmetic."""
from __future__ import annotations

import torch
import torch.distributed as dist


def sum_partials(parts):
    """Accumulate rank-ordered partials in FP32 (FP64 for FP64 inputs), then round once."""
    dtype = parts[0].dtype
    total = parts[0].to(torch.float64 if dtype == torch.float64 else torch.float32).clone()
    for part in parts[1:]:
        total.add_(part)
    return total.to(dtype)


def _sum_at_owners(flat, group, world, chunk_elements):
    """Each owner receives its element range from every source, in rank order.

    One all-to-all distributes the input columns. Each owner executes the same ascending FP32/FP64
    additions as sum_partials. One all-gather shares its completed range. The total received per
    rank is at most twice the input size (plus tail padding), independent of the group size.
    """
    result = torch.empty_like(flat)
    for start in range(0, flat.numel(), world * chunk_elements):
        block = flat[start:start + world * chunk_elements]
        width = (block.numel() + world - 1) // world
        total = width * world
        if total == block.numel():
            send = block
            output = result.narrow(0, start, total)
        else:
            send = flat.new_zeros(total)
            send[:block.numel()].copy_(block)
            output = flat.new_empty(total)
        received = torch.empty_like(send)
        dist.all_to_all_single(received, send, group=group)
        root = sum_partials(received.view(world, width).unbind())
        dist.all_gather_into_tensor(output, root, group=group)
        if block.numel() != total:
            result[start:start + block.numel()].copy_(output[:block.numel()])
    return result


@torch.no_grad()
def ordered_sum(tensor, group=None, *, chunk_elements=262144):
    """Sum replicated-parameter or input gradients over ``group`` in ascending group-rank order.

    All ranks must enter, including ranks with no local tokens (zero partials). Chunking bounds
    scratch space by group size rather than parameter size. No averaging or floating-point NCCL
    reduction is involved. This promises repeatability for a fixed layout, not layout invariance.
    """
    if chunk_elements <= 0:
        raise ValueError("chunk_elements must be positive")
    if not tensor.is_floating_point():
        raise TypeError("ordered_sum expects a floating-point gradient")
    if not dist.is_initialized() or dist.get_world_size(group) == 1:
        return tensor
    world = dist.get_world_size(group)
    flat = tensor.contiguous().view(-1)
    # With exactly two contributors the policy's ascending chain has just one FP32 add:
    # rank 0 is its left operand and rank 1 is its right operand in the peer kernel.
    if (world == 2 and flat.is_cuda and flat.dtype == torch.float32
            and flat.numel() and flat.numel() % 8 == 0 and dist.get_backend(group) == "nccl"):
        from math import gcd
        from .pik_bootstrap import ensure_pik

        ensure_pik()
        from pik.owner import lamport_all_reduce

        # Row boundaries only partition independent columns between the two senders.
        columns = gcd(flat.numel(), 4096)
        staged = flat.view(1, -1, columns)
        peers = dist.group.WORLD if group is None else group
        merged = lamport_all_reduce(staged, peers, flat.dtype)
        if merged is not None:
            return merged.view_as(tensor)
    if world > 2 and flat.numel() >= max(world, chunk_elements) and dist.get_backend(group) in ("nccl", "gloo"):
        return _sum_at_owners(flat, group, world, chunk_elements).view_as(tensor)
    result = torch.empty_like(flat)
    for start in range(0, flat.numel(), chunk_elements):
        local = flat[start:start + chunk_elements]
        parts = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(parts, local, group=group)
        result[start:start + local.numel()].copy_(sum_partials(parts))
    return result.view_as(tensor)


@torch.no_grad()
def ordered_sum_scatter(tensor, group=None):
    """This rank's equal dim-0 slice of ``ordered_sum(tensor, group)``: the same ascending-rank FP32/FP64 additions,
    one rounding, element by element (``sum_partials``), at a reduce-scatter's cost -- one all-to-all of the row
    chunks, no all-gather. The sequence-parallel adjoint of a gather whose consumers leave per-rank partials.

    All ranks must enter; dim 0 must split into equal chunks (an empty tensor gives an empty chunk)."""
    if not tensor.is_floating_point():
        raise TypeError("ordered_sum_scatter expects a floating-point gradient")
    world = dist.get_world_size(group) if dist.is_initialized() else 1
    if tensor.shape[0] % world:
        raise ValueError(f"ordered_sum_scatter: {tensor.shape[0]} rows do not split into {world} equal chunks")
    if world == 1:
        return tensor
    tensor = tensor.contiguous()
    received = torch.empty_like(tensor)
    if tensor.numel():
        dist.all_to_all_single(received, tensor, group=group)  # received[r] = rank r's partial of this rank's rows
    return sum_partials(received.view(world, tensor.shape[0] // world, *tensor.shape[1:]).unbind(0))
