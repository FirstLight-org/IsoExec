"""Gather TP shards and EP-held experts into full logical tensors."""

from __future__ import annotations

from typing import Sequence

import torch

from isoexec.runtimes.parallel import LocalSpec, assemble_full, units_replicate
from isoexec.schema import ShardError


def _gather_tp_to_full(shard: torch.Tensor, dim: int, stride: int, tp_group) -> torch.Tensor:
    """All-gather a TP shard across the group and rebuild the full tensor along ``dim``.

    Reconstruction matches Megatron's own sharding (``_initialize_affine_weight_*``): the full
    dim is split into ``world*stride`` equal pieces and rank r owns pieces ``[r, r+world, ...]``
    (strided). So master piece k came from rank ``k % world``'s ``(k // world)``-th sub-piece.
    stride==1 (the common case) collapses to a plain concat in rank order.
    """
    import torch.distributed as dist

    world = dist.get_world_size(tp_group)
    if world == 1:
        return shard
    shard = shard.contiguous()
    gathered = [torch.empty_like(shard) for _ in range(world)]
    dist.all_gather(gathered, shard, group=tp_group)
    if stride == 1:
        return torch.cat(gathered, dim=dim)
    subs = [torch.chunk(gathered[r], stride, dim=dim) for r in range(world)]  # [world][stride]
    pieces = [None] * (world * stride)
    for r in range(world):
        for j in range(stride):
            pieces[r + j * world] = subs[r][j]
    return torch.cat(pieces, dim=dim)


def _byte_view(t: torch.Tensor) -> torch.Tensor | None:
    """A 1-byte float tensor (FP8 codes, E8M0 scales) as uint8, for collectives (NCCL has no E8M0); else None."""
    return t.view(torch.uint8) if t.element_size() == 1 and t.is_floating_point() else None


def gather_full(local: torch.Tensor, spec: LocalSpec, group) -> torch.Tensor:
    """The FULL logical tensor from this rank's shard, identical on every rank of ``group``."""
    if not spec.sharded:
        return local
    raw = _byte_view(local)
    if raw is not None:
        return gather_full(raw, spec, group).view(local.dtype)
    if group is None:
        raise ShardError(f"{spec.name}: gathering a tp={spec.tp} shard needs the Placement's group handle")
    import torch.distributed as dist

    world = dist.get_world_size(group)
    if world != spec.tp:
        raise ShardError(f"{spec.name}: group world {world} != the shard's tp {spec.tp}")
    local = local.contiguous()
    if spec.segments is None and not units_replicate(spec.tp, spec.units, spec.policy or "replicate"):
        assert spec.dim is not None
        return _gather_tp_to_full(local, spec.dim, spec.stride, group)
    shards = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(shards, local, group=group)
    return assemble_full(dict(enumerate(shards)), spec, spec.tp)


def trainer_only(module: torch.nn.Module, logical_name: str) -> bool:
    """Whether the registered tensor ``logical_name`` of ``module`` is held by the trainer alone and therefore not
    part of a weight stream: its holder module names the role in ``trainer_only_roles`` (e.g. the BF16 master of
    an FP8 tensor whose engines run the streamed operand bytes and register no master)."""
    owner_path, _, role = logical_name.rpartition(".")
    owner = module.get_submodule(owner_path) if owner_path else module
    return role in getattr(owner, "trainer_only_roles", ())


def gather_expert_stack(held: Sequence[torch.Tensor], group, *, ids: Sequence[int] | None = None,
                        num_experts: int | None = None) -> torch.Tensor:
    """All-gather each EP rank's held experts into one stack in global expert order (1-byte floats as bytes).

    Without ``ids``: every rank holds the same number of experts, a contiguous ascending range in rank order (one
    gather orders them globally).

    With ``ids`` (the GLOBAL expert id of each tensor of ``held``, in the same order) and ``num_experts``: the
    ranks may hold different numbers of experts (an ownership map whose counts do not divide, e.g. 288 experts over
    64 ranks: 5, 4, 5, 4, ...), in any order. Every rank states its ids; row ``e`` of the result is the tensor the
    rank holding global expert ``e`` stated for it. An id held by no rank, by two ranks, or out of range refuses
    by name: placement is by the stated global id, never by a rank's local index.
    """
    import torch.distributed as dist

    dtype = held[0].dtype
    raw = _byte_view(held[0]) is not None
    local = torch.stack([t.view(torch.uint8) for t in held] if raw else list(held))
    world = dist.get_world_size(group)
    if ids is None:
        out = torch.empty((world * local.shape[0], *local.shape[1:]), dtype=local.dtype, device=local.device)
        dist.all_gather_into_tensor(out, local.contiguous(), group=group)
        return out.view(dtype) if raw else out
    if num_experts is None:
        raise ShardError("gather_expert_stack: global ids need the number of experts")
    mine = torch.tensor([int(i) for i in ids], dtype=torch.int64, device=local.device)
    if mine.numel() != local.shape[0]:
        raise ShardError(f"gather_expert_stack: {local.shape[0]} held tensors for {mine.numel()} global ids")
    counts = torch.empty(world, dtype=torch.int64, device=local.device)
    dist.all_gather_into_tensor(counts, mine.new_tensor([mine.numel()]), group=group)
    width = int(counts.max())
    # every rank sends ``width`` slots: its experts, then padding (id -1, zeros)
    padded_ids = torch.full((width,), -1, dtype=torch.int64, device=local.device)
    padded_ids[: mine.numel()] = mine
    all_ids = torch.empty(world * width, dtype=torch.int64, device=local.device)
    dist.all_gather_into_tensor(all_ids, padded_ids, group=group)
    slots = torch.empty((world * width, *local.shape[1:]), dtype=local.dtype, device=local.device)
    if mine.numel() == width:
        dist.all_gather_into_tensor(slots, local.contiguous(), group=group)
    else:
        padded = torch.zeros((width, *local.shape[1:]), dtype=local.dtype, device=local.device)
        padded[: mine.numel()] = local
        dist.all_gather_into_tensor(slots, padded, group=group)
        del padded
    del local
    valid = (all_ids >= 0).nonzero().flatten()
    stated = all_ids.index_select(0, valid)
    seen = torch.zeros(num_experts + 1, dtype=torch.int64, device=stated.device)
    seen.scatter_add_(0, stated.clamp(0, num_experts), torch.ones_like(stated))
    if bool((stated >= num_experts).any()) or bool((seen[:num_experts] != 1).any()):
        missing = (seen[:num_experts] == 0).nonzero().flatten().tolist()
        twice = (seen[:num_experts] > 1).nonzero().flatten().tolist()
        beyond = stated[stated >= num_experts].tolist()
        raise ShardError(f"gather_expert_stack: the EP ranks' global expert ids are not one partition of "
                         f"0..{num_experts - 1}: held by no rank {missing[:8]}, by several {twice[:8]}, out of "
                         f"range {beyond[:8]}")
    if bool((stated == torch.arange(num_experts, device=stated.device)).all()):
        # ids ascend in rank order (a contiguous map): compact the slots in place, rank by rank (a rank's rows move
        # to lower or equal rows, never onto rows not yet moved)
        at = 0
        for rank, count in enumerate(counts.tolist()):
            if at != rank * width and count:
                slots[at:at + count] = slots[rank * width:rank * width + count].clone()
            at += count
        out = slots[:num_experts]
    else:
        out = torch.empty((num_experts, *slots.shape[1:]), dtype=slots.dtype, device=slots.device)
        out.index_copy_(0, stated, slots.index_select(0, valid))
    return out.view(dtype) if raw else out


def gather_expert_split(stack: torch.Tensor, spec: LocalSpec, group) -> torch.Tensor:
    """Rebuild a ``[E, ...]`` stack of full experts from every expert-tensor rank's split of the same experts.

    ``spec`` plans one expert tensor's split (its ``tp`` is the ETP degree); every row of ``stack`` is split the same
    way, so one gather over ``group`` rebuilds the whole stack along ``spec.dim + 1``. Bytes only."""
    import torch.distributed as dist

    if not spec.sharded:
        return stack
    if group is None or dist.get_world_size(group) != spec.tp:
        raise ShardError(f"{spec.name}: an ETP={spec.tp} expert split needs its expert-tensor group")
    if spec.segments is not None or spec.dim is None or units_replicate(spec.tp, spec.units, spec.policy or "replicate"):
        raise ShardError(f"{spec.name}: an expert split must be one contiguous axis (got {spec.axis})")
    return _gather_tp_to_full(stack.contiguous(), spec.dim + 1, spec.stride, group)


__all__ = ["gather_expert_split", "gather_expert_stack", "gather_full", "trainer_only"]
