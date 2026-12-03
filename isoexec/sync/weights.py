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


def trainer_only(module: torch.nn.Module, logical_name: str) -> bool:
    """Whether the registered tensor ``logical_name`` of ``module`` is held by the trainer alone and therefore not
    part of a weight stream: its holder module names the role in ``trainer_only_roles`` (e.g. the BF16 master of
    an FP8 tensor whose engines run the streamed operand bytes and register no master)."""
    owner_path, _, role = logical_name.rpartition(".")
    owner = module.get_submodule(owner_path) if owner_path else module
    return role in getattr(owner, "trainer_only_roles", ())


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


def gather_expert_stack(held: Sequence[torch.Tensor], group) -> torch.Tensor:
    """All-gather each EP rank's contiguous held experts into one stack in global expert order (1-byte float codes
    and scales as their bytes)."""
    import torch.distributed as dist

    dtype = held[0].dtype
    raw = _byte_view(held[0]) is not None
    local = torch.stack([t.view(torch.uint8) for t in held] if raw else list(held)).contiguous()
    out = torch.empty((dist.get_world_size(group) * local.shape[0], *local.shape[1:]), dtype=local.dtype,
                      device=local.device)
    dist.all_gather_into_tensor(out, local, group=group)
    return out.view(dtype) if raw else out


__all__ = ["gather_expert_stack", "gather_full", "trainer_only"]
