"""IsoExec trainer NCCL communicators: NVLS off, world-rank groups share the world's, all created and connected before
the grad buffer so NCCL's own allocations fail at init, not mid-step. Adapted from SkyRL's ``nccl_warmup.py``."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Iterable

import torch
import torch.distributed as dist

NVLS_ENV = "NCCL_NVLS_ENABLE"
#: ``ProcessGroupCollection`` groups that take the world's communicator when their ranks are the world's.
SHARED_WITH_WORLD = ("ep", "tp_dp_cp", "intra_dist_opt")
#: Total bytes of each warm-up collective: latency-bound, mid and bandwidth-bound (gradient buckets are tens of MB).
WARM_BYTES = (4 << 10, 1 << 20, 64 << 20)
OPS = ("all_reduce", "all_gather", "reduce_scatter", "all_to_all", "broadcast")


def trainer_process_env(environ=os.environ) -> None:
    """Before ``init_process_group``: NVLS off to save its memory (the trainer's NCCL sums are deterministic anyway)."""
    environ[NVLS_ENV] = "0"


def _ranks(group) -> list[int]:
    return list(dist.get_process_group_ranks(group))


def share_world(pg_collection, *, synchronous: bool, overlap: bool) -> list[str]:
    """Point the ``SHARED_WITH_WORLD`` groups whose ranks are the world's, in its order, at the world group. One
    communicator orders collectives by host issue order, so this refuses async or overlapped steps. Returns names."""
    if not (dist.is_available() and dist.is_initialized()):
        return []
    world = dist.group.WORLD
    ranks = _ranks(world)
    shared = [name for name in SHARED_WITH_WORLD
              if getattr(pg_collection, name, None) is not None and getattr(pg_collection, name) is not world
              and _ranks(getattr(pg_collection, name)) == ranks]
    if shared and not (synchronous and not overlap):
        raise RuntimeError(
            f"ISOEXEC_SHARED_COMMUNICATOR: {shared} would share the world's NCCL communicator, which orders its "
            "collectives in host issue order; that needs synchronous training without overlapped weight sync, DDP "
            "reduction or parameter gather")
    for name in shared:
        setattr(pg_collection, name, world)
    return shared


@dataclass(frozen=True)
class GroupUse:
    """A group the IsoExec trainer's step issues NCCL collectives on, and the kinds it issues."""

    name: str
    group: Callable[[], object]
    ops: tuple[str, ...]
    users: str


def _pgc(name: str):
    return lambda pgc: getattr(pgc, name, None)


def _mpu(getter: str, **kwargs):
    def get(pgc):
        from megatron.core import parallel_state
        return getattr(parallel_state, getter)(**kwargs)
    return get


#: The trainer's groups at TP / DP / EP (PP = CP = 1) and the collective kinds its step issues on each. ``tp_ep``
#: (Megatron's dispatcher) is unused: IsoExec runs its own MoE.
GROUP_USES = (
    GroupUse("world", lambda pgc: dist.group.WORLD, ("all_reduce", "all_gather", "broadcast"),
             "SkyRL barriers and object collectives, the weight source's object gathers"),
    GroupUse("tp", _pgc("tp"), ("all_gather", "all_to_all", "all_reduce", "broadcast"),
             "sequence-parallel gathers / all-to-all, ordered TP sums, vocab-parallel embedding, symmetric-memory "
             "setup, Megatron's TP sum of the sequence-partial gradients"),
    GroupUse("ep", _pgc("ep"), ("all_to_all", "all_gather", "all_reduce"),
             "fixed-order EP exchange, ordered EP step sum, MAX all-reduces"),
    GroupUse("tp_dp_cp", _pgc("tp_dp_cp"), ("all_reduce", "all_gather"),
             "node-shared host buffers, expert-bias token counts"),
    GroupUse("dp_cp", _pgc("dp_cp"), ("reduce_scatter", "all_gather", "all_reduce"),
             "DDP gradient reduce-scatter, the distributed optimizer's parameter all-gather"),
    GroupUse("dp", _mpu("get_data_parallel_group", with_context_parallel=False), ("all_reduce",),
             "SkyRL's metric all-reduce"),
    GroupUse("expt_dp", _pgc("expt_dp"), ("reduce_scatter", "all_gather"),
             "expert DDP reduce-scatter and parameter all-gather (a 1-rank communicator at expert DP 1)"),
    GroupUse("intra_dist_opt", _pgc("intra_dist_opt"), ("all_reduce",), "grad norm and zero count"),
)

#: Process groups a warm-up created, by ``id``.
_WARMED: dict[int, str] = {}


def _nccl_backend(group):
    try:
        backend = group._get_backend(torch.device("cuda"))
    except (RuntimeError, ValueError, AttributeError):
        return None
    return backend if type(backend).__name__ == "ProcessGroupNCCL" else None


def _run(op: str, nbytes: int, group) -> None:
    """One ``op`` over ``group`` moving ``nbytes`` in total, on zeros (FP32 for reductions, BF16 otherwise)."""
    size = dist.get_world_size(group)
    dtype = torch.float32 if op in ("all_reduce", "reduce_scatter") else torch.bfloat16
    per = max(1, nbytes // dtype.itemsize // size)
    zeros = lambda n: torch.zeros(n, dtype=dtype, device="cuda")  # noqa: E731
    if op == "all_reduce":
        dist.all_reduce(zeros(per * size), group=group)
    elif op == "all_gather":
        dist.all_gather_into_tensor(zeros(per * size), zeros(per), group=group)
    elif op == "reduce_scatter":
        dist.reduce_scatter_tensor(zeros(per), zeros(per * size), group=group)
    elif op == "all_to_all":
        dist.all_to_all_single(zeros(per * size), zeros(per * size), group=group)
    elif op == "broadcast":
        dist.broadcast(zeros(per * size), src=dist.get_global_rank(group, 0), group=group)
    else:
        raise ValueError(f"unknown collective {op!r}; known: {OPS}")


def _device_used() -> int:
    free, total = torch.cuda.mem_get_info()
    return total - free


def warm_communicators(pg_collection, uses: Iterable[GroupUse] = GROUP_USES, *, log=print) -> list[dict]:
    """Create and connect the communicator of every group in ``uses`` this rank is in. Collective over the world.
    Returns one row per group, with the device memory its communicator took."""
    if not (dist.is_available() and dist.is_initialized() and torch.cuda.is_available()):
        return []
    distinct: dict[int, tuple[object, list[str], list[str]]] = {}
    for use in uses:
        group = use.group(pg_collection)
        if group is None or group == dist.GroupMember.NON_GROUP_MEMBER or _nccl_backend(group) is None:
            continue
        _, names, ops = distinct.setdefault(id(group), (group, [], []))
        names.append(use.name)
        ops.extend(op for op in use.ops if op not in ops)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    start = _device_used()
    rows = []
    for key, (group, names, ops) in distinct.items():
        before = _device_used()
        created = key not in _WARMED and not _nccl_backend(group)._is_initialized()
        for op in ops:
            for nbytes in WARM_BYTES:
                _run(op, nbytes, group)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        _WARMED[key] = "+".join(names)
        rows.append(dict(name="+".join(names), size=dist.get_world_size(group), ops=ops, created=created,
                         gib=(_device_used() - before) / 2**30))
    total = (_device_used() - start) / 2**30
    created = [r for r in rows if r["created"]]
    log(f"[ISOEXEC-NCCL] rank {dist.get_rank()}: created {len(created)} communicators, {total:.2f} GiB "
        f"(mem_get_info delta; NVLS {os.environ.get(NVLS_ENV, 'default')}): "
        + ", ".join(f"{r['name']}[{r['size']}] {r['gib']:.2f}" for r in rows))
    return rows


def lazy_communicators() -> list[str]:
    """NCCL communicators of this rank created outside a warm-up (each group's description)."""
    lazy = []
    for group in list(dist.distributed_c10d._world.pg_map):
        if id(group) in _WARMED:
            continue
        backend = _nccl_backend(group)
        if backend is not None and backend._is_initialized():
            lazy.append(getattr(group, "group_desc", None) or group.group_name)
    return lazy


__all__ = ["GROUP_USES", "NVLS_ENV", "SHARED_WITH_WORLD", "WARM_BYTES", "GroupUse", "lazy_communicators",
           "share_world", "trainer_process_env", "warm_communicators"]
