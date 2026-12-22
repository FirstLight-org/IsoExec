"""Read membership from initialized worker process groups without executing a collective."""
import os
from pathlib import Path
import socket


def _store_endpoint(dist):
    store = dist.distributed_c10d._get_default_store()
    while hasattr(store, "underlying_store"):
        store = store.underlying_store
    if hasattr(store, "host") and hasattr(store, "port"):
        return f"tcp://{store.host}:{store.port}"
    if hasattr(store, "path"):
        return f"file://{store.path}"
    return None


def _group(dist, group):
    coordinator = hasattr(group, "ranks")
    pg = getattr(group, "device_group", group)
    if pg is None:
        if not coordinator:
            raise ValueError("runtime did not expose its process group")
        return {"members": list(group.ranks), "source": "runtime coordinator"}
    result = list(dist.get_process_group_ranks(pg))
    if coordinator and result != list(group.ranks):
        raise ValueError(f"process-group membership {result} differs from coordinator {group.ranks}")
    return {"members": result, "source": "torch process group"}


def placement(side, worker):
    import torch
    import torch.distributed as dist

    if not dist.is_initialized():
        raise ValueError("torch.distributed was not initialized at actor setup")
    if side == "trainer":
        from megatron.core import parallel_state as mp

        world = dist.group.WORLD
        tp, ep = mp.get_tensor_model_parallel_group(), mp.get_expert_model_parallel_group()
    else:
        from vllm.distributed import parallel_state as vp

        world, tp, ep = vp.get_world_group(), vp.get_tp_group(), vp.get_ep_group()
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    record = dict(side=side, pid=os.getpid(), hostname=socket.gethostname(),
                  boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                  cuda_device=device, gpu_uuid=str(properties.uuid), gpu_name=properties.name,
                  rank=dist.get_rank(), world=_group(dist, world), tp=_group(dist, tp), ep=_group(dist, ep),
                  endpoint=_store_endpoint(dist) or getattr(worker, "distributed_init_method", None))
    from glm_vllm_observer import isoexec_modules

    names = isoexec_modules()
    record.update(isoexec_modules=len(names), isoexec_examples=names[:5])
    import ray

    if ray.is_initialized():
        context = ray.get_runtime_context()
        record.update(ray_node_id=str(context.get_node_id()), ray_actor_id=str(context.get_actor_id()))
    return record


_seen = set()


def after_setup(side, old, worker, *args, **kwargs):
    result = old(worker, *args, **kwargs)
    from glm_vllm_observer import emit

    try:
        record = placement(side, worker)
        key = (side, record["endpoint"], record["gpu_uuid"], record["rank"],
               tuple(record["world"]["members"]), tuple(record["tp"]["members"]), tuple(record["ep"]["members"]))
        if key not in _seen:
            emit("runtime_placement", **record)
            _seen.add(key)
    except Exception as error:
        emit("runtime_placement_error", side=side, pid=os.getpid(), error=repr(error))
    return result
