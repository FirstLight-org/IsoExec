"""Observe actual GPUModelRunner V2 requests, cache admissions, and completed replay calls."""
from collections import Counter
from contextvars import ContextVar
import functools
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import socket
import sys
import time
import types

_active = ContextVar("glm_vllm_real_requests", default=None)
_part = ContextVar("glm_vllm_piecewise", default=False)


def emit(event, **values):
    record = {"time_ns": time.monotonic_ns(), "event": event, **values}
    events = Path(os.environ["GLM_VLLM_EVENTS"])
    events.mkdir(parents=True, exist_ok=True)   # node-local RUN_ROOT: the launcher creates it on the head only
    with (events / f"{socket.gethostname()}-{os.getpid()}.jsonl").open("a") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")


def patch(cls, name, body):
    old = getattr(cls, name)
    wrapper = functools.wraps(old)(lambda self, *a, **kw: body(old, self, *a, **kw))
    if isinstance(old, types.FunctionType) and old.__module__ == cls.__module__:
        # A Ray actor class made at import, before this patch, holds the original. Its qualified name now names
        # the wrapper, so cloudpickle would pickle it by value with its module's globals (Loguru's enqueue=True
        # sink holds a SimpleQueue, which refuses). An alias keeps it picklable by reference.
        alias = f"_glm_observed_{name}"
        setattr(cls, alias, old)
        old.__qualname__ = f"{cls.__qualname__}.{alias}"
    setattr(cls, name, wrapper)


def in_ray_actor():
    """Whether this process hosts a Ray actor (the actor ID is set before Ray unpickles the actor's class)."""
    ray = sys.modules.get("ray")
    try:
        return ray is not None and ray.is_initialized() and ray.get_runtime_context().get_actor_id() is not None
    except Exception:
        return False


def cache(old, self, request, *args, **kwargs):
    result = old(self, request, *args, **kwargs)
    emit("cache_lookup", request=request.request_id, hit=int(result[1]), prompt=int(request.num_prompt_tokens))
    return result


def advances(old, self, scheduler_output, *args, **kwargs):
    prefills = []
    for req_id, n in scheduler_output.num_scheduled_tokens.items():
        req = self.requests[req_id]
        if req.num_computed_tokens < req.num_prompt_tokens:
            prefills.append([req_id, int(req.num_computed_tokens), int(n), int(req.num_prompt_tokens)])
    if os.getenv("GLM_LOAD_OBSERVER"):
        counts = scheduler_output.num_scheduled_tokens
        if counts:
            emit("scheduled_batch", requests=len(counts), batched_tokens=sum(counts.values()),
                 active=len(self.running), waiting=len(self.waiting), decode_requests=len(counts)-len(prefills),
                 preempted=len(scheduler_output.preempted_req_ids or ()))
    result = old(self, scheduler_output, *args, **kwargs)
    if prefills:
        emit("scheduled_prefill", entries=prefills)
    return result


@functools.lru_cache(maxsize=1)
def observes_engine():
    # TP workers replay the same scheduler output. Record each engine's real requests once.
    from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

    return get_tensor_model_parallel_rank() == 0


def run(old, self, scheduler_output, intermediate_tensors=None, dummy_run=False, *args, **kwargs):
    # The engine uses this same entrypoint while profiling. Its dummy runs must never count.
    real = None
    if not dummy_run and not kwargs.get("is_profile", False) and scheduler_output.num_scheduled_tokens and observes_engine():
        real = {key:int(value) for key,value in scheduler_output.num_scheduled_tokens.items()}
    token = _active.set(real)
    try:
        return old(self, scheduler_output, intermediate_tensors, dummy_run, *args, **kwargs)
    finally:
        _active.reset(token)


def full(old, self, desc):
    out = old(self, desc)
    if _active.get():
        emit("replay", mode="FULL", requests=_active.get(), captured_tokens=int(desc.num_tokens))
    return out


def piecewise(old, self, *args, **kwargs):
    token = _part.set(True)
    try:
        return old(self, *args, **kwargs)
    finally:
        _part.reset(token)


def segments(old, self):
    out = old(self)
    if _part.get() and _active.get() and self.num_graphs > 0:
        emit("replay", mode="PIECEWISE", requests=_active.get(), segments=self.num_graphs, eager_breaks=self.num_eager_breaks)
    return out


def publish(old, self, request, num_tokens, retention_interval):
    result = old(self, request, num_tokens, retention_interval)
    if result is not None and 0 < num_tokens < self.block_size:
        emit("mamba_partial_publish", request=request.request_id, tokens=int(num_tokens),
             physical_block=int(self.block_size), hash_block=int(self.block_pool.hash_block_size))
    return result


def isoexec_modules():
    """The isoexec modules this process has imported. A native-arm process must have none."""
    return sorted(name for name in sys.modules if name == "isoexec" or name.startswith("isoexec."))


def _type_name(obj):
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def native_identity(worker):
    """The stock vLLM worker's receipt, with the keys of IsoExec's ``worker_identity``, read without importing
    isoexec: a native engine never loads it (``isoexec``'s import alone would honor IsoExec settings)."""
    import torch
    from vllm.distributed import get_tp_group

    model = worker.get_model()
    providers, layers, routed, groups = Counter(), [], [], set()
    for layer in model.modules():
        if _type_name(layer) == "vllm.models.glm5next.common.model.Glm5NextDecoderLayer":
            layers.append(layer.layer_idx)
            if type(layer.mlp).__name__ == "Glm5NextMoE":
                routed.append(layer.layer_idx)
                groups.add(layer.mlp.ep_group)
                method = layer.mlp.experts.routed_experts.quant_method
                kernel = getattr(method, "moe_kernel", None)
                providers[_type_name(getattr(kernel, "fused_experts", None) or method)] += 1
    rank = torch.distributed.get_rank()
    ep = {tuple(torch.distributed.get_process_group_ranks(g)) if g is not None else (rank,) for g in groups}
    cfg = worker.vllm_config
    return dict(model=_type_name(model), package=getattr(getattr(model, "source", None), "package", None),
                layers=sorted(layers), routed=sorted(routed), expert_providers=dict(providers), program=None,
                rank=rank, tp_members=list(get_tp_group().ranks), ep_members=list(next(iter(ep))) if len(ep) == 1 else [],
                gpu_uuid=str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid),
                dtype=str(cfg.model_config.dtype), cache_dtype=str(cfg.cache_config.cache_dtype),
                checkpoint=str(cfg.model_config.model), deployment=None, worker_model_source=None)


def isoexec_engine():
    # The IsoExec arm's launcher registers its plugin in every engine worker; the native arm sets 0.
    return os.environ.get("VLLM_ISOEXEC_REGISTERED") == "1"


def loaded_model(old, worker, *args, **kwargs):
    result = old(worker, *args, **kwargs)
    if not kwargs.get("load_dummy_weights") and "Glm5NextForConditionalGeneration" in (
            (worker.vllm_config.additional_config or {}).get("isoexec", {}).get("raw_model_config", {}).get("architectures", [])
            or getattr(worker.vllm_config.model_config.hf_config, "architectures", []) or []):
        if isoexec_engine():
            from isoexec.models.glm5_3_flash.serving_receipt import worker_identity

            record = worker_identity(worker)
        else:
            record = native_identity(worker)
        emit("loaded_model", **record, isoexec_engine=isoexec_engine(), isoexec_modules=len(isoexec_modules()),
             isoexec_examples=isoexec_modules()[:5])
    return result


def slept(old, worker, *args, **kwargs):
    # Once per colocated step: the engine sleeps for the trainer. Records that no later code imported isoexec.
    names = isoexec_modules()
    emit("engine_modules", pid=os.getpid(), isoexec_engine=isoexec_engine(), isoexec_modules=len(names),
         isoexec_examples=names[:5])
    return old(worker, *args, **kwargs)


def warmed_model(old, worker, *args, **kwargs):
    from isoexec.models.glm5_3_flash.serving_receipt import worker_identity

    result = old(worker, *args, **kwargs)
    record = worker_identity(worker)
    path = Path(os.environ["GLM_SERVING_MODELS"]) / f"rank-{record['rank']}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(path)
    return result


def placement_hook(side):
    def observe(old, worker, *args, **kwargs):
        from runtime_placement import after_setup

        return after_setup(side, old, worker, *args, **kwargs)
    return observe


# Patched only inside Ray actors. The process that creates the trainer actors pickles their class, which holds
# the original method by reference; each actor then resolves that reference to its own patched method, so the
# hook runs whether the arm's worker class is SkyRL's (native) or IsoExec's subclass.
actor_only = {"skyrl.backends.skyrl_train.workers.megatron.megatron_worker"}

hooks = {
    "vllm.v1.worker.gpu_worker": [("Worker", "init_device", placement_hook("engine")),
                                ("Worker", "load_model", loaded_model), ("Worker", "sleep", slept)],
    "skyrl.backends.skyrl_train.workers.megatron.megatron_worker": [
        ("MegatronPolicyWorkerBase", "init_model", placement_hook("trainer"))],
    "vllm.v1.core.single_type_kv_cache_manager": [("MambaManager", "_cache_partial_tail_block", publish)],
    "vllm.v1.core.kv_cache_manager": [("KVCacheManager", "get_computed_blocks", cache)],
    "vllm.v1.core.sched.scheduler": [("Scheduler", "_update_after_schedule", advances)],
    "vllm.v1.worker.gpu.model_runner": [("GPUModelRunner", "execute_model", run)],
    "vllm.v1.worker.gpu.cudagraph_utils": [("CudaGraphManager", "run_fullgraph", full), ("CudaGraphManager", "run_pw_graph", piecewise)],
    "vllm.compilation.breakable_cudagraph": [("BreakableCUDAGraphCapture", "replay", segments)],
}


class AfterImport(importlib.abc.MetaPathFinder):
    def __init__(self, selected):
        self.selected = selected

    def find_spec(self, fullname, path, target=None):
        if fullname not in self.selected:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return None
        execute = spec.loader.exec_module
        def load(module):
            execute(module)
            if fullname in actor_only and not in_ray_actor():
                return
            for cls, method, body in self.selected[fullname]:
                patch(getattr(module, cls), method, body)
        spec.loader.exec_module = load
        return spec


def install():
    selected = dict(hooks) if os.environ.get("GLM_VLLM_EVENTS") else {}
    if os.environ.get("GLM_SERVING_MODELS"):
        worker = "vllm.v1.worker.gpu_worker"
        selected[worker] = [*selected.get(worker, ()), ("Worker", "compile_or_warm_up_model", warmed_model)]
    sys.meta_path.insert(0, AfterImport(selected))
