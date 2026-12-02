"""Observe actual GPUModelRunner V2 requests, cache admissions, and completed replay calls."""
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

_active = ContextVar("glm_vllm_real_requests", default=None)
_part = ContextVar("glm_vllm_piecewise", default=False)


def emit(event, **values):
    record = {"time_ns": time.monotonic_ns(), "event": event, **values}
    with (Path(os.environ["GLM_VLLM_EVENTS"]) / f"{socket.gethostname()}-{os.getpid()}.jsonl").open("a") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")


def patch(cls, name, body):
    old = getattr(cls, name)
    setattr(cls, name, functools.wraps(old)(lambda self, *a, **kw: body(old, self, *a, **kw)))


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


def loaded_model(old, worker, *args, **kwargs):
    result = old(worker, *args, **kwargs)
    # Only an IsoExec-served model publishes its receipt: a stock (native) engine never imports isoexec.
    isoexec = (worker.vllm_config.additional_config or {}).get("isoexec")
    if not kwargs.get("load_dummy_weights") and isoexec and "Glm5NextForConditionalGeneration" in (
            isoexec.get("raw_model_config", {}).get("architectures", [])
            or getattr(worker.vllm_config.model_config.hf_config, "architectures", []) or []):
        from isoexec.models.glm5_3_flash.serving_receipt import worker_identity

        emit("loaded_model", **worker_identity(worker))
    return result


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


hooks = {
    "vllm.v1.worker.gpu_worker": [("Worker", "init_device", placement_hook("engine")),
                                ("Worker", "load_model", loaded_model)],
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
