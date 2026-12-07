"""Resolved-value probe of the three-arm DeepSeek-V4.1-Flash comparison: what each live process actually built.

Installed by this directory's sitecustomize in every Python process of a run when V41_3ARM_PROBE_DIR is set (the
launcher sets it, identically in every arm). It hooks module imports and, after the hooked call returns, writes one
JSON record per event into V41_3ARM_PROBE_DIR (``<host>-<pid>-<seq>-<kind>.json``, written whole then renamed):

    trainer_built     SkyRL's Megatron policy/ref worker after init_model: every TransformerConfig the built model
                      holds (and the worker's provider), the DistributedDataParallelConfig of each DDP chunk, the
                      OptimizerConfig of each (chained) optimizer, the Megatron grid, the worker's resolved
                      empty-cache flags, the trained-parameter census by category, wgrad-fusion availability,
                      the fake-quant switch as the trainer module resolved it, the worker's SkyRL config
    train_runtime     the first two policy forward_backward calls: activation-recompute calls (megatron-core
                      checkpoint / CheckpointWithoutOutput and TE's checkpoint; IsoExec's
                      recompute calls megatron-core's) and PackedSeqParams formats
                      constructed so far in the process
    engine_kv_ready   vLLM's EngineCore after KV-cache initialization: the whole VllmConfig and the KV cache
    engine_worker     each vLLM GPU worker after compile/warm-up: rank, model class and file, resolved compilation
    engine_sleep      each vLLM GPU worker sleep (level) and wake-up
    engine_weight_sync  each vLLM GPU worker's completed weight update (finish_weight_update), with the running
                      counts of update_weights and finish_weight_update calls in that worker

Every record carries the process's identity (pid, ppid, argv), its environment as the process sees it at that
moment (os.environ; names that look like credentials are redacted) and where the key packages were imported from.
The probe never changes a value it observes, and a failure inside it is recorded (``probe_error``), never raised.
"""
from __future__ import annotations

import dataclasses
import enum
import importlib.abc
import importlib.util
import json
import os
import re
import socket
import sys
import threading
import time

DIR = os.environ.get("V41_3ARM_PROBE_DIR", "")
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|NETRC|AUTH", re.IGNORECASE)
KEY_MODULES = ("skyrl", "skyrl_gym", "isoexec", "vllm", "megatron.core", "megatron.bridge", "transformer_engine",
               "flashinfer", "deep_gemm", "torch", "triton", "ray", "transformers", "flash_attn",
               "fused_weight_gradient_mlp_cuda", "v41_3arm_probe")
_lock = threading.Lock()
_seq = [0]
_counters: dict = {"recompute": {}, "packed_seq_params": {}}
_sleeps: list = []
_fb_calls = [0]


# ---------------------------------------------------------------------------------------------------- records
def _plain(value, depth=0):
    """A JSON-able rendering of a config value: primitives as they are, enums by name, dtypes and callables by name,
    containers recursively (bounded), anything else by type and a short repr."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else repr(value)
    if isinstance(value, enum.Enum):
        return f"{type(value).__name__}.{value.name}"
    if depth > 4:
        return f"<{type(value).__name__}>"
    if isinstance(value, dict):
        return {str(k): _plain(v, depth + 1) for k, v in list(value.items())[:400]}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        out = [_plain(v, depth + 1) for v in items[:400]]
        return out + [f"<... {len(items) - 400} more>"] if len(items) > 400 else out
    module = type(value).__module__
    if module == "torch" and type(value).__name__ == "dtype":
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {"__class__": f"{type(value).__module__}.{type(value).__qualname__}",
                **{f.name: _plain(getattr(value, f.name, None), depth + 1) for f in dataclasses.fields(value)}}
    if callable(value):
        name = getattr(value, "__qualname__", None) or getattr(value, "__name__", None) or type(value).__name__
        return f"<callable {getattr(value, '__module__', '?')}.{name}>"
    if hasattr(value, "__dict__") and type(value).__name__.endswith("Config") and depth < 3:
        return {"__class__": f"{module}.{type(value).__qualname__}",
                **{k: _plain(v, depth + 1) for k, v in vars(value).items() if not k.startswith("_")}}
    text = repr(value)
    return f"<{type(value).__name__}> {text[:200]}"


def _environment() -> dict:
    return {k: ("<redacted>" if SECRET.search(k) else v) for k, v in sorted(os.environ.items())}


def _module_path(name):
    module = sys.modules.get(name)
    if module is None:
        return None
    path = getattr(module, "__file__", None)
    if path is None:
        paths = list(getattr(module, "__path__", []) or [])
        path = paths[0] if paths else None
    return os.path.realpath(path) if path else "<no file>"


def _modules() -> dict:
    """Where the key packages came from, every isoexec module loaded, and loaded module files per sys.path entry."""
    entries = sorted({os.path.realpath(p) for p in sys.path if p and os.path.isdir(p)}, key=len, reverse=True)
    per_entry, unplaced = {}, []
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if not path:
            continue
        real = os.path.realpath(path)
        root = next((e for e in entries if real.startswith(e + os.sep)), None)
        if root is None:
            if len(unplaced) < 50:
                unplaced.append(real)
        else:
            per_entry[root] = per_entry.get(root, 0) + 1
    isoexec = sorted(n for n in sys.modules if n == "isoexec" or n.startswith("isoexec."))
    return dict(key={name: _module_path(name) for name in KEY_MODULES}, isoexec_count=len(isoexec),
                isoexec_examples=isoexec[:20], files_per_sys_path_entry=per_entry, files_outside_sys_path=unplaced,
                sys_path=list(sys.path))


def _identity() -> dict:
    try:
        with open(f"/proc/{os.getpid()}/cmdline", "rb") as f:
            cmdline = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        cmdline = " ".join(sys.argv)
    return dict(pid=os.getpid(), ppid=os.getppid(), host=socket.gethostname(), cmdline=cmdline[:2000],
                executable=sys.executable, cwd=os.getcwd())


def write(kind: str, payload: dict) -> None:
    if not DIR:
        return
    with _lock:
        _seq[0] += 1
        seq = _seq[0]
    record = dict(kind=kind, t=time.time(), **_identity(), **payload)
    try:
        record["environment"] = _environment()
        record["modules"] = _modules()
    except Exception as exc:  # noqa: BLE001
        record["probe_error_context"] = repr(exc)
    os.makedirs(DIR, exist_ok=True)
    name = f"{socket.gethostname()}-{os.getpid()}-{seq:03d}-{kind}.json"
    tmp = os.path.join(DIR, f".{name}.tmp")
    with open(tmp, "w") as f:
        json.dump(record, f, default=str)
    os.replace(tmp, os.path.join(DIR, name))


def _guarded(kind, fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - never break the observed process
        import traceback

        try:
            write("probe_error", dict(event=kind, error=f"{type(exc).__name__}: {exc}",
                                      traceback=traceback.format_exc()[-4000:]))
        except Exception:  # noqa: BLE001
            print(f"V41_3ARM_PROBE_ERROR {kind} {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------------- trainer
PARAM_CATEGORIES = (
    ("indexer", re.compile(r"\.indexer\.")),
    ("router_bias", re.compile(r"(expert_bias|gate\.bias|gate\.bias_vl)$")),
    ("router", re.compile(r"(\.router\.|\.gate\.(weight|wg)|\.gate$)")),
    ("routed_experts", re.compile(r"\.experts\.")),
    ("shared_experts", re.compile(r"shared_expert")),
    ("engram", re.compile(r"engram")),
    ("embedding", re.compile(r"(embedding|embed_tokens|\.embed\.)")),
    ("head", re.compile(r"(output_layer|lm_head|\.head\.)")),
    ("mhc", re.compile(r"(\.hc_|hyper|\.mhc)")),
    ("norm", re.compile(r"norm")),
    ("attention", re.compile(r"(self_attention|\.attn\.|attention)")),
)


def _category(name: str) -> str:
    qualified = "." + name
    return next((label for label, pattern in PARAM_CATEGORIES if pattern.search(qualified)), "other")


def _census(chunks) -> dict:
    out = dict(total=0, trainable=0, by_category={}, dtypes={}, buffers={})
    for chunk in chunks:
        for name, p in chunk.named_parameters():
            n = p.numel()
            cat = out["by_category"].setdefault(_category(name), dict(total=0, trainable=0, tensors=0,
                                                                       trainable_tensors=0, example=name))
            cat["total"] += n
            cat["tensors"] += 1
            out["total"] += n
            key = str(p.dtype)
            out["dtypes"][key] = out["dtypes"].get(key, 0) + n
            if p.requires_grad:
                cat["trainable"] += n
                cat["trainable_tensors"] += 1
                out["trainable"] += n
        for name, b in chunk.named_buffers():
            cat = out["buffers"].setdefault(_category(name), dict(numel=0, tensors=0, example=name))
            cat["numel"] += b.numel()
            cat["tensors"] += 1
    return out


def _transformer_configs(worker, chunks) -> list:
    from megatron.core.transformer.transformer_config import TransformerConfig

    found = {}
    provider = getattr(worker, "provider", None)
    if isinstance(provider, TransformerConfig):
        found[id(provider)] = (provider, "worker.provider")
    for i, chunk in enumerate(chunks):
        for mod_name, module in chunk.named_modules():
            config = getattr(module, "config", None)
            if isinstance(config, TransformerConfig) and id(config) not in found:
                found[id(config)] = (config, f"chunk{i}:{mod_name or '<root>'}:{type(module).__name__}")
    out, by_content = [], {}
    for config, where in found.values():
        dump = _plain(config)
        key = json.dumps(dump, sort_keys=True, default=str)
        if key in by_content:
            by_content[key]["where"].append(where)
            continue
        entry = dict(where=[where], cls=f"{type(config).__module__}.{type(config).__qualname__}", fields=dump)
        by_content[key] = entry
        out.append(entry)
    return out


def _safe_attr(obj, name):
    try:
        return getattr(obj, name, None)
    except Exception:  # noqa: BLE001 - properties that assert on some states
        return None


def _optimizer_configs(optimizer) -> list:
    if optimizer is None:
        return []
    out, stack, seen = [], [("optimizer", optimizer)], set()
    while stack:
        where, opt = stack.pop()
        if id(opt) in seen:
            continue
        seen.add(id(opt))
        chained = _safe_attr(opt, "chained_optimizers")
        config = _safe_attr(opt, "config")
        inner = None if chained else _safe_attr(opt, "optimizer")     # a ChainedOptimizer of several asserts here
        out.append(dict(where=where, cls=f"{type(opt).__module__}.{type(opt).__qualname__}",
                        config=_plain(config) if config is not None else None,
                        inner=f"{type(inner).__module__}.{type(inner).__qualname__}"))
        for i, child in enumerate(chained or []):
            stack.append((f"{where}.chained_optimizers[{i}]", child))
    return out


def _grid() -> dict:
    import torch

    out = {}
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        out.update(rank=torch.distributed.get_rank(), world=torch.distributed.get_world_size())
    try:
        from megatron.core import parallel_state as mpu

        for name in ("tensor_model_parallel", "pipeline_model_parallel", "context_parallel", "expert_model_parallel",
                     "expert_tensor_parallel", "data_parallel", "expert_data_parallel"):
            size = getattr(mpu, f"get_{name}_world_size", None)
            rank = getattr(mpu, f"get_{name}_rank", None)
            try:
                out[name] = dict(size=size() if size else None, rank=rank() if rank else None)
            except Exception as exc:  # noqa: BLE001
                out[name] = dict(error=repr(exc)[:200])
    except ImportError:
        pass
    try:
        device = torch.cuda.current_device()
        out["cuda_device"] = device
        out["cuda_uuid"] = str(torch.cuda.get_device_properties(device).uuid)
    except Exception as exc:  # noqa: BLE001
        out["cuda_device_error"] = repr(exc)[:200]
    return out


def _switches() -> dict:
    """Process-wide switches as the loaded modules resolved them."""
    out = {}
    layers = sys.modules.get("megatron.core.tensor_parallel.layers")
    if layers is not None:
        out["mcore_grad_accum_fusion_available"] = getattr(layers, "_grad_accum_fusion_available", None)
    wgrad = sys.modules.get("isoexec.ops.mm.wgrad")
    if wgrad is not None:
        out["isoexec_wgrad_fusion_enabled"] = bool(wgrad.enabled())
        out["isoexec_wgrad_counts"] = dict(getattr(wgrad, "COUNTS", {}))
    fq = sys.modules.get("skyrl.backends.skyrl_train.patches.megatron.deepseek_v41.fake_quant")
    if fq is not None:
        out["skyrl_dsv41_fake_quant"] = {k: _plain(getattr(fq, k)) for k in ("ENABLED", "RECIPE") if hasattr(fq, k)}
    attn = sys.modules.get("skyrl.backends.skyrl_train.patches.megatron.deepseek_v41.attention")
    if attn is not None:
        out["skyrl_dsv41_attention_switches"] = {k: _plain(v) for k, v in vars(attn).items()
                                                 if k.isupper() and isinstance(v, (bool, int, str, float))}
    try:
        import torch

        out["torch_deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
        out["cuda_allocator_settings"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
        out["tf32_matmul"] = torch.backends.cuda.matmul.allow_tf32
        out["cudnn_allow_tf32"] = torch.backends.cudnn.allow_tf32
    except Exception:  # noqa: BLE001
        pass
    return out


# Module attributes that switch activation recompute on where they are True (megatron-core: TransformerLayer,
# attention, MLA, MoE layer and experts, TransformerBlock's mHC), or that list the recomputed regions (IsoExec's
# MegatronModel). Inert settings (recompute_modules without a granularity) are not module state, so they are not here.
_RECOMPUTE_ATTR = __import__("re").compile(r"recompute|^checkpoint_core_attention$")
_RECOMPUTE_REGIONS = ("activation_checkpoint_layers", "_activation_checkpoint_regions")


def _recompute_active(chunks) -> dict:
    """Every module attribute of the built model that turns activation recompute on, by attribute name."""
    active: dict = {}
    scanned = 0
    for i, chunk in enumerate(chunks):
        for path, module in chunk.named_modules():
            scanned += 1
            for name, value in vars(module).items():
                if name not in _RECOMPUTE_REGIONS and not _RECOMPUTE_ATTR.search(name):
                    continue
                on = value is True if name not in _RECOMPUTE_REGIONS else bool(value)
                if on:
                    entry = active.setdefault(name, dict(count=0, examples=[]))
                    entry["count"] += 1
                    if len(entry["examples"]) < 3:
                        entry["examples"].append(f"{i}:{path or '<root>'}")
    return dict(modules_scanned=scanned, active=active)


def _dump_trainer(worker, role) -> None:
    chunks = list(getattr(worker, "actor_module", None) or [])
    ddp = []
    for i, chunk in enumerate(chunks):
        config = getattr(chunk, "ddp_config", None)
        ddp.append(dict(chunk=i, cls=f"{type(chunk).__module__}.{type(chunk).__qualname__}",
                        ddp_config=_plain(config) if config is not None else None))
    cfg = getattr(worker, "cfg", None)
    try:
        skyrl_cfg = _plain(dataclasses.asdict(cfg)) if dataclasses.is_dataclass(cfg) else _plain(cfg)
    except Exception as exc:  # noqa: BLE001
        skyrl_cfg = f"<unserializable {exc!r}>"
    resolved = {k: _plain(getattr(worker, k, "<absent>")) for k in
                ("empty_cuda_cache", "empty_cuda_cache_after_backward", "enable_router_replay", "is_vlm")}
    write("trainer_built", dict(
        role=role, worker_cls=f"{type(worker).__module__}.{type(worker).__qualname__}", grid=_grid(),
        transformer_configs=_transformer_configs(worker, chunks), ddp=ddp,
        optimizers=_optimizer_configs(getattr(worker, "optimizer", None)), worker_resolved=resolved,
        params=_census(chunks), recompute=_recompute_active(chunks), switches=_switches(),
        counters=_snapshot_counters(), skyrl_cfg=skyrl_cfg))


def _transports():
    """This process's V4.1 symmetric-memory fast-path receipts (IsoExec's ``providers.TRANSPORT_RECEIPTS``:
    ``tp_reducer`` / ``ep_exchange`` per group, "tree" / "mega..." or the NCCL form with its reason); None where
    IsoExec's V4.1 providers are not loaded (the native arms)."""
    table = getattr(sys.modules.get("isoexec.models.deepseek_v4_1_flash.providers"), "TRANSPORT_RECEIPTS", None)
    return json.loads(json.dumps(table, default=str)) if table is not None else None


def _dump_runtime(worker, call) -> None:
    write("train_runtime", dict(call=call, grid=_grid(), counters=_snapshot_counters(), switches=_switches(),
                                transports=_transports()))


def _snapshot_counters() -> dict:
    with _lock:
        return json.loads(json.dumps(_counters))


def _bump(group, key):
    with _lock:
        bucket = _counters.setdefault(group, {})
        bucket[key] = bucket.get(key, 0) + 1


def _install(cls, name, wrapper, original) -> None:
    """Put ``wrapper`` on ``cls`` as ``name``, named where it now lives (``cls.__module__``, ``<cls>.<name>``), so a
    pickler finds it by reference. Ray exports an actor class by value with the functions it cannot find by name, and
    the wrapped original (no longer reachable under its own name) would drag its module's globals along, e.g. SkyRL's
    loguru logger, whose queue of an enqueue=True sink refuses pickling."""
    wrapper._v41_probe = True
    wrapper.__wrapped__ = original
    wrapper.__module__ = cls.__module__
    wrapper.__name__ = name
    wrapper.__qualname__ = f"{cls.__qualname__}.{name}"
    wrapper.__doc__ = getattr(original, "__doc__", None)
    setattr(cls, name, wrapper)


_WORKER_ROLES = {"MegatronPolicyWorkerBase": "policy", "MegatronRefWorkerBase": "ref"}


def _worker_role(cls):
    for base in getattr(cls, "__mro__", ()):
        if base.__name__ in _WORKER_ROLES and "megatron_worker" in base.__module__:
            return _WORKER_ROLES[base.__name__]
    return None


def _patch_worker_class(cls) -> None:
    """Wrap a SkyRL Megatron worker class's init_model (and the policy's forward_backward) before Ray makes it an
    actor class. Ray captures every method when ray.remote runs (its tracing wrappers close over them) and pickles
    them with the actor class: a method replaced afterwards would be bypassed in the worker, and the replaced
    original, no longer reachable by name, would be pickled by value with its module's globals (SkyRL's loguru
    logger and its queue). Wrappers are named where they live, so they pickle by reference; nested calls (a subclass
    calling super()) record once, from the outermost."""
    role = _worker_role(cls)
    if role is None:
        return
    names = ("init_model", "forward_backward") if role == "policy" else ("init_model",)
    for name in names:
        original = getattr(cls, name, None)
        if original is None or getattr(original, "_v41_probe", False) and name not in vars(cls):
            continue                     # inherited from a class already wrapped
        if getattr(vars(cls).get(name), "_v41_probe", False):
            continue                     # this class's own method is already wrapped

        def wrapper(self, *args, _original=original, _name=name, _role=role, **kwargs):
            depth = self.__dict__.get(f"_v41_depth_{_name}", 0)
            self.__dict__[f"_v41_depth_{_name}"] = depth + 1
            try:
                result = _original(self, *args, **kwargs)
            finally:
                self.__dict__[f"_v41_depth_{_name}"] = depth
            if depth == 0:
                if _name == "init_model":
                    _guarded("trainer_built", lambda: _dump_trainer(self, _role))
                else:
                    _fb_calls[0] += 1
                    if _fb_calls[0] <= 2:
                        call = _fb_calls[0]
                        _guarded("train_runtime", lambda: _dump_runtime(self, call))
            return result

        _install(cls, name, wrapper, original)


def _patch_ray_actor(mod) -> None:
    original = getattr(mod, "_make_actor", None)
    if original is None or getattr(original, "_v41_probe", False):
        return

    def _make_actor(cls, *args, **kwargs):
        _guarded("ray_actor_patch", lambda: _patch_worker_class(cls))
        return original(cls, *args, **kwargs)

    _make_actor._v41_probe = True
    _make_actor.__wrapped__ = original
    _make_actor.__module__ = mod.__name__
    _make_actor.__qualname__ = _make_actor.__name__ = "_make_actor"
    mod._make_actor = _make_actor


def _count_calls(owner, attr, label):
    original = getattr(owner, attr, None)
    if original is None or getattr(original, "_v41_probe", False):
        return

    def wrapper(*args, **kwargs):
        _bump("recompute", label)
        return original(*args, **kwargs)

    wrapper._v41_probe = True
    wrapper.__wrapped__ = original
    for name in ("__name__", "__qualname__", "__doc__", "__module__"):
        try:
            setattr(wrapper, name, getattr(original, name))
        except (AttributeError, TypeError):
            pass
    setattr(owner, attr, wrapper)


def _patch_mcore_random(mod) -> None:
    _count_calls(mod, "checkpoint", "megatron.core.tensor_parallel.checkpoint")
    cls = getattr(mod, "CheckpointWithoutOutput", None)
    if cls is not None:
        _count_calls(cls, "checkpoint", "megatron.core.CheckpointWithoutOutput.checkpoint")


def _patch_te_checkpoint(mod) -> None:
    _count_calls(mod, "checkpoint", "transformer_engine.pytorch.distributed.checkpoint")


def _patch_packed_seq_params(mod) -> None:
    cls = getattr(mod, "PackedSeqParams", None)
    if cls is None or getattr(cls.__init__, "_v41_probe", False):
        return
    original = cls.__init__

    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        _bump("packed_seq_params", str(getattr(self, "qkv_format", None)))

    _install(cls, "__init__", __init__, original)


# ---------------------------------------------------------------------------------------------------- engine
def _kv_summary(kv) -> dict:
    if kv is None:
        return {}
    out = {"num_blocks": getattr(kv, "num_blocks", None)}
    groups = getattr(kv, "kv_cache_groups", None) or []
    out["groups"] = [dict(layers=len(getattr(g, "layer_names", []) or []),
                          spec=_plain(getattr(g, "kv_cache_spec", None))) for g in groups[:16]]
    tensors = getattr(kv, "kv_cache_tensors", None) or []
    out["tensor_bytes"] = sum(int(getattr(t, "size", 0) or 0) for t in tensors)
    return out


def _patch_engine_core(mod) -> None:
    cls = getattr(mod, "EngineCore", None)
    if cls is None or getattr(cls._initialize_kv_caches, "_v41_probe", False):
        return
    original = cls._initialize_kv_caches

    def _initialize_kv_caches(self, vllm_config, *args, **kwargs):
        result = original(self, vllm_config, *args, **kwargs)
        _guarded("engine_kv_ready", lambda: write("engine_kv_ready", dict(
            engine_cls=f"{type(self).__module__}.{type(self).__qualname__}",
            vllm_config=_plain(vllm_config), kv_cache=_kv_summary(result))))
        return result

    _install(cls, "_initialize_kv_caches", _initialize_kv_caches, original)


def _engine_worker_record(worker) -> dict:
    runner = getattr(worker, "model_runner", None)
    model = getattr(runner, "model", None)
    inner = getattr(model, "model", model)
    import inspect

    def where(obj):
        try:
            return inspect.getsourcefile(type(obj))
        except (TypeError, OSError):
            return None

    config = getattr(worker, "vllm_config", None)
    return dict(rank=getattr(worker, "rank", None), local_rank=getattr(worker, "local_rank", None),
                runner_cls=f"{type(runner).__module__}.{type(runner).__qualname__}",
                model_cls=f"{type(model).__module__}.{type(model).__qualname__}", model_file=where(model),
                inner_model_cls=f"{type(inner).__module__}.{type(inner).__qualname__}",
                compilation_config=_plain(getattr(config, "compilation_config", None)),
                cache_config=_plain(getattr(config, "cache_config", None)), grid=_grid(), switches=_switches())


def _patch_gpu_worker(mod) -> None:
    cls = getattr(mod, "Worker", None)
    if cls is None:
        return
    if not getattr(cls.compile_or_warm_up_model, "_v41_probe", False):
        original = cls.compile_or_warm_up_model

        def compile_or_warm_up_model(self, *args, _original=original, **kwargs):    # bound now: `original` is reused
            result = _original(self, *args, **kwargs)
            _guarded("engine_worker", lambda: write("engine_worker", _engine_worker_record(self)))
            return result

        _install(cls, "compile_or_warm_up_model", compile_or_warm_up_model, original)
    for name in ("update_weights", "finish_weight_update"):
        original = getattr(cls, name, None)
        if original is None or getattr(original, "_v41_probe", False):
            continue

        def sync(self, *args, _original=original, _name=name, **kwargs):
            result = _original(self, *args, **kwargs)
            _bump("weight_sync", _name)
            if _name == "finish_weight_update":
                _guarded("engine_weight_sync", lambda: write("engine_weight_sync", dict(
                    rank=getattr(self, "rank", None), counts=_snapshot_counters().get("weight_sync", {}),
                    cuda_uuid=_grid().get("cuda_uuid"))))
            return result

        _install(cls, name, sync, original)
    for name in ("sleep", "wake_up"):
        original = getattr(cls, name, None)
        if original is None or getattr(original, "_v41_probe", False):
            continue

        def method(self, *args, _original=original, _name=name, **kwargs):
            result = _original(self, *args, **kwargs)
            level = kwargs.get("level", args[0] if args else None) if _name == "sleep" else None
            tags = kwargs.get("tags", args[0] if args else None) if _name == "wake_up" else None
            _guarded("engine_sleep", lambda: write("engine_sleep", dict(
                call=_name, level=_plain(level), tags=_plain(tags), rank=getattr(self, "rank", None))))
            return result

        _install(cls, name, method, original)


# ---------------------------------------------------------------------------------------------------- install
# ---------------------------------------------------------------------------------------------------- rollouts
ROLLOUTS = os.path.join(os.path.dirname(DIR.rstrip("/")), "rollouts") if DIR else ""
_writers: list = []


def _rollout_note(record: dict) -> None:
    os.makedirs(ROLLOUTS, exist_ok=True)
    with _lock, open(os.path.join(ROLLOUTS, "timing.jsonl"), "a") as f:
        f.write(json.dumps(record) + "\n")


def _right_aligned(t, lengths):
    """Rows of a (batch, max_response) tensor whose responses are right-aligned (SkyRL's batch layout)."""
    if t is None:
        return None
    t = t.detach().cpu()
    width = t.shape[1]
    return [t[i, width - n:] if n else t[i, :0] for i, n in enumerate(lengths)]


def _write_rollouts(step, gen, uids, trainer_lp, rollout_lp, loss_mask, advantages, tokenizer, capture_s):
    """RUN/rollouts/step_<N>.npz (token ids, both log-probs, loss mask, reward, advantage) and step_<N>.jsonl.gz (one
    line per response: decoded prompt and response, finish reason, reward, per-response log-prob mismatch)."""
    import gzip

    import numpy as np
    import torch

    t0 = time.perf_counter()
    prompts, responses = gen["prompt_token_ids"], gen["response_ids"]
    lengths = [len(r) for r in responses]
    rewards = [float(sum(r)) if isinstance(r, (list, tuple)) else float(r) for r in gen["rewards"]]
    reasons = list(gen.get("stop_reasons") or [None] * len(responses))
    tr, ro, lm, ad = (_right_aligned(x, lengths) for x in (trainer_lp, rollout_lp, loss_mask, advantages))
    if ro is None and gen.get("rollout_logprobs") is not None:
        ro = [torch.tensor(x, dtype=torch.float32) for x in gen["rollout_logprobs"]]
    cat = lambda rows, dt: (np.concatenate([np.asarray(r.float() if dt == np.float32 else r, dtype=dt) for r in rows])
                            if rows is not None and rows else np.zeros(0, dt))
    offsets = lambda seqs: np.concatenate([[0], np.cumsum([len(x) for x in seqs])]).astype(np.int64)
    adv = [float((a.float() * m.float()).sum() / max(1.0, float(m.float().sum()))) for a, m in zip(ad, lm)] \
        if ad is not None and lm is not None else [float("nan")] * len(responses)
    base = os.path.join(ROLLOUTS, f"step_{step:03d}")
    os.makedirs(ROLLOUTS, exist_ok=True)
    np.savez_compressed(
        base + ".npz.tmp.npz", step=np.int64(step),
        prompt_ids=np.concatenate([np.asarray(x, np.int32) for x in prompts]), prompt_offsets=offsets(prompts),
        response_ids=np.concatenate([np.asarray(x, np.int32) for x in responses]), response_offsets=offsets(responses),
        rollout_logprobs=cat(ro, np.float32), trainer_logprobs=cat(tr, np.float32), loss_mask=cat(lm, np.int8),
        reward=np.asarray(rewards, np.float32), advantage=np.asarray(adv, np.float32))
    os.replace(base + ".npz.tmp.npz", base + ".npz")
    with gzip.open(base + ".jsonl.gz.tmp", "wt") as f:
        for i, (p, r) in enumerate(zip(prompts, responses)):
            row = dict(i=i, uid=uids[i] if i < len(uids) else None, finish_reason=reasons[i], reward=rewards[i],
                       advantage=adv[i], prompt_tokens=len(p), response_tokens=len(r))
            if tr is not None and ro is not None and lm is not None:
                m = lm[i] > 0
                a, b = tr[i].float()[m], ro[i].float()[m]
                d = (a - b).abs()
                row.update(lp_tokens=int(m.sum()), lp_abs_diff_mean=float(d.mean()) if d.numel() else 0.0,
                           lp_abs_diff_max=float(d.max()) if d.numel() else 0.0,
                           lp_bits_differ=int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32))
                                              .sum()))
            row.update(prompt=tokenizer.decode(p, skip_special_tokens=False),
                       response=tokenizer.decode(r, skip_special_tokens=False))
            f.write(json.dumps(row) + "\n")
    os.replace(base + ".jsonl.gz.tmp", base + ".jsonl.gz")
    _rollout_note(dict(step=step, responses=len(responses), capture_s=round(capture_s, 4),
                       write_s=round(time.perf_counter() - t0, 4),
                       bytes=os.path.getsize(base + ".npz") + os.path.getsize(base + ".jsonl.gz")))


def _patch_trainer(mod) -> None:
    """Every update's rollouts, every arm alike (logging only): the generator output after reward post-processing,
    the trainer's log-probs of the scoring forward, and the advantages are captured on the driver; a writer thread
    decodes and writes them (RUN/rollouts), so the step waits only for the capture (timed in rollouts/timing.jsonl)."""
    cls = getattr(mod, "RayPPOTrainer", None)
    if cls is None or getattr(cls, "_v41_rollouts", False):
        return
    cls._v41_rollouts = True
    post, score, advantages = (cls.postprocess_generator_output, cls.fwd_logprobs_values_reward,
                               cls.compute_advantages_and_returns)

    def postprocess_generator_output(self, generator_output, uids):
        out = post(self, generator_output, uids)
        try:
            gen, ids = out
            self.__dict__["_v41_rollout"] = dict(step=int(self.global_step), gen=gen, uids=list(ids))
        except Exception as exc:  # noqa: BLE001 - logging only: never break the step
            _rollout_note(dict(error=f"capture generator output: {exc!r}"))
        return out

    def fwd_logprobs_values_reward(self, training_input):
        out = score(self, training_input)
        try:
            t0 = time.perf_counter()
            r = self.__dict__.get("_v41_rollout")
            if r is not None:
                take = lambda k: None if out.get(k) is None else out[k].detach().to("cpu", copy=True)
                r.update(trainer_lp=take("action_log_probs"), rollout_lp=take("rollout_logprobs"),
                         loss_mask=take("loss_mask"), capture_s=time.perf_counter() - t0)
        except Exception as exc:  # noqa: BLE001
            _rollout_note(dict(error=f"capture log-probs: {exc!r}"))
        return out

    def compute_advantages_and_returns(self, data):
        out = advantages(self, data)
        try:
            t0 = time.perf_counter()
            r = self.__dict__.pop("_v41_rollout", None)
            if r is not None:
                adv = None if out.get("advantages") is None else out["advantages"].detach().to("cpu", copy=True)
                capture_s = r.get("capture_s", 0.0) + time.perf_counter() - t0
                args = (r["step"], r["gen"], r["uids"], r.get("trainer_lp"), r.get("rollout_lp"), r.get("loss_mask"),
                        adv, self.tokenizer, capture_s)

                def run(args=args):
                    try:
                        _write_rollouts(*args)
                    except Exception as exc:  # noqa: BLE001
                        _rollout_note(dict(step=args[0], error=f"write: {type(exc).__name__}: {exc}"))

                th = threading.Thread(target=run, name=f"v41-rollouts-{r['step']}", daemon=False)
                th.start()
                _writers.append(th)
        except Exception as exc:  # noqa: BLE001
            _rollout_note(dict(error=f"capture advantages: {exc!r}"))
        return out

    for name, fn, orig in (("postprocess_generator_output", postprocess_generator_output, post),
                           ("fwd_logprobs_values_reward", fwd_logprobs_values_reward, score),
                           ("compute_advantages_and_returns", compute_advantages_and_returns, advantages)):
        _install(cls, name, fn, orig)


TARGETS = {
    "ray.actor": _patch_ray_actor,
    "megatron.core.tensor_parallel.random": _patch_mcore_random,
    "megatron.core.packed_seq_params": _patch_packed_seq_params,
    "transformer_engine.pytorch.distributed": _patch_te_checkpoint,
    "vllm.v1.engine.core": _patch_engine_core,
    "vllm.v1.worker.gpu_worker": _patch_gpu_worker,
    "skyrl.train.trainer": _patch_trainer,
}


class _PostImport(importlib.abc.MetaPathFinder):
    """Finds nothing itself: for a hooked module it asks the finders behind it, then runs the patch after the
    module's own code."""

    def find_spec(self, fullname, path, target=None):
        if fullname not in TARGETS:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        loader = spec.loader
        if loader is None or not hasattr(loader, "exec_module"):
            return spec
        original = loader.exec_module

        def exec_module(module, _original=original, _name=fullname):
            _original(module)
            _guarded(f"patch {_name}", lambda: TARGETS[_name](module))

        loader.exec_module = exec_module
        return spec


_installed = [False]


def install() -> None:
    if _installed[0] or not DIR:
        return
    _installed[0] = True
    sys.meta_path.insert(0, _PostImport())
    for name, patch in TARGETS.items():   # anything imported before the hook (sitecustomize runs first: nothing)
        if name in sys.modules:
            _guarded(f"patch {name}", lambda: patch(sys.modules[name]))
