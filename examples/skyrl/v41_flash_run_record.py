"""Pin and record the inputs of one arm of the multi-node DeepSeek-V4.1-Flash low-bit GSM8K comparison (the GLM-5.3
four-node record, examples/skyrl/glm53_flash_run_record.py, on V4.1's checkpoint, declarations and capacity).

    checkpoint-manifest MODEL --output MANIFEST.json
        once per prepared checkpoint (the release-format files and the config.json that declares the low-bit recipe):
        hash every file and write the manifest the launches check against
    inputs --run RUN ...      on the Ray head, before an arm starts: the workload, the code (commits, clean trees,
        the SkyRL lock), the runtime (package versions, torch's CUDA/NCCL/cuDNN, driver, nvcc, the vLLM sleep
        allocator), the checkpoint (config, index, and every file's size against the manifest), the declaration and
        the program digest both sides run, and the data hashes, into RUN/inputs.json
    cluster --run RUN ...     on the Ray head: one task on every Ray node records the host (GPUs, driver, clocks and
        slowdown reasons, running GPU processes, InfiniBand ports, NCCL/UCX environment, host memory and /dev/shm,
        locked-memory limit, free optimizer storage, imported source trees and package versions) into
        RUN/cluster.json, and fails before any model loads if the nodes disagree, cannot hold the arm's host and disk
        state (docs/v41-flash-lowbit-training-capacity.md) or would run something other than the declaration
    memory --run RUN          on the Ray head, beside the arm: one task on every Ray node samples host memory
        (MemAvailable, Shmem, page cache) and every GPU's used memory into RUN/memory/<host>.jsonl until
        RUN/memory/stop exists
    release --run RUN ...     after the arm: delete the arm's optimizer and frozen-tensor files on every node

Every failed check is reported by name; nothing is written that contains a credential.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys
import time

FULL_SHA = re.compile(r"[0-9a-f]{40}")


def runtime_lock(root: Path) -> str:
    """The SkyRL uv.lock the managed runtime was installed from (environments/default.toml)."""
    import tomllib

    return tomllib.loads((root / "environments" / "default.toml").read_text())["skyrl"]["lock_sha256"]
GIB = 1 << 30
# Per eight-GPU node, by arm and trainer (TP, EP) (docs/v41-flash-lowbit-training-capacity.md): the free optimizer
# storage one arm needs (FP32 Adam files, with headroom for bucket alignment and the frozen-tensor files), and the host
# memory the arm pins during rollout (two Engram table copies, Megatron's pinned parameter copy, the disk optimizer's
# staging). TP4: the recipe's 3x8 (EP24) and 4x8 (EP32) declarations; TP1: the earlier layouts.
ADAM_GIB = {("native", 4, 24): 2065 * 1.05, ("isoexec", 4, 24): 2200 * 1.05,
            ("native", 4, 32): 1549 * 1.05, ("isoexec", 4, 32): 1683 * 1.05,
            ("native", 1, 32): 1542 * 1.05, ("isoexec", 1, 32): 1672 * 1.05,
            ("native", 1, 24): 2056 * 1.05, ("isoexec", 1, 24): 2184 * 1.05}
HOST_GIB = {("native", 4, 24): 757, ("isoexec", 4, 24): 780, ("native", 4, 32): 673, ("isoexec", 4, 32): 696,
            ("native", 1, 32): 756, ("isoexec", 1, 32): 756, ("native", 1, 24): 840, ("isoexec", 1, 24): 840}
# One copy of the two Engram hash tables (FP8 rows and scales); the IsoExec arm keeps the engine's and the trainer's
# copy in /dev/shm, one segment per node and stage.
ENGRAM_COPY_GIB = 188.9
# Site setting for hosts without shared storage: every node writes RUN_ROOT on its own disk, and the operator gathers
# the other nodes' arm directories into the head's after each arm (the cluster check records it as a warning).
NODE_LOCAL_ENV = "V41_NODE_LOCAL_RUN_ROOT"
EXPECTED_LAYERS = 40
PACKAGES = ("torch", "vllm", "megatron-core", "megatron-bridge", "transformer-engine", "transformer_engine",
            "transformer-engine-cu13", "flashinfer-python", "flashinfer-cubin", "triton", "transformers", "ray",
            "nvidia-nccl-cu13", "nvidia-cudnn-cu13", "nvidia-cutlass-dsl", "deep-gemm", "flash-attn", "numpy",
            "safetensors", "skyrl", "skyrl-gym", "isoexec", "wandb", "huggingface-hub")
# Process environment recorded per node. Names only from this list (or these prefixes) are written; a name that
# looks like a credential is never written.
ENV_PREFIXES = ("NCCL_", "UCX_", "CUDA_", "ISOEXEC_", "VLLM_", "TORCH", "TRITON_", "NVTE_", "SKYRL_", "RAY_",
                "OMP_", "MKL_", "PYTORCH_", "GLOO_", "TP_SOCKET", "FI_", "HF_", "WANDB_")
ENV_NAMES = ("PYTHONPATH", "LD_LIBRARY_PATH", "PATH", "CXX", "CC", "TMPDIR", "XDG_CACHE_HOME", "HOME")
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.IGNORECASE)
# nvidia-smi clock event reasons that slow a GPU down: HW slowdown, SW/HW thermal slowdown, HW power brake.
SLOWDOWN_BITS = 0x8 | 0x20 | 0x40 | 0x80


def sha256_file(path: Path, chunk: int = 16 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def run(cmd, **kw) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True, **kw).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {exc.__class__.__name__}"


def recorded_environment(env=None) -> dict:
    # Read at call time: a default of os.environ would be pickled with the head's environment into a Ray task.
    env = os.environ if env is None else env
    return {k: env[k] for k in sorted(env)
            if (k.startswith(ENV_PREFIXES) or k in ENV_NAMES) and not SECRET.search(k)}


def checkpoint_files(model: Path) -> list[Path]:
    return sorted(p for p in model.rglob("*") if p.is_file() and ".cache" not in p.relative_to(model).parts)


# ---------------------------------------------------------------------------------------------------- checkpoint


def checkpoint_manifest(args) -> int:
    model = args.model.resolve()
    files = checkpoint_files(model)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        hashes = dict(zip(files, pool.map(sha256_file, files)))
    entries = {p.relative_to(model).as_posix(): dict(size=p.stat().st_size, sha256=hashes[p]) for p in files}
    manifest = dict(model=str(model), files=entries, total_bytes=sum(e["size"] for e in entries.values()))
    args.output.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"{len(entries)} files, {manifest['total_bytes'] / GIB:.2f} GiB; manifest {sha256_file(args.output)}")
    return 0


def check_checkpoint(model: Path, manifest_path: Path, rehash: bool) -> tuple[dict, list[str]]:
    manifest = json.loads(manifest_path.read_bytes())
    problems = []
    local = {p.relative_to(model).as_posix(): p for p in checkpoint_files(model)}
    for name, entry in manifest["files"].items():
        path = local.get(name)
        if path is None:
            problems.append(f"checkpoint file {name} is missing")
        elif path.stat().st_size != entry["size"]:
            problems.append(f"checkpoint file {name} has {path.stat().st_size} bytes, the manifest {entry['size']}")
        elif rehash and sha256_file(path) != entry["sha256"]:
            problems.append(f"checkpoint file {name} differs from the manifest")
    extra = sorted(set(local) - set(manifest["files"]))
    problems += [f"checkpoint file {name} is not in the manifest" for name in extra]
    for name in ("config.json", "model.safetensors.index.json"):
        if name in local and sha256_file(local[name]) != manifest["files"].get(name, {}).get("sha256"):
            problems.append(f"{name} differs from the manifest")
    record = dict(manifest_sha256=sha256_file(manifest_path), files=len(manifest["files"]),
                  total_bytes=manifest.get("total_bytes"), rehashed=rehash)
    return record, problems


# ---------------------------------------------------------------------------------------------------- code, runtime


def source_tree(module: str) -> dict:
    spec = importlib.util.find_spec(module)            # locates the package without importing it
    if spec is None or not spec.submodule_search_locations:
        return dict(module=module, path=None)
    path = Path(list(spec.submodule_search_locations)[0]).resolve()
    top = run(["git", "-C", str(path), "rev-parse", "--show-toplevel"])
    tree = dict(module=module, path=str(path))
    if top.startswith("/"):
        changed = run(["git", "-C", top, "diff", "--name-only", "HEAD"])      # tracked files, staged or not
        tree.update(root=top, commit=run(["git", "-C", top, "rev-parse", "HEAD"]),
                    dirty=sorted(changed.splitlines()) if not changed.startswith("unavailable") else changed)
        lock = Path(top) / "uv.lock"
        if lock.is_file():
            tree["uv_lock_sha256"] = sha256_file(lock)
    return tree


def versions() -> dict:
    found = {}
    for name in PACKAGES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return found


def runtime() -> dict:
    """The runtime one process resolves, without initializing CUDA."""
    import torch

    info = dict(python=platform.python_version(), executable=sys.executable, packages=versions(),
                torch=torch.__version__, torch_cuda=torch.version.cuda, torch_git=torch.version.git_version)
    try:
        info["nccl"] = ".".join(map(str, torch.cuda.nccl.version()))
    except Exception as exc:  # noqa: BLE001 - recorded, not fatal
        info["nccl"] = f"unavailable: {exc}"
    try:
        info["cudnn"] = torch.backends.cudnn.version()
    except Exception as exc:  # noqa: BLE001
        info["cudnn"] = f"unavailable: {exc}"
    allocator = importlib.util.find_spec("vllm.cumem_allocator")
    if allocator is not None and allocator.origin:
        info["vllm_cumem_allocator"] = dict(path=allocator.origin, sha256=sha256_file(Path(allocator.origin)))
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    nvcc = str(Path(cuda_home) / "bin" / "nvcc") if cuda_home else (shutil.which("nvcc") or "nvcc")
    info["nvcc"] = run([nvcc, "--version"]).splitlines()[-1:]
    drivers = run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    info["driver"] = sorted(set(drivers.splitlines()))
    info["kernel"] = platform.release()
    return info


EP_GRAD_SUM_ENV = ("ISOEXEC_RUN_RECEIPTS",)


def packed_row_problems(declared: dict, name: str, settings: dict) -> list[str]:
    """The trainer's prebuilt kernels cover the declaration's rows per launch (trainer_max_tokens): SkyRL's derived
    capture bound, max(token budget + packed sequences x (TP - 1) alignment rows, longest sequence)."""
    tp, dp = declared["trainer"]["tp"], declared["trainer"]["dp"]
    budget = int(settings["max_tokens_per_microbatch"])
    sequences = min(budget, -(-int(settings["train_batch_size"]) * int(settings["samples_per_prompt"]) // dp))
    rows = max(budget + sequences * (tp - 1), int(settings["max_prompt_length"]) + int(settings["max_generate_length"]))
    if declared["trainer_max_tokens"] < rows:
        return [f"{name}: trainer_max_tokens {declared['trainer_max_tokens']} < {rows} rows (token budget {budget}, "
                f"{sequences} packed sequences x {tp - 1} alignment rows, longest sequence)"]
    return []


def inputs(args) -> int:
    model, data, run_dir, root = args.checkpoint, args.data, args.run, args.root
    problems = []
    cfg = json.loads((model / "config.json").read_bytes())
    if (cfg.get("text_config", cfg).get("num_hidden_layers") != EXPECTED_LAYERS
            or "DeepseekV41ForCausalLM" not in cfg.get("architectures", ())):
        problems.append(f"{model} is not the full {EXPECTED_LAYERS}-layer DeepSeek-V4.1-Flash")
    index = (model / "model.safetensors.index.json").read_bytes()
    shards = set(json.loads(index)["weight_map"].values())
    if not shards or any(not (model / shard).is_file() for shard in shards):
        problems.append(f"incomplete safetensors checkpoint at {model}")
    production = args.profile == "lowbit"
    checkpoint = None
    if args.checkpoint_manifest:
        checkpoint, found = check_checkpoint(model, args.checkpoint_manifest, args.rehash_checkpoint)
        problems += found
    elif production:
        problems.append("the timed comparison needs CHECKPOINT_MANIFEST (checkpoint-manifest, once per checkpoint)")
    sys.path.insert(0, str(root))
    from isoexec.models.deepseek_v4_1_flash import deployment as D

    declared = json.loads(args.deployment.read_bytes())
    program = None
    try:
        dep = D.load(args.deployment)
        D.admit(dep, cfg)
        program = D.program_digest(dep, cfg)
    except ValueError as exc:
        problems.append(f"{args.deployment.name}: {exc}")
    code = dict(isoexec=source_tree("isoexec"), skyrl=source_tree("skyrl"), skyrl_gym=source_tree("skyrl_gym"),
                launcher_root=str(root))
    iso, sky = code["isoexec"], code["skyrl"]
    if iso.get("root") is None or Path(iso["root"]).resolve() != root.resolve():
        problems.append(f"isoexec imports from {iso.get('path')}, not from the launcher's checkout {root}")
    for name, tree, expected in (("IsoExec", iso, args.expect_isoexec_commit),
                                 ("SkyRL", sky, args.expect_skyrl_commit)):
        if "commit" not in tree:
            problems.append(f"{name} is not imported from a git checkout ({tree.get('path')})")
            continue
        if expected and (not FULL_SHA.fullmatch(expected) if production else len(expected) < 7):
            problems.append(f"the pinned {name} commit {expected!r} is not a full 40-hex commit SHA")
        elif expected and not tree["commit"].startswith(expected):
            problems.append(f"{name} checkout {tree['root']} is at {tree['commit']}, not the pinned {expected}")
        if production and not expected:
            problems.append(f"the timed comparison needs the pinned {name} commit "
                            f"({'PINNED_ISOEXEC_COMMIT' if name == 'IsoExec' else 'PINNED_SKYRL_COMMIT'})")
        if production and tree["dirty"]:
            problems.append(f"{name} checkout {tree['root']} has uncommitted changes: {tree['dirty']}")
    lock = runtime_lock(root)
    if sky.get("uv_lock_sha256") not in (None, lock):
        problems.append(f"SkyRL uv.lock {sky['uv_lock_sha256']} is not the runtime's lock {lock} "
                        f"(environments/default.toml)")
    settings = json.loads(args.settings)
    problems += packed_row_problems(declared, args.deployment.name, settings)
    ep_grad_sum = {name: os.environ.get(name) for name in EP_GRAD_SUM_ENV}
    if args.arm == "isoexec" and not ep_grad_sum["ISOEXEC_RUN_RECEIPTS"]:
        problems.append(f"the IsoExec arm records its per-step EP gradient-sum receipts: {ep_grad_sum}")
    manifest = dict(
        profile=args.profile, arm=args.arm, recorded_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        host=socket.gethostname(), settings=settings, ep_grad_sum=ep_grad_sum,
        launcher_sha256=sha256_file(root / "examples/skyrl/run_v41_flash.sh"),
        entry_sha256=sha256_file(root / "examples/run_v41_gsm8k.py"),
        model=str(model), model_index_sha256=hashlib.sha256(index).hexdigest(),
        model_config_sha256=sha256_file(model / "config.json"), program_sha256=program,
        checkpoint=checkpoint, deployment=declared, deployment_sha256=sha256_file(args.deployment),
        data_sha256={name: sha256_file(data / name) for name in ("train.parquet", "validation.parquet")},
        code=code, runtime=runtime(), environment=recorded_environment(), problems=problems)
    (run_dir / "inputs.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if problems:
        print("\n".join(["INPUT CHECK FAILED", *problems]), file=sys.stderr)
        return 1
    print(f"inputs recorded in {run_dir / 'inputs.json'}: IsoExec {iso.get('commit')}, SkyRL {sky.get('commit')}, "
          f"torch {manifest['runtime']['torch']}, vLLM {manifest['runtime']['packages'].get('vllm')}, "
          f"NCCL {manifest['runtime']['nccl']}, program {program}", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------- cluster


def plugin_imports(plugins: str) -> dict:
    """Load vLLM's plugins the way an engine worker of this node does, with ``VLLM_PLUGINS=plugins`` over this
    process's environment, in a fresh interpreter; report the isoexec modules that loading imported."""
    code = ("import json, sys\nfrom vllm.plugins import load_general_plugins\nload_general_plugins()\n"
            "print(json.dumps(sorted(m for m in sys.modules if m == 'isoexec' or m.startswith('isoexec.'))))")
    env = dict(os.environ, VLLM_PLUGINS=plugins, CUDA_VISIBLE_DEVICES="")
    try:
        done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
        modules = json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as exc:
        return dict(plugins=plugins, error=repr(exc))
    return dict(plugins=plugins, isoexec_modules=modules,
                error=None if modules is not None else done.stderr.strip().splitlines()[-3:])


def meminfo() -> dict:
    """/proc/meminfo's totals in GiB (MemTotal, MemAvailable, Shmem, Cached, Dirty)."""
    out = {}
    path = Path("/proc/meminfo")
    for line in path.read_text().splitlines() if path.is_file() else ():
        name, _, value = line.partition(":")
        if name in ("MemTotal", "MemAvailable", "Shmem", "Cached", "Dirty"):
            out[name] = int(value.split()[0]) / (1 << 20)
    return out


def host_record(adam_root: str, run_dir: str, model: str, data: str, wandb: bool, plugins: str | None = None) -> dict:
    """What one Ray node runs and holds. Executes in a Ray task on that node (the Ray daemon's environment).

    ``plugins``, the native arm's ``VLLM_PLUGINS``, also loads those plugins here as an engine worker would."""
    gpus = []
    for reasons in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):    # new name, then the old
        query = ("index,uuid,name,pci.bus_id,driver_version,memory.used,memory.total,temperature.gpu,clocks.sm,"
                 f"clocks.max.sm,{reasons},persistence_mode,ecc.errors.uncorrected.volatile.total,power.limit")
        for line in run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]).splitlines():
            values = [v.strip() for v in line.split(",")]
            if len(values) == 14:
                gpus.append(dict(zip(query.replace(reasons, "clock_slowdown_reasons").split(","), values)))
        if gpus:
            break
    apps = run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"])
    ib = {}
    for port in sorted(Path("/sys/class/infiniband").glob("*/ports/*")):
        read = lambda name: (port / name).read_text().strip() if (port / name).is_file() else None  # noqa: E731
        ib[f"{port.parent.parent.name}/{port.name}"] = dict(state=read("state"), rate=read("rate"),
                                                             link_layer=read("link_layer"))
    adam = Path(adam_root)
    storage = dict(path=adam_root)
    try:
        adam.mkdir(parents=True, exist_ok=True)
        probe = adam / f".probe-{socket.gethostname()}-{os.getpid()}"
        probe.write_bytes(b"x")
        probe.unlink()
        usage = shutil.disk_usage(adam)
        storage.update(writable=True, free_gib=usage.free / GIB,
                       filesystem=run(["df", "-T", str(adam)]).splitlines()[-1:])
    except OSError as exc:
        storage.update(writable=False, error=str(exc))
    marker = Path(run_dir) / "nodes" / socket.gethostname()
    if os.environ.get(NODE_LOCAL_ENV) == "1":
        # Site without shared storage: every node's processes write the arm's per-process records under the node's
        # own copy of the run directory (gathered into the head's after the arm), so create them here first.
        for sub in ("logs", "receipts", "load-timers", "vllm-steps", "memory"):
            try:
                (Path(run_dir) / sub).mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(socket.gethostname() + "\n")
        shared = True
    except OSError:
        shared = False
    data_sha = {}
    for name in ("train.parquet", "validation.parquet"):
        path = Path(data) / name
        data_sha[name] = sha256_file(path) if path.is_file() else None
    model_dir = Path(model)
    reach = None
    if wandb:
        try:
            socket.create_connection(("api.wandb.ai", 443), timeout=10).close()
            reach = True
        except OSError:
            reach = False
    limits = {}
    try:
        import resource

        for name in ("RLIMIT_MEMLOCK", "RLIMIT_NOFILE", "RLIMIT_NPROC"):
            soft, _ = resource.getrlimit(getattr(resource, name))
            limits[name] = "unlimited" if soft == resource.RLIM_INFINITY else soft
    except (ImportError, ValueError):
        pass
    shm = shutil.disk_usage("/dev/shm") if Path("/dev/shm").is_dir() else None
    boot = Path("/proc/sys/kernel/random/boot_id")
    return dict(
        host=socket.gethostname(), boot_id=boot.read_text().strip() if boot.is_file() else None,
        kernel=platform.release(), cpus=os.cpu_count(), gpus=gpus, gpu_processes=[a for a in apps.splitlines() if a],
        infiniband=ib, storage=storage, run_root_writable=shared, run_marker=str(marker), limits=limits,
        dev_shm_gib=shm.total / GIB if shm else None, dev_shm_free_gib=shm.free / GIB if shm else None,
        memory=meminfo(), data_sha256=data_sha,
        checkpoint=dict(config=(model_dir / "config.json").is_file(),
                        shards=len(list(model_dir.glob("*.safetensors")))),
        wandb_reachable=reach, sources=dict(isoexec=source_tree("isoexec"), skyrl=source_tree("skyrl")),
        packages=versions(), python=platform.python_version(), prefix=sys.prefix,
        environment=recorded_environment(),
        nvcc=run([str(Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "nvcc"),
                  "--version"]).splitlines()[-1:],
        isoexec_in_task=sorted(m for m in sys.modules if m == "isoexec" or m.startswith("isoexec.")),
        vllm_plugin_load=plugin_imports(plugins) if plugins is not None else None,
    )


def cluster_problems(nodes: list[dict], head: dict, *, arm: str, gpus_per_node: int, node_count: int, ep: int,
                     tp: int = 4, launcher_env: dict | None = None) -> list[str]:
    """``launcher_env`` is the launcher's environment (after its exports), which the IsoExec arm's Ray daemons
    may repeat but not extend."""
    launcher_env = os.environ if launcher_env is None else launcher_env
    memfd = launcher_env.get("ISOEXEC_HOST_BUFFERS") == "memfd"
    problems = []
    if len(nodes) != node_count:
        problems.append(f"{len(nodes)} Ray GPU nodes, the declaration has {node_count}")
    hosts = [n["host"] for n in nodes]
    if len(set(hosts)) != len(hosts):
        problems.append(f"repeated hosts {hosts}")
    same = {"packages": head["packages"], "python": head["python"], "prefix": head["prefix"]}
    for n in nodes:
        name = n["host"]
        if len(n["gpus"]) != gpus_per_node or any("B200" not in g["name"] for g in n["gpus"]):
            problems.append(f"{name}: {[g['name'] for g in n['gpus']]}, expected {gpus_per_node} B200 GPUs")
        if n["gpu_processes"]:
            problems.append(f"{name}: GPUs are in use: {n['gpu_processes']}")
        for g in n["gpus"]:
            reasons = g.get("clock_slowdown_reasons", "")
            try:
                slow = int(reasons, 16) & SLOWDOWN_BITS
            except ValueError:
                slow = 0
            if slow:
                problems.append(f"{name} GPU {g['index']}: clock slowdown {reasons} (thermal, power brake or HW)")
            if g.get("ecc.errors.uncorrected.volatile.total", "0") not in ("0", "[N/A]", "N/A"):
                problems.append(f"{name} GPU {g['index']}: uncorrected ECC errors")
        daemon = n["environment"]
        if arm == "native":
            # A runtime env can override a variable but not unset it: the native cluster's daemons must not hold one.
            leaked = sorted(k for k in daemon if k.startswith("ISOEXEC_") or k == "VLLM_BATCH_INVARIANT"
                            or (k == "VLLM_ISOEXEC_REGISTERED" and daemon[k] != "0"))
            if leaked:
                problems.append(f"{name}: the Ray daemon's environment sets {leaked}, which every native worker "
                                f"inherits (stop Ray and start it from the native node environment)")
            load = n.get("vllm_plugin_load") or {}
            if load.get("isoexec_modules") is None:
                problems.append(f"{name}: could not load the native vLLM plugins {load.get('plugins')!r}: "
                                f"{load.get('error')}")
            elif load["isoexec_modules"]:
                problems.append(f"{name}: VLLM_PLUGINS={load['plugins']!r} imports isoexec in a native engine "
                                f"({load['isoexec_modules'][:5]})")
            if n.get("isoexec_in_task"):
                problems.append(f"{name}: a bare Ray task of the native cluster has isoexec imported "
                                f"({n['isoexec_in_task'][:5]}; a sitecustomize or .pth on the node path loads it)")
        else:
            # The IsoExec cluster's daemons may repeat the launcher's IsoExec settings, never add or change one.
            foreign = sorted(k for k in daemon if k.startswith("ISOEXEC_") and launcher_env.get(k) != daemon[k])
            if foreign:
                problems.append(f"{name}: the Ray daemon's environment sets {foreign} to values the launcher does "
                                f"not use ({ {k: daemon[k] for k in foreign} }); the engines would not run the "
                                f"benchmarked configuration")
        for key, value in same.items():
            if n[key] != value:
                problems.append(f"{name}: {key} differs from the head's")
        for module in ("isoexec", "skyrl"):
            got, want = n["sources"][module], head["sources"][module]
            if any(got.get(k) != want.get(k) for k in ("path", "commit", "dirty")):
                problems.append(f"{name}: imports {module} from {got.get('path')} @ {got.get('commit')}, "
                                f"the head from {want.get('path')} @ {want.get('commit')}")
        if n["nvcc"] != head["nvcc"]:
            problems.append(f"{name}: nvcc {n['nvcc']} differs from the head's {head['nvcc']}")
        drivers = {g["driver_version"] for g in n["gpus"]}
        head_drivers = {g["driver_version"] for g in head["gpus"]} or drivers
        if drivers != head_drivers:
            problems.append(f"{name}: driver {sorted(drivers)}, the head {sorted(head_drivers)}")
        storage = n["storage"]
        need = ADAM_GIB[arm, tp, ep]
        if not storage.get("writable"):
            problems.append(f"{name}: optimizer storage {storage['path']} is not writable ({storage.get('error')})")
        elif storage["free_gib"] < need:
            problems.append(f"{name}: optimizer storage {storage['path']} has {storage['free_gib']:.0f} GiB free, "
                            f"the {arm} arm needs {need:.0f} GiB")
        if not n["run_root_writable"]:
            problems.append(f"{name}: cannot write the run directory")
        if n["data_sha256"] != head["data_sha256"]:
            problems.append(f"{name}: GSM8K parquet differs from the head's ({n['data_sha256']})")
        if not n["checkpoint"]["config"] or n["checkpoint"]["shards"] != head["checkpoint"]["shards"]:
            problems.append(f"{name}: checkpoint {n['checkpoint']}, the head {head['checkpoint']}")
        if n["wandb_reachable"] is False:
            problems.append(f"{name}: api.wandb.ai:443 is unreachable")
        available = n.get("memory", {}).get("MemAvailable", 0)
        if available < HOST_GIB[arm, tp, ep]:
            problems.append(f"{name}: {available:.0f} GiB of host memory available, the arm pins about "
                            f"{HOST_GIB[arm, tp, ep]} GiB during rollout (two Engram copies, the trainer's parameter "
                            f"copy)")
        # ISOEXEC_HOST_BUFFERS=memfd keeps the two Engram segments in memfds, bounded by host memory (checked above,
        # with both copies counted), not by the /dev/shm mount.
        if arm == "isoexec" and not memfd and (n.get("dev_shm_free_gib") or 0) < 2 * ENGRAM_COPY_GIB:
            problems.append(f"{name}: /dev/shm has {n.get('dev_shm_free_gib') or 0:.0f} GiB free, the IsoExec engine's "
                            f"and trainer's Engram segments take {2 * ENGRAM_COPY_GIB:.0f} GiB")
        memlock = n["limits"].get("RLIMIT_MEMLOCK")
        if n["infiniband"] and memlock != "unlimited":
            problems.append(f"{name}: locked-memory limit {memlock} (InfiniBand needs unlimited)")
    return problems


def cluster_warnings(nodes: list[dict]) -> list[str]:
    """Differences that may be intended (per-host interface names), recorded beside the problems."""
    hosts = [n["host"] for n in nodes]
    nccl = [{k: v for k, v in n["environment"].items() if k.startswith(("NCCL_", "UCX_", "GLOO_"))} for n in nodes]
    warnings = []
    if any(env != nccl[0] for env in nccl[1:]):
        warnings.append(f"NCCL/UCX/Gloo environment differs between hosts: {dict(zip(hosts, nccl))}")
    if not any(n["infiniband"] for n in nodes):
        warnings.append("no InfiniBand port is visible on any host; NCCL will use the socket or another network plugin")
    for n in nodes:
        store = n.get("object_store_gib")
        if store and store > 8:
            warnings.append(f"{n['host']}: Ray's object store may take {store:.0f} GiB of /dev/shm and host memory "
                            f"(start Ray with RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES=2147483648)")
        down = [port for port, info in n["infiniband"].items() if info["state"] and "ACTIVE" not in info["state"]]
        if down:
            warnings.append(f"{n['host']}: InfiniBand ports not active: {down}")
    return warnings


def ray_address() -> str:
    """RAY_ADDRESS (default ``auto``), after checking that an explicit host:port answers within 15 s: ray.init
    retries an unreachable address for many minutes."""
    address = os.environ.get("RAY_ADDRESS", "auto")
    host, _, port = address.rpartition(":")
    if host and port.isdigit():
        try:
            socket.create_connection((host, int(port)), timeout=15).close()
        except OSError as exc:
            raise SystemExit(f"no Ray cluster answers at RAY_ADDRESS={address} ({exc}); start Ray first") from None
    return address


def cluster(args) -> int:
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    deployment = json.loads(args.deployment.read_bytes())
    plugins = None
    if args.arm == "native":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from run_v41_gsm8k import native_vllm_plugins

        plugins = native_vllm_plugins()           # what the launcher hands the native engines
    # The task runs with the Ray daemon's own environment plus only the source path, so what it records is what
    # every worker inherits before the launcher's runtime env.
    env = {k: os.environ[k] for k in ("PYTHONPATH", "LD_LIBRARY_PATH", NODE_LOCAL_ENV) if k in os.environ}
    here = str(Path(__file__).resolve().parent)         # this module, for a worker that unpickles host_record
    env["PYTHONPATH"] = here + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    ray.init(address=ray_address(), runtime_env=dict(env_vars=env), log_to_driver=False,
             logging_level="ERROR")
    try:
        record = ray.remote(num_cpus=1)(host_record)
        problems, nodes = [], []
        for _ in range(30):            # a node that just joined reports its GPUs a moment later
            alive = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU")]
            if len(alive) >= deployment["nodes"]:
                break
            time.sleep(1)
        for attempt in range(args.wait_idle // 15 + 1):
            alive = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU")]
            capacity = sorted(n["Resources"]["GPU"] for n in alive)
            available = ray.available_resources().get("GPU", 0)
            refs = [record.options(scheduling_strategy=NodeAffinitySchedulingStrategy(n["NodeID"], soft=False)).remote(
                str(args.adam_root), str(args.run), str(args.checkpoint), str(args.data), args.wandb, plugins)
                for n in alive]
            nodes = ray.get(refs, timeout=600)
            stores = {n["NodeManagerAddress"]: n["Resources"].get("object_store_memory", 0) / GIB for n in alive}
            for node, ray_node in zip(nodes, alive, strict=True):
                node["object_store_gib"] = stores[ray_node["NodeManagerAddress"]]
            head = host_record(str(args.adam_root), str(args.run), str(args.checkpoint), str(args.data), False)
            problems = cluster_problems(nodes, head, arm=args.arm, gpus_per_node=deployment["gpus_per_node"],
                                        node_count=deployment["nodes"], ep=deployment["trainer"]["ep"],
                                        tp=deployment["trainer"]["tp"])
            tpu = sorted(n["NodeManagerAddress"] for n in ray.nodes() if n["Alive"] and n["Resources"].get("TPU"))
            if tpu:
                problems.append(f"Ray registered a TPU on {tpu} (a /dev/vfio group): export TPU_VISIBLE_CHIPS= "
                                f"before ray start on every node")
            if capacity != [deployment["gpus_per_node"]] * deployment["nodes"] or available != sum(capacity):
                problems.append(f"Ray GPUs per node {capacity}, {available} free; the declaration needs "
                                f"{deployment['nodes']} x {deployment['gpus_per_node']}, all free")
            busy = [p for p in problems if "in use" in p or "free;" in p]
            if not busy or len(busy) != len(problems) or attempt * 15 >= args.wait_idle:
                break
            time.sleep(15)         # the previous arm's processes may still be exiting
        missing = [n["host"] for n in nodes if not (args.run / "nodes" / n["host"]).is_file()]
        if missing and os.environ.get(NODE_LOCAL_ENV) == "1":
            print(f"cluster warning: node-local RUN_ROOT ({NODE_LOCAL_ENV}=1); gather {missing}'s arm directories "
                  f"after the run", file=sys.stderr)
        elif missing:
            problems.append(f"{missing} wrote the run directory, but the head does not see it (not shared storage)")
    finally:
        ray.shutdown()
    report = dict(arm=args.arm, recorded_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), head=head, nodes=nodes,
                  problems=problems, warnings=cluster_warnings(nodes))
    for warning in report["warnings"]:
        print(f"cluster warning: {warning}", file=sys.stderr)
    (args.run / "cluster.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if problems:
        print("\n".join(["CLUSTER CHECK FAILED", *problems]), file=sys.stderr)
        return 1
    print(f"cluster recorded in {args.run / 'cluster.json'}: {len(nodes)} hosts x "
          f"{deployment['gpus_per_node']} idle B200s, one runtime and source tree", flush=True)
    return 0


def sample_memory(run_dir: str, period: float) -> dict:
    """On one node: append host memory and every GPU's used memory to RUN/memory/<host>.jsonl every ``period``
    seconds until RUN/memory/stop exists."""
    folder = Path(run_dir) / "memory"
    folder.mkdir(parents=True, exist_ok=True)
    stop, samples = folder / "stop", 0
    query = ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]
    with (folder / f"{socket.gethostname()}.jsonl").open("a") as out:
        while not stop.exists():
            gpus = [int(line.split(",")[1]) for line in run(query).splitlines() if line.count(",") == 1]
            out.write(json.dumps(dict(t=round(time.time(), 1), gpu_used_mib=gpus, **meminfo())) + "\n")
            out.flush()
            samples += 1
            time.sleep(period)
    return dict(host=socket.gethostname(), samples=samples)


def touch_stop(run_dir: str) -> None:
    """On one node: create RUN/memory/stop, which ends that node's sampler."""
    folder = Path(run_dir) / "memory"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "stop").touch()


def memory(args) -> int:
    """Sample every GPU node's host and GPU memory for the arm's duration (the launcher starts this beside SkyRL
    and touches RUN/memory/stop when the arm ends). The tasks take no CPU from the run's placement."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    here = str(Path(__file__).resolve().parent)
    ray.init(address=ray_address(), runtime_env=dict(env_vars={"PYTHONPATH": here}),
             log_to_driver=False, logging_level="ERROR")
    try:
        task = ray.remote(num_cpus=0)(sample_memory)
        nodes = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU")]
        pinned = [NodeAffinitySchedulingStrategy(n["NodeID"], soft=False) for n in nodes]
        refs = [task.options(scheduling_strategy=s).remote(str(args.run), args.period) for s in pinned]
        # The launcher touches RUN/memory/stop on the head; a node-local RUN_ROOT (no shared storage) does not show it
        # to the other nodes, so the head repeats it on every node (a no-op on shared storage).
        stop = args.run / "memory" / "stop"
        while not stop.exists():
            time.sleep(2)
        touch = ray.remote(num_cpus=0)(touch_stop)
        ray.get([touch.options(scheduling_strategy=s).remote(str(args.run)) for s in pinned])
        done = ray.get(refs)
    finally:
        ray.shutdown()
    (args.run / "memory" / "samplers.json").write_text(json.dumps(done, indent=2, sort_keys=True) + "\n")
    return 0


def release_directory(path: str, root: str) -> dict:
    """Delete this node's copy of an arm's optimizer and frozen-tensor files (``path``, inside ``root``)."""
    target, base = Path(path).resolve(), Path(root).resolve()
    if base == target or base not in target.parents:
        return dict(host=socket.gethostname(), error=f"{target} is not inside {base}")
    size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) if target.is_dir() else 0
    shutil.rmtree(target, ignore_errors=True)
    return dict(host=socket.gethostname(), freed_gib=size / GIB, removed=not target.exists())


def release(args) -> int:
    """SkyRL leaves the disk-offloaded optimizer state behind; the next arm needs the space on every node."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    here = str(Path(__file__).resolve().parent)
    ray.init(address=ray_address(), runtime_env=dict(env_vars={"PYTHONPATH": here}),
             log_to_driver=False, logging_level="ERROR")
    try:
        task = ray.remote(num_cpus=1)(release_directory)
        nodes = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU")]
        done = ray.get([task.options(scheduling_strategy=NodeAffinitySchedulingStrategy(n["NodeID"], soft=False))
                        .remote(str(args.dir), str(args.adam_root)) for n in nodes], timeout=1800)
    finally:
        ray.shutdown()
    (args.run / "storage-released.json").write_text(json.dumps(done, indent=2, sort_keys=True) + "\n")
    failed = [d for d in done if d.get("error") or not d.get("removed")]
    print(f"released {args.dir} on {len(done) - len(failed)} of {len(done)} hosts "
          f"({sum(d.get('freed_gib', 0) for d in done):.0f} GiB)", flush=True)
    if failed:
        print(f"could not release {args.dir}: {failed}", file=sys.stderr)
    return 1 if failed else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("checkpoint-manifest")
    m.add_argument("model", type=Path)
    m.add_argument("--output", type=Path, required=True)
    m.add_argument("--jobs", type=int, default=16)
    for name in ("inputs", "cluster"):
        p = sub.add_parser(name)
        p.add_argument("--run", type=Path, required=True)
        p.add_argument("--arm", choices=("native", "isoexec"), required=True)
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--deployment", type=Path, required=True)
    i = sub.choices["inputs"]
    i.add_argument("--profile", choices=("lowbit", "rehearsal"), required=True)
    i.add_argument("--root", type=Path, required=True)
    i.add_argument("--settings", required=True, help="the workload, as JSON")
    i.add_argument("--checkpoint-manifest", type=Path)
    i.add_argument("--rehash-checkpoint", action="store_true")
    i.add_argument("--expect-isoexec-commit", default="")
    i.add_argument("--expect-skyrl-commit", default="")
    c = sub.choices["cluster"]
    c.add_argument("--adam-root", type=Path, required=True)
    c.add_argument("--wandb", action="store_true")
    c.add_argument("--wait-idle", type=int, default=180, help="seconds to wait for busy GPUs to free")
    s = sub.add_parser("memory")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--period", type=float, default=5.0, help="seconds between samples")
    r = sub.add_parser("release")
    r.add_argument("--run", type=Path, required=True)
    r.add_argument("--adam-root", type=Path, required=True)
    r.add_argument("--dir", type=Path, required=True, help="the arm's directory inside --adam-root")
    args = parser.parse_args(argv)
    return {"checkpoint-manifest": checkpoint_manifest, "inputs": inputs, "cluster": cluster, "memory": memory,
            "release": release}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
