"""Process environment of each mode, and what a process records about the code it ran.

**Enabled**: IsoExec on, from THIS worktree (put first on ``PYTHONPATH``, so the venv's editable install,
which points at another checkout, never supplies it), with the environment ``isoenv.py`` resolves.
**Native**: stock vLLM / stock Megatron with IsoExec unimportable in every process (``native_block``).

``record.py`` and ``score.py`` start as a CPU launcher: it computes the mode's environment, then replaces
itself with the GPU process (``STAGE_ENV`` set). No Ray anywhere: the managed cluster's ``RAY_*`` is dropped
and ``RAY_ADDRESS=local`` only guards against an accidental ``ray.init()`` attaching to it.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLOCK_DIR = HERE / "native_block"
ISOEXEC_ROOT = HERE.parents[1]
MODES = ("enabled", "native")
STAGE_ENV = "HT_STAGE"
PACKAGES = ("torch", "vllm", "megatron-core", "megatron-bridge", "transformer-engine", "transformers", "flash-attn",
            "numpy", "triton", "nvidia-nccl-cu13")


def isoexec_modules() -> list[str]:
    return sorted(m for m in sys.modules if m == "isoexec" or m.startswith("isoexec."))


def general_plugins_without_isoexec() -> str:
    """vLLM general plugins installed in the venv except IsoExec's (what a user without IsoExec loads)."""
    names = [e.name for e in metadata.entry_points(group="vllm.general_plugins") if not e.value.startswith("isoexec")]
    return ",".join(sorted(names)) or "hetero_trace_no_plugins"


def mode_env(mode: str) -> dict[str, str]:
    """Environment additions every process of a run inherits."""
    path = [str(HERE)] + ([str(ISOEXEC_ROOT)] if mode == "enabled" else [])
    env = {"HT_MODE": mode}
    if mode == "native":
        path.insert(0, str(BLOCK_DIR))
        env["HT_BLOCK_ISOEXEC"] = "1"
        env["VLLM_PLUGINS"] = general_plugins_without_isoexec()
    existing = os.environ.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(path + ([existing] if existing else []))
    return env


def enabled_setup(model_path: str, pinned: dict[str, str] | None = None) -> dict:
    """``isoenv.py`` in a CPU subprocess with this tree: ``{"env", "function_flags", "record"}``.

    ``pinned`` are function flags another party already ran with (a bundle's engine); they are set for this
    run (``score.py`` refuses a shell that sets one differently before it gets here).
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("RAY_")}
    env.update(pinned or {})
    env.update(mode_env("enabled"))
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run([sys.executable, str(HERE / "isoenv.py"), "--model", model_path], env=env,
                          capture_output=True, text=True, timeout=1200)
    if proc.returncode != 0:
        raise RuntimeError(f"isoenv.py failed ({proc.returncode}):\n{proc.stderr[-4000:]}")
    return json.loads(proc.stdout)


def launch_env(mode: str, iso_env: dict[str, str] | None = None) -> dict[str, str]:
    """The GPU process's environment: the shell's (GPUs and caches included), the mode's, ``isoenv``'s."""
    drop = ("RAY_", "ISOEXEC") if mode == "native" else ("RAY_",)
    env = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
    env.update(mode_env(mode))
    env.update(iso_env or {})
    env.update({"RAY_ADDRESS": "local", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", STAGE_ENV: "run"})
    return env


def require_gpus(count: int) -> None:
    """The launcher starts a GPU process only on GPUs it was explicitly given."""
    ids = [v for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v]
    if len(ids) < count:
        sys.exit(f"this run needs {count} GPU(s) and CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}; "
                 f"start it under the GPU lease (it sets CUDA_VISIBLE_DEVICES), or pass --check-only for the CPU checks")


def assert_native_clean(where: str) -> None:
    if os.environ.get("HT_MODE") == "native":
        loaded = isoexec_modules()
        if loaded:
            raise RuntimeError(f"{where}: isoexec modules loaded in a Native process: {loaded[:5]}")
        try:
            import isoexec  # noqa: F401
        except ModuleNotFoundError as error:
            if "blocked" not in str(error):
                raise RuntimeError(f"{where}: isoexec import failed for another reason: {error}") from error
        else:
            raise RuntimeError(f"{where}: isoexec is importable in a Native process")


def assert_tree(file: str | None, where: str) -> None:
    """An Enabled process must run this worktree's IsoExec, not another checkout the venv knows."""
    if file is None or ISOEXEC_ROOT not in Path(file).resolve().parents:
        raise RuntimeError(f"{where}: isoexec resolves to {file}, not to the tree under test {ISOEXEC_ROOT}")


def git_identity() -> dict:
    """Commit of the tree under test, the git tree id of its ``isoexec/`` (equal on two checkouts exactly
    when their committed ``isoexec/`` is identical) and whether ``isoexec/`` has uncommitted changes."""
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", "-C", str(ISOEXEC_ROOT), *args], capture_output=True, text=True, check=True,
                                  timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain", "--", "isoexec")
    return {"commit": git("rev-parse", "HEAD"), "isoexec_tree": git("rev-parse", "HEAD:isoexec"),
            "isoexec_dirty": None if status is None else bool(status), "root": str(ISOEXEC_ROOT)}


def versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def host() -> dict:
    return {"host": socket.gethostname(), "python": sys.version.split()[0], "versions": versions()}
