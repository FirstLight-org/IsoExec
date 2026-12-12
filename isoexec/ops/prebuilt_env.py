"""Environment side of the prebuilt cache (``ops/prebuilt.py``), importable without the rest of it.

``isoexec/__init__`` calls :func:`activate` when a prebuilt cache or prebuilt-only mode is configured, before any JIT
can run; keeping this module separate lets ``python -m isoexec.ops.prebuilt`` run as ``__main__`` without a second
copy of the store module.
"""
from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

ENV_DIR = "ISOEXEC_PREBUILT_DIR"
ENV_ONLY = "ISOEXEC_PREBUILT_ONLY"
MARKER = "ISOEXEC_PREBUILT_MISSING"


def prebuilt_only() -> bool:
    return os.environ.get(ENV_ONLY, "0") == "1"


def cache_root() -> Path:
    """The prebuilt cache root (``ISOEXEC_PREBUILT_DIR``, else under the torch extension cache)."""
    configured = os.environ.get(ENV_DIR)
    if configured:
        return Path(configured).expanduser().absolute()
    root = os.environ.get("TORCH_EXTENSIONS_DIR")
    base = Path(root).expanduser() if root else Path(os.environ.get("XDG_CACHE_HOME")
                                                     or Path.home() / ".cache") / "torch_extensions"
    return base.absolute() / "isoexec" / "prebuilt"


def _real_nvcc() -> str | None:
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if home and os.access(os.path.join(home, "bin", "nvcc"), os.X_OK):
        return os.path.join(home, "bin", "nvcc")
    return shutil.which("nvcc")


_NVCC_SHIM = """#!/bin/sh
# IsoExec prebuilt-only mode (ISOEXEC_PREBUILT_ONLY=1): the DeepGEMM JIT must not compile in this process.
# --version is answered by the real nvcc so the JIT's cache keys are those of the toolchain.
case "$1" in --version) exec "{nvcc}" "$@";; esac
kernel=$(tr -s ' \\n' ' ' < "$1" 2>/dev/null | grep -o 'reinterpret_cast<void\\*>(&[^;]*' | head -c 800)
[ -n "$kernel" ] || kernel=$(grep -m1 '#include <deep_gemm/impls/' "$1" 2>/dev/null)
echo "{marker} deepgemm-jit kernel: $kernel; not in the prebuilt cache {where}; {only}=1 forbids compiling it in this process (source $1). Prebuild with \\`python -m isoexec.ops.prebuilt build --dir <cache> --warm <cmd>\\` on a GPU of this arch."
exit 86
"""


def _nvcc_refusal_shim(where: str) -> str:
    nvcc = _real_nvcc() or "nvcc"
    text = _NVCC_SHIM.format(nvcc=nvcc, marker=MARKER, where=where, only=ENV_ONLY)
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    directory = Path(os.environ.get("TMPDIR") or "/tmp") / f"isoexec-prebuilt-{os.getuid()}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"nvcc-refuse-{digest}"
    if not path.exists():
        tmp = directory / f".{path.name}.{os.getpid()}"
        tmp.write_text(text)
        tmp.chmod(0o755)
        os.replace(tmp, path)
    return str(path)


#: Debug assertion that a process compiles no DeepGEMM kernel after a point of its life (unset: off). ``load``: from the
#: end of the engine worker's ``load_model`` (weights loaded and every component prepared, the engine's derived kernels
#: launched once), so vLLM's memory profile, warm-up and graph capture are covered too; ``serve``: from the end of the
#: worker's warm-up (graph capture done), the serving steps only; ``train``: from the end of the trainer's preparation
#: (GLM ``prebuilt_sweep.warm_trainer``, V4.1 ``bind_trainer_state``): every training step. Several points: a comma
#: list (``load,train`` for a run whose engine and trainer share one environment). :func:`seal` marks the point
#: (``SEALED`` in the process environment); after it a DeepGEMM compile fails with ``SEALED`` naming the kernel,
#: through a gate in front of nvcc that the JIT runs for every compile (``--version`` passes through, so every cache
#: key is unchanged), and a torch extension build fails the same way. A Triton compile fails in the cache manager,
#: before the compiler runs, from the process's Triton point: ``serve`` in an engine sealed at ``load`` or ``serve``
#: (vLLM compiles its own Triton kernels between the two, in its memory profile, kernel warm-up and graph capture, and
#: arms its own JIT monitor at the end of the warm-up), ``train`` in a trainer. A Triton or extension refusal is
#: ``prebuilt.JitSealed``, which no ``except Exception`` fallback absorbs; a DeepGEMM refusal reaches Python as the
#: JIT's own ``RuntimeError`` (nvcc exited non-zero), so a fallback that caught ``Exception`` around a DeepGEMM call
#: would hide it and run its other path.
ENV_SEAL = "ISOEXEC_DG_JIT_SEAL"
SEALED = "ISOEXEC_DG_JIT_SEALED"
SEAL_POINTS = ("load", "serve", "train")

_NVCC_GATE = """#!/bin/sh
# IsoExec JIT seal ({env}): once the process has set {sealed}, a DeepGEMM JIT compile is refused.
if [ -n "${sealed}" ] && [ "$1" != "--version" ]; then
  kernel=$(tr -s ' \\n' ' ' < "$1" 2>/dev/null | grep -o 'reinterpret_cast<void\\*>(&[^;]*' | head -c 800)
  [ -n "$kernel" ] || kernel=$(grep -m1 '#include <deep_gemm/impls/' "$1" 2>/dev/null)
  echo "{sealed} deepgemm-jit kernel: $kernel; compiled after the ${sealed} point ({env}): the warm before that point does not cover it (source $1)."
  exit 87
fi
exec "{nvcc}" "$@"
"""


def _nvcc_gate(nvcc: str) -> str:
    text = _NVCC_GATE.format(env=ENV_SEAL, sealed=SEALED, nvcc=nvcc)
    directory = Path(os.environ.get("TMPDIR") or "/tmp") / f"isoexec-prebuilt-{os.getuid()}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"nvcc-seal-{hashlib.sha256(text.encode()).hexdigest()[:12]}"
    if not path.exists():
        tmp = directory / f".{path.name}.{os.getpid()}"
        tmp.write_text(text)
        tmp.chmod(0o755)
        os.replace(tmp, path)
    return str(path)


def seal_points() -> tuple:
    """The points ``ISOEXEC_DG_JIT_SEAL`` names (a comma list; empty: off)."""
    return tuple(p.strip() for p in os.environ.get(ENV_SEAL, "").split(",") if p.strip())


#: The point at which this process armed the seal's Triton half (None: not armed). Set by :func:`seal` only, read by
#: ``prebuilt.TritonSealed`` through :func:`triton_seal_point`; in-process state, not a setting.
_TRITON_POINT: str | None = None


def seal(point: str) -> bool:
    """Mark the process at ``point`` of its life. When ``ISOEXEC_DG_JIT_SEAL`` names ``point``, DeepGEMM JIT compiles and
    torch extension builds are forbidden from here on; Triton JIT compiles from ``serve`` or ``train`` when the seal
    names that point, and from ``serve`` also when it names ``load`` (inductor then compiles in-process: pool workers
    would miss the seal). Returns whether this call armed either half."""
    global _TRITON_POINT
    points = seal_points()
    armed = False
    if point in points and not os.environ.get(SEALED):
        os.environ[SEALED] = point
        armed = True
    if _TRITON_POINT is None and point != "load" and (point in points or (point == "serve" and "load" in points)):
        _TRITON_POINT = point
        from torch._inductor import config as inductor_config

        inductor_config.compile_threads = 1
        armed = True
    return armed


def triton_seal_point() -> str | None:
    """The point from which this process refuses a Triton compile (None: it compiles)."""
    return _TRITON_POINT


def activate() -> None:
    """Point the DeepGEMM JIT and Triton caches at the prebuilt root and, in prebuilt-only mode, install the
    refusals; with ``ISOEXEC_DG_JIT_SEAL`` set, put the seal's gate in front of nvcc. Environment only (child
    processes inherit it); idempotent; cheap enough to call from import."""
    _activate_store()
    points = seal_points()
    if any(p not in SEAL_POINTS for p in points):
        raise ValueError(f"{ENV_SEAL}={os.environ.get(ENV_SEAL)!r}: a comma list of {SEAL_POINTS} (or unset)")
    compiler = os.environ.get("ISOEXEC_DG_JIT_NVCC_COMPILER", "")
    # a gate inherited from another host (forwarded driver environment) names a file in that host's TMPDIR: replace it
    inherited = "nvcc-seal-" in compiler and not os.access(compiler, os.X_OK)
    if points and not prebuilt_only() and ("nvcc-seal-" not in compiler or inherited):   # prebuilt-only refuses all
        os.environ["ISOEXEC_DG_JIT_NVCC_COMPILER"] = _nvcc_gate(("" if inherited else compiler) or _real_nvcc() or "nvcc")
    if points and not prebuilt_only() and not os.environ.get("TRITON_CACHE_MANAGER"):
        os.environ["TRITON_CACHE_MANAGER"] = "isoexec.ops.prebuilt:TritonSealed"


def _activate_store() -> None:
    configured = os.environ.get(ENV_DIR)
    only = prebuilt_only()
    if configured:
        root = cache_root()
        dg = str(root / "dg-jit")
        if only:
            # A miss creates its temporary entry in the FIRST directory before compiling; keep that one writable so
            # a read-only shared cache still ends in the named refusal, not a filesystem error.
            scratch = Path(os.environ.get("TMPDIR") or "/tmp") / f"isoexec-prebuilt-{os.getuid()}" / "dg-jit-scratch"
            dg = f"{scratch}:{dg}"
        os.environ["ISOEXEC_DG_JIT_CACHE_DIR"] = dg
        os.environ["TRITON_CACHE_DIR"] = str(root / "triton")
    if only:
        os.environ["TRITON_CACHE_MANAGER"] = "isoexec.ops.prebuilt:TritonPrebuiltOnly"
        where = os.environ.get("ISOEXEC_DG_JIT_CACHE_DIR", "<default deep_gemm_jit>")
        os.environ["ISOEXEC_DG_JIT_NVCC_COMPILER"] = _nvcc_refusal_shim(where)
