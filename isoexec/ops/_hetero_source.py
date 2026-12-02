"""Portable kernel sources of the heterogeneous op class: ONE source, compiled for sm_90a and for sm_100a.

The class's GEMM and attention kernels are a vendored tree with per-arch files (``ops/_hetero_build.py``). The
operators here (norms, activations, rope, logprobs) need no tensor-core instruction: an existing arch family's
``csrc`` is arch-portable CUDA, so each side of the class compiles the SAME files for its own device under the
class's ONE numerical profile (``_hetero_build.NUMERICS_FLAGS``). What makes the two builds one program:

  * the source bytes are the same (``files_digest``; part of every recipe digest, so the two hosts compare them);
  * every rounding point in those sources is an explicit ``__f*_rn`` intrinsic / RN conversion and the profile
    passes ``--fmad=false``, so nvcc has no contraction or rounding choice to make per target;
  * libdevice routines (``expf``, ``exp``, ``log``, ...) are software sequences shipped with the CUDA toolkit:
    ``TOOLKIT`` pins its release, ``build`` refuses another one, and the pin is in every recipe digest;
  * ``ptx`` emits each arch's PTX and ``compare_targets`` compares, per kernel, the census of floating-point
    instructions (every rounded or approximate arithmetic, conversion and fused instruction with its rounding
    mode; exact sign operations excluded). The two targets' PTX is NOT the same text -- nvcc schedules, unrolls
    and names registers per target -- so the claim a CPU test can make is: the same kernels exist and each does
    the same counts of the same FP instructions (``differing == []``), or, for a kernel whose loop nvcc unrolls
    differently per target, the same KINDS of FP instruction (``differing_kinds == []``; static counts then say
    nothing). It is a compile-time screen against a target-specific contraction or approximation, not a proof
    of equal results: that is the Hopper-written bundle compared on Blackwell. The hardware (MUFU) ``.approx``
    instructions in the PTX (inside libdevice routines) must be ones measured identical on H100 and B200
    (``MUFU_IDENTICAL``).

``rebind`` gives a side its own instance of an arch family's torch-binding module (same python source, the kernel
extension swapped for this side's build), so the binding logic -- operand checks, autograd wrappers -- is the
family's, not a copy that can drift. The binding files are in the digest too. Importing this module builds nothing.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, Sequence
from unittest.mock import patch

from isoexec.ops import _hetero_build as hb

#: The CUDA toolkit release (nvcc and its libdevice) both hosts compile the portable sources with.
TOOLKIT = "13.0"

#: PTX ``.approx`` instructions (hardware MUFU paths) measured bit-identical on H100 and B200 over all 2^32 fp32
#: encodings (f64 forms: a sample): project-x, branch ``sfu/hopper-approx-sweep``,
#: ``alloy-portable-numerics/results/SFU-{H,B}`` ("all 56 function rows match the B200 reference"). An instruction
#: outside this set in a portable source's PTX fails the compile test: nothing says it is the same on both devices.
MUFU_IDENTICAL = frozenset({
    "ex2.approx.f32", "ex2.approx.ftz.f32", "lg2.approx.f32", "lg2.approx.ftz.f32",
    "rcp.approx.f32", "rcp.approx.ftz.f32", "rsqrt.approx.f32", "rsqrt.approx.ftz.f32",
    "sqrt.approx.f32", "sqrt.approx.ftz.f32", "sin.approx.f32", "sin.approx.ftz.f32",
    "cos.approx.f32", "cos.approx.ftz.f32", "div.approx.f32", "div.approx.ftz.f32",
    "div.full.f32", "div.full.ftz.f32", "tanh.approx.f32",
    "rcp.approx.ftz.f64", "rsqrt.approx.ftz.f64",
})

_LOCK = Lock()


class ToolkitError(RuntimeError):
    """The local CUDA toolkit is not the release the class's recipes pin."""


@lru_cache(None)
def toolkit_release() -> str | None:
    """``major.minor`` of the nvcc PyTorch's extension loader will use, or None without a toolkit."""
    from torch.utils.cpp_extension import CUDA_HOME

    nvcc = Path(CUDA_HOME or "") / "bin" / "nvcc"
    if not nvcc.is_file():
        return None
    out = subprocess.run([str(nvcc), "--version"], capture_output=True, text=True, check=False).stdout
    m = re.search(r"release (\d+\.\d+)", out)
    return m.group(1) if m else None


def require_toolkit() -> None:
    have = toolkit_release()
    if have != TOOLKIT:
        raise ToolkitError(
            f"the heterogeneous class's portable kernels are pinned to CUDA toolkit {TOOLKIT} (nvcc + libdevice: "
            f"expf / exp / log are that release's software sequences) and this host builds with {have!r}; the "
            f"other device's build would not be the same program. Install {TOOLKIT} (CUDA_HOME) on this host."
        )


def files_digest(files: Sequence[Path]) -> str:
    """SHA-256 over (file name, length, bytes) of ``files``, in the given order."""
    h = hashlib.sha256()
    for path in files:
        data = Path(path).read_bytes()
        h.update(Path(path).name.encode())
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


def recipe_digest(constants: dict, sources: str) -> str:
    """24 hex digits over a recipe's published constants, the profile, the toolkit pin and its source bytes."""
    blob = json.dumps({"constants": constants, "sources": sources, "numerics_flags": list(hb.NUMERICS_FLAGS),
                       "toolkit": TOOLKIT}, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:24]


def _standard() -> str:
    import torch

    version = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
    return "c++20" if version >= (2, 11) else "c++17"


def _includes(root: Path, include_cccl: bool) -> list[str]:
    from torch.utils.cpp_extension import CUDA_HOME

    out = [str(root)]
    if include_cccl and CUDA_HOME and (Path(CUDA_HOME) / "include" / "cccl").is_dir():
        out.append(str(Path(CUDA_HOME) / "include" / "cccl"))
    return out


def build_dir(name: str, arch: str, digest: str) -> Path:
    import torch

    tag = f"torch-{torch.__version__}-py{sys.version_info.major}{sys.version_info.minor}"
    key = f"{name}-{arch}-{tag}-cuda{TOOLKIT}-{digest[:16]}"
    configured = os.environ.get(hb.BUILD_DIR_ENV)
    if configured:
        return Path(configured).expanduser() / key
    root = os.environ.get("TORCH_EXTENSIONS_DIR")
    cache = Path(root).expanduser() if root else Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "torch_extensions"
    return cache / "isoexec" / "hetero" / key


def build(name: str, arch: str, root: Path, sources: Sequence[str], *, digest: str, include_cccl: bool = False,
          extra_cuda_flags: Sequence[str] = ()):
    """Compile ``root/<sources>`` for ``arch`` under the class profile and load the module (no GPU needed).

    ``digest`` (the recipe's source digest) keys the build directory, so an edited source or another checkout
    never reuses a stale object."""
    from torch.utils.cpp_extension import load

    require_toolkit()
    root = Path(root).resolve()
    out = build_dir(name, arch, digest)
    out.mkdir(parents=True, exist_ok=True)
    standard = _standard()
    with _LOCK, patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": hb.ARCHS[arch][1]}):
        return load(
            name=f"isoexec_hetero_{name}_{arch}",
            sources=[str(root / s) for s in sources],
            build_directory=str(out),
            extra_include_paths=_includes(root, include_cccl),
            extra_cflags=["-O3", f"-std={standard}"],
            extra_ldflags=["-lcuda"],
            extra_cuda_cflags=hb.cuda_flags(arch, standard, extra_cuda_flags),
            verbose=os.environ.get(hb.VERBOSE_ENV) == "1",
        )


def ptx(arch: str, root: Path, source: str, *, include_cccl: bool = False) -> str:
    """The PTX nvcc emits for one ``.cu`` of ``root`` on ``arch`` under the class profile (CPU only)."""
    import sysconfig
    import tempfile

    from torch.utils.cpp_extension import CUDA_HOME, include_paths

    require_toolkit()
    root = Path(root).resolve()
    standard = _standard()
    incs = [*include_paths("cuda"), sysconfig.get_paths()["include"], *_includes(root, include_cccl)]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "k.ptx"
        cmd = [str(Path(CUDA_HOME) / "bin" / "nvcc"), "-ptx", *[f"-I{i}" for i in incs],
               "-DTORCH_EXTENSION_NAME=isoexec_hetero_ptx", "-DTORCH_API_INCLUDE_EXTENSION_H", "-D_GLIBCXX_USE_CXX11_ABI=1",
               *[f for f in hb.cuda_flags(arch, standard) if f != "-lineinfo"], str(root / source), "-o", str(out)]
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if done.returncode:
            raise RuntimeError(f"nvcc -ptx failed for {source} on {arch}:\n{done.stderr[-4000:]}")
        return out.read_text()


def ptx_body(text: str) -> str:
    """PTX with what legitimately names the target removed: comments, ``.version`` / ``.target`` and blank lines."""
    keep = []
    for line in text.splitlines():
        line = re.sub(r"//.*", "", line).rstrip()
        if line and not line.startswith((".version", ".target", ".address_size")):
            keep.append(line)
    return "\n".join(keep)


def approx_ops(text: str) -> set[str]:
    """The ``.approx`` / ``.full`` (hardware-approximate) instructions a PTX text contains."""
    return set(re.findall(r"\b((?:ex2|lg2|rcp|rsqrt|sqrt|sin|cos|tanh|div)\.(?:approx|full)(?:\.ftz)?\.(?:f32|f64|f16|bf16)(?:x2)?)\b", text))


_FP_OP = re.compile(
    r"^\s*(?:@!?%p\d+\s+)?((?:add|sub|mul|div|fma|sqrt|rsqrt|rcp|ex2|lg2|sin|cos|tanh|neg|abs|min|max|cvt)"
    r"(?:\.[a-z0-9]+)*\.(?:f32|f64|bf16|f16|bf16x2|f16x2)(?:\.[a-z0-9]+)*)\s")
#: Exact operations are not rounding points and nvcc picks them per target: a sign flip (``fma(-a, c, d)`` for
#: ``fma(a, -c, d)``), a selection (``max.f32 x, -inf`` on sm_90a is ``setp.ne`` + ``selp`` on sm_100a), the
#: widening ``cvt.f64.f32`` (recomputed or reused).
_EXACT_FP = ("neg.", "abs.", "max.", "min.", "cvt.f64.f32")


def fp_census(text: str) -> dict[str, dict[str, int]]:
    """``{kernel or function: {rounded floating-point instruction: count}}`` of a PTX text.

    Exact operations (``_EXACT_FP``) are left out and ``sub`` is counted as ``add`` (``x - y`` and ``x + (-y)``
    are the same rounded operation; sm_100a emits the second where sm_90a emits the first). What is left is every
    rounding point and every approximate instruction a kernel's text contains: an fma contraction, another
    libdevice sequence or another approximate instruction on one target changes it. Static counts are per
    instruction of the TEXT, so a loop the two targets unroll or peel differently changes them without changing
    what executes: see ``compare_targets``."""
    out: dict[str, dict[str, int]] = {}
    cur = None
    for line in text.splitlines():
        m = re.match(r"\.(?:visible |weak )?\.?(?:entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)", line.strip())
        if m:
            cur = m.group(1)
            out.setdefault(cur, {})
            continue
        f = _FP_OP.match(line)
        if f and cur is not None and not f.group(1).startswith(_EXACT_FP):
            op = re.sub(r"^sub\.", "add.", f.group(1))
            out[cur][op] = out[cur].get(op, 0) + 1
    return out


def _proportional(a: dict[str, int], b: dict[str, int]) -> bool:
    """One census is the other times one factor (a loop body unrolled k times, plus its remainder copy)."""
    if set(a) != set(b) or not a:
        return False
    first = next(iter(a))
    return all(a[k] * b[first] == b[k] * a[first] for k in a)


def compare_targets(root: Path, sources: Sequence[str], *, include_cccl: bool = False) -> dict:
    """Emit sm_90a and sm_100a PTX of each ``.cu`` and compare the floating-point census per kernel.

    Returns ``{"kernels", "fp_instructions", "approx", "differing", "differing_shape", "differing_kinds"}``, each
    ``differing*`` a list of kernels, from the strictest claim to the weakest:

      ``differing``        the census is not the same on both targets;
      ``differing_shape``  nor the same up to one factor (the kernel is not just a loop unrolled differently);
      ``differing_kinds``  the two targets do not even use the same SET of rounded instructions.

    ``approx`` lists the hardware-approximate instructions either target contains. This is a compile-time screen
    (a target-specific contraction, libdevice sequence or approximate instruction shows up in it); the proof of
    equal results is the Hopper-written bundle compared on a Blackwell device."""
    kernels, total, approx, differing, shape, kinds = 0, 0, set(), [], [], []
    for src in sources:
        a, b = (ptx(arch, root, src, include_cccl=include_cccl) for arch in ("sm90", "sm100"))
        ca, cb = fp_census(a), fp_census(b)
        approx |= approx_ops(a) | approx_ops(b)
        kernels += len(ca)
        total += sum(sum(v.values()) for v in ca.values())
        for k in sorted(set(ca) | set(cb)):
            x, y = ca.get(k, {}), cb.get(k, {})
            if x != y:
                differing.append(f"{src}:{k}")
                if not _proportional(x, y):
                    shape.append(f"{src}:{k}")
                if set(x) != set(y):
                    kinds.append(f"{src}:{k}")
    return {"kernels": kernels, "fp_instructions": total, "approx": sorted(approx), "differing": differing,
            "differing_shape": shape, "differing_kinds": kinds}


def rebind(module: str, name: str, **overrides: Any):
    """A second, private instance of ``module`` (its python source, unchanged) with ``overrides`` set as module
    globals after import -- the kernel ``extension`` above all. Functions of the instance read their globals at
    call time, so they run on the overriding extension; the original module is untouched."""
    if name in sys.modules:
        return sys.modules[name]
    origin = importlib.util.find_spec(module).origin
    spec = importlib.util.spec_from_file_location(name, origin)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    vars(mod).update(overrides)
    return mod


def constant(value: Any):
    """A zero-argument callable that returns ``value`` without a Python frame.

    A rebound family binding calls its ``extension()`` accessor on every launch; the family's is an lru_cache
    (C). A side first binds a checking method there (device arch, lazy build) and swaps this in once the
    extension is loaded, so the class's entry points cost no more host time per call than the family's."""
    import itertools

    return itertools.repeat(value).__next__


def require_device(arch: str, what: str) -> None:
    """Refuse to RUN a side's kernels on the other generation's device (building them is fine anywhere)."""
    from isoexec.core.arch import live_device_arch

    live = live_device_arch()
    if live != arch:
        raise RuntimeError(f"{what}: this side of the heterogeneous class runs on {arch} devices and the live "
                           f"device is {live!r}")


__all__ = ["MUFU_IDENTICAL", "TOOLKIT", "ToolkitError", "approx_ops", "build", "build_dir", "compare_targets", "constant",
           "files_digest", "fp_census", "ptx", "ptx_body", "rebind", "recipe_digest", "require_device", "require_toolkit", "toolkit_release"]
