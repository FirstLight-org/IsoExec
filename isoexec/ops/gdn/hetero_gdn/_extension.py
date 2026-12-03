"""Build the heterogeneous class's GDN extensions for one device arch (lazily; nothing is built on import).

One source tree. ``core("sm90")`` and ``core("sm100")`` compile the SAME portable files with the SAME numerical
profile and the SAME schedule definitions (``hetero_recipe.cuda_defines()``); only the ``-gencode`` target
differs. ``core_hopper()`` compiles the Hopper-side execution of the same program (``kernels/core_sm90``, wgmma;
sm_90a only) with the same profile and definitions. Loading needs no GPU, so a Hopper host can compile and
import the sm_100a modules.
"""

from __future__ import annotations

import re
import subprocess
from functools import lru_cache
from pathlib import Path

from isoexec.ops import _hetero_build as hb
from isoexec.ops.gdn import hetero_recipe as recipe
from isoexec.ops.gdn import hetero_recipe_conv as conv_recipe
from isoexec.ops.gdn.hetero_gdn import TREE

CORE_SOURCES = ("core/bindings.cu", "core/core.cu", "core/prepared.cu", "core/decode.cu", "core/rows.cu")
HOPPER_SOURCES = tuple(f"core_sm90/{n}" for n in ("bindings.cpp", "prefill.cu", "wy.cu", "sweep.cu", "fused.cu",
                                                   "decode.cu", "backward.cu", "rows.cu"))
#: the Blackwell build: core_sm90's sources with the Blackwell-only executions of kernels/core_sm100 in their place
_TC_OWN = {"core_sm90/wy.cu": "core_sm100/wy.cu", "core_sm90/sweep.cu": "core_sm100/pass2.cu"}
TC_SOURCES = tuple(_TC_OWN.get(s, s) for s in HOPPER_SOURCES)
CONV_SOURCES = ("conv/bindings.cpp", "conv/conv_fwd.cu", "conv/conv_bwd.cu")
REFERENCE_SOURCES = ("reference/prims.cu",)
DIAGNOSTIC_FLAGS = ("-Xptxas=-v,-warn-spills",)
ARCHS = tuple(hb.ARCHS)


class ToolkitMismatch(RuntimeError):
    """The CUDA toolkit on this host is not the release the recipe pins."""


@lru_cache(None)
def toolkit_release() -> str:
    """``major.minor.patch`` of the nvcc PyTorch's extension loader will run."""
    from torch.utils.cpp_extension import CUDA_HOME

    nvcc = str(Path(CUDA_HOME) / "bin" / "nvcc") if CUDA_HOME else "nvcc"
    out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True).stdout
    found = re.search(r"release [\d.]+, V(\d+\.\d+\.\d+)", out)
    if found is None:
        raise ToolkitMismatch(f"cannot read a release from `{nvcc} --version`: {out!r}")
    return found.group(1)


def require_toolkit() -> None:
    """Refuse a toolkit other than the recipe's: libdevice ``expf`` / ``log1pf`` (and the lowering of
    ``__fdividef`` / ``__frsqrt_rn``) belong to the toolkit, and a different release on one side is the
    realistic way for the two devices to disagree."""
    have = toolkit_release()
    if have != recipe.CUDA_TOOLKIT:
        raise ToolkitMismatch(
            f"hetero GDN: nvcc is {have}, the recipes pin CUDA toolkit {recipe.CUDA_TOOLKIT} "
            f"(ops/gdn/hetero_recipe.py::CUDA_TOOLKIT, inside both recipe digests). The Hopper evidence and the "
            f"twin bundle were produced with that release; to move, change the pin, rebuild BOTH sides and "
            f"regenerate hetero_gdn/oracle.")


def _cccl() -> tuple[str, ...]:
    from torch.utils.cpp_extension import CUDA_HOME

    cccl = Path(CUDA_HOME) / "include" / "cccl" if CUDA_HOME else None
    return (str(cccl),) if cccl is not None and cccl.is_dir() else ()


def _check_arch(arch: str) -> None:
    if arch not in hb.ARCHS:
        raise ValueError(f"hetero GDN builds for {sorted(hb.ARCHS)}, not {arch!r}")


@lru_cache(None)
def core(arch: str):
    """The loaded gated-delta-rule module for ``arch``; refuses a module compiled with another schedule."""
    _check_arch(arch)
    require_toolkit()
    mod = hb.build("gdn_core", arch, TREE, CORE_SOURCES, include_dirs=("core",),
                   extra_cuda_flags=(*recipe.cuda_defines(), *DIAGNOSTIC_FLAGS), cutlass=False)
    got = dict(mod.schedule())
    if got != recipe.module_schedule():
        raise RuntimeError(f"hetero GDN: {hb.built_from(mod)} was compiled with schedule {got}; the policy gives "
                           f"{recipe.module_schedule()} (ops/gdn/hetero_recipe.py)")
    return mod


@lru_cache(None)
def core_hopper():
    """The loaded Hopper-side module (``kernels/core_sm90``: the sm90 family's wgmma chunk form and its decode,
    compiled with the policy's schedule); refuses a module compiled with another schedule."""
    require_toolkit()
    mod = hb.build("gdn_core_wg", "sm90", TREE, HOPPER_SOURCES, include_dirs=("core_sm90", *_cccl()),
                   extra_cuda_flags=(*recipe.cuda_defines(), *DIAGNOSTIC_FLAGS), cutlass=False)
    got = dict(mod.schedule())
    if got != recipe.module_schedule():
        raise RuntimeError(f"hetero GDN: {hb.built_from(mod)} was compiled with schedule {got}; the policy gives "
                           f"{recipe.module_schedule()} (ops/gdn/hetero_recipe.py)")
    return mod


#: the flag that selects the tcgen05 realisation of the chunk chains in ``kernels/core_sm90`` (tile.cuh, tc.cuh)
TCGEN05_FLAG = "-DGDN_CHAINS_TCGEN05=1"


@lru_cache(None)
def core_tc():
    """The loaded Blackwell-side module: ``kernels/core_sm90`` compiled for sm_100a with the chunk chains on
    tcgen05 (``tc.cuh``), pass 1 and the sequential sweep from ``kernels/core_sm100`` (``TC_SOURCES``) -- the same
    programs, record layout, decode and Gram rows as ``core_hopper``; refuses a module compiled with another
    schedule."""
    require_toolkit()
    mod = hb.build("gdn_core_tc", "sm100", TREE, TC_SOURCES, include_dirs=("core_sm100", "core_sm90", *_cccl()),
                   extra_cuda_flags=(*recipe.cuda_defines(), TCGEN05_FLAG, *DIAGNOSTIC_FLAGS), cutlass=True)
    got = dict(mod.schedule())
    if got != recipe.module_schedule():
        raise RuntimeError(f"hetero GDN: {hb.built_from(mod)} was compiled with schedule {got}; the policy gives "
                           f"{recipe.module_schedule()} (ops/gdn/hetero_recipe.py)")
    return mod


@lru_cache(None)
def core_chunk():
    """The chunk-form module of this process's device: ``core_hopper`` (wgmma) on sm_90a, ``core_tc`` (tcgen05)
    on sm_100a. Resolved once."""
    return core_hopper() if live_arch() == "sm90" else core_tc()


@lru_cache(None)
def conv(arch: str):
    """The loaded short-convolution module for ``arch``."""
    _check_arch(arch)
    require_toolkit()
    assert conv_recipe.TREE == TREE
    return hb.build("gdn_conv", arch, TREE, CONV_SOURCES, include_dirs=("conv", *_cccl()),
                    extra_cuda_flags=DIAGNOSTIC_FLAGS, cutlass=False)


@lru_cache(None)
def reference(arch: str):
    """The loaded primitives of the literal reference for ``arch`` (``reference.py``)."""
    _check_arch(arch)
    require_toolkit()
    return hb.build("gdn_reference", arch, TREE, REFERENCE_SOURCES, include_dirs=("reference",),
                    extra_cuda_flags=DIAGNOSTIC_FLAGS, cutlass=False)


def build_all(arch: str) -> dict:
    """Compile and load every extension for ``arch`` (no GPU needed); ``{name: shared object}``."""
    _check_arch(arch)
    out = {name: hb.built_from(fn(arch)) for name, fn in (("core", core), ("conv", conv), ("reference", reference))}
    if arch == "sm90":
        out["core_hopper"] = hb.built_from(core_hopper())
    else:
        out["core_tc"] = hb.built_from(core_tc())
    return out


def live_arch() -> str:
    """The arch tag of this process's device; refuses a device the class has no side for."""
    from isoexec.ops import _dispatch

    arch = _dispatch.current_arch()
    _check_arch(arch)
    return arch


@lru_cache(None)
def live_core():
    """The portable module of this process's device. Resolved ONCE: a process has one device arch, and asking the
    driver on every kernel call was a third of a decode call's host time."""
    return core(live_arch())


@lru_cache(None)
def live_conv():
    return conv(live_arch())


__all__ = ["ARCHS", "CONV_SOURCES", "CORE_SOURCES", "HOPPER_SOURCES", "REFERENCE_SOURCES", "ToolkitMismatch",
           "build_all", "conv", "core", "core_chunk", "core_hopper", "core_tc", "live_arch", "live_conv", "live_core", "reference", "require_toolkit", "toolkit_release"]
