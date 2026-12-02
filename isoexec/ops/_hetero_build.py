"""Build the vendored heterogeneous-class kernels (``ops/*/hetero_*/kernels``) for one device arch.

One profile for every kernel of the class and for BOTH arches -- the upstream contract's
(``kernels/RECIPE.md``): ``--fmad=false --ftz=false -prec-div=true -prec-sqrt=true``; every operation whose
rounding matters is explicit PTX in the sources. Importing this module builds nothing.

Build directory: ``ISOEXEC_HETERO_BUILD_DIR`` if set, else PyTorch's extension cache; either way a
subdirectory keyed by the extension, the arch, the torch/python tag, the CUTLASS revision and the SHA-256 of the
vendored tree, so an edited source or another checkout never reuses a stale object. Never inside the repository.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Sequence
from unittest.mock import patch

#: The numerical build profile (upstream ``NUMERICS_FLAGS``); part of every recipe digest of the class.
NUMERICS_FLAGS = ("--fmad=false", "--ftz=false", "-prec-div=true", "-prec-sqrt=true")

#: device arch tag -> (nvcc arch, TORCH_CUDA_ARCH_LIST entry, CUTLASS override suffix)
ARCHS = {"sm90": ("sm_90a", "9.0a", "SM90"), "sm100": ("sm_100a", "10.0a", "SM100")}

BUILD_DIR_ENV = "ISOEXEC_HETERO_BUILD_DIR"
VERBOSE_ENV = "ISOEXEC_HETERO_BUILD_VERBOSE"

_SOURCE_SUFFIXES = frozenset({".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inc", ".inl"})
_BUILD_LOCK = Lock()


def manifest(tree: Path) -> dict:
    return json.loads((Path(tree) / "SOURCES.json").read_text())


@lru_cache(None)
def tree_digest(tree: str) -> str:
    """SHA-256 over (relative path, bytes) of every vendored file the manifest lists, read from disk.

    The manifest names the files; the bytes are the disk's, so a locally edited kernel changes the digest (and
    ``verify_tree`` names the file). Both arches' sources are in the one tree, so both sides of a deployment
    hash the same files.
    """
    root = Path(tree)
    h = hashlib.sha256()
    for rec in sorted(manifest(root)["files"], key=lambda r: r["file"]):
        data = (root / "kernels" / rec["file"]).read_bytes()
        h.update(rec["file"].encode())
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


def verify_tree(tree: Path) -> list[str]:
    """Files whose bytes differ from the manifest's upstream SHA-256, plus unlisted files under kernels/."""
    root = Path(tree)
    listed = {rec["file"]: rec["sha256"] for rec in manifest(root)["files"]}
    bad = [f for f, want in sorted(listed.items())
           if not (root / "kernels" / f).is_file()
           or hashlib.sha256((root / "kernels" / f).read_bytes()).hexdigest() != want]
    on_disk = {str(p.relative_to(root / "kernels")) for p in (root / "kernels").rglob("*")
               if p.is_file() and "__pycache__" not in p.parts}
    return bad + sorted(f"unlisted:{f}" for f in on_disk - set(listed))


def cutlass_include(arch: str) -> Path:
    """IsoExec's pinned CUTLASS include root (``ops/build_cache``); ``ISOEXEC_HETERO_<ARCH>_CUTLASS`` overrides
    (an override that setup did not install carries no revision and is the caller's responsibility)."""
    from isoexec.ops import build_cache

    return build_cache.require_pinned_cutlass("hetero", ARCHS[arch][2])


def cuda_flags(arch: str, standard: str, extra: Sequence[str] = ()) -> list[str]:
    nvcc_arch = ARCHS[arch][0]
    cc = nvcc_arch.split("_")[1]
    return ["-O3", f"-std={standard}", f"-gencode=arch=compute_{cc},code={nvcc_arch}", *NUMERICS_FLAGS,
            "--expt-relaxed-constexpr", "-lineinfo", *extra]


def build_dir(name: str, arch: str, tree: Path, tag: str) -> Path:
    key = f"{name}-{arch}-{tag}-{tree_digest(str(tree))[:16]}"
    configured = os.environ.get(BUILD_DIR_ENV)
    if configured:
        return Path(configured).expanduser() / key
    root = os.environ.get("TORCH_EXTENSIONS_DIR")
    cache = Path(root).expanduser() if root else Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "torch_extensions"
    return cache / "isoexec" / "hetero" / key


def build(name: str, arch: str, tree: Path, sources: Sequence[str], *, include_dirs: Sequence[str] = (),
          extra_cuda_flags: Sequence[str] = (), host_opt: str = "-O3", cutlass: bool = True,
          owned: Sequence[Path] = ()):
    """Compile ``sources`` (paths relative to ``tree/kernels``) for ``arch`` and load the module.

    Refuses a tree that differs from its manifest: the class's kernels are vendored, not edited.
    Loading needs no GPU, so the other generation's kernels can be compiled (not run) on any host.
    ``owned``: IsoExec-owned translation units OUTSIDE ``tree/kernels`` (launch plans that instantiate the
    vendored templates; ownership only), compiled with the same flags; their bytes extend the build key.
    """
    import torch
    from torch.utils.cpp_extension import load

    tree = Path(tree).resolve()
    bad = verify_tree(tree)
    if bad:
        raise RuntimeError(f"{tree}: vendored kernel files differ from SOURCES.json: {bad[:8]}; the heterogeneous "
                           f"class's sources are byte-identical copies (re-vendor instead of editing)")
    kernels = tree / "kernels"
    version = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
    standard = "c++20" if version >= (2, 11) else "c++17"
    tag = f"torch-{torch.__version__}-py{sys.version_info.major}{sys.version_info.minor}"
    includes = [str(kernels / d) for d in include_dirs]
    if cutlass:
        from isoexec.ops import build_cache

        inc = cutlass_include(arch)
        tag += f"-cutlass-{(build_cache.cutlass_revision(inc) or 'unrecorded')[:12]}"
        includes += [str(inc), str(inc.parent / "tools" / "util" / "include")]
    owned = [Path(o).resolve() for o in owned]
    if owned:
        h = hashlib.sha256()
        for o in owned:
            h.update(o.name.encode())
            h.update(o.read_bytes())
        tag += f"-owned-{h.hexdigest()[:12]}"
    out = build_dir(name, arch, tree, tag)
    out.mkdir(parents=True, exist_ok=True)
    with _BUILD_LOCK, patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": ARCHS[arch][1]}):
        mod = load(
            name=f"isoexec_hetero_{name}_{arch}",
            sources=[str(kernels / s) for s in sources] + [str(o) for o in owned],
            build_directory=str(out),
            extra_include_paths=[p for p in includes if Path(p).is_dir()],
            extra_cflags=[host_opt, f"-std={standard}"],
            extra_ldflags=["-lcuda"],
            extra_cuda_cflags=cuda_flags(arch, standard, extra_cuda_flags),
            verbose=os.environ.get(VERBOSE_ENV) == "1",
        )
    return mod


def vendored_module(tree: Path, relative: str):
    """Import one vendored Python file (``tree/kernels/<relative>``) by path, under a private module name.

    The vendored trees keep upstream's layout and are not packages; tests use this for upstream's portable
    input corpus (``common/corpus.py``) and published tables (``*/segments.py``)."""
    import importlib.util

    path = Path(tree) / "kernels" / relative
    name = "isoexec_hetero_vendored_" + hashlib.sha256(str(path).encode()).hexdigest()[:12]
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def built_from(mod) -> str:
    """The path of the loaded shared object (tests assert it lies under the expected build directory)."""
    return str(getattr(mod, "__file__", ""))


__all__ = ["ARCHS", "BUILD_DIR_ENV", "NUMERICS_FLAGS", "VERBOSE_ENV", "build", "build_dir", "built_from",
           "cuda_flags", "cutlass_include", "manifest", "tree_digest", "vendored_module", "verify_tree"]
