"""The pik owner extensions load through the content-keyed store: a second checkout with identical sources hits it.

Before, each loader ran ``cpp_extension.load`` into one shared build directory per arch with the checkout's absolute
source path in ``build.ninja``, so every change of checkout (a worktree, another clone) re-ran nvcc for
~75 s per extension inside the first rollout / the trainer's first forward.
"""

import shutil
import types
from pathlib import Path

import pytest

from isoexec.ops import prebuilt
from isoexec.ops.collectives.pik import owner

REAL_PIK = Path(owner.__file__).resolve().parent
LOADERS = (("allreduce", owner._ext), ("lamport", owner._lext), ("flat", owner._fext))


def _checkout(root: Path) -> Path:
    """A checkout at ``root`` holding byte-identical copies of the pik package's csrc tree."""
    pik = root / "isoexec" / "ops" / "collectives" / "pik"
    shutil.copytree(REAL_PIK / "csrc", pik / "csrc")
    return pik


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv(prebuilt.ENV_DIR, str(tmp_path / "cache"))
    monkeypatch.setenv("PIK_CACHE", str(tmp_path / "pik-cache"))
    monkeypatch.delenv(prebuilt.ENV_ONLY, raising=False)
    for var in prebuilt.INCLUDE_PATH_ENV:          # host include env (e.g. CPATH=/opt/cudnn/include) is not under test
        monkeypatch.delenv(var, raising=False)
    prebuilt._tree_digest.cache_clear()
    prebuilt._file_digest.cache_clear()
    for _, fn in LOADERS:
        fn.cache_clear()
    yield tmp_path / "cache"
    for _, fn in LOADERS:
        fn.cache_clear()


@pytest.fixture
def fake_nvcc(tmp_path, monkeypatch):
    """``cpp_extension.load`` that records its call and leaves a loadable module where torch's would be."""
    import torch.utils.cpp_extension as cpp

    calls = []

    def load(**kwargs):
        calls.append(kwargs)
        build = Path(kwargs["build_directory"])
        build.mkdir(parents=True, exist_ok=True)
        path = build / f"{kwargs['name']}.py"
        path.write_text(f"NAME = {kwargs['name']!r}\n")
        module = types.ModuleType(kwargs["name"])
        module.__file__ = str(path)
        module.NAME = kwargs["name"]
        return module

    monkeypatch.setattr(cpp, "load", load)
    monkeypatch.setattr(prebuilt, "_classify_dependencies", lambda *a: ([], []))
    return calls


def _use(monkeypatch, pik: Path):
    monkeypatch.setattr(owner, "_HERE", str(pik))
    monkeypatch.setattr(prebuilt, "PACKAGE_ROOT", pik.parents[2])
    prebuilt._tree_digest.cache_clear()
    prebuilt._file_digest.cache_clear()
    for _, fn in LOADERS:
        fn.cache_clear()


@pytest.mark.parametrize("kind,loader", LOADERS, ids=[k for k, _ in LOADERS])
def test_a_second_checkout_with_identical_sources_hits_the_store(tmp_path, monkeypatch, store, fake_nvcc, kind,
                                                                 loader):
    a = _checkout(tmp_path / "wt-a")
    b = _checkout(tmp_path / "elsewhere" / "wt-b")
    _use(monkeypatch, a)
    first = loader("90a")
    assert len(fake_nvcc) == 1 and fake_nvcc[0]["sources"][0].startswith(str(a))
    assert first.NAME == f"isoexec_pik_owner_{kind}_sm90a"
    _use(monkeypatch, b)
    second = loader("90a")
    assert len(fake_nvcc) == 1, "a checkout at another path recompiled identical sources"
    assert second.NAME == first.NAME and str(store) in second.__file__
    # prebuilt-only (booked clusters): the second checkout's key is the stored one
    loader.cache_clear()
    monkeypatch.setenv(prebuilt.ENV_ONLY, "1")
    assert loader("90a").NAME == first.NAME


def test_an_edited_source_misses_and_the_arch_is_part_of_the_key(tmp_path, monkeypatch, store, fake_nvcc):
    a = _checkout(tmp_path / "wt-a")
    _use(monkeypatch, a)
    owner._ext("90a")
    owner._ext("100a")
    assert len(fake_nvcc) == 2                       # one image per arch
    b = _checkout(tmp_path / "wt-b")
    (b / "csrc" / "owner_allreduce.cu").write_text((b / "csrc" / "owner_allreduce.cu").read_text() + "\n// edit\n")
    _use(monkeypatch, b)
    owner._ext("90a")
    assert len(fake_nvcc) == 3                       # changed bytes: a real miss


def test_the_key_does_not_depend_on_the_callers_arch_list(tmp_path, monkeypatch, store, fake_nvcc):
    """The image's -gencode decides the code: a prebuild with TORCH_CUDA_ARCH_LIST unset and a run with it set
    must agree on the key."""
    a = _checkout(tmp_path / "wt-a")
    _use(monkeypatch, a)
    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    owner._fext("90a")
    owner._fext.cache_clear()
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "8.0;9.0")
    owner._fext("90a")
    assert len(fake_nvcc) == 1


def test_the_registry_names_every_owner_image():
    labels = {e[0] for e in prebuilt.EXTENSIONS}
    for kind, _ in LOADERS:
        for arch in ("90a", "100a"):
            assert f"pik_owner_{kind}_sm{arch}" in labels


def test_warm_extensions_loads_all_three_and_reports_a_failure(monkeypatch, capsys):
    seen = []
    for name, fn in (("_ext", "allreduce"), ("_lext", "lamport"), ("_fext", "flat")):
        monkeypatch.setattr(owner, name, (lambda k: (lambda: seen.append(k)))(fn))

    assert owner.warm_extensions() == ["allreduce", "lamport", "flat"] and seen == ["allreduce", "lamport", "flat"]

    def boom():
        raise RuntimeError("no nvcc")

    monkeypatch.setattr(owner, "_lext", boom)
    assert owner.warm_extensions() == ["allreduce", "flat"]
    assert "owner extension lamport not warmed" in capsys.readouterr().out


def test_prebuilt_only_refuses_to_compile_a_missing_owner_image(tmp_path, monkeypatch, store, fake_nvcc):
    """The bypass this closes: with ISOEXEC_PREBUILT_ONLY=1 a direct ``cpp_extension.load`` still ran nvcc."""
    _use(monkeypatch, _checkout(tmp_path / "wt-a"))
    monkeypatch.setenv(prebuilt.ENV_ONLY, "1")
    for _, loader in LOADERS:
        with pytest.raises(prebuilt.PrebuiltMissing):
            loader("90a")
    assert not fake_nvcc


def test_owner_has_no_direct_cpp_extension_load():
    """Every build of pik/owner.py goes through ``prebuilt.load_extension`` (no import or call of torch's loader)."""
    import ast

    tree = ast.parse(Path(owner.__file__).read_text())
    direct = [n.lineno for n in ast.walk(tree)
              if (isinstance(n, ast.ImportFrom) and (n.module or "").endswith("cpp_extension"))
              or (isinstance(n, ast.Import) and any(a.name.endswith("cpp_extension") for a in n.names))
              or (isinstance(n, ast.Attribute) and n.attr == "cpp_extension")]
    assert not direct, f"pik/owner.py reaches torch.utils.cpp_extension directly at lines {direct}"
