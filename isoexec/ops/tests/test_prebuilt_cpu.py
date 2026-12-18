"""The prebuilt extension store: path-free keys, publish and hit, prebuilt-only refusals."""

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from isoexec.ops import prebuilt

_classify = prebuilt._classify_dependencies          # fake_build replaces it


def _package(root: Path, body: str = "kernel one") -> Path:
    csrc = root / "isoexec" / "ops" / "fam" / "csrc"
    (csrc / "inc").mkdir(parents=True)
    (csrc / "k.cu").write_text(body)
    (csrc / "inc" / "h.cuh").write_text("header")
    return root / "isoexec"


def _inputs(pkg: Path, **kw):
    csrc = pkg / "ops" / "fam" / "csrc"
    return prebuilt.extension_inputs("isoexec_fam_sm100_cuda", [str(csrc / "k.cu")],
                                     extra_include_paths=[str(csrc)], extra_cuda_cflags=kw.pop("flags", ["-O3"]),
                                     **kw)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv(prebuilt.ENV_DIR, str(tmp_path / "cache"))
    monkeypatch.delenv(prebuilt.ENV_ONLY, raising=False)
    prebuilt._tree_digest.cache_clear()
    prebuilt._file_digest.cache_clear()
    return tmp_path / "cache"


def test_key_is_independent_of_the_checkout_path(tmp_path, monkeypatch, store):
    a, b = _package(tmp_path / "A"), _package(tmp_path / "deeper" / "B")
    monkeypatch.setattr(prebuilt, "PACKAGE_ROOT", a)
    ia = _inputs(a)
    monkeypatch.setattr(prebuilt, "PACKAGE_ROOT", b)
    ib = _inputs(b)
    assert prebuilt.key_of(ia) == prebuilt.key_of(ib)
    assert prebuilt.path_dependent_inputs(ia) == []
    assert str(tmp_path) not in json.dumps(ia)


def test_key_folds_sources_include_trees_and_flags(tmp_path, monkeypatch, store):
    pkg = _package(tmp_path / "A")
    monkeypatch.setattr(prebuilt, "PACKAGE_ROOT", pkg)
    base = prebuilt.key_of(_inputs(pkg))
    assert prebuilt.key_of(_inputs(pkg, flags=["-O3", "--fmad=true"])) != base
    (pkg / "ops" / "fam" / "csrc" / "inc" / "h.cuh").write_text("header two")
    prebuilt._tree_digest.cache_clear()
    changed = _inputs(pkg)
    assert prebuilt.key_of(changed) != base
    old = _inputs(pkg)
    (pkg / "ops" / "fam" / "csrc" / "k.cu").write_text("kernel two")
    prebuilt._tree_digest.cache_clear()
    prebuilt._file_digest.cache_clear()
    diff = prebuilt.describe_difference(old, _inputs(pkg))
    assert any("k.cu" in d for d in diff) and any(d.startswith("tree") for d in diff)


def _fake_load(tmp_path, calls):
    def load(**kwargs):
        calls.append(kwargs)
        build = Path(kwargs.get("build_directory") or tmp_path / "build")
        build.mkdir(parents=True, exist_ok=True)
        path = build / f"{kwargs['name']}.py"
        path.write_text("VALUE = 7\n")
        module = types.ModuleType(kwargs["name"])
        module.__file__ = str(path)
        return module
    return load


def test_miss_builds_publishes_and_the_next_load_hits(tmp_path, monkeypatch, store):
    import torch.utils.cpp_extension as cpp

    pkg = _package(tmp_path / "A")
    monkeypatch.setattr(prebuilt, "PACKAGE_ROOT", pkg)
    calls = []
    monkeypatch.setattr(cpp, "load", _fake_load(tmp_path, calls))
    monkeypatch.setattr(prebuilt, "_classify_dependencies", lambda *a: ([], []))
    csrc = pkg / "ops" / "fam" / "csrc"
    args = dict(name="isoexec_fam_sm100_cuda", sources=[str(csrc / "k.cu")], extra_include_paths=[str(csrc)],
                build_directory=str(tmp_path / "build"))
    prebuilt.load_extension(**args)
    assert len(calls) == 1 and calls[0]["sources"] == [str(csrc / "k.cu")]
    entries = list((store / "ext" / "isoexec_fam_sm100_cuda").iterdir())
    assert len(entries) == 1 and (entries[0] / prebuilt.COMMITTED).exists()
    module = prebuilt.load_extension(**args)
    assert len(calls) == 1 and module.VALUE == 7 and str(store) in module.__file__
    # prebuilt-only: the same key still hits
    monkeypatch.setenv(prebuilt.ENV_ONLY, "1")
    assert prebuilt.load_extension(**args).VALUE == 7


def test_prebuilt_only_refuses_by_name_and_names_the_stale_input(tmp_path, monkeypatch, store):
    import torch.utils.cpp_extension as cpp

    pkg = _package(tmp_path / "A")
    monkeypatch.setattr(prebuilt, "PACKAGE_ROOT", pkg)
    calls = []
    monkeypatch.setattr(cpp, "load", _fake_load(tmp_path, calls))
    monkeypatch.setattr(prebuilt, "_classify_dependencies", lambda *a: ([], []))
    csrc = pkg / "ops" / "fam" / "csrc"
    args = dict(name="isoexec_fam_sm100_cuda", sources=[str(csrc / "k.cu")], extra_include_paths=[str(csrc)])
    prebuilt.load_extension(**args)
    (csrc / "k.cu").write_text("edited kernel")
    prebuilt._tree_digest.cache_clear()
    prebuilt._file_digest.cache_clear()
    monkeypatch.setenv(prebuilt.ENV_ONLY, "1")
    with pytest.raises(prebuilt.PrebuiltMissing) as error:
        prebuilt.load_extension(**args)
    text = str(error.value)
    assert text.startswith(prebuilt.MARKER) and "isoexec_fam_sm100_cuda" in text
    assert "<isoexec>/ops/fam/csrc/k.cu (changed)" in text
    assert len(calls) == 1                    # nothing was compiled for the refused load


def test_every_registry_extension_loads_through_the_store():
    """Every SM100 extension's key is computable without a build (no GPU, no compiler run)."""
    for label, *_ in prebuilt.EXTENSIONS:
        name, key, inputs = prebuilt.probe(label)
        assert name.startswith(("isoexec_", "_isoexec_")) and len(key) == 24, label
        assert prebuilt.path_dependent_inputs(inputs) == [], (label, prebuilt.path_dependent_inputs(inputs))


def test_dg_jit_refusal_keeps_the_version_and_names_the_kernel(tmp_path, monkeypatch):
    fake = tmp_path / "cuda" / "bin" / "nvcc"
    fake.parent.mkdir(parents=True)
    fake.write_text("#!/bin/sh\necho 'Cuda compilation tools, release 13.2, V13.2.51'\n")
    fake.chmod(0o755)
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "cuda"))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    shim = prebuilt._nvcc_refusal_shim("/cache/dg-jit")
    out = subprocess.run([shim, "--version"], capture_output=True, text=True)
    assert out.returncode == 0 and "release 13.2" in out.stdout
    kernel = tmp_path / "kernel.cu"
    kernel.write_text("static void __instantiate_kernel() {\n"
                      "    auto ptr = reinterpret_cast<void*>(&sm100_bf16_gemm_impl<128, 64>);\n};\n")
    out = subprocess.run([shim, str(kernel), "--cubin"], capture_output=True, text=True)
    assert out.returncode == 86 and out.stdout.startswith(prebuilt.MARKER)
    assert "sm100_bf16_gemm_impl<128, 64>" in out.stdout


def test_activate_places_the_jit_caches_under_the_root(tmp_path, monkeypatch):
    monkeypatch.setenv(prebuilt.ENV_DIR, str(tmp_path / "pre"))
    monkeypatch.delenv(prebuilt.ENV_ONLY, raising=False)
    for name in ("ISOEXEC_DG_JIT_CACHE_DIR", "TRITON_CACHE_DIR", "TRITON_CACHE_MANAGER",
                 "ISOEXEC_DG_JIT_NVCC_COMPILER"):
        monkeypatch.delenv(name, raising=False)
    prebuilt.activate()
    assert os.environ["ISOEXEC_DG_JIT_CACHE_DIR"] == str(tmp_path / "pre" / "dg-jit")
    assert os.environ["TRITON_CACHE_DIR"] == str(tmp_path / "pre" / "triton")
    assert "TRITON_CACHE_MANAGER" not in os.environ
    monkeypatch.setenv(prebuilt.ENV_ONLY, "1")
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    prebuilt.activate()
    assert os.environ["ISOEXEC_DG_JIT_CACHE_DIR"].endswith(":" + str(tmp_path / "pre" / "dg-jit"))
    assert os.environ["TRITON_CACHE_MANAGER"] == "isoexec.ops.prebuilt:TritonPrebuiltOnly"
    assert os.access(os.environ["ISOEXEC_DG_JIT_NVCC_COMPILER"], os.X_OK)


def test_a_seal_gate_inherited_from_another_host_is_rewritten_here(tmp_path, monkeypatch):
    """A seal gate inherited from another host (missing here) is replaced by this host's own gate."""
    fake = tmp_path / "cuda" / "bin" / "nvcc"
    fake.parent.mkdir(parents=True)
    fake.write_text("#!/bin/sh\necho 'Cuda compilation tools, release 13.0, V13.0.88'\n")
    fake.chmod(0o755)
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "cuda"))
    monkeypatch.setenv("PATH", f"{fake.parent}:{os.environ.get('PATH', '')}")
    monkeypatch.delenv(prebuilt.ENV_DIR, raising=False)
    monkeypatch.delenv(prebuilt.ENV_ONLY, raising=False)
    monkeypatch.delenv("TRITON_CACHE_MANAGER", raising=False)
    monkeypatch.setenv("ISOEXEC_DG_JIT_SEAL", "serve,train")
    monkeypatch.setenv("TMPDIR", str(tmp_path / "here"))
    monkeypatch.setenv("ISOEXEC_DG_JIT_NVCC_COMPILER", str(tmp_path / "elsewhere" / "nvcc-seal-0123456789ab"))
    prebuilt.activate()
    gate = os.environ["ISOEXEC_DG_JIT_NVCC_COMPILER"]
    assert gate.startswith(str(tmp_path / "here")) and "nvcc-seal-" in gate and os.access(gate, os.X_OK)
    out = subprocess.run([gate, "--version"], capture_output=True, text=True)
    assert out.returncode == 0 and "release 13.0" in out.stdout
    prebuilt.activate()                                 # an existing local gate is kept
    assert os.environ["ISOEXEC_DG_JIT_NVCC_COMPILER"] == gate


def test_triton_manager_refuses_a_missing_kernel(tmp_path, monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    manager = prebuilt.TritonPrebuiltOnly("abc")
    with pytest.raises(prebuilt.PrebuiltMissing) as error:
        manager.get_group("my_kernel.json")
    assert "triton my_kernel" in str(error.value)
    manager.put_group("my_kernel.json", {"my_kernel.json": manager.put("{}", "my_kernel.json")})
    assert manager.get_group("my_kernel.json") is not None



@pytest.fixture
def unsealed(monkeypatch):
    """A process before any seal point: no ``SEALED`` in the environment, the Triton half unarmed."""
    from isoexec.ops import prebuilt_env

    monkeypatch.setenv(prebuilt_env.SEALED, "")              # recorded, so the teardown removes what seal() sets
    monkeypatch.delenv(prebuilt_env.SEALED)
    monkeypatch.setattr(prebuilt_env, "_TRITON_POINT", None)
    from torch._inductor import config as inductor_config

    threads = inductor_config.compile_threads     # seal() sets it; monkeypatch's undo would delete the config entry
    yield prebuilt_env
    inductor_config.compile_threads = threads


def test_an_engine_sealed_at_load_refuses_triton_from_the_end_of_its_warm_up(tmp_path, monkeypatch, unsealed):
    """``load`` seals DeepGEMM and torch extensions at the end of ``load_model``; vLLM then compiles its own Triton
    kernels (memory profile, kernel warm-up, graph capture), so the Triton half arms at ``serve``."""
    pytest.importorskip("triton")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    monkeypatch.setenv(unsealed.ENV_SEAL, "load")
    assert unsealed.seal("load")
    assert os.environ[unsealed.SEALED] == "load" and unsealed.triton_seal_point() is None
    assert prebuilt.TritonSealed("WARMUP").get_group("_warm_up.json") is None        # vLLM's warm-up compiles
    cached = prebuilt.TritonSealed("CACHED")
    cached.put_group("_cached.json", {"_cached.json": cached.put("{}", "_cached.json")})
    assert unsealed.seal("serve") and not unsealed.seal("serve")
    assert os.environ[unsealed.SEALED] == "load" and unsealed.triton_seal_point() == "serve"
    assert prebuilt.TritonSealed("CACHED").get_group("_cached.json")                 # a cached kernel loads
    with pytest.raises(prebuilt.JitSealed, match="triton kernel _later .* after the serve point"):
        prebuilt.TritonSealed("LATER").get_group("_later.json")


@pytest.mark.parametrize("points", ["serve", "train", "serve,train", "train,serve"])
def test_a_seal_without_load_arms_both_halves_at_one_point_as_before(monkeypatch, unsealed, points):
    """Without ``load`` (V4.1's ``serve,train``) every sequence of seal calls arms both halves at one point: the
    first named point reached."""
    import itertools

    monkeypatch.setenv(unsealed.ENV_SEAL, points)
    named = points.split(",")
    for length in range(1, 4):
        for calls in itertools.product(("load", "serve", "train"), repeat=length):
            monkeypatch.delenv(unsealed.SEALED, raising=False)
            unsealed._TRITON_POINT = None
            before = None                                    # the armed point: one point, both halves
            for point in calls:
                expected = point in named and before is None
                before = point if expected else before
                assert unsealed.seal(point) is expected, calls
                assert os.environ.get(unsealed.SEALED) == before, calls
                assert unsealed.triton_seal_point() == before, calls


def test_a_seal_refusal_passes_through_a_transport_fallback(monkeypatch):
    """pik falls back from its P2P all-reduce to the NCCL transport on any ``Exception``; a seal refusal raised by a
    P2P kernel's compile is not one, so the sealed process fails instead of switching transport."""
    import torch

    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    from pik import allreduce

    monkeypatch.setattr(allreduce.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(allreduce, "_tree_all_reduce_nccl", lambda partial, group, out, root_dtype: "nccl")
    partial = torch.zeros(8)

    def p2p_raising(error):
        def p2p(partial, group, out, root_dtype):
            raise error
        return p2p

    monkeypatch.setattr(allreduce, "_tree_all_reduce_p2p", p2p_raising(RuntimeError("no symmetric memory")))
    assert allreduce._tree_all_reduce_legacy(partial, None, None, "p2p", None) == "nccl"
    monkeypatch.setattr(allreduce, "_tree_all_reduce_p2p", p2p_raising(prebuilt.JitSealed("triton kernel _p2p")))
    with pytest.raises(prebuilt.JitSealed, match="triton kernel _p2p"):
        allreduce._tree_all_reduce_legacy(partial, None, None, "p2p", None)


def test_manifest_and_verify_detect_a_changed_artefact(tmp_path, monkeypatch, store):
    import torch.utils.cpp_extension as cpp

    pkg = _package(tmp_path / "A")
    monkeypatch.setattr(prebuilt, "PACKAGE_ROOT", pkg)
    monkeypatch.setattr(cpp, "load", _fake_load(tmp_path, []))
    monkeypatch.setattr(prebuilt, "_classify_dependencies", lambda *a: ([], []))
    csrc = pkg / "ops" / "fam" / "csrc"
    prebuilt.load_extension(name="isoexec_fam_sm100_cuda", sources=[str(csrc / "k.cu")])
    data = prebuilt.write_manifest(store)
    assert [e["name"] for e in data["ext"]] == ["isoexec_fam_sm100_cuda"] and len(data["digest"]) == 64
    monkeypatch.setattr(prebuilt, "EXTENSIONS", ())
    assert prebuilt.verify(store) == []
    entry = data["ext"][0]
    (store / "ext" / entry["name"] / entry["key"] / entry["file"]).write_text("VALUE = 8\n")
    problems = prebuilt.verify(store)
    assert len(problems) == 1 and problems[0].startswith("STALE torch-extension isoexec_fam_sm100_cuda")


def test_cli_lists_the_registry():
    out = subprocess.run([sys.executable, "-m", "isoexec.ops.prebuilt", "list"], capture_output=True, text=True,
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert out.returncode == 0 and out.stdout.split() == [e[0] for e in prebuilt.EXTENSIONS]


def test_deepgemm_signatures_are_recorded_once_while_a_cache_is_recorded(tmp_path, monkeypatch):
    from isoexec.ops.mm.deepgemm_sm100 import jit_warm

    monkeypatch.setattr(jit_warm, "_STATE", {"on": None, "seen": set()})
    monkeypatch.setenv(prebuilt.ENV_DIR, str(tmp_path))
    monkeypatch.delenv(prebuilt.ENV_ONLY, raising=False)
    for _ in range(3):
        jit_warm.note("gemm", n=5120, k=1024)
    jit_warm.note("bhr", g=8, r=1024, d=512)
    rows = jit_warm.shapes(tmp_path)
    assert [r["kind"] for r in rows] == ["bhr", "gemm"] and rows[1] == {"kind": "gemm", "n": 5120, "k": 1024,
                                                                        "inference": False}
    # prebuilt-only: nothing is recorded (the hot path is one boolean test)
    monkeypatch.setattr(jit_warm, "_STATE", {"on": None, "seen": set()})
    monkeypatch.setenv(prebuilt.ENV_ONLY, "1")
    jit_warm.note("gemm", n=1, k=64)
    assert len(jit_warm.shapes(tmp_path)) == 2


def _args(pkg):
    csrc = pkg / "ops" / "fam" / "csrc"
    return dict(name="isoexec_fam_sm100_cuda", sources=[str(csrc / "k.cu")], extra_include_paths=[str(csrc)])


@pytest.fixture
def fake_build(tmp_path, monkeypatch, store):
    import torch.utils.cpp_extension as cpp

    pkg = _package(tmp_path / "A")
    monkeypatch.setattr(prebuilt, "PACKAGE_ROOT", pkg)
    calls = []
    monkeypatch.setattr(cpp, "load", _fake_load(tmp_path, calls))
    monkeypatch.setattr(prebuilt, "_classify_dependencies", lambda *a: ([], []))
    return pkg, calls


@pytest.mark.parametrize("name,value", [("NVCC_PREPEND_FLAGS", "-DX=1"), ("NVCC_APPEND_FLAGS", "--use_fast_math"),
                                        ("LIBRARY_PATH", "/opt/lib")])
def test_compiler_environment_is_a_key_input(fake_build, monkeypatch, name, value):
    pkg, _ = fake_build
    monkeypatch.delenv(name, raising=False)
    prebuilt.toolchain.cache_clear()
    base = prebuilt.key_of(_inputs(pkg))
    monkeypatch.setenv(name, value)
    prebuilt.toolchain.cache_clear()
    try:
        assert prebuilt.key_of(_inputs(pkg)) != base
    finally:
        prebuilt.toolchain.cache_clear()


def test_include_path_environment_is_keyed_by_content(fake_build, tmp_path, monkeypatch):
    pkg, _ = fake_build
    extra = tmp_path / "cpath"
    extra.mkdir()
    (extra / "x.h").write_text("one")
    monkeypatch.delenv("CPATH", raising=False)
    without = prebuilt.key_of(_inputs(pkg))
    monkeypatch.setenv("CPATH", str(extra))
    with_dir = prebuilt.key_of(_inputs(pkg))
    (extra / "x.h").write_text("two")
    prebuilt._tree_digest.cache_clear()
    assert len({without, with_dir, prebuilt.key_of(_inputs(pkg))}) == 3


def test_include_path_environment_is_keyed_without_its_location(fake_build, tmp_path, monkeypatch):
    pkg, _ = fake_build
    for var in prebuilt.INCLUDE_PATH_ENV:
        monkeypatch.delenv(var, raising=False)
    inputs = []
    for root in ("node_a", "elsewhere/node_b"):
        (tmp_path / root / "cudnn" / "include").mkdir(parents=True)
        (tmp_path / root / "cudnn" / "include" / "cudnn.h").write_text("same bytes")
        monkeypatch.setenv("CUDNN_PATH", str(tmp_path / root / "cudnn"))
        inputs.append(_inputs(pkg))
    assert inputs[0]["trees"][-1][0] == "<env>/CUDNN_PATH[0]"
    assert prebuilt.path_dependent_inputs(inputs[0]) == []
    assert prebuilt.key_of(inputs[0]) == prebuilt.key_of(inputs[1])
    # a header read from that directory is covered by the key, so the build may be published
    header = tmp_path / "elsewhere/node_b/cudnn/include/cudnn.h"
    monkeypatch.setattr(prebuilt.subprocess, "run", lambda *a, **k: types.SimpleNamespace(
        returncode=0, stdout=f"k.o: #deps 1\n    {header}\n", stderr=""))
    monkeypatch.setattr(prebuilt, "_system_include_dirs", lambda: ())
    assert _classify(str(tmp_path), inputs[1], []) == ([], [])


def test_a_build_reading_an_unhashed_header_is_refused_not_published(fake_build, store, monkeypatch):
    pkg, calls = fake_build
    monkeypatch.setattr(prebuilt, "_classify_dependencies", lambda *a: (["<abs>/opt/vendor/x.cuh"], []))
    with pytest.raises(prebuilt.PrebuiltUncovered) as error:
        prebuilt.load_extension(**_args(pkg))
    assert "ISOEXEC_PREBUILT_UNCOVERED" in str(error.value) and "<abs>/opt/vendor/x.cuh" in str(error.value)
    assert not (store / "ext" / "isoexec_fam_sm100_cuda").exists() or not any(
        (p / prebuilt.COMMITTED).exists() for p in (store / "ext" / "isoexec_fam_sm100_cuda").iterdir())


def test_dependency_classes_from_the_ninja_log(tmp_path, monkeypatch, store):
    pkg = _package(tmp_path / "A")
    monkeypatch.setattr(prebuilt, "PACKAGE_ROOT", pkg)
    csrc = pkg / "ops" / "fam" / "csrc"
    sysdir = tmp_path / "sysinc"
    sysdir.mkdir()
    (sysdir / "stdio.h").write_text("")
    stray = tmp_path / "stray" / "y.h"
    stray.parent.mkdir()
    stray.write_text("")
    log = f"k.o: #deps 3\n    {csrc / 'inc' / 'h.cuh'}\n    {sysdir / 'stdio.h'}\n    {stray}\n"
    inputs = _inputs(pkg)
    monkeypatch.setattr(prebuilt, "_system_include_dirs", lambda: (str(sysdir.resolve()),))
    monkeypatch.setattr(prebuilt.subprocess, "run",
                        lambda *a, **k: types.SimpleNamespace(returncode=0, stdout=log, stderr=""))
    missing, external = prebuilt._classify_dependencies(str(tmp_path), inputs, [str(csrc / "k.cu")])
    assert missing == ["<abs>" + str(stray.resolve())]
    assert external == [str((sysdir / "stdio.h").resolve())]
    # an unreadable / empty dependency log is itself uncovered (refused, never published blind)
    monkeypatch.setattr(prebuilt.subprocess, "run",
                        lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="", stderr=""))
    assert prebuilt._classify_dependencies(str(tmp_path), inputs, [])[0] == ["<ninja deps unavailable>"]


def test_an_entry_of_the_previous_schema_is_a_miss_never_a_hit(fake_build, store, monkeypatch):
    pkg, calls = fake_build
    monkeypatch.setattr(prebuilt, "SCHEMA", "isoexec-prebuilt-v1")
    prebuilt.load_extension(**_args(pkg))
    assert len(calls) == 1
    monkeypatch.setattr(prebuilt, "SCHEMA", "isoexec-prebuilt-v2")
    monkeypatch.setenv(prebuilt.ENV_ONLY, "1")
    with pytest.raises(prebuilt.PrebuiltMissing) as error:
        prebuilt.load_extension(**_args(pkg))
    assert "differs in: schema" in str(error.value)
    monkeypatch.delenv(prebuilt.ENV_ONLY)
    prebuilt.load_extension(**_args(pkg))
    assert len(calls) == 2                         # rebuilt, not loaded from the v1 entry
    assert prebuilt.SCHEMA == "isoexec-prebuilt-v2"


def test_verify_on_load_catches_a_changed_object_and_toolchain_header(fake_build, store, tmp_path, monkeypatch):
    # The stand-in shared object is Python source. Read its live bytes after same-size edits.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    pkg, calls = fake_build
    header = tmp_path / "sys" / "a.h"
    header.parent.mkdir()
    header.write_text("v1")
    monkeypatch.setattr(prebuilt, "_classify_dependencies", lambda *a: ([], [str(header)]))
    prebuilt.load_extension(**_args(pkg))
    entry = next(p for p in (store / "ext" / "isoexec_fam_sm100_cuda").iterdir() if p.name[0] != ".")
    so = entry / json.loads((entry / "entry.json").read_text())["file"]
    so.write_text(so.read_text().replace("7", "9"))   # same size, different bytes
    assert prebuilt.load_extension(**_args(pkg)).VALUE == 9 and len(calls) == 1   # size check only: a hit
    monkeypatch.setenv("ISOEXEC_PREBUILT_VERIFY", "1")
    monkeypatch.setenv(prebuilt.ENV_ONLY, "1")
    with pytest.raises(prebuilt.PrebuiltMissing, match="fails the load check"):
        prebuilt.load_extension(**_args(pkg))
    so.write_text(so.read_text().replace("9", "7"))
    assert prebuilt.load_extension(**_args(pkg)).VALUE == 7       # restored: passes the deep check
    header.write_text("v2")                                        # a toolchain header edited in place
    with pytest.raises(prebuilt.PrebuiltMissing, match="fails the load check"):
        prebuilt.load_extension(**_args(pkg))


def test_the_seal_moves_inductor_compiles_into_the_sealed_process(monkeypatch, unsealed):
    """The seal makes inductor compile in the sealed process (pool workers keep their start state)."""
    from torch._inductor import config as inductor_config

    monkeypatch.setenv(unsealed.ENV_SEAL, "train")
    inductor_config.compile_threads = 32
    assert not unsealed.seal("serve")
    assert inductor_config.compile_threads == 32
    assert unsealed.seal("train")
    assert os.environ[unsealed.SEALED] == "train" and unsealed.triton_seal_point() == "train"
    assert inductor_config.compile_threads == 1


@pytest.mark.parametrize("log,explained", [
    ("exception.hpp:17:10: fatal error: format: No such file or directory", True),       # GCC before 13
    ("exception.hpp:17:10: fatal error: 'format' file not found", True),                 # clang
    ("k.cu:3:10: fatal error: cute/tensor.hpp: No such file or directory", False)])
def test_a_compiler_without_std_format_is_named_in_the_build_error(fake_build, monkeypatch, log, explained):
    import torch.utils.cpp_extension as cpp

    def load(**kwargs):
        raise RuntimeError(f"Error building extension '{kwargs['name']}': {log}")
    monkeypatch.setattr(cpp, "load", load)
    with pytest.raises(RuntimeError) as error:
        prebuilt.load_extension(**_args(fake_build[0]))
    text = prebuilt.build_error(error.value)
    assert ("GCC 13 or newer" in text and "set CXX" in text) is explained
    assert log in str(error.value.__cause__ if explained else error.value)


def test_a_failed_build_reports_the_compiler_error_not_the_log_tail():
    log = ("Error building extension 'isoexec_dsa_attn_sm100_cuda': [1/4] nvcc ... leaf_h64.cu\n"
           "FAILED: [code=255] leaf_h64.cuda.o\n"
           "ptxas /tmp/x.ptx, line 48282; error   : Unexpected instruction types specified for 'cvt'\n"
           "[2/4] nvcc ... sink.cu\n"
           "nvcc warning : incompatible redefinition for option 'ftz', the last value of this option was used\n")
    msg = prebuilt.build_error(RuntimeError(log))
    assert msg.startswith("RuntimeError: FAILED: [code=255] leaf_h64.cuda.o | ptxas /tmp/x.ptx")
    assert "Unexpected instruction types" in msg and "ftz" not in msg
    assert prebuilt.build_error(ValueError("no compiler output")) == "ValueError: no compiler output"
