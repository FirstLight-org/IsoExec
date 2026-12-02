"""The engine's kernel warm (``prebuilt_sweep.warm_engine``) launches the ENGINE side's derived list at preparation, so
the list must name every DeepGEMM JIT kernel a BF16 checkpoint's engine runs at TP4 and TP8: the dense projections
the shared BF16 provider serves (``gemm``), pik's leaf tree of the row-parallel projections (``seg_leaf``, mutable
weight), the mHC coefficients' four-launch path above the fused bound (``seg_partials``), KDA's O / packed input
projections and the router. The JIT seal (``ISOEXEC_DG_JIT_SEAL``) is the runtime proof that nothing else compiles."""
import json
import os
import subprocess
from pathlib import Path

import pytest

from isoexec.models.glm5_3_flash import config as gcfg
from isoexec.models.glm5_3_flash import prebuilt_sweep as ps
from isoexec.ops import prebuilt_env

FIXTURES = Path(__file__).parent / "fixtures"
DEPLOY = Path(gcfg.__file__).parent / "deploy"


def _bf16_geometry():
    config = json.loads((FIXTURES / "config.json").read_text())
    config.pop("quantization_config")                      # the BF16 checkpoint's config.json
    return gcfg.geometry(config)


def _engine(name):
    out = {}
    for key, m in ps.signatures(_bf16_geometry(), gcfg.Deployment.load(DEPLOY / f"{name}.json"),
                                sides=("engine",)).items():
        row = json.loads(key)
        row.pop("source", None)                            # the router's source digest
        out[json.dumps(row, sort_keys=True)] = m
    return out


def _row(**kw):
    return json.dumps(dict(inference=True, **kw), sort_keys=True)


ROUTER = _row(kind="glm_router", experts=288, hidden=4096, top_k=8, routed_scale=2.5)
MHC = _row(kind="seg_partials", n=24, k=16384, segments=4, noswap=True, single_n_tile=True, stable_weight=False)


def test_tp4_engine_list_is_the_bf16_checkpoints_kernels():
    assert _engine("rollout_1x4_bf16") == {key: 4096 for key in (
        _row(kind="gemm", n=4096, k=1536), _row(kind="gemm", n=3072, k=4096),
        _row(kind="seg_leaf", n=4096, k=4096, leaves=2, out_dtype="float32", mutable_weight=True),   # o_proj
        _row(kind="seg_leaf", n=4096, k=3072, leaves=2, out_dtype="float32", mutable_weight=True),   # dense down
        _row(kind="seg_leaf", n=4096, k=2048, leaves=2, out_dtype="float32"),                        # KDA O
        _row(kind="seg_linear", n=6416, k=4096, segments=1, noswap=False, out_dtype="bfloat16"),     # KDA input
        MHC, ROUTER)}


def test_tp8_engine_list_is_the_bf16_checkpoints_kernels():
    assert _engine("node4x8_gsm8k_bf16") == {key: 4096 for key in (
        _row(kind="gemm", n=2048, k=1536), _row(kind="gemm", n=4096, k=1536), _row(kind="gemm", n=1536, k=4096),
        _row(kind="seg_leaf", n=4096, k=1024, leaves=1, out_dtype="float32"),
        _row(kind="seg_linear", n=3344, k=4096, segments=1, noswap=False, out_dtype="bfloat16"),
        MHC, ROUTER)}


@pytest.mark.parametrize("name", ["rollout_1x4_bf16", "node4x8_gsm8k_bf16"])
def test_a_bf16_checkpoint_derives_no_fp8_kernel(name):
    kinds = {json.loads(key)["kind"] for key in ps.signatures(_bf16_geometry(), gcfg.Deployment.load(
        DEPLOY / f"{name}.json"))}
    assert not {k for k in kinds if k.startswith("glm_fp8") or k == "triton_swiglu"}, kinds


def test_the_engine_side_is_the_inference_half_of_the_full_list():
    geom, dep = _bf16_geometry(), gcfg.Deployment.load(DEPLOY / "rollout_1x4_bf16.json")
    full = ps.signatures(geom, dep)
    engine = ps.signatures(geom, dep, sides=("engine",))
    assert engine and all(json.loads(key)["inference"] for key in engine)
    assert {k: m for k, m in full.items() if json.loads(k)["inference"]} == engine
    small = ps.signatures(geom, dep, sides=("engine",), engine_rows=256)
    assert set(small) <= set(engine) and max(small.values()) == 256


@pytest.mark.parametrize("name", ["rollout_1x4_bf16", "node4x8_gsm8k_bf16"])
def test_pik_leaf_rows_start_inside_the_grid(name):
    """pik picks its leaf tree only at resident row counts; the grid's first class must not be above the first."""
    from isoexec.ops.mm.mm_sm100 import segments

    for key, m in ps.signatures(_bf16_geometry(), gcfg.Deployment.load(DEPLOY / f"{name}.json")).items():
        row = json.loads(key)
        if row["kind"] != "seg_leaf" or not row.get("mutable_weight"):
            continue
        leaf_k = row["k"] // row["leaves"]
        first = next(r for r in range(1, m + 1)
                     if segments.resident_leaf_wave(r, row["n"], row["leaves"], leaf_k, ps.B200_SMS))
        assert ps.grid(row, m)[0] <= -(-first // ps.GRID) * ps.GRID, (key, first)


def test_every_m_replay_launches_the_same_classes():
    for key, m in ps.signatures(_bf16_geometry(), gcfg.Deployment.load(DEPLOY / "rollout_1x4_bf16.json"),
                                sides=("engine",), engine_rows=300).items():
        row = json.loads(key)
        classes = {-(-r // ps.GRID) for r in ps.grid(row, m)}
        every = ps.grid(row, m, every=True)
        assert {-(-r // ps.GRID) for r in every} == classes, key
        assert len(every) >= len(ps.grid(row, m))


def test_warm_engine_is_off_without_a_gpu_or_by_flag(monkeypatch):
    import torch

    geom, dep = _bf16_geometry(), gcfg.Deployment.load(DEPLOY / "rollout_1x4_bf16.json")
    monkeypatch.setenv(ps.WARM_ENV, "0")
    assert ps.warm_engine(geom, dep, rows=16) is None
    monkeypatch.delenv(ps.WARM_ENV)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert ps.warm_engine(geom, dep, rows=16) is None


def _fake_nvcc(tmp_path):
    nvcc = tmp_path / "nvcc"
    nvcc.write_text('#!/bin/sh\necho "real nvcc $*"\n')
    nvcc.chmod(0o755)
    return str(nvcc)


def test_the_seal_refuses_a_compile_after_its_point(monkeypatch, tmp_path):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("ISOEXEC_DG_JIT_NVCC_COMPILER", _fake_nvcc(tmp_path))
    monkeypatch.delenv(prebuilt_env.SEALED, raising=False)
    monkeypatch.delenv(prebuilt_env.ENV_ONLY, raising=False)
    monkeypatch.delenv(prebuilt_env.ENV_DIR, raising=False)
    monkeypatch.setenv(prebuilt_env.ENV_SEAL, "load")
    prebuilt_env.activate()
    gate = os.environ["ISOEXEC_DG_JIT_NVCC_COMPILER"]
    assert "nvcc-seal-" in gate
    prebuilt_env.activate()                                # idempotent: no gate in front of the gate
    assert os.environ["ISOEXEC_DG_JIT_NVCC_COMPILER"] == gate
    source = tmp_path / "kernel.cu"
    source.write_text("#include <deep_gemm/impls/sm100_bf16_gemm.cuh>\n")

    def run(*args):
        return subprocess.run([gate, *args], capture_output=True, text=True, env=dict(os.environ))

    assert run(str(source), "-o", "x").stdout.startswith("real nvcc")      # before the seal: the compiler
    assert not prebuilt_env.seal("serve")                  # not the configured point
    assert prebuilt_env.seal("load") and not prebuilt_env.seal("load")
    assert run("--version").stdout.startswith("real nvcc")                 # keys unchanged
    refused = run(str(source), "-o", "x")
    assert refused.returncode == 87
    assert prebuilt_env.SEALED in refused.stdout and "sm100_bf16_gemm" in refused.stdout


def test_the_seal_names_its_points(monkeypatch):
    monkeypatch.setenv(prebuilt_env.ENV_SEAL, "later")
    with pytest.raises(ValueError, match="ISOEXEC_DG_JIT_SEAL"):
        prebuilt_env.activate()
