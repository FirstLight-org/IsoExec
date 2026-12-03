"""The engine's kernel warm (``prebuilt_sweep.warm_engine``) launches the ENGINE side's derived list at preparation, so
the list must name every DeepGEMM JIT kernel a BF16 checkpoint's engine runs at TP4 and TP8: the dense projections
the shared BF16 provider serves (``gemm``), pik's leaf tree of the row-parallel projections (``seg_leaf``, mutable
weight), the mHC coefficients' four-launch path above the fused bound (``seg_partials``), KDA's O / packed input
projections, the router and the experts' MegaMoE (``glm_bf16_mega_moe``: every tile geometry of the workspace
``bf16_mega.prepare`` places, replicated-input at a colocated TP = EP engine). The JIT seal (``ISOEXEC_DG_JIT_SEAL``)
is the runtime proof that nothing else compiles."""
import dataclasses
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


@pytest.fixture(autouse=True)
def _declared_megamoe_mode(monkeypatch):
    """The engine's default MegaMoE protocol (the replicated input at a colocated TP = EP group)."""
    from isoexec.models.glm5_3_flash import bf16_mega

    monkeypatch.delenv(bf16_mega.REPLICATED_ENV, raising=False)


def _engine(name, dep=None):
    out = {}
    for key, m in ps.signatures(_bf16_geometry(), dep or gcfg.Deployment.load(DEPLOY / f"{name}.json"),
                                sides=("engine",)).items():
        row = json.loads(key)
        row.pop("source", None)                            # the router's source digest
        out[json.dumps(row, sort_keys=True)] = m
    return out


def _row(**kw):
    return json.dumps(dict(inference=True, **kw), sort_keys=True)


ROUTER = _row(kind="glm_router", experts=288, hidden=4096, top_k=8, routed_scale=2.5)
MHC = _row(kind="seg_partials", n=24, k=16384, segments=4, noswap=True, single_n_tile=True, stable_weight=False)


def _mega(ranks, capacity=1920, replicated=True):
    """The engine's MegaMoE at the GLM shape (288 experts, top 8, H 4096, I 2048; post-down, gate/up in 2 segments);
    ``capacity``: the workspace's rows per rank (the step's rows over EP, aligned to 1920)."""
    return _row(kind="glm_bf16_mega_moe", ranks=ranks, experts=288, top_k=8, hidden=4096, inter=2048,
                capacity=capacity, replicated=replicated, gate_segments=2, weight_after_down=True, limit=10.0)


#: The official 1 x 4 slice the GRPO rehearsal runs (``slice_1x4_gsm8k_bf16``): rollout_1x4_bf16's engine, the trainer
#: at TP 2 / DP 2 / EP 4
SLICE = {"name": "glm53-flash-l4-1x4-b200-bf16-gsm8k", "nodes": 1, "gpus_per_node": 4,
         "engine": {"count": 1, "per_node": 1, "tp": 4, "ep": 4, "dp": 1, "sequence_parallel": False},
         "trainer": {"tp": 2, "dp": 2, "ep": 4, "etp": 1, "sequence_parallel": False},
         "shared": {"target_batch": 128, "latent_cache": "bf16", "pooled_keys": "bf16", "projection": "bf16_master"},
         "prefix_caching": True, "chunked_prefill": True, "cuda_graphs": True, "piecewise_graphs": True,
         "max_num_batched_tokens": 4096, "max_num_seqs": 128, "trainer_max_tokens": 1792, "rendezvous_timeout_s": 300}


def _mega_rows(dep, **kw):
    return {key: m for key, m in ps.signatures(_bf16_geometry(), dep, **kw).items()
            if json.loads(key)["kind"] == "glm_bf16_mega_moe"}


def test_tp4_engine_list_is_the_bf16_checkpoints_kernels():
    assert _engine("rollout_1x4_bf16") == {key: 4096 for key in (
        _row(kind="gemm", n=4096, k=1536), _row(kind="gemm", n=3072, k=4096),
        _row(kind="seg_leaf", n=4096, k=4096, leaves=2, out_dtype="float32", mutable_weight=True),   # o_proj
        _row(kind="seg_leaf", n=4096, k=3072, leaves=2, out_dtype="float32", mutable_weight=True),   # dense down
        _row(kind="seg_leaf", n=4096, k=2048, leaves=2, out_dtype="float32"),                        # KDA O
        _row(kind="seg_linear", n=6416, k=4096, segments=1, noswap=False, out_dtype="bfloat16"),     # KDA input
        MHC, ROUTER)} | {_mega(4): 1}


def test_tp8_engine_list_is_the_bf16_checkpoints_kernels():
    assert _engine("node4x8_gsm8k_bf16") == {key: 4096 for key in (
        _row(kind="gemm", n=2048, k=1536), _row(kind="gemm", n=4096, k=1536), _row(kind="gemm", n=1536, k=4096),
        _row(kind="seg_leaf", n=4096, k=1024, leaves=1, out_dtype="float32"),
        _row(kind="seg_linear", n=3344, k=4096, segments=1, noswap=False, out_dtype="bfloat16"),
        MHC, ROUTER)} | {_mega(8): 1}


@pytest.mark.parametrize("name, ranks", [("rollout_1x4_bf16", 4), ("slice_1x4_gsm8k_bf16", 4), ("node4x8_gsm8k_bf16", 8)])
def test_every_bf16_engine_derives_its_megamoe_for_the_sweep(name, ranks, tmp_path):
    """The store is complete from the sweep alone: each released engine placement derives its MegaMoE (EP degree,
    step rows over EP, replicated input) as an ENGINE signature, which ``--sweep`` compiles and ``--replay`` loads
    under prebuilt-only, and which the preflight therefore asks the store's record for."""
    if name == "slice_1x4_gsm8k_bf16":
        (tmp_path / f"{name}.json").write_text(json.dumps(SLICE))
        dep = gcfg.Deployment.load(tmp_path / f"{name}.json")
    else:
        dep = gcfg.Deployment.load(DEPLOY / f"{name}.json")
    assert _mega_rows(dep) == _mega_rows(dep, sides=("engine",)) == {_mega(ranks): 1}     # 4096 rows: 1024 / 512
    assert _mega_rows(dep, sides=("trainer",)) == {}                     # the trainer runs the grouped experts
    assert ps.missing(tmp_path, ps.derive(_bf16_geometry(), [dep]))   # an empty store lacks it ...
    assert _mega(ranks) in {key for key, _, _ in ps.missing(tmp_path, ps.derive(_bf16_geometry(), [dep]))}
    row = json.loads(_mega(ranks))
    assert row["kind"] in ps.LOCAL_KINDS and ps.grid(row, 1) == [1]      # ... one launch: every geometry at once


def test_the_megamoe_signature_follows_the_running_engine_and_the_protocol(monkeypatch):
    from isoexec.models.glm5_3_flash import bf16_mega

    geom, dep = _bf16_geometry(), gcfg.Deployment.load(DEPLOY / "rollout_1x4_bf16.json")
    # ``warm_engine``: the running engine's own step bound, through the workspace's aligned capacity
    assert _mega_rows(dep, sides=("engine",), engine_rows=256) == {_mega(4): 1}
    assert _mega_rows(dep, sides=("engine",), engine_rows=8192) == {_mega(4, 3840): 1}
    # the dispatch protocol (FP32 returns): another kernel
    monkeypatch.setenv(bf16_mega.REPLICATED_ENV, "0")
    assert _mega_rows(dep, sides=("engine",)) == {_mega(4, replicated=False): 1}
    node = gcfg.Deployment.load(DEPLOY / "node4x8_gsm8k_bf16.json")
    assert _mega_rows(node, sides=("engine",)) == {_mega(8, replicated=False): 1}
    monkeypatch.delenv(bf16_mega.REPLICATED_ENV)
    # EP 1: one rank's workspace (no group), never the replicated input
    one = dataclasses.replace(dep, engine=dataclasses.replace(dep.engine, ep=1))
    assert _mega_rows(one, sides=("engine",)) == {_mega(1, 5760, replicated=False): 1}
    # an EP group that is not the TP group (DP engines, or EP != TP) keeps the grouped exchange: no MegaMoE
    for engine in (dataclasses.replace(dep.engine, tp=2, dp=2), dataclasses.replace(dep.engine, tp=2)):
        assert _mega_rows(dataclasses.replace(dep, engine=engine), sides=("engine",)) == {}
    assert bf16_mega.plan(288, 4096, 2048, 8, 4096, 128) == (
        bf16_mega.Plan(bf16_mega.mega.ExpertSchedule(2, True), True, 512, False))


def test_the_sweep_compiles_megamoe_without_a_group(monkeypatch):
    """``--sweep`` / ``--replay`` reach the compile-only entry with the signature's placement (no group, no launch)."""
    from isoexec.ops.moe.deepseek_v41_sm100 import mega

    calls = []
    monkeypatch.setattr(mega, "compile_geometries", lambda *a, **kw: calls.append((a, kw)) or [16])
    ps._launch(json.loads(_mega(8)), 1, {}, "cpu")
    assert calls == [((8, 288, 8, 4096, 2048, 1920),
                      {"replicated": True, "limit": 10.0, "schedule": mega.ExpertSchedule(2, True)})]


def test_megamoe_geometries_are_the_first_row_count_of_each_block_m():
    from isoexec.ops.moe.deepseek_v41_sm100 import mega

    block = {n: 16 if n <= 360 else 32 if n <= 870 else 64 if n < 1100 else 128 for n in range(1, 1921)}
    assert mega.tile_geometries(block.__getitem__, 1920) == [1, 361, 871, 1100]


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
    monkeypatch.setenv(prebuilt_env.SEALED, "")              # recorded, so the teardown removes what seal() sets
    monkeypatch.delenv(prebuilt_env.SEALED)
    monkeypatch.setattr(prebuilt_env, "_TRITON_POINT", None)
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
    assert not prebuilt_env.seal("train")                  # not the configured point
    assert prebuilt_env.seal("load") and not prebuilt_env.seal("load")
    assert run("--version").stdout.startswith("real nvcc")                 # keys unchanged
    refused = run(str(source), "-o", "x")
    assert refused.returncode == 87
    assert prebuilt_env.SEALED in refused.stdout and "sm100_bf16_gemm" in refused.stdout


def test_the_seal_names_its_points(monkeypatch):
    monkeypatch.setenv(prebuilt_env.ENV_SEAL, "later")
    with pytest.raises(ValueError, match="ISOEXEC_DG_JIT_SEAL"):
        prebuilt_env.activate()
