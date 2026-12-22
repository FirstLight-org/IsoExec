"""The four-node launcher's input and cluster records (examples/skyrl/glm53_flash_run_record.py), without Ray or GPUs."""
import copy
import hashlib
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def record(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "examples" / "skyrl"))
    return importlib.import_module("glm53_flash_run_record")


def node(host, **changes):
    gpus = [{"index": str(i), "name": "NVIDIA B200", "driver_version": "595.58.03", "clock_slowdown_reasons": "0x0",
             "ecc.errors.uncorrected.volatile.total": "0"} for i in range(8)]
    result = dict(host=host, gpus=gpus, gpu_processes=[], environment={"NCCL_IB_HCA": "mlx5"},
                  packages={"vllm": "0.33.0"}, python="3.12.13", prefix="/venv",
                  sources=dict(isoexec=dict(path="/r/isoexec", commit="i1", dirty=[]),
                               skyrl=dict(path="/s/skyrl", commit="s1", dirty=[])),
                  nvcc=["cuda_13.5"], storage=dict(path="/adam", writable=True, free_gib=2000.0),
                  run_root_writable=True, data_sha256={"train.parquet": "t"},
                  checkpoint=dict(config=True, shards=120), wandb_reachable=True,
                  limits={"RLIMIT_MEMLOCK": "unlimited"}, infiniband={"mlx5_0/1": {"state": "4: ACTIVE"}},
                  isoexec_in_task=[], vllm_plugin_load=dict(plugins="skyrl_r3_pp_relay", isoexec_modules=[], error=None))
    result.update(changes)
    return result


def problems(record, nodes, arm, launcher_env=None):
    head = copy.deepcopy(nodes[0])
    return record.cluster_problems(nodes, head, arm=arm, gpus_per_node=8, node_count=4,
                                   launcher_env=launcher_env or {})


def test_clean_cluster_passes_both_arms(record):
    nodes = [node(f"n{i}") for i in range(4)]
    assert problems(record, nodes, "native") == []
    assert problems(record, nodes, "isoexec") == []


@pytest.mark.parametrize("environment", [{"ISOEXEC_PREBUILT_DIR": "/store"}, {"VLLM_BATCH_INVARIANT": "1"},
                                         {"VLLM_ISOEXEC_REGISTERED": "1"}])
def test_native_cluster_started_with_an_isoexec_setting_fails(record, environment):
    nodes = [node(f"n{i}") for i in range(4)]
    nodes[2]["environment"].update(environment)
    found = problems(record, nodes, "native")
    assert len(found) == 1 and found[0].startswith("n2: the Ray daemon's environment sets")


@pytest.mark.parametrize("load,message", [
    (dict(plugins="", isoexec_modules=["isoexec", "isoexec.runtimes"], error=None), "imports isoexec"),
    (dict(plugins="x", isoexec_modules=None, error=["ImportError"]), "could not load"),
])
def test_native_plugin_selection_that_loads_isoexec_fails(record, load, message):
    nodes = [node(f"n{i}") for i in range(4)]
    nodes[1]["vllm_plugin_load"] = load
    found = problems(record, nodes, "native")
    assert len(found) == 1 and message in found[0]


def test_isoexec_cluster_may_repeat_but_not_add_isoexec_settings(record):
    nodes = [node(f"n{i}") for i in range(4)]
    for n in nodes:
        n["environment"]["ISOEXEC_PREBUILT_DIR"] = "/store"
    assert problems(record, nodes, "isoexec", {"ISOEXEC_PREBUILT_DIR": "/store"}) == []
    nodes[3]["environment"]["ISOEXEC_GLM53_EP_OVERLAP"] = "default"
    found = problems(record, nodes, "isoexec", {"ISOEXEC_PREBUILT_DIR": "/store",
                                                "ISOEXEC_GLM53_EP_OVERLAP": "replicated_direct"})
    assert len(found) == 1 and "ISOEXEC_GLM53_EP_OVERLAP" in found[0]


@pytest.mark.parametrize("index,changes,message", [
    (1, dict(gpu_processes=["GPU-1, 77, 1000 MiB"]), "GPUs are in use"),
    (2, dict(storage=dict(path="/adam", writable=True, free_gib=900.0)), "needs"),
    (3, dict(sources=dict(isoexec=dict(path="/r/isoexec", commit="other", dirty=[]),
                          skyrl=dict(path="/s/skyrl", commit="s1", dirty=[]))), "imports isoexec from"),
    (1, dict(limits={"RLIMIT_MEMLOCK": 65536}), "locked-memory"),
    (2, dict(wandb_reachable=False), "wandb"),
    (3, dict(packages={"vllm": "0.32.0"}), "packages differs"),
])
def test_host_differences_fail(record, index, changes, message):
    nodes = [node(f"n{i}") for i in range(4)]
    nodes[index].update(changes)
    found = problems(record, nodes, "isoexec")
    assert any(message in p and p.startswith(f"n{index}") for p in found), found


def test_slow_gpu_fails_and_three_nodes_fail(record):
    nodes = [node(f"n{i}") for i in range(4)]
    nodes[0]["gpus"][6]["clock_slowdown_reasons"] = "0x0000000000000020"
    assert any("GPU 6: clock slowdown" in p for p in problems(record, nodes, "native"))
    assert any("3 Ray GPU nodes" in p for p in problems(record, [node(f"n{i}") for i in range(3)], "native"))


def test_recorded_environment_drops_secrets(record):
    env = {"WANDB_API_KEY": "secret", "HF_TOKEN": "secret", "NCCL_IB_HCA": "mlx5", "ISOEXEC_PIK": "1",
           "VLLM_PLUGINS": "a", "UNRELATED": "x"}
    assert record.recorded_environment(env) == {"ISOEXEC_PIK": "1", "NCCL_IB_HCA": "mlx5", "VLLM_PLUGINS": "a"}


def test_checkpoint_manifest_and_check(record, tmp_path):
    model = tmp_path / "model"
    (model / ".cache").mkdir(parents=True)
    (model / ".cache/ignored").write_text("x")
    (model / "config.json").write_text('{"a": 1}')
    (model / "model-00001.safetensors").write_bytes(b"\0" * 100)
    manifest = tmp_path / "manifest.json"
    assert record.main(["checkpoint-manifest", str(model), "--repo", "", "--output", str(manifest)]) == 0
    files = json.loads(manifest.read_text())["files"]
    assert files == {"config.json": dict(size=8, sha256=hashlib.sha256(b'{"a": 1}').hexdigest()),
                     "model-00001.safetensors": dict(size=100, sha256=hashlib.sha256(b"\0" * 100).hexdigest())}
    assert record.check_checkpoint(model, manifest, rehash=True)[1] == []
    (model / "model-00001.safetensors").write_bytes(b"\1" * 100)        # same size, other bytes
    assert record.check_checkpoint(model, manifest, rehash=False)[1] == []
    assert record.check_checkpoint(model, manifest, rehash=True)[1] == ["checkpoint file model-00001.safetensors "
                                                                        "differs from the manifest"]
    (model / "config.json").write_text('{"a": 2}')
    (model / "extra.bin").write_text("x")
    found = record.check_checkpoint(model, manifest, rehash=False)[1]
    assert "config.json differs from the manifest" in found and "checkpoint file extra.bin is not in the manifest" in found


NATIVE_WORKER = r'''
import json, os, sys, types
import torch
import glm_vllm_observer as observer

Layer = type("Glm5NextDecoderLayer", (), {"__module__": "vllm.models.glm5next.common.model"})
Moe = type("Glm5NextMoE", (), {})
Fused = type("FusedMoE", (), {"__module__": "vllm.model_executor.layers.fused_moe"})
layers = []
for index in range(3):
    layer = Layer()
    layer.layer_idx = index
    layer.mlp = Moe() if index else object()
    if index:
        layer.mlp.ep_group = "ep"
        layer.mlp.experts = types.SimpleNamespace(routed_experts=types.SimpleNamespace(
            quant_method=types.SimpleNamespace(moe_kernel=types.SimpleNamespace(fused_experts=Fused()))))
    layers.append(layer)
Model = type("Glm5NextForConditionalGeneration", (), {"__module__": "vllm.models.glm5next",
                                                      "modules": lambda self: iter(layers)})
config = types.SimpleNamespace(additional_config=None, model_config=types.SimpleNamespace(
    hf_config=types.SimpleNamespace(architectures=["Glm5NextForConditionalGeneration"]), dtype=torch.bfloat16,
    model="/ckpt"), cache_config=types.SimpleNamespace(cache_dtype="auto"))
worker = types.SimpleNamespace(vllm_config=config, get_model=lambda: Model())
torch.distributed.get_rank = lambda: 3
torch.distributed.get_process_group_ranks = lambda group: list(range(8))
torch.cuda.current_device = lambda: 0
torch.cuda.get_device_properties = lambda device: types.SimpleNamespace(uuid="GPU-3")
sys.modules["vllm.distributed"] = types.SimpleNamespace(get_tp_group=lambda: types.SimpleNamespace(ranks=list(range(8))))
observer.loaded_model(lambda w, *a, **k: None, worker)
observer.slept(lambda w, *a, **k: None, worker)
print(json.dumps(sorted(m for m in sys.modules if m.split(".")[0] == "isoexec")))
'''


def test_observer_reads_a_native_engine_without_importing_isoexec(tmp_path):
    import os
    import subprocess
    import sys

    observer = Path(__file__).resolve().parents[4] / "examples" / "skyrl" / "glm53_flash_observer"
    env = dict(os.environ, PYTHONPATH=str(observer), GLM_VLLM_EVENTS=str(tmp_path), VLLM_ISOEXEC_REGISTERED="0",
               CUDA_VISIBLE_DEVICES="")
    done = subprocess.run([sys.executable, "-c", NATIVE_WORKER], env=env, capture_output=True, text=True,
                          timeout=300, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[-1]) == []
    events = [json.loads(line) for f in tmp_path.glob("*.jsonl") for line in f.read_text().splitlines()]
    loaded, modules = (next(e for e in events if e["event"] == name) for name in ("loaded_model", "engine_modules"))
    assert (loaded["model"], loaded["package"], loaded["expert_providers"]) == (
        "vllm.models.glm5next.Glm5NextForConditionalGeneration", None,
        {"vllm.model_executor.layers.fused_moe.FusedMoE": 2})
    assert (loaded["layers"], loaded["routed"], loaded["ep_members"], loaded["rank"]) == ([0, 1, 2], [1, 2],
                                                                                          list(range(8)), 3)
    assert loaded["isoexec_engine"] is False and loaded["isoexec_modules"] == 0 and modules["isoexec_modules"] == 0


OBSERVED_TRAINER = r'''
import json, os, sys, tempfile
import ray
from ray import cloudpickle


def entrypoint_logging():
    # As skyrl_entrypoint: the audit file, then the trainer's logging setup (Loguru's enqueue=True stderr sink).
    from skyrl.train.utils import utils
    if hasattr(utils, "add_rollout_audit_log"):
        utils.add_rollout_audit_log(os.path.join(tempfile.mkdtemp(), "coordinator.log"))
    utils.configure_ray_worker_logging()


def worker_classes():
    from skyrl.backends.skyrl_train.workers.megatron.megatron_worker import PolicyWorker as native
    from isoexec.integrations.skyrl.workers import PolicyWorker as isoexec
    return dict(native=native, isoexec=isoexec)


def export_all():
    for cls in worker_classes().values():
        cloudpickle.dumps(cls.__ray_metadata__.modified_class)         # Ray's export_actor_class


@ray.remote(num_cpus=0)
def entrypoint():
    entrypoint_logging()
    export_all()
    from skyrl.backends.skyrl_train.workers.megatron import megatron_worker
    found = dict(entrypoint_patched=hasattr(megatron_worker.MegatronPolicyWorkerBase, "_glm_observed_init_model"))
    for arm, cls in worker_classes().items():
        class Probe(cls.__ray_metadata__.modified_class.__mro__[1]):
            def __init__(self):
                pass

            def runs_observer(self):
                # Ray's tracing wrapper holds the init_model it calls in a closure cell.
                from skyrl.backends.skyrl_train.workers.megatron import megatron_worker as mw
                held = [c.cell_contents for c in type(self).init_model.__closure__ if callable(c.cell_contents)]
                base = mw.MegatronPolicyWorkerBase
                observed = base.__dict__.get("_glm_observed_init_model") not in (None, base.init_model)
                return [observed, "observer" if held[0] is base.init_model else held[0].__qualname__]
        found[arm] = ray.get(ray.remote(num_cpus=0)(Probe).remote().runs_observer.remote())
    return found


entrypoint_logging()
export_all()
if sys.argv[1] == "ray":
    ray.init(num_cpus=2, num_gpus=0, include_dashboard=False, _temp_dir=sys.argv[2], runtime_env=dict(
        env_vars={k: os.environ[k] for k in ("PYTHONPATH", "GLM_VLLM_EVENTS", "CUDA_VISIBLE_DEVICES")}))
    print(json.dumps(ray.get(entrypoint.remote())))
    ray.shutdown()
'''


@pytest.mark.parametrize("ray_cluster", [False, True], ids=["export", "actors"])
def test_observed_trainer_classes_export_and_their_actors_run_the_hook(tmp_path, ray_cluster):
    """The observer must not make SkyRL's worker class unpicklable (native arm), and the trainer actors of both
    arms must run its init_model hook."""
    import os
    import subprocess
    import sys
    import tempfile

    pytest.importorskip("skyrl.train.utils.utils")
    root = Path(__file__).resolve().parents[4]
    observer = root / "examples" / "skyrl" / "glm53_flash_observer"
    events = tmp_path / "events"
    events.mkdir()
    # The private Ray instance must not take a managed node's settings (Anyscale: RAY_OVERRIDE_RESOURCES replaces
    # num_gpus=0 with the node's GPUs).
    ambient = {name: value for name, value in os.environ.items() if not name.startswith("RAY_")}
    env = dict(ambient, GLM_VLLM_EVENTS=str(events), CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join([str(observer), str(root), os.environ.get("PYTHONPATH", "")]))
    ray_tmp = tempfile.mkdtemp(prefix="rt", dir="/tmp")          # Ray's socket paths must stay short
    try:
        done = subprocess.run([sys.executable, "-c", OBSERVED_TRAINER, "ray" if ray_cluster else "export", ray_tmp],
                              env=env, capture_output=True, text=True, timeout=600, cwd=tmp_path)
    finally:
        import shutil
        shutil.rmtree(ray_tmp, ignore_errors=True)
    assert done.returncode == 0, done.stderr[-3000:]
    if ray_cluster:
        # The native actor calls the observer's wrapper directly; IsoExec's init_model reaches it through super().
        assert json.loads(done.stdout.splitlines()[-1]) == dict(
            entrypoint_patched=False, native=[True, "observer"], isoexec=[True, "IsoExecPolicyWorker.init_model"])


def test_packed_rows_must_fit_the_trainer_declaration(record):
    deployment = Path(__file__).resolve().parents[1] / "deploy" / "node4x8_gsm8k_bf16.json"
    declared = json.loads(deployment.read_text())
    bf16 = dict(train_batch_size=128, samples_per_prompt=4, max_tokens_per_microbatch=1536)
    assert record.packed_row_problems(declared, deployment.name, bf16) == []      # 1536 + 64 x 3 = 1728
    found = record.packed_row_problems(dict(declared, trainer_max_tokens=1727), deployment.name, bf16)
    assert found == [f"{deployment.name}: trainer_max_tokens 1727 < 1728 rows (token budget 1536 + 64 packed "
                     f"sequences x 3 alignment rows)"]
