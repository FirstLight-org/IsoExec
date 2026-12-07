"""The multi-node comparison's gate rigor on CPU (``examples/skyrl/v41_flash_run_record.py`` launch / watch / cluster,
``examples/skyrl/v41_3arm/gate.py`` and ``config_diff.py`` on a launch.json that names a declaration): what the arm
must build, every node's processes, per-node venv, checkpoint and host-RAM checks, and the cross-arm classes."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "examples/skyrl/v41_3arm"
DEPLOY = ROOT / "isoexec/models/deepseek_v4_1_flash/deploy"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rec = load("v41_flash_run_record", ROOT / "examples/skyrl/v41_flash_run_record.py")
sys.path.insert(0, str(HARNESS))
gate = load("gate", HARNESS / "gate.py")
config_diff = load("config_diff", HARNESS / "config_diff.py")

MC = "trainer.policy.megatron_config"
TK = f"{MC}.transformer_config_kwargs"


def launch(tmp_path, arm="native", precision="bf16", name="native", overrides=("trainer.seed=42",),
           declaration="node3x8_gsm8k_lowbit.json"):
    run, ckpt = tmp_path / name, tmp_path / "ckpt"
    run.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(exist_ok=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": {}}))
    assert rec.main(["launch", "--run", str(run), "--arm", arm, "--native-precision", precision, "--profile",
                     "lowbit", "--deployment", str(DEPLOY / declaration), "--checkpoint", str(ckpt),
                     "--checkpoint-manifest", str(manifest), "--root", str(ROOT), "--skyrl", str(tmp_path),
                     "--steps", "10", "--engine-util", "0.8", "--", *overrides]) == 0
    return run, json.loads((run / "launch.json").read_text())


@pytest.mark.parametrize("arm, precision, name", [("native", "bf16", "native-bf16"),
                                                  ("native", "fake_quant", "native-fq"),
                                                  ("isoexec", "bf16", "isoexec")])
def test_launch_names_the_arm_and_the_declarations_shape(tmp_path, arm, precision, name):
    _, got = launch(tmp_path, arm, precision, overrides=(f"{TK}.sequence_parallel=true",))
    assert got["arm"] == name and got["final"] and got["nodes"] == 3
    assert (got["engines"], got["engine_tp"]) == (3, 8)
    assert got["trainer"] == dict(tp=4, dp=6, ep=24, etp=1, pp=1, cp=1)
    assert got["engine"]["max_num_seqs"] == 128 and got["engine"]["gpu_memory_utilization"] == 0.8
    assert got["overrides"] == [f"{TK}.sequence_parallel=true"] and got["run_id"].count(name) == 1
    assert gate.trainer_ranks(got) == 24 and gate.engine_count(got) == (3, 8)


def test_gate_wants_the_arms_resolved_settings(tmp_path):
    run, got = launch(tmp_path)
    cfg = {"trainer": {"gradient_checkpointing": False, "remove_microbatch_padding": False,
                       "policy": {"optimizer_config": {"lr": 1e-6, "max_grad_norm": 1.0},
                                  "megatron_config": {"freeze_dsa_indexer": False, "transformer_config_kwargs": {
                                      "sequence_parallel": True, "mlp_chunks_for_training": 64,
                                      "gradient_accumulation_fusion": True}}}}}
    (run / "resolved-config.json").write_text(json.dumps(cfg))
    g = gate.Gate(gate.Evidence(run, got), got, lambda line: None)
    want = g.want()
    assert (want["ranks"], want["sequence_parallel"], want["recompute"], want["mlp_chunks"]) == (24, True, False, 64)
    assert (want["native_gaf"], want["remove_microbatch_padding"], want["indexer_frozen"]) == (True, False, False)
    assert want["engine"]["max_model_len"] == 2048 and want["manifest"] == got["checkpoint_manifest"]
    # the four-card harness's launch.json (no declaration): the SPEC's settings
    four = gate.Gate(gate.Evidence(run, {"arm": "native-bf16"}), {"arm": "native-bf16"}, lambda line: None).want()
    assert (four["ranks"], four["mlp_chunks"], four["remove_microbatch_padding"]) == (4, 64, True)


def proc(pid, **env):
    return dict(pid=pid, exe=sys.executable, cmd="ray::worker", env=dict(V41_3ARM_RUN_ID="r", **env), maps=[])


def test_gate_reads_every_nodes_processes(tmp_path):
    run, got = launch(tmp_path)
    results = {}
    for host, procs in (("h1", [proc(10)]), ("h2", [proc(10, ISOEXEC_PREBUILT_DIR="/p")])):
        (run / "nodes" / host).mkdir(parents=True)
        (run / "nodes" / host / "procs.json").write_text(json.dumps(procs))
    g = gate.Gate(gate.Evidence(run, got), got, lambda line: None)
    g.proc_checks()
    results = g.results
    assert results["procs.nodes"]["status"] == "FAIL"            # 2 of the declaration's 3 nodes seen
    assert results["procs.environment_and_maps"]["status"] == "FAIL"
    assert "h2:10" in json.dumps(results["procs.environment_and_maps"]["observed"])


def test_node_watch_hands_the_head_new_probe_records_and_the_arms_processes(tmp_path, monkeypatch):
    monkeypatch.setattr(rec, "run", lambda cmd, **kw: "")         # no nvidia-smi: no GPU is read here
    node_run, head_run = tmp_path / "node", tmp_path / "head"
    (node_run / "probe").mkdir(parents=True)
    (node_run / "probe" / "h-1-001-trainer_built.json").write_text("{}")
    child = subprocess.Popen(["sleep", "30"], env=dict(os.environ, V41_3ARM_RUN_ID="run-7"))
    try:
        time.sleep(0.2)
        watch = rec.NodeWatch(str(node_run), "run-7", 0.01)
        first = watch.poll()
        assert list(first["probe"]) == ["h-1-001-trainer_built.json"]
        assert [p["pid"] for p in first["procs"]] == [child.pid]
        assert first["procs"][0]["env"]["V41_3ARM_RUN_ID"] == "run-7"
        rec.keep(head_run, first)
        last = watch.close()
        assert last["probe"] == {}                                 # each record once
        rec.keep(head_run, last)
    finally:
        child.kill()
    host = first["host"]
    assert (head_run / "probe" / "h-1-001-trainer_built.json").read_text() == "{}"
    assert len((head_run / "memory" / f"{host}.jsonl").read_text().splitlines()) == 2
    assert json.loads((head_run / "nodes" / host / "procs.json").read_text())[0]["pid"] == child.pid


def node(host, **extra):
    base = dict(host=host, gpus=[dict(index=str(i), name="NVIDIA B200", driver_version="580",
                                      clock_slowdown_reasons="0x0") for i in range(8)],
                gpu_processes=[], environment={"TPU_VISIBLE_CHIPS": ""}, packages={}, python="3.12", prefix="/rt",
                sources={"isoexec": {}, "skyrl": {}}, nvcc=["13.0"],
                storage=dict(writable=True, free_gib=3000.0, path="/nvme"), run_root_writable=True, data_sha256={},
                checkpoint=dict(config=True, shards=48), wandb_reachable=None, limits={}, infiniband={},
                memory=dict(MemAvailable=1900.0), dev_shm_free_gib=1000.0, vllm_plugin_load=dict(isoexec_modules=[]),
                isoexec_in_task=[], vfio_groups=["47"],
                venv_record=dict(summary=dict(files=10, modified=0, missing=0), problems=[]),
                checkpoint_verified=dict(problems=[]), host_ram=dict(min_available_gib=1900.0, big_processes=[]))
    base.update(extra)
    return base


def test_cluster_checks_every_nodes_venv_checkpoint_tpu_and_host_ram():
    nodes = [node(f"n{i}") for i in range(3)]
    assert rec.cluster_problems(nodes, nodes[0], arm="isoexec", gpus_per_node=8, node_count=3, ep=24,
                                launcher_env={}) == []
    nodes[1] = node("n1", environment={}, venv_record=dict(summary=dict(files=11, modified=1, missing=0),
                                                           problems=["torch: 1 modified"]),
                    checkpoint_verified=dict(problems=["checkpoint file a differs from the manifest (sha256)"]))
    nodes[2] = node("n2", environment={"TPU_VISIBLE_CHIPS": "", "SKYRL_DSV41_FAKE_QUANT": "vllm_sm100"},
                    host_ram=dict(min_available_gib=500.0, big_processes=[dict(pid=1, rss_gib=700.0)]))
    found = "\n".join(rec.cluster_problems(nodes, nodes[0], arm="isoexec", gpus_per_node=8, node_count=3, ep=24,
                                           launcher_env={}))
    for text in ("n1: /dev/vfio groups", "n1: venv RECORD: torch", "n1: installed files", "n1: checkpoint file a",
                 "n2: the Ray daemon's environment sets SKYRL_DSV41_FAKE_QUANT", "n2: processes hold 600 GiB",
                 "n2: 500 GiB of host memory"):
        assert text in found, text


def test_checkpoint_hashes_against_the_manifest_with_a_cache(tmp_path):
    model, adam = tmp_path / "model", tmp_path / "adam"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "a.safetensors").write_bytes(b"x" * 100)
    manifest = {p.name: [p.stat().st_size, rec.sha256_file(p)] for p in model.iterdir()}
    first = rec.checkpoint_hashes(str(model), manifest, str(adam))
    assert first["problems"] == [] and first["hashed"] == 2
    again = rec.checkpoint_hashes(str(model), manifest, str(adam))
    assert again["problems"] == [] and (again["hashed"], again["cached"]) == (0, 2)
    (model / "a.safetensors").write_bytes(b"y" * 100)              # same size, new bytes: read again
    assert rec.checkpoint_hashes(str(model), manifest, str(adam))["problems"] == [
        "checkpoint file a.safetensors differs from the manifest (sha256)"]


def tk(**kwargs):
    return {"policy": {"megatron_config": {"transformer_config_kwargs": dict(sequence_parallel=True, **kwargs)}}}


def write_pair(tmp_path, declaration, native, iso, response=None):
    """Both multi-node arms of ``declaration``, launched as run_v41_flash.sh does (the declaration's overrides, the
    workload it fixes, each arm's scratch paths and IsoExec's own setting), with the given resolved configurations."""
    from isoexec.models.deepseek_v4_1_flash import deployment as D

    dep = D.load(DEPLOY / declaration)
    work = D.workload(dep)
    for name, arm, cfg in (("native", "native", native), ("isoexec", "isoexec", iso)):
        own = ("isoexec.trainer_capture_max_tokens=1728",) if arm == "isoexec" else ()
        cfg["trainer"]["extra_runtime_env_vars"] = {"SKYRL_FROZEN_OFFLOAD_DIR": f"/adam/{name}/frozen"}
        cfg["trainer"]["max_tokens_per_microbatch"] = work["max_tokens_per_microbatch"]
        cfg["generator"] = {"sampling_params": {"max_generate_length": (response or {}).get(
            name, work["max_generate_length"])}}
        run, _ = launch(tmp_path, arm, "bf16", name=name, declaration=declaration, overrides=(
            *D.skyrl_overrides(dep), f"trainer.max_tokens_per_microbatch={work['max_tokens_per_microbatch']}",
            f"generator.sampling_params.max_generate_length={work['max_generate_length']}",
            f"{MC}.optimizer_offload_to_disk.dir=/adam/{name}", *own))
        (run / "resolved-config.json").write_text(json.dumps(cfg))
        manifest = json.loads((run / "launch.json").read_text())["checkpoint_manifest"]
        (run / "inputs.json").write_text(json.dumps({"checkpoint": {"manifest_sha256": manifest}, "code": {},
                                                     "runtime": {}}))


def diff_rows(tmp_path, monkeypatch, verdict):
    monkeypatch.setattr(sys, "argv", ["config_diff.py", str(tmp_path), "--arms", "native,isoexec"])
    assert config_diff.main() == (0 if verdict == "PASS" else 1)
    result = json.loads((tmp_path / "config-diff.json").read_text())
    assert result["arms"] == ["native-bf16", "isoexec"] and result["verdict"] == verdict
    return {r["key"]: r["classes"] for r in result["differences"]}


@pytest.mark.parametrize("native_tk, iso_extra, verdict, cls", [
    ({}, {}, "PASS", {}),
    ({}, {"fused_lm_head_logprob": True}, "FAIL", {"cfg.trainer.fused_lm_head_logprob": "d"}),
    # one MLP chunk in both arms (the declaration's override): any other count is class c
    ({"mlp_chunks_for_training": 64}, {}, "FAIL",
     {"cfg.trainer.policy.megatron_config.transformer_config_kwargs.mlp_chunks_for_training": "c"}),
])
def test_config_diff_classes_the_multinode_pair(tmp_path, monkeypatch, native_tk, iso_extra, verdict, cls):
    """Each arm is named by its launch.json. Recomputation (IsoExec full, native none until the static-memory work
    lands) is class b with the comparison's written reason, as is IsoExec's own launch setting; each arm's scratch
    paths are volatile; a declared setting that differs is c; anything else unexplained is d."""
    native = {"trainer": {"gradient_checkpointing": False, **tk(**{"mlp_chunks_for_training": 1, **native_tk})}}
    iso = {"trainer": {"gradient_checkpointing": True, **tk(mlp_chunks_for_training=1), **iso_extra}}
    write_pair(tmp_path, "node3x8_gsm8k_lowbit.json", native, iso)
    rows = {k: c["native-bf16 vs isoexec"] for k, c in diff_rows(tmp_path, monkeypatch, verdict).items()
            if "native-bf16 vs isoexec" in c}
    recompute = rows["cfg.trainer.gradient_checkpointing"]
    assert recompute["cls"] == "b" and "the target is none in both" in recompute["reason"]
    assert rows["launch.overrides.isoexec.trainer_capture_max_tokens"]["cls"] == "b"
    assert rows[f"launch.overrides.{MC}.optimizer_offload_to_disk.dir"]["cls"] == "volatile"
    assert rows["cfg.trainer.extra_runtime_env_vars.SKYRL_FROZEN_OFFLOAD_DIR"]["cls"] == "volatile"
    for key, want in cls.items():
        assert rows[key]["cls"] == want, (key, rows[key])


@pytest.mark.parametrize("declaration", ["node3x8_gsm8k_lowbit_reduced.json",
                                         "node3x8_gsm8k_lowbit_reduced_fallback.json"])
@pytest.mark.parametrize("iso_gc, response, verdict", [(False, None, "PASS"), (True, None, "FAIL"),
                                                       (False, {"isoexec": 1024}, "FAIL")])
def test_config_diff_labels_the_reduced_workload(tmp_path, monkeypatch, declaration, iso_gc, response, verdict):
    """The reduced declarations: the workload's deviation from the recipe is class b with the declaration's label
    and reason in every arm; both arms are launched without recomputation and packed, so a recomputing arm is c (not
    the recipe's written reason), and an arm off the declared workload is c."""
    packed = {"gradient_checkpointing": False, "remove_microbatch_padding": True, **tk(mlp_chunks_for_training=1)}
    iso = {"trainer": dict(packed, gradient_checkpointing=iso_gc)}
    write_pair(tmp_path, declaration, {"trainer": dict(packed)}, iso, response)
    rows = diff_rows(tmp_path, monkeypatch, verdict)
    budget = next(v for k, v in rows.items() if k.startswith("cfg.trainer.max_tokens_per_microbatch (recipe 1536)"))
    assert {c["cls"] for c in budget.values()} == {"b"}
    assert all("labelled workload 'reduced" in c["reason"] for c in budget.values())
    if iso_gc:
        assert rows["cfg.trainer.gradient_checkpointing"]["native-bf16 vs isoexec"]["cls"] == "c"
    if response:
        length = next(v for k, v in rows.items() if k.startswith("cfg.generator.sampling_params.max_generate_length ("))
        assert length["isoexec workload"]["cls"] == "c" and length["native-bf16 workload"]["cls"] == "b"
