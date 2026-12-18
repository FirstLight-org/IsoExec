"""CPU tests of the V4.1 multi-node comparison's record checks and report, on a synthetic two-arm RUN_ROOT."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "isoexec/models/deepseek_v4_1_flash/deploy"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rec = load("v41_flash_run_record", "examples/skyrl/v41_flash_run_record.py")
rep = load("report_v41_flash_gsm8k", "examples/skyrl/report_v41_flash_gsm8k.py")
SETTINGS = {"seed": 42, "steps": 5, "max_prompt_length": 512, "train_batch_size": 96, "samples_per_prompt": 4,
            "max_generate_length": 1024, "max_tokens_per_microbatch": 1536, "engine_gpu_memory_utilization": 0.8,
            "workload": "recipe"}


def declared(name="node4x8_gsm8k_lowbit.json"):
    return json.loads((DEPLOY / name).read_text())


def test_trainer_rows_cover_the_budget_and_the_longest_sequence():
    assert rec.packed_row_problems(declared(), "4x8", SETTINGS) == []
    assert rec.packed_row_problems(declared("node3x8_gsm8k_lowbit.json"), "3x8", SETTINGS) == []
    reduced = dict(SETTINGS, max_generate_length=512, max_tokens_per_microbatch=1024)
    assert rec.packed_row_problems(declared("node3x8_gsm8k_lowbit_reduced.json"), "r", reduced) == []
    fallback = dict(SETTINGS, max_generate_length=384, max_tokens_per_microbatch=768)
    assert rec.packed_row_problems(declared("node3x8_gsm8k_lowbit_reduced_fallback.json"), "f", fallback) == []
    assert rec.packed_row_problems(declared("node3x8_gsm8k_lowbit_reduced_fallback.json"), "f", reduced) != []
    short = dict(declared(), trainer_max_tokens=1024)
    assert rec.packed_row_problems(short, "4x8", SETTINGS)
    assert rec.packed_row_problems(declared(), "4x8", dict(SETTINGS, max_generate_length=2048))


def node(host, available=1900.0, shm_free=1000.0):
    return dict(host=host, gpus=[dict(index=str(i), name="NVIDIA B200", driver_version="580",
                                      clock_slowdown_reasons="0x0") for i in range(8)],
                gpu_processes=[], environment={}, packages={}, python="3.12", prefix="/rt",
                sources={"isoexec": {}, "skyrl": {}}, nvcc=["13.0"], storage=dict(writable=True, free_gib=3000.0,
                                                                                    path="/nvme"),
                run_root_writable=True, data_sha256={}, checkpoint=dict(config=True, shards=48),
                wandb_reachable=None, limits={}, infiniband={}, memory=dict(MemAvailable=available),
                dev_shm_free_gib=shm_free, vllm_plugin_load=dict(isoexec_modules=[]), isoexec_in_task=[])


def test_cluster_checks_host_memory_shm_and_disk():
    nodes = [node(f"n{i}") for i in range(4)]
    assert rec.cluster_problems(nodes, nodes[0], arm="isoexec", gpus_per_node=8, node_count=4, ep=32,
                                launcher_env={}) == []
    nodes[1] = node("n1", available=500.0, shm_free=300.0)
    nodes[2]["storage"]["free_gib"] = 1600.0
    found = rec.cluster_problems(nodes, nodes[0], arm="isoexec", gpus_per_node=8, node_count=4, ep=32,
                                 launcher_env={})
    assert any("n1: 500 GiB of host memory" in p for p in found)
    assert any("n1: /dev/shm has 300 GiB free" in p for p in found)
    assert any("n2: optimizer storage" in p for p in found)
    # native keeps its Engram copies in pinned memory, not /dev/shm; 1600 GiB holds its Adam files at EP32
    assert not any("/dev/shm" in p or "optimizer" in p for p in rec.cluster_problems(
        [node("n0", shm_free=0.0)] + [node(f"n{i}") for i in range(1, 4)], node("n0"), arm="native",
        gpus_per_node=8, node_count=4, ep=32, launcher_env={}))


def test_meminfo_reads_the_host():
    assert rec.meminfo()["MemTotal"] > 0


# ---------------------------------------------------------------------------------------------------- SkyRL's commit


def git(root, *args):
    env = dict({k: v for k, v in os.environ.items() if not k.startswith("GIT_")}, GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CONFIG_NOSYSTEM="1")
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args], env=env,
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def skyrl(tmp_path):
    """A SkyRL stand-in: ``base``, then on one branch the original commit, on another its rewrite, each with a later
    commit on top; ``check(root)`` is the launcher's check of the checkout at ``root``."""
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-q")

    def commit(name):
        git(origin, "commit", "-q", "--allow-empty", "-m", name)
        return git(origin, "rev-parse", "HEAD")

    at = {"base": commit("base")}
    for side in ("original", "rewrite"):
        git(origin, "checkout", "-q", "-b", side, at["base"])
        at[side], at[side + "-later"] = commit(side), commit(side + " later")
    commits = {at["rewrite"]: "the branch", at["original"]: "the tag"}

    def check(root):
        head = rec.run(["git", "-C", str(root), "rev-parse", "HEAD"])
        return rec.native_thd_problems(dict(root=str(root), commit=head), commits)

    return origin, at, check


def named(at, problems):
    assert len(problems) == 1
    return all(at[side][:8] in problems[0] for side in ("original", "rewrite"))


@pytest.mark.parametrize("where", ["original", "original-later", "rewrite", "rewrite-later"])
def test_packed_native_accepts_the_commit_and_its_rewrite(skyrl, where):
    origin, at, check = skyrl
    git(origin, "checkout", "-q", "--detach", at[where])
    assert check(origin) == []


def test_packed_native_refuses_a_checkout_with_neither_commit(skyrl, tmp_path):
    origin, at, check = skyrl
    git(origin, "checkout", "-q", "-b", "other", at["base"])
    found = check(origin)                                   # the clone holds both commits, HEAD has neither
    assert named(at, found) and f"{at['base']} has neither" in found[0] and "shallow" not in found[0]
    git(tmp_path, "clone", "-q", "--single-branch", "--branch", "other", f"file://{origin}", "other")
    found = check(tmp_path / "other")                       # the clone does not know either commit
    assert named(at, found) and f"{at['base']} has neither" in found[0] and "shallow" not in found[0]


@pytest.mark.parametrize("branch", ["original", "rewrite"])
def test_packed_native_names_a_shallow_clone(skyrl, tmp_path, branch):
    origin, at, check = skyrl
    git(tmp_path, "clone", "-q", "--depth", "1", "--branch", branch, f"file://{origin}", "shallow")
    found = check(tmp_path / "shallow")
    assert named(at, found) and "shallow clone" in found[0] and "fetch --unshallow" in found[0]
    git(tmp_path / "shallow", "fetch", "-q", "--unshallow")  # the remedy the refusal gives
    assert check(tmp_path / "shallow") == []
    git(tmp_path, "clone", "-q", "--depth", "2", "--branch", branch, f"file://{origin}", "deeper")
    assert check(tmp_path / "deeper") == []                 # shallow, but its history reaches the commit


def test_packed_native_refuses_a_checkout_without_a_head(skyrl, tmp_path):
    _, _, check = skyrl
    git(tmp_path, "init", "-q", "empty")
    found = check(tmp_path / "empty")
    assert len(found) == 1 and "cannot read the HEAD" in found[0]


def test_validate_only_checks_natives_skyrl_commit(skyrl, tmp_path, monkeypatch, capsys):
    """run_v41_flash.sh native --validate-only runs this on the SkyRL its PYTHONPATH imports."""
    from isoexec.models.deepseek_v4_1_flash import deployment as D

    origin, at, _ = skyrl
    monkeypatch.setattr(D, "NATIVE_THD_SKYRL", {at["rewrite"]: "the branch", at["original"]: "the tag"})
    (origin / "skyrl").mkdir()
    (origin / "skyrl" / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(origin))

    def validate(name):
        return rec.main(["skyrl", "--root", str(ROOT), "--deployment", str(DEPLOY / name)])

    packed, padded = "node3x8_gsm8k_lowbit_reduced_fallback.json", "node3x8_gsm8k_lowbit.json"
    git(origin, "checkout", "-q", "--detach", at["rewrite-later"])
    assert validate(packed) == 0
    git(origin, "checkout", "-q", "--detach", at["base"])
    assert validate(packed) == 1
    err = capsys.readouterr().err
    assert err.startswith("INPUT CHECK FAILED\n") and named(at, [err])
    assert validate(padded) == 0                            # native pads this declaration's microbatches
    (origin / ".git").rename(tmp_path / "moved")
    assert validate(packed) == 1 and "not imported from a git checkout" in capsys.readouterr().err


def test_run06s_records_still_read():
    """A record names SkyRL by its checkout's commit, never by the commits the launcher asks for."""
    for arm in ("native", "isoexec"):
        path = ROOT / "docs/results/v41-lowbit-3x8-reduced-run06" / arm / "inputs.json"
        record = json.loads(path.read_text())
        assert record["problems"] == [] and len(record["code"]["skyrl"]["commit"]) == 40
        assert rep.arm_workload(record) == {k: rep.workload_of(record)[k] for k in rep.arm_workload(record)}


# ---------------------------------------------------------------------------------------------------- report


def step_record(step, iso):
    return {"step": step, "timing/step": 100.0 + step + (5 if iso else 0), "timing/generate": 40.0,
            "timing/fwd_logprobs_values_reward": 10.0, "timing/policy_logprob_forward": 9.0,
            "timing/policy_forward_backward": 30.0, "timing/policy_optim_step": 8.0, "timing/policy_train": 40.0,
            "timing/sync_weights": 5.0, "timing/sync_weights_only_transfer": 4.0,
            "generate/returned_response_tokens": 384 * 200, "generate/returned_response_count": 384,
            "generate/min_num_tokens": 100, "generate/max_num_tokens": 300, "generate/response_length_max": 300,
            "generate/response_length_p50": 200, "generate/response_length_p90": 280,
            "generate/responses_at_length_cap": 0, "generate/responses_stopped_by_length": 0,
            "generate/tokens_per_second": 1920.0, "trainer/policy_train_tokens": 100000,
            "trainer/policy_train_tokens_per_second": 2500.0, "reward/avg_raw_reward": 0.8,
            "policy/rollout_train_logprobs_abs_diff_max": 0.0 if iso else 0.25,
            "policy/rollout_train_logprobs_abs_diff_mean": 0.0 if iso else 0.01,
            "policy/rollout_train_mismatched_tokens": 0 if iso else 70000,
            "policy/rollout_train_audited_tokens": 76800, "policy/grad_norm": 0.5,
            "policy/peak_mem_allocated_gb_max": 150.0}


def write_arm(root, arm, *, log_extra="", capture=1680, fake_quant="test-fake-quant-recipe", settings=None,
              gate="PASS", sp=True, chunks=1, declaration="node4x8_gsm8k_lowbit.json", aligned=False):
    iso = arm == "isoexec"
    path = root / arm
    deployment = declared(declaration)
    workers, world = deployment["engine"]["count"] * deployment["engine"]["tp"], deployment["trainer"]["ep"]
    (path / "logs").mkdir(parents=True)
    records = [step_record(s, iso) for s in range(1, 6)]
    (path / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (path / "rc.txt").write_text("0\n")
    audit = "".join(f"Rollout audit step {r['step']}: {r['policy/rollout_train_mismatched_tokens']} of 76800 differ; "
                    f"mean={r['policy/rollout_train_logprobs_abs_diff_mean']} "
                    f"max={r['policy/rollout_train_logprobs_abs_diff_max']}\n" for r in records)
    (path / "coordinator.log").write_text(audit)
    timers = "".join(f"2026-12-04 10:0{s}:00.000 | INFO | Started: 'generate'\n"
                     f"2026-12-04 10:0{s}:40.000 | INFO | Finished: 'generate', time cost: 40.00s\n" for s in range(5))
    patch = "INFO Installed DeepSeek-V4/V4.1 weight-sync reload patch (vllm#64357 finalize)\n"  # the driver, either arm
    (path / "skyrl.log").write_text(timers + patch + log_extra)
    if not iso:   # one line per engine worker: engines x TP8, a node each
        (path / "logs" / "infra-1.log").write_text("".join(
            f"(RayWorkerProc pid={100 + w % 8}, ip=10.0.0.{w // 8}) INFO {patch}" for w in range(workers)))
    inputs = dict(profile="lowbit", settings=settings or SETTINGS, deployment=deployment, data_sha256={"train.parquet": "d"},
                  launcher_sha256="l", entry_sha256="e", deployment_sha256="ds", model_index_sha256="i",
                  model_config_sha256="c", program_sha256="p", checkpoint={"manifest_sha256": "m"},
                  code={"isoexec": {"commit": "a" * 40}, "skyrl": {"commit": "b" * 40}},
                  runtime={"packages": {}, "torch": "2.14"}, problems=[])
    (path / "inputs.json").write_text(json.dumps(inputs))
    (path / "cluster.json").write_text(json.dumps({"nodes": [{"host": f"n{i}"} for i in range(4)], "problems": []}))
    env = {"OMP_NUM_THREADS": "8"}
    if iso:
        env["ISOEXEC_RUN_RECEIPTS"] = f"/runs/{arm}/receipts"
    elif fake_quant is not None:
        env["SKYRL_DSV41_FAKE_QUANT"] = fake_quant
    sp = {"policy": {"megatron_config": {"transformer_config_kwargs": {"sequence_parallel": sp,
                                                                       "mlp_chunks_for_training": chunks}}}}
    config = {"trainer": {"run_name": f"group-{arm}", "ckpt_path": f"/runs/{arm}/checkpoints",
                          "gradient_checkpointing": iso and not aligned, "remove_microbatch_padding": iso or aligned,
                          "max_tokens_per_microbatch": (settings or SETTINGS)["max_tokens_per_microbatch"],
                          "extra_runtime_env_vars": env, **sp},
              "isoexec": {"model_package": "isoexec.models.deepseek_v4_1_flash",
                          "trainer_capture_max_tokens": capture} if iso else None}
    (path / "resolved-config.json").write_text(json.dumps(config))
    if gate:
        (path / "gate.json").write_text(json.dumps({"verdict": gate}))
    (root / "config-diff.json").write_text(json.dumps({"verdict": "PASS"}))
    if iso:
        (path / "receipts").mkdir()
        for r in range(world):
            (path / "receipts" / f"trainer-ep-grad-sum-rank{r:05d}.json").write_text(
                json.dumps({"ep_grad_sum": "per_step", "reason": "fp32 main grads", "sums_per_step": 40}))
    (path / "memory").mkdir()
    t0 = rep.dt.datetime.strptime("2026-12-04 10:00:00.000", "%Y-%m-%d %H:%M:%S.%f").timestamp()
    for host in ("n0", "n1"):
        rows = [dict(t=t0 + dt, MemTotal=2015.5, MemAvailable=1300.0 - dt, Shmem=380.0, Cached=100.0,
                     gpu_used_mib=[100000 + dt] * 8) for dt in (10, 50, 70)]
        (path / "memory" / f"{host}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def comparison(tmp_path):
    write_arm(tmp_path, "native")
    write_arm(tmp_path, "isoexec")
    return tmp_path


def test_report_reads_both_arms(comparison):
    result = rep.compare(comparison)
    errors = {k: result[k].get("error") for k in ("native", "isoexec")}
    assert result["valid_measurement"] and result["accepted"], errors
    iso, native = result["isoexec"], result["native"]
    assert iso["log_evidence"]["counts"]["refusals"] == 0
    assert native["log_evidence"]["reload_patched_engine_workers"] == 32
    assert iso["ep_gradient_sum"]["mode"] == "per_step" and iso["ep_gradient_sum"]["ranks"] == 32
    assert [r["differing_tokens"] for r in iso["paper_table"]] == [0] * 5
    assert result["iso_over_native_time_steps_2_on"] == pytest.approx(sum(105.0 + s for s in range(2, 6))
                                                                       / sum(100.0 + s for s in range(2, 6)))
    memory = iso["memory"]["n0"]
    assert memory["whole_arm"]["host_used_gib"] == pytest.approx(2015.5 - 1230.0)
    assert memory["phases"]["generate"]["samples"] == 2 and memory["whole_arm"]["gpu_used_mib"] == [100070] * 8
    assert all(d["justification"] for d in result["config_differences"])


@pytest.mark.parametrize("arm, line", [("isoexec", "RuntimeError: WEIGHTS_DISCARDED: layer 3\n"),
                                       ("isoexec", "ISOEXEC_DG_JIT_SEALED: kernel sm100_fp8\n"),
                                       ("native", "[ISOEXEC-EP-SUM] mode=per_step\n"),
                                       ("native", "INFO Running FlashInfer autotune with 1 dummy runs\n")])
def test_report_refuses_a_flagged_log(tmp_path, arm, line):
    for name in ("native", "isoexec"):
        write_arm(tmp_path, name, log_extra=line if name == arm else "")
    result = rep.compare(tmp_path)
    assert not result[arm]["complete_steps"] and not result["accepted"]


@pytest.mark.parametrize("workers", [0, 31])
def test_report_refuses_a_native_engine_without_skyrls_reload_patch(comparison, workers):
    """The driver's own line does not count: every engine worker must have installed the patch."""
    log = comparison / "native" / "logs" / "infra-1.log"
    log.write_text("".join(log.read_text().splitlines(keepends=True)[:workers]))
    result = rep.compare(comparison)
    assert result["native"]["log_evidence"]["reload_patched_engine_workers"] == workers and not result["accepted"]


@pytest.mark.parametrize("capture", [None, 1536, 6144])
def test_report_refuses_an_isoexec_capture_bound_other_than_the_declared_rows(tmp_path, capture):
    """The capture bound must be the declaration's trainer_max_tokens (budget plus TP - 1 rows per sequence)."""
    write_arm(tmp_path, "native")
    write_arm(tmp_path, "isoexec", capture=capture)
    result = rep.compare(tmp_path)
    assert not result["isoexec"]["complete_steps"] and not result["accepted"]


def test_report_refuses_a_native_arm_without_its_fake_quant_recipe(tmp_path):
    """Native's fake-quant recipe (SKYRL_DSV41_FAKE_QUANT) must reach its workers."""
    write_arm(tmp_path, "native", fake_quant=None)
    write_arm(tmp_path, "isoexec")
    result = rep.compare(tmp_path)
    assert not result["native"]["complete_steps"] and not result["accepted"]


@pytest.mark.parametrize("fake_quant, accepted", [(None, True), ("test-fake-quant-recipe", False)])
def test_a_bf16_native_variant_runs_without_fake_quant_and_is_labelled(tmp_path, fake_quant, accepted):
    """V41_NATIVE_PRECISION=bf16, recorded in both arms' settings: native must not carry the fake-quant recipe."""
    settings = {**SETTINGS, "native_precision": "bf16"}
    write_arm(tmp_path, "native", fake_quant=fake_quant, settings=settings)
    write_arm(tmp_path, "isoexec", settings=settings)
    result = rep.compare(tmp_path)
    assert result["native"]["native_precision"] == "bf16"
    assert result["native"]["complete_steps"] is accepted


def test_fake_quant_difference_is_justified_and_sequence_parallelism_is_shared(comparison):
    found = {d["key"]: d for d in rep.compare(comparison)["config_differences"]}
    assert "trainer.policy.megatron_config.transformer_config_kwargs.sequence_parallel" not in found
    assert found["trainer.extra_runtime_env_vars.SKYRL_DSV41_FAKE_QUANT"]["justification"]


def test_sequence_parallelism_in_one_arm_only_is_unexplained(tmp_path):
    """Both arms take SP from the declaration, so a difference is unexplained."""
    write_arm(tmp_path, "native")
    write_arm(tmp_path, "isoexec", sp=False)
    result = rep.compare(tmp_path)
    assert not result["input_checks"]["configuration"] and not result["accepted"]


def test_mlp_chunks_differing_is_unexplained_and_recomputation_carries_its_reason(tmp_path):
    """A differing MLP chunk count is unexplained; recomputation differs with its written reason."""
    write_arm(tmp_path, "native", chunks=64)
    write_arm(tmp_path, "isoexec")
    result = rep.compare(tmp_path)
    found = {d["key"]: d for d in result["config_differences"]}
    chunks = "trainer.policy.megatron_config.transformer_config_kwargs.mlp_chunks_for_training"
    assert found[chunks]["native"] == 64 and not found[chunks]["justification"]
    assert "trainer.recompute=false" in found["trainer.gradient_checkpointing"]["justification"]
    assert not result["input_checks"]["configuration"] and not result["accepted"]


REDUCED = dict(SETTINGS, max_generate_length=512, max_tokens_per_microbatch=1024, workload="reduced")


def test_reduced_workload_is_a_labelled_deviation(tmp_path):
    """The reduced 3x8 declaration is accepted and labelled with its deviation from the recipe and its reason."""
    for arm in ("native", "isoexec"):
        write_arm(tmp_path, arm, settings=REDUCED, declaration="node3x8_gsm8k_lowbit_reduced.json", aligned=True,
                  capture=1216)
    result = rep.compare(tmp_path)
    assert result["accepted"] and result["input_checks"]["workload"] and result["config_differences"] == [
        d for d in result["config_differences"] if "gradient_checkpointing" not in d["key"]]
    deviation = result["workload_deviation"]
    assert deviation["label"] == "reduced" and deviation["recipe_vs_declared"] == {
        "max_generate_length": [1024, 512], "max_tokens_per_microbatch": [1536, 1024]}
    assert "without activation recomputation" in deviation["reason"]
    rep.write_tables(result, markdown_path=tmp_path / "table.md")
    assert (tmp_path / "table.md").read_text().startswith("Workload deviation from the recipe (reduced): "
                                                         "max_generate_length 1024 -> 512")


def test_an_arm_off_the_declared_workload_is_refused(tmp_path):
    write_arm(tmp_path, "native", settings=REDUCED, declaration="node3x8_gsm8k_lowbit_reduced.json", aligned=True,
              capture=1216)
    write_arm(tmp_path, "isoexec", declaration="node3x8_gsm8k_lowbit_reduced.json", aligned=True, capture=1216)
    result = rep.compare(tmp_path)
    assert not result["accepted"] and result["input_checks"]["workload"] is False
    assert rep.workload_of(json.loads((tmp_path / "isoexec/inputs.json").read_text()))["max_generate_length"] == 512


@pytest.mark.parametrize("arm, gate", [("native", "FAIL"), ("isoexec", None)])
def test_report_requires_each_arms_live_gate(tmp_path, arm, gate):
    for name in ("native", "isoexec"):
        write_arm(tmp_path, name, gate=gate if name == arm else "PASS")
    result = rep.compare(tmp_path)
    assert not result["input_checks"][f"gate_{arm}"] and not result["accepted"]


def test_report_requires_the_cross_arm_diff(comparison):
    (comparison / "config-diff.json").write_text(json.dumps({"verdict": "FAIL"}))
    result = rep.compare(comparison)
    assert not result["input_checks"]["cross_arm_diff"] and not result["accepted"]


def test_compiled_artifacts_not_the_signature_log(tmp_path):
    """jit_warm's signature log may grow in an unsealed arm; an added or rewritten compiled artifact is a compile."""
    (tmp_path / "prebuilt-before.tsv").write_text("dg-shapes.jsonl\t100\ndeepgemm/a.cubin\t5\n")
    (tmp_path / "prebuilt-after.tsv").write_text("dg-shapes.jsonl\t900\ndeepgemm/a.cubin\t5\n")
    assert rep.prebuilt_compiles(tmp_path)["files_added"] == 0
    (tmp_path / "prebuilt-after.tsv").write_text("dg-shapes.jsonl\t900\ndeepgemm/a.cubin\t7\ntriton/b.so\t1\n")
    assert rep.prebuilt_compiles(tmp_path)["examples"] == ["deepgemm/a.cubin", "triton/b.so"]
