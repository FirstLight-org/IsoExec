"""Four-node reporting with the real fast-path and worker-placement receipt schemas."""
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "examples" / "skyrl"))
    report = importlib.import_module("report_glm53_flash_gsm8k")
    placement = importlib.import_module("glm53_flash_observer.test_runtime_placement_cpu")
    manifest = dict(profile="bf16", model_index_sha256=report.BF16_INDEX, model_config_sha256="cfg",
                    deployment=placement.deployment(), launcher_sha256="sha",
                    settings=dict(steps=5, train_batch_size=2, samples_per_prompt=2, max_generate_length=64),
                    data_sha256={"train.parquet": "train", "validation.parquet": "val"})
    events = [dict(event="cache_lookup", request="req", hit=64),
              dict(event="scheduled_prefill", entries=[["req", 64, 8, 90]]),
              dict(event="scheduled_prefill", entries=[["req", 72, 18, 90]]),
              dict(event="replay", mode="PIECEWISE", requests={"req": 8}, segments=1),
              dict(event="replay", mode="FULL", requests={"req": 1}), *placement.examples()]
    for arm in ("native", "isoexec"):
        run = tmp_path / arm
        (run / "events").mkdir(parents=True)
        (run / "inputs.json").write_text(json.dumps(manifest))
        (run / "rc.txt").write_text("0\n")
        (run / "events/worker.jsonl").write_text("".join(json.dumps(dict(time_ns=i, **e)) + "\n"
                                                        for i, e in enumerate(events)))
        iso = arm == "isoexec"
        lines = []
        for i in range(1, 6):
            # Timing/generate deliberately differs from the returned workload.
            data = {"policy/grad_norm": 0.31, "timing/step": 40 if i == 1 else 10.9 if iso else 10,
                    "timing/generate": 60 if iso and i == 1 else 2 if iso else 3,
                    "timing/policy_train": 4.3 if iso else 4, "timing/sync_weights": 1,
                    "generate/returned_response_tokens": (50 if iso else 60) + i,
                    "generate/returned_response_count": 4, "generate/min_num_tokens": 8,
                    "generate/max_num_tokens": 20}
            lines.extend([f"Rollout audit step {i}: {0 if iso else 5} of 48 differ; "
                          + ("mean=0.0 max=0.0" if iso else "mean=0.1 max=1.0"),
                          f"\x1b[33m(SkyRL pid=123) INFO | Rollout step metrics {i}: " + json.dumps(data) + "\x1b[0m"])
        (run / "coordinator.log").write_text("\n".join([*lines, "Training done!"]))
    return report, tmp_path


def change(root, arm, old, new):
    path = root / arm / "coordinator.log"
    data = path.read_text()
    assert old in data
    path.write_text(data.replace(old, new))


def test_joint_gate_uses_raw_wall_time_and_counts_actual_responses(comparison):
    report, root = comparison
    got = report.compare(root, "bf16")
    assert got["accepted"] and got["performance_target_met"]
    assert got["iso_over_native_time"] == 1.09
    assert got["iso_over_native_generate_time"] == pytest.approx(2 / 3)
    assert got["iso_over_native_policy_train_time"] == 1.075
    assert got["isoexec"]["steps"][2]["mean_response_tokens"] == 53 / 4
    assert got["isoexec"]["steps"][2]["audited_tokens"] == 48
    assert got["isoexec"]["mean_seconds"] == {
        "step": 10.9, "generate": 2, "policy_train": 4.3, "sync_weights": 1}
    assert got["paired_steps"][1] == dict(
        step=3, iso_over_native_time=dict(step=1.09, generate=2 / 3, policy_train=1.075),
        iso_generated_response_tokens=53, native_generated_response_tokens=63,
        generated_response_token_difference=-10)
    assert got["isoexec"]["generated_workload"] == {
        "generated_response_tokens": 214, "returned_responses": 16, "mean_generated_tokens_per_step": 53.5,
        "mean_tokens_per_response": 214/16, "generated_response_tokens_per_generate_second": 214/8}
    assert got["native"]["generated_workload"]["generated_response_tokens"] == 254
    assert not report.compare(root, "bf16-smoke")["accepted"]


@pytest.mark.parametrize("field,original,exact", [("step", "10.9", "11"), ("generate", "2", "3.3"),
                                                 ("policy_train", "4.3", "4.4")])
def test_exactly_ten_percent_fails_each_gate_independently(comparison, field, original, exact):
    report, root = comparison
    change(root, "isoexec", f'"timing/{field}": {original},', f'"timing/{field}": {exact},')
    got = report.compare(root)
    assert got["valid_measurement"] and not got["accepted"]
    assert got["performance_target_checks"] == {k: k != field for k in ("step", "generate", "policy_train")}


@pytest.mark.parametrize("old,new", [
    ("mean=0.0", "mean=1e-6"), ("max=0.0", "max=1e-6"), ("0 of 48", "1 of 48"), ("0 of 48", "0 of 0"),
    ("Rollout step metrics 3", "Rollout step metrics 2"), ('"timing/generate":', '"omitted":'),
    ('"timing/sync_weights": 1', '"timing/sync_weights": 0'),
    ('"policy/grad_norm": 0.31', '"policy/grad_norm": NaN'),
    ('"generate/returned_response_tokens":', '"misspelled":'),
    ('"generate/returned_response_count": 4', '"generate/returned_response_count": 3'),
    ('"generate/max_num_tokens": 20', '"generate/max_num_tokens": 11'),
])
def test_incomplete_or_inconsistent_numeric_evidence_fails_closed(comparison, old, new):
    report, root = comparison
    change(root, "isoexec", old, new)
    got = report.compare(root)
    assert not got["accepted"] and not got["valid_measurement"]
    json.dumps(got, allow_nan=False)


def test_changed_dataset_fails(comparison):
    report, root = comparison
    path = root / "isoexec/inputs.json"
    manifest = json.loads(path.read_text())
    manifest["data_sha256"]["train.parquet"] = "other"
    path.write_text(json.dumps(manifest))
    assert not report.compare(root)["valid_measurement"]


def test_legacy_console_and_control_acceptance(comparison):
    report, root = comparison
    for arm in ("native", "isoexec"):
        lines = []
        for i in range(1, 6):
            lines += [f"Rollout audit step {i}: 0 of 48 differ; mean=0 max=0",
                      "Number of sequences before padding: 4", "avg_final_rewards: 0.0, avg_response_length: 13.25",
                      "{'grad_norm': 0.31}", "{'timing/generate': '1.1', 'timing/policy_train': '2.1', "
                      "'timing/sync_weights': '3.1'}", "Finished: 'step', time cost: 11s"]
        (root/arm/"coordinator.log").write_text("\n".join([*lines, "Training done!"]))
    got = report.compare(root, "bf16")
    assert got["accepted"] and got["isoexec"]["steps"][0]["generated_response_tokens"] == 53
    change(root, "isoexec", "avg_response_length: 13.25", "no response length")
    assert not report.compare(root, "bf16")["accepted"]
    for arm in ("native", "isoexec"):
        p = root / arm / "inputs.json"
        m = json.loads(p.read_text())
        m["profile"] = "bf16-smoke"
        p.write_text(json.dumps(m))
    change(root, "isoexec", "cost: 11s", "cost: 40s")
    got = report.compare(root, "bf16-smoke")
    assert got["accepted"] and got["performance_target_met"] is None
    for arm in ("native", "isoexec"):
        (root/arm/"inputs.json").unlink()
    assert report.compare(root)["accepted"]
    assert not report.compare(root, "bf16")["accepted"]


def test_full_bf16_tp8_context_accounts_for_layer_payloads():
    from isoexec.models.glm5_3_flash import config, preflight

    raw = json.loads((Path(__file__).parent / "fixtures/config.json").read_text())
    del raw["quantization_config"]
    geom = config.geometry(raw)
    dep = config.Deployment.load(Path(config.__file__).parent / "deploy/node4x8_gsm8k_bf16.json")
    inventory = {"direct_bf16": True, "fp8_params": 0, "other_bytes": 0, "expert_params": {}}
    report = preflight.Report()
    assert preflight.check_engine_graphs(report, geom, dep) == 0
    for cached_tokens in (2047, 2048):
        needed = preflight.check_memory(report, geom, dep, inventory, cached_tokens, "engine",
                                        free_total=(100 << 30, 180 << 30))
        assert needed == 1_705_123_840 and not report.failed
    inventory["other_bytes"] = 1024
    assert preflight.weight_bytes(inventory, "trainer", "bf16_master")["training"] == 2048


def _record(iso, step):
    """The audited step's tracker payload (SkyRL SKYRL_STEP_METRICS_JSONL), matching the fixture's console lines."""
    return {"step": step, "policy/grad_norm": 0.31, "timing/step": 40 if step == 1 else 10.9 if iso else 10,
            "timing/generate": 60 if iso and step == 1 else 2 if iso else 3,
            "timing/policy_train": 4.3 if iso else 4, "timing/sync_weights": 1,
            "timing/fwd_logprobs_values_reward": 1.5, "timing/policy_logprob_forward": 1.25,
            "timing/policy_forward_backward": 3.5, "timing/policy_optim_step": 0.5,
            "generate/returned_response_tokens": (50 if iso else 60) + step, "generate/returned_response_count": 4,
            "generate/min_num_tokens": 8, "generate/max_num_tokens": 20,
            "generate/response_length_max": 20, "generate/response_length_p50": 12.0,
            "generate/response_length_p90": 18.5, "generate/responses_at_length_cap": 0,
            "generate/responses_stopped_by_length": 0, "generate/tokens_per_second": 25.0,
            "trainer/policy_train_tokens": 400, "trainer/policy_train_tokens_per_second": 100.0,
            "reward/avg_raw_reward": 0.5,
            "policy/rollout_train_mismatched_tokens": 0 if iso else 5, "policy/rollout_train_audited_tokens": 48,
            "policy/rollout_train_logprobs_abs_diff_mean": 0.0 if iso else 0.1,
            "policy/rollout_train_logprobs_abs_diff_max": 0.0 if iso else 1.0}


@pytest.fixture
def recorded(comparison):
    """The comparison as the four-node launcher records it: inputs with code and runtime, the cluster record,
    the resolved configuration, one step record per update and every engine worker's loaded model."""
    report, root = comparison
    for arm in ("native", "isoexec"):
        iso, run = arm == "isoexec", root / arm
        (run / "steps.jsonl").write_text("".join(json.dumps(_record(iso, i)) + "\n" for i in range(1, 6)))
        manifest = json.loads((run / "inputs.json").read_text())
        manifest.update(code=dict(isoexec=dict(commit="i1"), skyrl=dict(commit="s1")), problems=[],
                        runtime=dict(packages={"vllm": "0.33.0"}, python="3.12", torch="2.14"),
                        entry_sha256="e", deployment_sha256="d", checkpoint=dict(manifest_sha256="m"))
        (run / "inputs.json").write_text(json.dumps(manifest))
        (run / "cluster.json").write_text(json.dumps(dict(nodes=[dict(host=f"n{i}") for i in range(4)], problems=[])))
        env = {"VLLM_PLUGINS": "isoexec,isoexec_skyrl", "ISOEXEC_GLM53_EP_OVERLAP": "replicated_direct"} if iso \
            else {"VLLM_PLUGINS": "skyrl_r3_pp_relay"}
        config = {"generator": {"sampling_params": {"temperature": 1.0}}, "trainer": {
            "extra_runtime_env_vars": env, "run_name": f"glm53-{arm}", "export_path": f"/runs/x/{arm}"}}
        if iso:
            config["isoexec"] = {"model_package": "isoexec.models.glm5_3_flash"}
        (run / "resolved-config.json").write_text(json.dumps(config))
        package = "isoexec.models.glm5_3_flash"
        model = (dict(model="isoexec.runtimes.vllm.factory.GlmModel", package=package,
                      expert_providers={package + ".moe.Experts": 22}, isoexec_modules=40) if iso
                 else dict(model="vllm.models.glm5next.Glm5NextForConditionalGeneration", package=None,
                           expert_providers={"vllm.model_executor.layers.fused_moe.FusedMoE": 22}, isoexec_modules=0))
        (run / "events/engines.jsonl").write_text("".join(
            json.dumps(dict(time_ns=10**6 + rank, event="loaded_model", rank=rank % 8, **model)) + "\n"
            for rank in range(32)))
        if iso:
            write_receipts(run, ["per_step"] * 32)
    return report, root


def write_receipts(run, modes):
    """Each trainer rank's EP gradient-sum receipt (isoexec.ops.collectives.ep_step_sum.report)."""
    (run / "receipts").mkdir(exist_ok=True)
    for rank, mode in enumerate(modes):
        (run / "receipts" / f"trainer-ep-grad-sum-rank{rank:05d}.json").write_text(json.dumps(dict(
            ep_grad_sum=mode, reason="r", parameters=86, elements=1000, sums_per_step=43, rank=rank)))


def test_recorded_launch_reports_the_normalized_paper_table(recorded, tmp_path):
    report, root = recorded
    got = report.compare(root, "bf16")
    assert got["accepted"], (got["native"].get("error"), got["isoexec"].get("error"))
    assert got["input_checks"] and all(got["input_checks"].values())
    assert {d["key"] for d in got["config_differences"]} == {
        "isoexec", "trainer.extra_runtime_env_vars.ISOEXEC_GLM53_EP_OVERLAP",
        "trainer.extra_runtime_env_vars.VLLM_PLUGINS"}
    row = got["isoexec"]["paper_table"][2]
    assert row["step_without_logprob_forward_s"] == pytest.approx(10.9 - 1.25)
    assert (row["response_length_p90"], row["generate_tokens_per_s"], row["train_tokens_per_s"]) == (18.5, 25.0, 100.0)
    assert got["native"]["native_isoexec_imports"] == dict(records=32, importing=[])
    assert got["measured_steps"] == [2, 5]
    assert got["paper_means"]["generate_s"]["iso_over_native"] == pytest.approx(2 / 3)
    report.write_tables(got, tmp_path / "t.csv", tmp_path / "t.md")
    assert (tmp_path / "t.csv").read_text().splitlines()[0].startswith("arm,step,step_s,step_without_logprob_forward_s")
    table = (tmp_path / "t.md").read_text().splitlines()
    # header, ten step rows, three summary rows, a blank line and the EP gradient-sum line
    assert len(table) == 2 + 10 + 3 + 2 and "| IsoExec / native |" in table[-3]
    assert table[-5].startswith("| native mean 2-5 | | 10 |") and table[-4].startswith("| isoexec mean 2-5 | | 10.9 |")
    assert table[-1].startswith("EP gradient sum of the router and shared experts: native megatron_ddp")



def test_means_cover_steps_two_to_the_last_whether_or_not_accepted(recorded, monkeypatch, tmp_path):
    report, root = recorded
    monkeypatch.setattr(report, "STEPS", 7)
    for arm in ("native", "isoexec"):
        records = [_record(arm == "isoexec", i) for i in range(1, 8)]
        if arm == "isoexec":
            for r in records[1:]:
                r["timing/generate"] = 3.3  # exactly 10 percent above native: the generation gate fails
        (root / arm / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        (root / arm / "coordinator.log").write_text("Training done!")
    got = report.compare(root, "bf16")
    assert got["valid_measurement"] and not got["accepted"] and got["measured_steps"] == [2, 7]
    assert got["performance_target_checks"] == dict(step=True, generate=False, policy_train=True)
    assert [p["step"] for p in got["paired_steps"]] == [2, 3, 4, 5, 6, 7]
    assert got["paper_means"]["generate_s"] == dict(native_mean=3, isoexec_mean=pytest.approx(3.3),
                                                    iso_over_native=pytest.approx(1.1))
    assert got["isoexec"]["generated_workload"]["mean_generated_tokens_per_step"] == sum(range(52, 58)) / 6
    report.write_tables(got, markdown_path=tmp_path / "t.md")
    table = (tmp_path / "t.md").read_text().splitlines()
    assert table[-5].startswith("| native mean 2-7 | | 10 |") and table[-4].startswith("| isoexec mean 2-7 | | 10.9 |")
    assert table[-3].startswith("| IsoExec / native | | 1.09 |")

def _events(root, arm):
    path = root / arm / "events/engines.jsonl"
    return path, [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("where", ["loaded_model", "engine_modules", "unreported"])
def test_native_engine_that_imported_isoexec_fails(recorded, where):
    report, root = recorded
    path, rows = _events(root, "native")
    if where == "loaded_model":
        rows[5]["isoexec_modules"] = 3
    elif where == "engine_modules":
        rows.append(dict(time_ns=2 * 10**6, event="engine_modules", pid=7, isoexec_modules=1,
                         isoexec_examples=["isoexec"]))
    else:
        del rows[0]["isoexec_modules"]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = report.compare(root, "bf16")
    assert not got["native"]["complete_steps"] and not got["accepted"]


@pytest.mark.parametrize("arm,key", [("native", "generate/response_length_p90"),
                                     ("isoexec", "timing/policy_logprob_forward"),
                                     ("isoexec", "trainer/policy_train_tokens_per_second")])
def test_recorded_launch_without_a_paper_metric_fails(recorded, arm, key):
    report, root = recorded
    path = root / arm / "steps.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    del rows[3][key]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = report.compare(root, "bf16")
    assert not got["accepted"] and got[arm]["missing_paper_columns"]


@pytest.mark.parametrize("change_config", [
    lambda c: c["generator"]["sampling_params"].update(temperature=0.9),
    lambda c: c["trainer"]["extra_runtime_env_vars"].update(NCCL_ALGO="Ring"),
])
def test_unexplained_configuration_difference_fails(recorded, change_config):
    report, root = recorded
    path = root / "isoexec/resolved-config.json"
    config = json.loads(path.read_text())
    change_config(config)
    path.write_text(json.dumps(config))
    got = report.compare(root, "bf16")
    assert not got["accepted"] and got["input_checks"]["configuration"] is False
    assert [d for d in got["config_differences"] if d["justification"] is None]


@pytest.mark.parametrize("change_record", [lambda r: r.update({"timing/step": 12.5}),
                                           lambda r: r.update({"policy/rollout_train_mismatched_tokens": 1})])
def test_step_records_must_agree_with_the_coordinator_log(recorded, change_record):
    report, root = recorded
    path = root / "isoexec/steps.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    change_record(rows[2])
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert not report.compare(root, "bf16")["accepted"]


def test_recorded_launch_needs_its_step_records(recorded):
    report, root = recorded
    (root / "native/steps.jsonl").unlink()
    got = report.compare(root, "bf16")
    assert not got["accepted"] and "steps.jsonl" in got["native"]["error"]


SKYRL_FIXTURE = Path(__file__).parent / "fixtures/skyrl_step_audit"


@pytest.fixture
def skyrl_produced(recorded):
    """The recorded launch with steps.jsonl and coordinator.log written by SkyRL's own trainer loop
    (SkyRL tests/train/test_step_audit_records.py with SKYRL_STEP_AUDIT_FIXTURE_DIR; 4 responses of at most
    8 tokens per update, one differing native token per update)."""
    report, root = recorded
    for arm in ("native", "isoexec"):
        for name in ("steps.jsonl", "coordinator.log"):
            (root / arm / name).write_bytes((SKYRL_FIXTURE / arm / name).read_bytes())
        path = root / arm / "inputs.json"
        manifest = json.loads(path.read_text())
        manifest["settings"].update(train_batch_size=2, samples_per_prompt=2, max_generate_length=8)
        path.write_text(json.dumps(manifest))
    return report, root


def test_report_reads_the_step_records_skyrl_writes(skyrl_produced):
    report, root = skyrl_produced
    got = report.compare(root, "bf16")
    assert got["valid_measurement"], (got["native"].get("error"), got["isoexec"].get("error"))
    native, iso = got["native"], got["isoexec"]
    assert native["metrics_source"] == iso["metrics_source"] == "steps_jsonl"
    assert [r["different_tokens"] for r in native["steps"]] == [1] * 5
    assert all(r["different_tokens"] == r["max_abs_diff_nats"] == 0 for r in iso["steps"])
    assert native["missing_paper_columns"] == iso["missing_paper_columns"] == []
    rows = native["paper_table"]
    assert [r["responses_at_length_cap"] for r in rows] == [0, 0, 1, 0, 0]
    assert [r["response_length_max"] for r in rows] == [6, 6, 8, 6, 7]
    assert all(r["step_s"] > r["step_without_logprob_forward_s"] > 0 for r in rows)
    assert got["iso_over_native_time"] is not None


def test_step_records_stand_without_the_coordinator_lines(skyrl_produced):
    """The coordinator.log of a run whose audit sink was dropped holds no step line; the records still decide."""
    report, root = skyrl_produced
    for arm in ("native", "isoexec"):
        path = root / arm / "coordinator.log"
        path.write_text("".join(line + "\n" for line in path.read_text().splitlines() if "Rollout" not in line))
    assert report.compare(root, "bf16")["valid_measurement"]


@pytest.mark.parametrize("old,new", [("1 of 18 differ", "0 of 18 differ"), ("max=0.25", "max=0.5")])
def test_a_coordinator_line_that_disagrees_with_the_records_fails(skyrl_produced, old, new):
    report, root = skyrl_produced
    path = root / "native/coordinator.log"
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))
    got = report.compare(root, "bf16")
    assert not got["valid_measurement"] and "disagrees" in got["native"]["error"]


def test_cold_start_records_show_what_the_isoexec_processes_compiled(recorded):
    report, root = recorded
    timers = root / "isoexec/load-timers"
    timers.mkdir()
    for i, (side, compiled) in enumerate([("engine", {}), ("engine", {}),
                                          ("trainer", {"ext.build": {"s": 77.0, "n": 1}})]):
        (timers / f"{side}-n0-{i}.json").write_text(json.dumps(dict(
            side=side, timers={"ext.store_hit": {"s": 0.5, "n": 20}, **compiled})))
    got = report.compare(root, "bf16")
    assert got["isoexec"]["cold_start_compiles"] == {
        "engine": dict(processes=2, compiles={}),
        "trainer": dict(processes=1, compiles={"ext.build": dict(count=1, seconds=77.0)})}
    assert got["native"]["cold_start_compiles"] is None and got["accepted"]


def test_each_arm_reports_its_ep_gradient_sum(recorded, tmp_path):
    report, root = recorded
    got = report.compare(root, "bf16")
    assert got["accepted"]
    assert got["isoexec"]["ep_gradient_sum"]["mode"] == "per_step" and got["isoexec"]["ep_gradient_sum"]["ranks"] == 32
    assert got["native"]["ep_gradient_sum"] == dict(mode="megatron_ddp", ranks=0)
    report.write_tables(got, markdown_path=tmp_path / "t.md")
    assert ("native megatron_ddp (0 rank receipts); isoexec per_step (32 rank receipts)"
            in (tmp_path / "t.md").read_text())


@pytest.mark.parametrize("arm,modes", [("isoexec", ["per_step"] * 31 + ["per_microbatch"]),
                                       ("isoexec", ["per_step"] * 31), ("isoexec", []),
                                       ("native", ["per_step"] * 32)])
def test_a_trainer_without_the_per_step_ep_sum_fails(recorded, arm, modes):
    import shutil

    report, root = recorded
    shutil.rmtree(root / arm / "receipts", ignore_errors=True)
    if modes:
        write_receipts(root / arm, modes)
    got = report.compare(root, "bf16")
    assert not got["valid_measurement"] and not got[arm]["complete_steps"]


def test_a_node_environment_name_only_isoexec_forwards_is_justified(recorded):
    """An operator shell exporting e.g. MAX_JOBS reaches only IsoExec's resolved worker environment."""
    report, root = recorded
    path = root / "isoexec/resolved-config.json"
    config = json.loads(path.read_text())
    config["trainer"]["extra_runtime_env_vars"]["MAX_JOBS"] = "2"
    path.write_text(json.dumps(config))
    got = report.compare(root, "bf16")
    assert got["accepted"], (got["native"].get("error"), got["isoexec"].get("error"))
    entry = next(d for d in got["config_differences"] if d["key"] == "trainer.extra_runtime_env_vars.MAX_JOBS")
    assert entry["native"] == "<absent>" and "node environment" in entry["justification"]
