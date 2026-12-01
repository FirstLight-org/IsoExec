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
    assert got["iso_over_native_time_steps_2_to_5"] == 1.09
    assert got["iso_over_native_generate_time_steps_2_to_5"] == pytest.approx(2 / 3)
    assert got["iso_over_native_policy_train_time_steps_2_to_5"] == 1.075
    assert got["isoexec"]["steps"][2]["mean_response_tokens"] == 53 / 4
    assert got["isoexec"]["steps"][2]["audited_tokens"] == 48
    assert got["isoexec"]["mean_seconds_steps_2_to_5"] == {
        "step": 10.9, "generate": 2, "policy_train": 4.3, "sync_weights": 1}
    assert got["paired_steps_2_to_5"][1] == dict(
        step=3, iso_over_native_time=dict(step=1.09, generate=2 / 3, policy_train=1.075),
        iso_generated_response_tokens=53, native_generated_response_tokens=63,
        generated_response_token_difference=-10)
    assert got["isoexec"]["generated_workload_steps_2_to_5"] == {
        "generated_response_tokens": 214, "returned_responses": 16, "mean_generated_tokens_per_step": 53.5,
        "mean_tokens_per_response": 214/16, "generated_response_tokens_per_generate_second": 214/8}
    assert got["native"]["generated_workload_steps_2_to_5"]["generated_response_tokens"] == 254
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


def test_full_bf16_tp8_context_accounts_for_equal_prefix_pages():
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
        assert needed == 2_209_075_200 and not report.failed
    inventory["other_bytes"] = 1024
    assert preflight.weight_bytes(inventory, "trainer", "bf16_master")["training"] == 2048
