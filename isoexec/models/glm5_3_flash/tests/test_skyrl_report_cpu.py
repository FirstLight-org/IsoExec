"""Four-node report acceptance, using synthetic coordinator records and actual observer event schemas."""
import importlib
import json
from pathlib import Path


def test_paired_wall_time_gate_requires_five_audited_updates_and_matched_inputs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "examples" / "skyrl"))
    report = importlib.import_module("report_glm53_flash_gsm8k")
    manifest = dict(profile="bf16", model_index_sha256=report.BF16_INDEX, model_config_sha256="cfg",
                    deployment={"nodes": 4}, launcher_sha256="sha", settings={"steps": 5},
                    data_sha256={"train.parquet": "train", "validation.parquet": "val"})
    events = [dict(event="cache_lookup", request="req", hit=64),
              dict(event="scheduled_prefill", entries=[["req", 64, 8, 90]]),
              dict(event="scheduled_prefill", entries=[["req", 72, 18, 90]]),
              dict(event="replay", mode="PIECEWISE", requests={"req": 8}, segments=1),
              dict(event="replay", mode="FULL", requests={"req": 1})]
    for arm, elapsed in (("native", 10), ("isoexec", 11)):
        run = tmp_path / arm
        (run / "events").mkdir(parents=True)
        (run / "inputs.json").write_text(json.dumps(manifest))
        (run / "rc.txt").write_text("0\n")
        (run / "events/worker.jsonl").write_text("".join(json.dumps(dict(time_ns=i, **e)) + "\n"
                                                        for i, e in enumerate(events)))
        lines = []
        for step in range(1, 6):
            lines.extend([f"Rollout audit step {step}: 0 of 48 differ; mean=0.0 max=0.0",
                          "{'grad_norm': 0.31}",
                          "{'timing/generate': '1.1', 'timing/policy_train': '2.1', 'timing/sync_weights': '3.1'}",
                          f"Finished: 'step', time cost: {40 if step == 1 else elapsed}s"])
        (run / "coordinator.log").write_text("\n".join([*lines, "Training done!"]))
    got = report.compare(tmp_path)
    assert got["accepted"] and got["performance_target_met"]
    assert got["iso_over_native_time_steps_2_to_5"] == got["iso_over_native_median_steps_2_to_5"] == 1.1

    (tmp_path / "isoexec/inputs.json").write_text(json.dumps(dict(manifest, data_sha256={"train.parquet": "other"})))
    assert not report.compare(tmp_path)["valid_measurement"]
    (tmp_path / "isoexec/inputs.json").write_text(json.dumps(manifest))
    path = tmp_path / "isoexec/coordinator.log"
    log = path.read_text().replace("cost: 11s", "cost: 12s")
    path.write_text(log)
    got = report.compare(tmp_path)
    assert got["valid_measurement"] and not got["accepted"] and got["iso_over_native_time_steps_2_to_5"] == 1.2
    path.write_text(log.replace("0 of 48", "1 of 48"))
    assert not report.compare(tmp_path)["valid_measurement"]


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
