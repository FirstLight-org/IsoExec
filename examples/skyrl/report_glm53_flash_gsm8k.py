"""Summarize a four-node, five-update GLM-5.3-Flash GSM8K comparison."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics

from glm53_flash_observer.check_events import check
from glm53_flash_observer.check_placement import read as actual_placement


BF16_INDEX = "e6007bd58fb7e07f9fe69544257ee2713f252ef5855bbf685b48c991d524ef0f"


def read_arm(path, iso):
    log = (path / "coordinator.log").read_text(errors="replace")
    rc = int((path / "rc.txt").read_text())
    times = [float(s) for s in re.findall(r"Finished: 'step', time cost: ([\d.]+)s", log)]
    gradients = [float(s) for s in re.findall(r"'grad_norm': ([-+\d.eE]+)", log)]
    rows = [
        dict(step=int(step), different_tokens=int(different), audited_tokens=int(total),
             mean_abs_diff_nats=float(mean), max_abs_diff_nats=float(maximum))
        for step, different, total, mean, maximum in re.findall(
            r"Rollout audit step (\d+): (\d+) of (\d+) differ; mean=(\S+) max=(\S+)", log)
    ]
    approved = (rc == 0 and "Training done!" in log and len(times) == len(gradients) == len(rows) == 5
                and [r["step"] for r in rows] == list(range(1, 6))
                and all(math.isfinite(g) for g in gradients)
                and all(t > 0 and math.isfinite(t) for t in times)
                and all(0 <= r["different_tokens"] <= r["audited_tokens"] and r["audited_tokens"] > 0
                        and math.isfinite(r["mean_abs_diff_nats"]) and math.isfinite(r["max_abs_diff_nats"])
                        for r in rows))
    if iso:
        approved = approved and all(r["different_tokens"] == r["max_abs_diff_nats"] == 0 for r in rows)
    components = {k: [float(s) for s in re.findall(r"'timing/" + k + r"': '?([\d.]+)", log)]
                  for k in ("generate", "policy_train", "sync_weights")}
    events, observed = check(path / "events")
    input_file = path / "inputs.json"
    inputs = json.loads(input_file.read_bytes()) if input_file.is_file() else None
    placement = None
    if inputs and inputs.get("profile") in ("bf16", "bf16-smoke"):
        try:
            placement = dict(verified=True, **actual_placement(path / "events", inputs["deployment"]))
        except (OSError, ValueError, KeyError) as exc:
            placement = dict(verified=False, error=str(exc))
        approved = approved and all(len(v) == 5 and all(math.isfinite(t) and t > 0 for t in v)
                                    for v in components.values())
    backend = set()
    for f in (path / "logs").glob("infra-*.log"):
        with f.open(errors="replace") as stream:
            for line in stream:
                found = re.search(r"Using ([A-Za-z0-9_]+) MoE backend", line)
                if found:
                    backend.add(found[1])
    return dict(exit_code=rc, complete_five_steps=approved, observed_fast_paths=observed,
                steps=rows, step_seconds=times, grad_norm=gradients, runtime_events=events, runtime_placement=placement,
                inputs=inputs, step_components_seconds=components, rollout_moe_backends=sorted(backend),
                audited_response_tokens_per_step_second_2_to_5=(
                    sum(r["audited_tokens"] for r in rows[1:]) / sum(times[1:]) if approved else None),
                median_step_seconds_2_to_5=statistics.median(times[1:]) if approved else None,
                mean_step_seconds_2_to_5=statistics.mean(times[1:]) if approved else None)


def compare(root):
    arms = {}
    for arm in ("native", "isoexec"):
        try:
            arms[arm] = read_arm(root / arm, arm == "isoexec")
        except (OSError, ValueError, KeyError, AssertionError) as exc:
            arms[arm] = dict(complete_five_steps=False, observed_fast_paths=False, error=str(exc))
    valid = all(r["complete_five_steps"] and r["observed_fast_paths"] for r in arms.values())
    valid = valid and all(r.get("runtime_placement") is None or r["runtime_placement"]["verified"] for r in arms.values())
    native, iso = arms["native"], arms["isoexec"]
    manifests = [arm.get("inputs") for arm in (native, iso)]
    profiles = [m.get("profile") if m else None for m in manifests]
    # Historical FP8-control runs predate input manifests. They still get their measured ratio.
    profile = profiles[0] if profiles[0] == profiles[1] else "mismatched"
    same_inputs = None
    if any(manifests):
        same_inputs = all(manifests) and profile != "mismatched"
        if same_inputs:
            a, b = manifests
            keys = ("deployment", "settings", "data_sha256", "launcher_sha256")
            same_inputs = all(a.get(k) is not None and a.get(k) == b.get(k) for k in keys)
            if profile in ("bf16", "bf16-smoke"):
                same_inputs = (same_inputs and a.get("model_index_sha256") == b.get("model_index_sha256") == BF16_INDEX
                               and a.get("model_config_sha256") is not None and a.get("model_config_sha256") == b.get("model_config_sha256"))
        valid = valid and same_inputs
    ratio = iso["mean_step_seconds_2_to_5"] / native["mean_step_seconds_2_to_5"] if valid else None
    median_ratio = iso["median_step_seconds_2_to_5"] / native["median_step_seconds_2_to_5"] if valid else None
    target = ratio <= 1.10 if valid and profile == "bf16" else None
    return dict(model="GLM-5.3-Flash", nodes=4, gpus_per_node=8, profile=profile,
                same_comparison_inputs=same_inputs, valid_measurement=valid,
                iso_over_native_time_steps_2_to_5=ratio, iso_over_native_median_steps_2_to_5=median_ratio,
                performance_target_met=target, accepted=valid and target is not False, **arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    result = compare(parser.parse_args().comparison)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["accepted"] else 1)
