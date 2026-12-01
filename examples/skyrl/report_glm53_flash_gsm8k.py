"""Summarize a four-node, five-update GLM-5.3-Flash GSM8K comparison."""
import argparse
from decimal import Decimal
import json
import math
from pathlib import Path
import re
import statistics

from glm53_flash_observer.check_events import check
from glm53_flash_observer.check_placement import read as actual_placement


BF16_INDEX = "e6007bd58fb7e07f9fe69544257ee2713f252ef5855bbf685b48c991d524ef0f"


PHASES = ("generate", "policy_train", "sync_weights")
NUMBER = r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?"


def finite(value, field):
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"Expected finite {field}, got {value!r}")
    return float(value)


def count(value, field):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Invalid {field}: {value!r}")
    return value


def step_measurements(log, production):
    # The coordinator writes these before optional external tracking. A partial stream cannot be
    # combined with rounded legacy timings from different update indices.
    records = re.findall(r"Rollout step metrics (\d+): ([^\r\n]*)", log, flags=re.MULTILINE)
    if "Rollout step metrics" in log:
        if [int(step) for step, _ in records] != list(range(1, 6)):
            raise ValueError("Expected one coordinator metrics record for each update 1 through 5")
        data = [json.loads(payload) for _, payload in records]
        times = [finite(r["timing/step"], "step time") for r in data]
        gradients = [finite(r["policy/grad_norm"], "grad_norm") for r in data]
        components = {k: [finite(r[f"timing/{k}"], k) for r in data] for k in PHASES}
        lengths = []
        for r in data:
            if not production and "generate/returned_response_tokens" not in r:
                lengths.append(None)
                continue
            tokens = count(r["generate/returned_response_tokens"], "returned response tokens")
            responses = count(r["generate/returned_response_count"], "returned responses")
            lengths.append(response_length(tokens, responses, r.get("generate/min_num_tokens"),
                                           r.get("generate/max_num_tokens")))
        return times, gradients, components, lengths, "coordinator_json"

    times = [finite(v, "step time") for v in re.findall(r"Finished: 'step', time cost: (" + NUMBER + r")s", log)]
    gradients = [finite(v, "grad_norm") for v in re.findall(r"'grad_norm': (" + NUMBER + r")", log)]
    components = {k: [finite(v, k) for v in re.findall(r"'timing/" + k + r"': '?(" + NUMBER + r")", log)]
                  for k in PHASES}
    lengths = []
    # Pinned SkyRL logs len(response_ids) before padding and prints the unrounded Python
    # average of the actual response-ID lengths. Under the one-turn synchronous recipe
    # these count the returned samples, including tokens that the subsequent loss mask removes.
    if production:
        counts = re.findall(r"Number of sequences before padding: (\d+)", log)
        means = re.findall(r"avg_response_length: (" + NUMBER + r")", log)
        extrema = [[int(v) for v in re.findall(r"'generate/" + key + r"_num_tokens': (\d+)", log)]
                   for key in ("min", "max")]
        if len(counts) != 5 or len(means) != 5 or any(v and len(v) != 5 for v in extrema):
            raise ValueError("Missing or ambiguous actual returned response lengths in the BF16 coordinator log")
        for i, (n, avg) in enumerate(zip(counts, means, strict=True)):
            total = Decimal(avg) * int(n)
            tokens = round(total)
            if abs(total - tokens) > Decimal("0.0000001"):
                raise ValueError("Unrounded response-length mean does not recover an integer token count")
            lengths.append(response_length(tokens, int(n), *(v[i] if v else None for v in extrema)))
    return times, gradients, components, lengths, "coordinator_text"


def response_length(tokens, responses, low, high):
    if not tokens or not responses:
        raise ValueError("Expected generated tokens and returned responses for this update")
    if (low is None) != (high is None):
        raise ValueError("Incomplete response-length extrema")
    if low is not None:
        low, high = count(low, "min response length"), count(high, "max response length")
        if not (low <= high and low * (responses - 1) + high <= tokens <= high * (responses - 1) + low):
            raise ValueError("Response-length extrema disagree with the returned token count")
    return dict(generated_response_tokens=tokens, returned_responses=responses,
                mean_response_tokens=tokens / responses, min_response_tokens=low, max_response_tokens=high)


def read_arm(path, iso):
    log = re.sub(r"\x1b\[[0-9;]*m", "", (path / "coordinator.log").read_text(errors="replace"))
    rc = int((path / "rc.txt").read_text())
    input_file = path / "inputs.json"
    inputs = json.loads(input_file.read_bytes()) if input_file.is_file() else None
    if inputs is not None and not isinstance(inputs, dict):
        raise ValueError("Expected an object in inputs.json")
    profile = inputs.get("profile") if inputs else None
    times, gradients, components, lengths, source = step_measurements(log, profile == "bf16")
    rows = [
        dict(step=int(step), different_tokens=int(different), audited_tokens=int(total),
             mean_abs_diff_nats=finite(mean, "mean logprob difference"),
             max_abs_diff_nats=finite(maximum, "maximum logprob difference"))
        for step, different, total, mean, maximum in re.findall(
            r"Rollout audit step (\d+): (\d+) of (\d+) differ; mean=(\S+) max=(\S+)", log)
    ]
    approved = (rc == 0 and "Training done!" in log and len(times) == len(gradients) == len(rows) == 5
                and [r["step"] for r in rows] == list(range(1, 6))
                and all(t > 0 for t in times)
                and all(0 <= r["different_tokens"] <= r["audited_tokens"] and r["audited_tokens"] > 0
                        and 0 <= r["mean_abs_diff_nats"] <= r["max_abs_diff_nats"] for r in rows))
    if iso:
        approved = approved and all(r["different_tokens"] == r["mean_abs_diff_nats"] == r["max_abs_diff_nats"] == 0
                                    for r in rows)
    events, observed = check(path / "events")
    placement = None
    if profile in ("bf16", "bf16-smoke"):
        try:
            placement = dict(verified=True, **actual_placement(path / "events", inputs["deployment"]))
        except (OSError, ValueError, KeyError) as exc:
            placement = dict(verified=False, error=str(exc))
        approved = approved and all(len(v) == 5 and all(t > 0 for t in v) for v in components.values())
    workload = None
    if lengths and len(lengths) == len(rows) and all(r is not None for r in lengths):
        for row, measured in zip(rows, lengths, strict=True):
            row.update(measured)
        tokens = sum(r["generated_response_tokens"] for r in rows[1:])
        samples = sum(r["returned_responses"] for r in rows[1:])
        if profile == "bf16":
            settings = inputs["settings"]
            expected = count(settings["train_batch_size"], "train batch size") * count(
                settings["samples_per_prompt"], "samples per prompt")
            limit = count(settings["max_generate_length"], "response length limit")
            approved = (approved and expected > 0 and limit > 0 and all(
                r["returned_responses"] == expected and r["generated_response_tokens"] <= expected * limit
                and (r["max_response_tokens"] is None or r["max_response_tokens"] <= limit)
                and r["audited_tokens"] <= r["generated_response_tokens"] for r in rows))
        if approved and len(components["generate"]) == 5 and sum(components["generate"][1:]) > 0:
            workload = dict(generated_response_tokens=tokens, returned_responses=samples,
                            mean_generated_tokens_per_step=tokens / 4, mean_tokens_per_response=tokens / samples,
                            generated_response_tokens_per_generate_second=tokens / sum(components["generate"][1:]))
    series = {"step": times, **components}
    for i, row in enumerate(rows):
        row["timing_seconds"] = {key: values[i] for key, values in series.items() if len(values) == 5}
    mean_seconds = {key: statistics.mean(values[1:]) for key, values in series.items() if len(values) == 5}
    backend = set()
    for f in (path / "logs").glob("infra-*.log"):
        with f.open(errors="replace") as stream:
            for line in stream:
                found = re.search(r"Using ([A-Za-z0-9_]+) MoE backend", line)
                if found:
                    backend.add(found[1])
    return dict(exit_code=rc, complete_five_steps=approved, observed_fast_paths=observed,
                steps=rows, step_seconds=times, grad_norm=gradients, runtime_events=events, runtime_placement=placement,
                metrics_source=source, generated_workload_steps_2_to_5=workload,
                mean_seconds_steps_2_to_5=mean_seconds,
                inputs=inputs, step_components_seconds=components, rollout_moe_backends=sorted(backend),
                audited_response_tokens_per_step_second_2_to_5=(
                    sum(r["audited_tokens"] for r in rows[1:]) / sum(times[1:]) if approved else None),
                median_step_seconds_2_to_5=statistics.median(times[1:]) if approved else None,
                mean_step_seconds_2_to_5=statistics.mean(times[1:]) if approved else None)


def compare(root, required_profile=None):
    arms = {}
    for arm in ("native", "isoexec"):
        try:
            arms[arm] = read_arm(root / arm, arm == "isoexec")
        except (OSError, ValueError, TypeError, KeyError, AssertionError) as exc:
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
    valid = valid and (required_profile is None or required_profile == profile)
    ratios, targets = {}, {}
    paired_steps = []
    if valid:
        def compare_time(name, a, b):
            if len(a) != 5 or len(b) != 5 or not all(t > 0 for t in (*a, *b)):
                return
            # Strict decimal comparison distinguishes exactly 10 percent from a pass
            # even when the binary float quotient rounds to a neighboring value.
            iso_total = sum(Decimal(str(v)) for v in a[1:])
            native_total = sum(Decimal(str(v)) for v in b[1:])
            ratios[name] = float(iso_total / native_total)
            targets[name] = iso_total * 10 < native_total * 11
        compare_time("step", iso["step_seconds"], native["step_seconds"])
        for k in ("generate", "policy_train"):
            compare_time(k, iso["step_components_seconds"][k], native["step_components_seconds"][k])
        for i in range(1, 5):
            iso_step, native_step = iso["steps"][i], native["steps"][i]
            by_phase = {name: iso_step["timing_seconds"][name] / native_step["timing_seconds"][name]
                        for name in ratios}
            paired = dict(step=i + 1, iso_over_native_time=by_phase)
            if "generated_response_tokens" in iso_step and "generated_response_tokens" in native_step:
                a, b = iso_step["generated_response_tokens"], native_step["generated_response_tokens"]
                paired.update(iso_generated_response_tokens=a, native_generated_response_tokens=b,
                              generated_response_token_difference=a-b)
            paired_steps.append(paired)
    median_ratio = iso["median_step_seconds_2_to_5"] / native["median_step_seconds_2_to_5"] if valid else None
    target = len(targets) == 3 and all(targets.values()) if valid and profile == "bf16" else None
    return dict(model="GLM-5.3-Flash", nodes=4, gpus_per_node=8, profile=profile, required_profile=required_profile,
                same_comparison_inputs=same_inputs, valid_measurement=bool(valid),
                iso_over_native_time_steps_2_to_5=ratios.get("step"), iso_over_native_median_steps_2_to_5=median_ratio,
                iso_over_native_generate_time_steps_2_to_5=ratios.get("generate"),
                iso_over_native_policy_train_time_steps_2_to_5=ratios.get("policy_train"),
                paired_steps_2_to_5=paired_steps,
                performance_target_checks=targets if valid and profile == "bf16" else None,
                performance_target_met=target, accepted=bool(valid and target is not False), **arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--require-profile", choices=("bf16", "bf16-smoke", "fp8-control"))
    args = parser.parse_args()
    result = compare(args.comparison, args.require_profile)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["accepted"] else 1)
