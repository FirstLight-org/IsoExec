"""Summarize a four-node, five-update GLM-5.3-Flash GSM8K comparison."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics

from glm53_flash_observer.check_events import check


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
    events, observed = check(path / "events")
    return dict(exit_code=rc, complete_five_steps=approved, observed_fast_paths=observed,
                steps=rows, step_seconds=times, grad_norm=gradients, runtime_events=events,
                mean_step_seconds_2_to_5=statistics.mean(times[1:]) if approved else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    root = parser.parse_args().comparison
    arms = {}
    for arm in ("native", "isoexec"):
        try:
            arms[arm] = read_arm(root / arm, arm == "isoexec")
        except (OSError, ValueError) as exc:
            arms[arm] = dict(complete_five_steps=False, observed_fast_paths=False, error=str(exc))
    valid = all(r["complete_five_steps"] and r["observed_fast_paths"] for r in arms.values())
    ratio = (arms["isoexec"]["mean_step_seconds_2_to_5"] / arms["native"]["mean_step_seconds_2_to_5"]
             if valid else None)
    print(json.dumps(dict(model="GLM-5.3-Flash", nodes=4, gpus_per_node=8, accepted=valid,
                          iso_over_native_time_steps_2_to_5=ratio, **arms), indent=2, allow_nan=False))
    raise SystemExit(0 if valid else 1)
