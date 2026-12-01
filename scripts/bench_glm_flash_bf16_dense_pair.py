"""Run the released BF16 dense actor arms in mirrored order on one fixed allocation."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys


def summarize(arms):
    if len(arms) != 4 or [a["arm"] for a in arms] != ["native", "isoexec", "isoexec", "native"]:
        raise ValueError("Expected native, IsoExec, IsoExec, native process receipts")
    first = arms[0]
    for a in arms[1:]:
        for key in ("devices", "checkpoint_index_sha256", "layer", "tp", "target_batch", "inputs"):
            if a[key] != first[key]:
                raise ValueError(f"Matched field changed between processes: {key}")
        if [(r["seed"], r["rows"]) for r in first["runs"]] != [(r["seed"], r["rows"]) for r in a["runs"]]:
            raise ValueError("Expected the same input for each process")
    results = []
    for index, baseline in enumerate(first["runs"]):
        phases = {}
        for phase, measure in enumerate(("forward", "backward")):
            process_medians = []
            for arm in arms:
                trial = arm["runs"][index]
                clean = [cost[phase] for cost, ok in zip(trial["max_rank_forward_backward_us"],
                                                        trial["clean_rounds"], strict=True) if ok]
                if len(clean) < 3:
                    raise ValueError("Fewer than three unoccupied rounds for a complete actor boundary")
                process_medians.append(median(clean))
            pair = [process_medians[1] / process_medians[0], process_medians[2] / process_medians[3]]
            phases[measure] = {"process_medians_us": process_medians, "paired_ratios": pair,
                               "median_ratio": median(pair)}
        results.append({"rows": baseline["rows"], "seed": baseline["seed"], "phases": phases})
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--skyrl-source", type=Path, required=True)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--rows", type=int, nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[827, 11887])
    p.add_argument("--target-batch", type=int, default=128)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.rounds < 3:
        p.error("At least three rounds per arm are required")
    program = Path(__file__).with_name("bench_glm_flash_bf16_dense.py").resolve()
    arms = []
    for trial, arm in enumerate(("native", "isoexec", "isoexec", "native")):
        path = args.output.with_suffix(f".{trial}-{arm}.json")
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={args.tp}",
               str(program), str(args.checkpoint), "--skyrl-source", str(args.skyrl_source), "--arm", arm,
               "--role", "trainer", "--rows", *map(str, args.rows), "--seeds", *map(str, args.seeds),
               "--expect-tp", str(args.tp), "--target-batch", str(args.target_batch),
               "--rounds", str(args.rounds), "--replays", "3", "--output", str(path)]
        subprocess.run(cmd, check=True)
        arms.append(json.loads(path.read_text()))
    results = summarize(arms)
    args.output.write_text(json.dumps({"arms": arms, "matched": results}, indent=2) + "\n")
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
