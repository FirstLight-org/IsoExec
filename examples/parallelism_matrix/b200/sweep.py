#!/usr/bin/env python3
"""Run cases concurrently on disjoint GPUs of one 8xB200 node.

    sweep.py STAGE RUN ATTEMPT CASE_ID [CASE_ID ...] [--gpus 0,1,...,7]

Cases start in the given order (first fit; a later case may start while an earlier, larger one
waits for GPUs). When the sweep includes vllm-enabled-base, Enabled scoring cases wait for it. Each case gets its own CUDA_VISIBLE_DEVICES set and runs b200/run_case.sh. Before a
case starts, its GPUs must hold no compute process (the node is shared; a foreign process stops the
sweep instead of being touched). Nothing is retried. One line per case goes to
RUN/logs/sweep-ATTEMPT.tsv.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cases


def busy_gpus() -> set[int]:
    """Indices of GPUs that hold any compute process or more than 2 GiB of memory."""
    uuids = {}
    for line in subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, check=True).stdout.splitlines():
        index, uuid, used = (x.strip() for x in line.split(","))
        uuids[uuid] = (int(index), int(used))
    busy = {i for i, used in uuids.values() if used > 2048}
    for line in subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                               capture_output=True, text=True, check=True).stdout.splitlines():
        if line.strip():
            busy.add(uuids[line.split(",")[0].strip()][0])
    return busy


def reference_ready(run: Path, attempt: str) -> bool:
    """Enabled scoring reads vllm-enabled-base (PM_EARLY_SCORING); wait for this attempt's run of it
    whenever this sweep also runs it, so scoring and `plan.py consistency` use the same output."""
    if not any(c.case_id == REFERENCE for c in SWEEP):
        return True
    import plan

    found = plan.latest_ok(run, "inference", REFERENCE)
    return found is not None and found.name == f"{REFERENCE}.{attempt}"


REFERENCE = "vllm-enabled-base"
SWEEP: list = []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage")
    parser.add_argument("run")
    parser.add_argument("attempt")
    parser.add_argument("case_ids", nargs="+")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    args = parser.parse_args(argv)
    pool = [int(g) for g in args.gpus.split(",")]
    todo = [cases.by_id(c) for c in args.case_ids]
    SWEEP.extend(todo)
    for c in todo:
        if c.gpus > len(pool):
            sys.exit(f"{c.case_id} needs {c.gpus} GPUs; pool has {len(pool)}")
    run = Path(args.run)
    (run / "logs").mkdir(parents=True, exist_ok=True)
    summary = run / "logs" / f"sweep-{args.attempt}.tsv"
    free = list(pool)
    running: dict[subprocess.Popen, tuple[cases.Case, list[int], float]] = {}
    failed = 0
    while todo or running:
        for proc in [p for p in running if p.poll() is not None]:
            case, gpus, start = running.pop(proc)
            free = sorted(free + gpus)
            line = "\t".join([datetime.now(timezone.utc).isoformat(timespec="seconds"), case.case_id, args.attempt,
                              str(proc.returncode), f"{time.time() - start:.0f}s", ",".join(map(str, gpus))])
            print("[sweep] done", line, flush=True)
            with summary.open("a") as f:
                f.write(line + "\n")
            failed |= proc.returncode != 0
        started = False
        for case in list(todo):
            if case.gpus > len(free):
                continue
            if case.phase == "scoring" and case.mode == "enabled" and not reference_ready(run, args.attempt):
                continue
            # Our own processes only ever hold GPUs outside `free`.
            # GPUs a finished case just released can take a moment to drain; wait up to 3 minutes.
            for _ in range(12):
                foreign = busy_gpus() & set(free)
                if not foreign:
                    break
                time.sleep(15)
            if foreign:
                print(f"[sweep] GPUs {sorted(foreign)} are in use by a process this sweep did not start; "
                      f"waiting for running cases, then stopping", flush=True)
                todo.clear()
                break
            gpus, free = free[:case.gpus], free[case.gpus:]
            env = {**__import__("os").environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus))}
            proc = subprocess.Popen([str(HERE / "run_case.sh"), args.stage, args.run, case.case_id, args.attempt],
                                    env=env)
            running[proc] = (case, gpus, time.time())
            todo.remove(case)
            print(f"[sweep] start {case.case_id} on GPUs {gpus}", flush=True)
            started = True
            time.sleep(20)  # stagger engine startup (checkpoint reads, port picks)
        if not started:
            time.sleep(10)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
