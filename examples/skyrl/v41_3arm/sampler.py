#!/usr/bin/env python3
"""Five-second sampler beside one arm: the four cards' memory and every compute process on them, the host's memory,
and the arm's own processes' resident memory, as JSON lines, until the job's root process exits.

    sampler.py --root PID --cards 1,2,4,5 [--period 5] > RUN/sampler.jsonl

Per sample: ``t``; ``gpu_used_mib`` per card (NVML, nvidia-smi indices); ``procs``: every compute process on those cards
classed ``ours`` (a descendant of --root), ``hold`` (the coordinator's hold.py) or ``foreign`` (anything else, with its
user and command); ``host`` (MemTotal, MemAvailable, Shmem, Cached, Dirty in GiB); ``ours_rss_gib`` and
``ours_pss_gib`` (the arm's process tree; PSS counts each shared page once over the tree, from smaps_rollup).
"""
import argparse
import json
import os
import pwd
import time


def parents():
    out = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/stat") as f:
                    s = f.read()
                out[int(d)] = int(s[s.rfind(")") + 2:].split()[1])
            except (OSError, IndexError, ValueError):
                pass
    return out


def tree(root, par):
    kids = {}
    for pid, ppid in par.items():
        kids.setdefault(ppid, []).append(pid)
    out, stack = {root}, [root]
    while stack:
        for c in kids.get(stack.pop(), []):
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def describe(pid):
    try:
        user = pwd.getpwuid(os.stat(f"/proc/{pid}").st_uid).pw_name
    except (OSError, KeyError):
        user = "?"
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()[:200]
    except OSError:
        cmd = "?"
    return user, cmd


def meminfo():
    out = {}
    with open("/proc/meminfo") as f:
        for line in f:
            name, _, value = line.partition(":")
            if name in ("MemTotal", "MemAvailable", "Shmem", "Cached", "Dirty", "AnonPages"):
                out[name] = round(int(value.split()[0]) / (1 << 20), 3)
    return out


def rss(pids):
    total_rss = total_pss = 0
    for pid in pids:
        try:
            with open(f"/proc/{pid}/smaps_rollup") as f:
                for line in f:
                    if line.startswith("Rss:"):
                        total_rss += int(line.split()[1])
                    elif line.startswith("Pss:"):
                        total_pss += int(line.split()[1])
        except OSError:
            pass
    return round(total_rss / (1 << 20), 3), round(total_pss / (1 << 20), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=int, required=True)
    ap.add_argument("--cards", required=True)
    ap.add_argument("--period", type=float, default=5.0)
    a = ap.parse_args()
    import pynvml

    pynvml.nvmlInit()
    cards = [int(c) for c in a.cards.split(",")]
    handles = {c: pynvml.nvmlDeviceGetHandleByIndex(c) for c in cards}
    while True:
        try:
            os.kill(a.root, 0)
        except OSError:
            break
        t = time.time()
        par = parents()
        ours = tree(a.root, par)
        rec = {"t": round(t, 2), "gpu_used_mib": {}, "sm_util": {}, "procs": []}
        for c, h in handles.items():
            try:
                rec["gpu_used_mib"][str(c)] = pynvml.nvmlDeviceGetMemoryInfo(h).used >> 20
                rec["sm_util"][str(c)] = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
                running = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
            except pynvml.NVMLError as exc:
                rec.setdefault("errors", []).append(f"card {c}: {exc}")
                running = []
            for r in running:
                user, cmd = describe(r.pid)
                kind = "ours" if r.pid in ours else "hold" if "hold.py" in cmd else "foreign"
                entry = {"card": c, "pid": r.pid, "mib": (r.usedGpuMemory or 0) >> 20, "kind": kind}
                if kind != "ours":
                    entry.update(user=user, cmd=cmd)
                rec["procs"].append(entry)
        rec["host"] = meminfo()
        rec["ours_rss_gib"], rec["ours_pss_gib"] = rss(ours)
        rec["ours_processes"] = len(ours)
        print(json.dumps(rec), flush=True)
        time.sleep(max(0.0, a.period - (time.time() - t)))


if __name__ == "__main__":
    main()
