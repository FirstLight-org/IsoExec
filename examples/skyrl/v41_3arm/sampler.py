#!/usr/bin/env python3
"""Five-second sampler beside one arm: the four cards' memory and every compute process on them, the host's memory,
and the arm's own processes' resident memory, as JSON lines, until the job's root process exits.

    sampler.py --root PID --cards 1,2,4,5 [--period 5] > RUN/sampler.jsonl

Per sample: ``t``; ``gpu_used_mib`` per card (NVML, nvidia-smi indices); ``procs``: every compute process on those cards
classed ``ours`` (a descendant of --root, or carrying the arm's V41_3ARM_RUN_ID), ``hold`` (the coordinator's hold.py) or ``foreign`` (anything else, with its
user and command); ``host`` (MemTotal, MemAvailable, Shmem, Cached, Dirty in GiB); ``ours_rss_gib`` and
``ours_pss_gib`` (the arm's process tree; PSS counts each shared page once over the tree, from smaps_rollup). Every
minute also ``shared`` (the arm's shared /dev/shm, memfd and deleted-file mappings over 64 MiB: size and how many of
its processes map each), ``top_rss`` (its eight largest processes) and ``dev_shm_used_gib``. Contamination per
sample: ``foreign_new`` (per card, foreign compute processes not seen on that card before: CUDA-context churn, which slows
every card's driver calls, e.g. a TP4 trainer's frees and weight transfers), ``nvml_s`` (the sample's NVML calls: their
latency rises with that contention) and ``loadavg`` (1-minute).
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


RUN_ID = os.environ.get("V41_3ARM_RUN_ID", "")


def carries_run_id(pid) -> bool:
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            return f"V41_3ARM_RUN_ID={RUN_ID}".encode() in f.read().split(b"\0")
    except OSError:
        return False


def shared_segments(pids):
    """Shared file-backed mappings of the arm's processes (/dev/shm files, memfds, deleted files) larger than 64 MiB:
    each segment's size (largest mapping seen) and how many of the arm's processes map it."""
    seen = {}
    for pid in pids:
        try:
            with open(f"/proc/{pid}/maps") as f:
                lines = f.readlines()
        except OSError:
            continue
        sizes = {}
        for line in lines:
            parts = line.split(None, 5)
            if len(parts) < 6 or "s" not in parts[1]:
                continue
            name = parts[5].strip()
            if not (name.startswith("/dev/shm/") or name.startswith("/memfd:") or name.endswith("(deleted)")):
                continue
            if name.startswith("/dev/zero"):       # anonymous shared memory (e.g. pinned host buffers): per process
                name = f"/dev/zero pid {pid}"
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            sizes[name] = sizes.get(name, 0) + hi - lo
        for name, size in sizes.items():
            if size >= 64 << 20:
                e = seen.setdefault(name, dict(gib=0.0, processes=0))
                e["gib"] = max(e["gib"], round(size / (1 << 30), 3))
                e["processes"] += 1
    return seen


def top_rss(pids, k=8):
    out = []
    for pid in pids:
        try:
            with open(f"/proc/{pid}/status") as f:
                rss = next((int(l.split()[1]) for l in f if l.startswith("VmRSS:")), 0)
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()[:100]
        except OSError:
            continue
        out.append((rss, pid, cmd))
    return [dict(pid=p, rss_gib=round(r / (1 << 20), 2), cmd=c) for r, p, c in sorted(out, reverse=True)[:k]]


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
    seen = {c: set() for c in cards}       # foreign pids seen per card
    n = 0
    while True:
        try:
            os.kill(a.root, 0)
        except OSError:
            break
        t = time.time()
        par = parents()
        ours = tree(a.root, par)
        rec = {"t": round(t, 2), "gpu_used_mib": {}, "sm_util": {}, "procs": [], "foreign_new": {}}
        nvml_s = 0.0
        for c, h in handles.items():
            t_nvml = time.perf_counter()
            try:
                rec["gpu_used_mib"][str(c)] = pynvml.nvmlDeviceGetMemoryInfo(h).used >> 20
                rec["sm_util"][str(c)] = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
                running = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
            except pynvml.NVMLError as exc:
                rec.setdefault("errors", []).append(f"card {c}: {exc}")
                running = []
            nvml_s += time.perf_counter() - t_nvml
            new = 0
            for r in running:
                user, cmd = describe(r.pid)
                mine = r.pid in ours or (RUN_ID and carries_run_id(r.pid))     # Ray workers may leave the tree
                kind = "ours" if mine else "hold" if "hold.py" in cmd else "foreign"
                entry = {"card": c, "pid": r.pid, "mib": (r.usedGpuMemory or 0) >> 20, "kind": kind}
                if kind != "ours":
                    entry.update(user=user, cmd=cmd)
                if kind == "foreign" and r.pid not in seen[c]:
                    seen[c].add(r.pid)
                    new += 1 if n else 0          # the first sample's processes were there before the arm
                rec["procs"].append(entry)
            rec["foreign_new"][str(c)] = new
        rec["nvml_s"] = round(nvml_s, 4)
        try:
            rec["loadavg"] = float(open("/proc/loadavg").read().split()[0])
        except (OSError, ValueError):
            pass
        rec["host"] = meminfo()
        rec["ours_rss_gib"], rec["ours_pss_gib"] = rss(ours)
        rec["ours_processes"] = len(ours)
        if n % 12 == 0:      # every minute: what holds host memory (Engram tables: /dev/shm, memfd, or anonymous)
            rec["shared"] = shared_segments(ours)
            rec["top_rss"] = top_rss(ours)
            try:
                st = os.statvfs("/dev/shm")
                rec["dev_shm_used_gib"] = round((st.f_blocks - st.f_bfree) * st.f_frsize / (1 << 30), 3)
            except OSError:
                pass
        n += 1
        print(json.dumps(rec), flush=True)
        time.sleep(max(0.0, a.period - (time.time() - t)))


if __name__ == "__main__":
    main()
