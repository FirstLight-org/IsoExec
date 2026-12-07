#!/usr/bin/env python3
"""Node-wide contamination sampler, run beside a whole chain of arms (one process, not one per arm), CPU/NVML only.

    contam_sampler.py --cards 1,2,4,5 [--period 5] [--stop FILE] >> OUT.jsonl

The per-arm sampler (sampler.py) sees each card's total SM utilization only. This one separates the other users' share,
so every phase of every step can carry its contamination. Per sample (``t``):

* ``cards``: per card ``sm`` (total), ``foreign_sm`` (the sum of NVML's per-process SM utilization over foreign
  processes since the previous sample), ``foreign_n`` (foreign compute processes), ``foreign_new`` (foreign pids not
  seen on that card before), ``ours_sm`` and ``procs`` (foreign: pid, user, MiB, SM%, command).
* ``host``: ``loadavg`` (1 minute), PSI ``cpu_some``/``mem_some``/``io_some`` (avg10), MemAvailable and AnonPages (GiB).
* ``foreign_cpu`` / ``ours_cpu``: CPU cores used since the previous sample (utime + stime) by every process that is
  neither the arm's nor a hold /
  by the arm's (processes carrying V41_3ARM_RUN_ID); ``foreign_anon_gib`` / ``foreign_rss_gib``: RssAnon / VmRSS summed
  over every process that is neither the arm's nor a hold; every minute ``foreign_top`` (their five largest by RssAnon) and ``foreign_top_cpu`` (five busiest).

A process is ``ours`` when it carries V41_3ARM_RUN_ID (every arm's processes do, Ray workers included), ``hold`` for
the card holds, ``akj2`` for this user's other processes and ``foreign`` for other users'. Everything but ``ours`` and
``hold`` counts as foreign in the totals.
"""
import argparse
import json
import os
import pwd
import time

CLK = os.sysconf("SC_CLK_TCK")
ME = os.getuid()


def users():
    cache = {}

    def name(uid):
        if uid not in cache:
            try:
                cache[uid] = pwd.getpwuid(uid).pw_name
            except KeyError:
                cache[uid] = str(uid)
        return cache[uid]
    return name


def classify(pid, uid):
    """ours / hold / akj2 / foreign, cached per (pid, start time) by the caller."""
    if uid != ME:
        return "foreign"
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            env = f.read()
        if b"\0V41_3ARM_RUN_ID=" in b"\0" + env:
            return "ours"
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            if b"hold.py" in f.read():
                return "hold"
    except OSError:
        pass
    return "akj2"


def scan(kinds):
    """Every process: kind, CPU ticks, RssAnon/VmRSS (kB). Returns per-pid rows and the per-kind CPU cores and memory."""
    rows = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        pid = int(d)
        try:
            with open(f"/proc/{d}/stat") as f:
                s = f.read()
            fields = s[s.rfind(")") + 2:].split()
            ticks = int(fields[11]) + int(fields[12])
            start = int(fields[19])
            uid = os.stat(f"/proc/{d}").st_uid
            anon = rss = 0
            with open(f"/proc/{d}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss = int(line.split()[1])
                    elif line.startswith("RssAnon:"):
                        anon = int(line.split()[1])
                        break
        except (OSError, IndexError, ValueError):
            continue
        key = (pid, start)
        if key not in kinds:
            kinds[key] = classify(pid, uid)
        rows[pid] = dict(kind=kinds[key], uid=uid, ticks=ticks, start=start, anon=anon, rss=rss)
    return rows


def psi(name):
    try:
        with open(f"/proc/pressure/{name}") as f:
            return float(f.readline().split()[1].split("=")[1])
    except (OSError, IndexError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", required=True)
    ap.add_argument("--period", type=float, default=5.0)
    ap.add_argument("--stop", default="", help="exit once this file exists")
    a = ap.parse_args()
    import pynvml

    pynvml.nvmlInit()
    cards = [int(c) for c in a.cards.split(",")]
    handles = {c: pynvml.nvmlDeviceGetHandleByIndex(c) for c in cards}
    seen = {c: set() for c in cards}
    kinds, name = {}, users()
    prev, prev_t = {}, None
    last_nvml = {c: int((time.time() - a.period) * 1e6) for c in cards}
    n = 0
    while not (a.stop and os.path.exists(a.stop)):
        t = time.time()
        rows = scan(kinds)
        dt = (t - prev_t) if prev_t else None
        cpu = {"foreign": 0.0, "ours": 0.0}
        busy = []
        for pid, r in rows.items():
            p = prev.get(pid)
            if dt and p and p["start"] == r["start"]:
                cores = (r["ticks"] - p["ticks"]) / CLK / dt
                kind = "foreign" if r["kind"] == "akj2" else r["kind"]
                if kind in cpu:
                    cpu[kind] += cores
                if kind == "foreign":
                    busy.append((cores, pid))
        rec = {"t": round(t, 2), "cards": {}}
        for c, h in handles.items():
            card = {"sm": None, "foreign_sm": 0, "ours_sm": 0, "foreign_n": 0, "foreign_new": 0, "procs": []}
            try:
                card["sm"] = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
                running = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
                try:
                    samples = pynvml.nvmlDeviceGetProcessUtilization(h, last_nvml[c])
                except pynvml.NVMLError:          # no samples since the last call
                    samples = []
            except pynvml.NVMLError as exc:
                card["error"] = str(exc)
                running, samples = [], []
            sm = {}
            for s in samples:
                sm[s.pid] = max(sm.get(s.pid, 0), s.smUtil)
                last_nvml[c] = max(last_nvml[c], s.timeStamp)
            for pr in running:
                r = rows.get(pr.pid)
                kind = r["kind"] if r else "foreign"
                util = sm.get(pr.pid, 0)
                if kind == "ours":
                    card["ours_sm"] += util
                elif kind == "foreign" or kind == "akj2":
                    card["foreign_sm"] += util
                    card["foreign_n"] += 1
                    if pr.pid not in seen[c]:
                        seen[c].add(pr.pid)
                        card["foreign_new"] += 1 if n else 0
                    try:
                        with open(f"/proc/{pr.pid}/cmdline", "rb") as f:
                            cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()[:160]
                    except OSError:
                        cmd = "?"
                    card["procs"].append(dict(pid=pr.pid, user=name(r["uid"]) if r else "?", kind=kind,
                                              mib=(pr.usedGpuMemory or 0) >> 20, sm=util, cmd=cmd))
            rec["cards"][str(c)] = card
        host = {}
        try:
            host["loadavg"] = float(open("/proc/loadavg").read().split()[0])
        except (OSError, ValueError):
            pass
        for k in ("cpu", "memory", "io"):
            host[f"{k[:3]}_some"] = psi(k)
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in ("MemAvailable", "AnonPages"):
                    host[k] = round(int(v.split()[0]) / (1 << 20), 2)
        rec["host"] = host
        foreign = [r for r in rows.values() if r["kind"] in ("foreign", "akj2")]
        rec["foreign_anon_gib"] = round(sum(r["anon"] for r in foreign) / (1 << 20), 2)
        rec["foreign_rss_gib"] = round(sum(r["rss"] for r in foreign) / (1 << 20), 2)
        rec["foreign_cpu"] = round(cpu["foreign"], 1) if dt else None
        rec["ours_cpu"] = round(cpu["ours"], 1) if dt else None
        if n % 12 == 0:
            top = sorted(((r["anon"], pid) for pid, r in rows.items() if r["kind"] in ("foreign", "akj2")), reverse=True)[:5]
            rec["foreign_top"] = [dict(pid=pid, user=name(rows[pid]["uid"]), anon_gib=round(an / (1 << 20), 1))
                                  for an, pid in top]
            rec["foreign_top_cpu"] = [dict(pid=pid, user=name(rows[pid]["uid"]), cores=round(co, 1))
                                      for co, pid in sorted(busy, reverse=True)[:5]]
        prev, prev_t = rows, t
        n += 1
        print(json.dumps(rec), flush=True)
        time.sleep(max(0.0, a.period - (time.time() - t)))


if __name__ == "__main__":
    main()
