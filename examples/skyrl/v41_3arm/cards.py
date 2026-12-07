#!/usr/bin/env python3
"""The four cards around an arm: who is on them, and waiting for the previous holder's leftovers.

    cards.py snapshot --cards 1,2,4,5                       JSON: each card's memory, clocks, and compute processes
    cards.py wait-leftovers --cards 1,2,4,5 [--timeout S] [--run-id ID]
        waits until no compute process of this user is on the cards except the coordinator's hold.py (with --run-id:
        except processes not carrying that V41_3ARM_RUN_ID); prints what it waited for and what remained
"""
import argparse
import json
import os
import pwd
import sys
import time


def processes(cards):
    import pynvml

    pynvml.nvmlInit()
    out = []
    for c in cards:
        h = pynvml.nvmlDeviceGetHandleByIndex(c)
        for r in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
            try:
                user = pwd.getpwuid(os.stat(f"/proc/{r.pid}").st_uid).pw_name
                with open(f"/proc/{r.pid}/cmdline", "rb") as f:
                    cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()[:200]
            except (OSError, KeyError):
                user, cmd = "?", "?"
            out.append(dict(card=c, pid=r.pid, mib=(r.usedGpuMemory or 0) >> 20, user=user, cmd=cmd))
    return out


def run_id(pid):
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            for item in f.read().split(b"\0"):
                if item.startswith(b"V41_3ARM_RUN_ID="):
                    return item.split(b"=", 1)[1].decode()
    except OSError:
        return None
    return None


def snapshot(cards):
    import pynvml

    pynvml.nvmlInit()
    out = dict(t=time.time(), cards={})
    for c in cards:
        h = pynvml.nvmlDeviceGetHandleByIndex(c)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        out["cards"][c] = dict(uuid=pynvml.nvmlDeviceGetUUID(h), used_mib=mem.used >> 20, total_mib=mem.total >> 20,
                               sm_clock=pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
                               temperature=pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
                               throttle=pynvml.nvmlDeviceGetCurrentClocksEventReasons(h))
    out["processes"] = processes(cards)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("snapshot", "wait-leftovers"))
    ap.add_argument("--cards", required=True)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--run-id")
    a = ap.parse_args()
    cards = [int(c) for c in a.cards.split(",")]
    if a.command == "snapshot":
        print(json.dumps(snapshot(cards), indent=1))
        return 0
    me = pwd.getpwuid(os.getuid()).pw_name

    def leftovers():
        procs = [p for p in processes(cards) if p["user"] == me and "hold.py" not in p["cmd"] and p["pid"] != os.getpid()]
        if a.run_id:
            procs = [p for p in procs if run_id(p["pid"]) == a.run_id]
        return procs

    t0 = time.time()
    first = leftovers()
    left = first
    while left and time.time() - t0 < a.timeout:
        time.sleep(5)
        left = leftovers()
    print(json.dumps(dict(t=time.strftime("%FT%T"), waited_s=round(time.time() - t0, 1), at_start=first,
                          remaining=left)))
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
