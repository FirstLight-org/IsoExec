#!/usr/bin/env python3
"""Clean-timing campaign after the three-arm chain: the timed arms again, round-robin, back to back, until told to stop.

    timing_campaign.py --curve RUNS/NAME [--after-pid PID] [--dry]

Environment as for final_sequence.sh: V41_3ARM_ROOT, PY, ISOEXEC_PIN, SKYRL_PIN, SKYRL_SRC (the chain's pins and
checkouts), HARNESS (the pinned checkout's harness directory: its run_v41_3arm.sh launches every run).

It waits for the chain (PID gone, RUNS/NAME.status.log ending in "done - PASSED"; anything else: it does not start),
then runs rounds rNN: isoexec, native-fq, native-bf16, each `run_v41_3arm.sh ARM --name timing-rNN --final`, the
curve runs' own launch at the same pins (10 updates; step 1 is the warm-up), until RUNS/timing.stop exists (checked
before every run); while RUNS/timing.hold exists it starts nothing (HELD lines every 10 min). Before a run: / and /raid must have >= 20 GB free (else PAUSED until they do), then the chain's
host-RAM admission (MemAvailable >= the arm's peak + 150 GiB for 2 min, no other user's process >= 600 GiB RSS), then
the card holds are released. After it: holds back up, the chain's verdict (report.run_verdict: rc 0, gate PASS,
acceptance PASS judged on the compiled artifacts, provenance without problems) and provenance equal to the curve's
first arm's (provenance.py compare). A run that fails is set aside as ARM.failed-HHMMSS with CAUSE.txt and the campaign
goes on; the same arm failing twice in a row stops it. After every run the report of the curve root is regenerated:
its clean-timing table counts the clean steps of every passed run, curve and campaign alike.

Status: RUNS/timing.status.log (one line per event; MILESTONE when an arm's clean counted steps reach 8, 16 or 32,
SUMMARY every 2 h with the counts and clean medians) and RUNS/timing.status.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report  # noqa: E402
import spec  # noqa: E402

ARMS = ["isoexec", "native-fq", "native-bf16"]
PEAK_GIB = {"isoexec": 900, "native-fq": 811, "native-bf16": 806}   # the chain driver's host-memory peaks
MARGIN_GIB, ADMIT_WINDOW_S, FOREIGN_RSS_GIB = 150, 120, 600
DISK_MIN_GB = 20
MILESTONES = (8, 16, 32)
SUMMARY_EVERY_S = 2 * 3600
HOLD_CARDS, HOLD_GIB = (1, 2, 4, 5), 150


class Campaign:
    def __init__(self, a):
        self.a = a
        self.curve = Path(a.curve).resolve()
        self.runs = self.curve.parent
        self.harness = Path(os.environ.get("HARNESS") or HERE).resolve()
        self.py = os.environ.get("PY", sys.executable)
        # a dry pass writes its status, host-memory log and report under --dry-output, never beside the real runs
        self.out = Path(a.dry_output) if a.dry else self.runs
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out / "timing.status.log"
        self.state_path = self.out / "timing.status.json"
        self.stop_path = self.runs / "timing.stop"
        self.hold_path = self.runs / "timing.hold"
        self.hold_dir = Path(os.environ.get("HOLD_DIR") or Path(os.environ.get("V41_3ARM_ROOT", self.runs.parent)) / "holds")
        self.state = json.loads(self.state_path.read_text()) if self.state_path.is_file() else {}
        self.state.setdefault("milestones", {arm: [] for arm in ARMS})
        self.state.setdefault("last_summary", 0)
        self.state.setdefault("failures", {arm: 0 for arm in ARMS})

    # ------------------------------------------------------------------------------------------------- status
    def note(self, what: str, arm: str, state: str, detail: str = ""):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {what} {arm} {state}{' ' + detail if detail else ''}"
        print(line, flush=True)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")
        self.state.update(updated=time.strftime("%Y-%m-%dT%H:%M:%S"), last=line)
        self.save()

    def save(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1) + "\n")
        tmp.replace(self.state_path)

    # ------------------------------------------------------------------------------------------- the chain
    def wait_for_chain(self) -> bool:
        if self.a.after_pid:
            self.note("chain", "-", "WAITING", f"for the chain driver (pid {self.a.after_pid}) to end")
            while Path(f"/proc/{self.a.after_pid}").exists():
                time.sleep(30)
        log = self.runs / f"{self.curve.name}.status.log"
        last = log.read_text().strip().splitlines()[-1] if log.is_file() else ""
        if " done - PASSED" not in last:
            self.note("chain", "-", "STOPPED", f"the chain did not pass, the campaign does not start (last line: {last[:200]})")
            return False
        return True

    def wait_hold(self, what: str, arm: str):
        """While RUNS/timing.hold exists (the coordinator lends the cards out), start nothing; a line every 10 min."""
        if not self.hold_path.exists():
            return
        since = last = time.time()
        self.note(what, arm, "HELD", f"{self.hold_path} exists: {self.hold_path.read_text().strip()[:200]}")
        if self.a.dry:
            return
        while self.hold_path.exists() and not self.stop_path.exists():
            time.sleep(30)
            if time.time() - last >= 600:
                last = time.time()
                self.note(what, arm, "HELD", f"for {time.time() - since:.0f} s ({self.hold_path})")
        self.note(what, arm, "RESUMED", f"{self.hold_path} gone after {time.time() - since:.0f} s")

    # ------------------------------------------------------------------------------------------- admission
    def disk_ok(self) -> bool:
        def free():
            return {fs: shutil.disk_usage(fs).free / 1e9 for fs in ("/", "/raid")}
        f, since = free(), time.time()
        low = {fs: v for fs, v in f.items() if v < DISK_MIN_GB}
        if not low:
            return True
        self.note("disk", "-", "PAUSED", ", ".join(f"{fs} {v:.0f} GB free < {DISK_MIN_GB}" for fs, v in low.items()))
        if self.a.dry:
            return False
        last = time.time()
        while low:
            if self.stop_path.exists():
                return False
            time.sleep(60)
            f = free()
            low = {fs: v for fs, v in f.items() if v < DISK_MIN_GB}
            if low and time.time() - last >= 600:
                last = time.time()
                self.note("disk", "-", "PAUSED", ", ".join(f"{fs} {v:.0f} GB free" for fs, v in low.items()))
        self.note("disk", "-", "RESUMED", f"after {time.time() - since:.0f} s: " + ", ".join(f"{fs} {v:.0f} GB free" for fs, v in f.items()))
        return True

    @staticmethod
    def avail_gib() -> int:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1048576
        return 0

    @staticmethod
    def foreign_big() -> str:
        """Other users' processes at or above FOREIGN_RSS_GIB of RSS: user:pid:GiB."""
        out = subprocess.run(["ps", "-eo", "user:20,pid,rss", "--no-headers", "--sort=-rss"], capture_output=True,
                             text=True).stdout.splitlines()[:20]
        me = os.environ.get("USER") or subprocess.run(["id", "-un"], capture_output=True, text=True).stdout.strip()
        big = []
        for line in out:
            user, pid, rss = line.split()[:3]
            if user != me and int(rss) / 1048576 >= FOREIGN_RSS_GIB:
                big.append(f"{user}:{pid}:{int(rss) / 1048576:.0f}GiB")
        return " ".join(big)

    def admit(self, arm: str, where: str):
        need = PEAK_GIB[arm] + MARGIN_GIB
        start = last = time.time()
        since = None
        while True:
            avail, big = self.avail_gib(), self.foreign_big()
            with open(self.out / "timing.hostmem.log", "a") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {where} {arm} need {need} avail {avail} big [{big}]\n")
            if avail >= need:
                since = since or time.time()
                if (time.time() - since >= ADMIT_WINDOW_S or self.a.dry) and not big:
                    window = "now (dry: one check)" if self.a.dry else f"for {ADMIT_WINDOW_S} s"
                    self.note(where, arm, "ADMITTED", f"host RAM: MemAvailable {avail} GiB >= {need} {window}, no "
                              f"foreign process >= {FOREIGN_RSS_GIB} GiB RSS (waited {time.time() - start:.0f} s)")
                    return
            else:
                since = None
            if self.a.dry:
                self.note(where, arm, "WAITING", f"host RAM: MemAvailable {avail} GiB (need {need}), foreign big [{big}]")
                return
            if time.time() - last >= 600:
                last = time.time()
                self.note(where, arm, "WAITING", f"host RAM: MemAvailable {avail} GiB (need {need}), foreign >= "
                          f"{FOREIGN_RSS_GIB} GiB: [{big}]")
            time.sleep(10)

    # ------------------------------------------------------------------------------------------- holds
    def hold_live(self, card: int) -> bool:
        pidf = self.hold_dir / f"gpu{card}" / "daemon.pid"
        try:
            return Path(f"/proc/{int(pidf.read_text())}").exists()
        except (OSError, ValueError):
            return False

    def holds_up(self):
        if self.a.no_holds:
            return
        script = self.harness / "hold_card.sh"
        for c in HOLD_CARDS:
            (self.hold_dir / f"gpu{c}").mkdir(parents=True, exist_ok=True)
            (self.hold_dir / f"gpu{c}" / "release").unlink(missing_ok=True)
            if not self.hold_live(c):
                subprocess.Popen(["setsid", "-f", "bash", str(script), str(c), str(HOLD_GIB)],
                                 env=dict(os.environ, HOLD_DIR=str(self.hold_dir)), stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).wait()
        self.note("holds", "-", "UP", f"cards {' '.join(map(str, HOLD_CARDS))}, {HOLD_GIB} GiB each")

    def holds_down(self) -> bool:
        if self.a.no_holds:
            return True
        for c in HOLD_CARDS:
            (self.hold_dir / f"gpu{c}").mkdir(parents=True, exist_ok=True)
            (self.hold_dir / f"gpu{c}" / "release").touch()
        t0 = time.time()
        while any(self.hold_live(c) for c in HOLD_CARDS):
            if time.time() - t0 > 300:
                self.note("holds", "-", "FAILED", "holders did not exit within 300 s")
                return False
            time.sleep(2)
        if subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", f"hold.py {HOLD_GIB} {self.hold_dir}/"],
                          capture_output=True).returncode == 0:
            self.note("holds", "-", "FAILED", f"a hold.py of {self.hold_dir} is still running")
            return False
        self.note("holds", "-", "RELEASED", f"after {time.time() - t0:.0f} s")
        return True

    # ------------------------------------------------------------------------------------------- one run
    def launch(self, arm: str, where: str) -> list[str]:
        run = self.runs / where / arm
        args = [self.a.launcher or str(self.harness / "run_v41_3arm.sh"), arm, "--name", where, "--final",
                "--wait-locks", "3600", "--hard-timeout", "16200"]
        env = dict(os.environ, TPU_VISIBLE_CHIPS="")
        with open(self.runs / f"{where}.{arm}.launcher.log", "w") as log:
            rc = subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        problems = report.run_verdict(run) if run.is_dir() else ["no run directory"]
        if not problems:
            cmp = subprocess.run([self.py, str(self.harness / "provenance.py"), "compare", str(self.curve / ARMS[0]),
                                  str(run)], capture_output=True, text=True)
            Path(f"{run}.provenance-compare.txt").write_text(cmp.stdout + cmp.stderr)
            if cmp.returncode != 0:
                problems.append(f"provenance differs from {self.curve.name}/{ARMS[0]} ({run}.provenance-compare.txt)")
        return [f"launcher rc {rc}"] + problems if problems else []

    def set_aside(self, run: Path, problems: list[str]) -> Path:
        dest = run.with_name(f"{run.name}.failed-{time.strftime('%H%M%S')}")
        run.rename(dest)
        (dest / "CAUSE.txt").write_text(f"Set aside {time.strftime('%Y-%m-%dT%H:%M:%S')} by the timing campaign: "
                                        f"{'; '.join(problems)}\n")
        log = self.runs / f"{run.parent.name}.{run.name}.launcher.log"
        if log.is_file():
            log.rename(dest / "launcher.log")
        return dest

    # ------------------------------------------------------------------------------------------- counting
    def count(self) -> dict:
        side = report.read_jsonl(self.curve.with_name(self.curve.name + ".contam.jsonl"))
        clean = report.clean_steps(self.curve, ARMS, side, 2)
        return {arm: dict(n=len(clean[arm]["rows"]),
                          medians={c: report.median([r.get(c) for _, r in clean[arm]["rows"]])
                                   for c in ("step_s", "train_fwd_bwd_s", "generate_s", "sync_s")})
                for arm in ARMS}

    def regenerate_report(self):
        out = self.out / "report" if self.a.dry else self.curve
        out.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([self.py, str(HERE / "report.py"), str(self.curve), "--arms", ",".join(ARMS),
                            "--output-dir", str(out)], capture_output=True, text=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        (out / "report.log").write_text(r.stdout + r.stderr)

    def progress(self):
        counts = self.count()
        self.state["counts"] = counts
        text = "; ".join(f"{arm} {c['n']} clean (median step {report.fmt(c['medians']['step_s'])} s, fwd-bwd "
                         f"{report.fmt(c['medians']['train_fwd_bwd_s'])} s)" for arm, c in counts.items())
        for arm, c in counts.items():
            for m in MILESTONES:
                if c["n"] >= m and m not in self.state["milestones"][arm]:
                    self.state["milestones"][arm].append(m)
                    self.note("clean", arm, "MILESTONE", f"{m} clean counted steps reached; {text}")
        if time.time() - self.state["last_summary"] >= SUMMARY_EVERY_S:
            self.state["last_summary"] = time.time()
            self.note("clean", "-", "SUMMARY", text)
        self.save()

    # ------------------------------------------------------------------------------------------- the loop
    def next_slot(self) -> tuple[int, str]:
        """The first (round, arm) without a passed or set-aside run."""
        r = 1
        while True:
            where = self.runs / f"timing-r{r:02d}"
            for arm in ARMS:
                if not (where / arm).exists() and not list(where.glob(f"{arm}.failed-*")):
                    return r, arm
            r += 1

    def run(self) -> int:
        if not self.a.dry and not self.wait_for_chain():
            return 1
        self.wait_hold("start", "-")
        self.note("start", "-", "RUNNING", f"IsoExec {os.environ.get('ISOEXEC_PIN')}, SkyRL {os.environ.get('SKYRL_PIN')}; "
                  f"curve {self.curve}; harness {self.harness}; analysis {HERE}; stop file {self.stop_path}")
        self.state["runs_this_start"] = 0
        self.regenerate_report()
        self.progress()
        self.holds_up()
        while not self.stop_path.exists():
            r, arm = self.next_slot()
            where = f"timing-r{r:02d}"
            self.wait_hold(where, arm)
            if self.a.dry and self.hold_path.exists():
                break
            if not self.disk_ok():
                if self.a.dry:
                    break
                continue
            self.admit(arm, where)
            if self.hold_path.exists() and not self.a.dry:
                continue                                    # held while it waited for host RAM: wait, then admit again
            if self.stop_path.exists() or (self.a.max_runs is not None and self.state["runs_this_start"] >= self.a.max_runs):
                break
            if not self.holds_down():
                return 1
            self.note(where, arm, "RUNNING", str(self.runs / where / arm))
            problems = self.launch(arm, where)
            self.state["runs_this_start"] += 1
            self.holds_up()
            if problems:
                dest = self.set_aside(self.runs / where / arm, problems) if (self.runs / where / arm).exists() else None
                self.state["failures"][arm] = self.state["failures"].get(arm, 0) + 1
                self.note(where, arm, "FAILED", f"{'; '.join(problems)[:400]}; set aside as {dest}")
                if self.state["failures"][arm] >= 2:
                    self.note("stop", arm, "STOPPED", f"{arm} failed twice in a row")
                    return 1
            else:
                self.state["failures"][arm] = 0
                self.note(where, arm, "PASSED", "rc 0, gate PASS, acceptance PASS, provenance equal to the curve's")
            self.regenerate_report()
            self.progress()
        self.note("stop", "-", "STOPPED", f"stop file {self.stop_path}" if self.stop_path.exists() else "run limit")
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curve", required=True, help="the chain's timed root, RUNS/NAME")
    ap.add_argument("--after-pid", type=int, help="the chain driver's pid: start when it has ended")
    ap.add_argument("--dry", action="store_true", help="no waiting, no holds, no status files: one pass that checks "
                                                       "disk and host RAM, counts the clean steps and writes the report "
                                                       "to --dry-output; with --launcher, runs through it")
    ap.add_argument("--dry-output", default="/tmp/timing-campaign-dry")
    ap.add_argument("--launcher", help="(tests) launch through this script instead of the harness's run_v41_3arm.sh")
    ap.add_argument("--no-holds", action="store_true", help="(tests) leave the card holds alone")
    ap.add_argument("--max-runs", type=int, help="(tests) stop after this many runs")
    a = ap.parse_args()
    if a.dry and not a.launcher:
        a.max_runs = 0
    if a.dry:
        a.no_holds = True
    for v in ("ISOEXEC_PIN", "SKYRL_PIN"):
        if not re.fullmatch(r"[0-9a-f]{40}", os.environ.get(v, "")):
            print(f"{v} must be a full 40-hex commit", file=sys.stderr)
            return 2
    return Campaign(a).run()


if __name__ == "__main__":
    sys.exit(main())
