#!/usr/bin/env python3
"""Report of the three-arm comparison: per-step table, steps 2..N means and ratios vs native-bf16, memory and foreign
processes per phase, curves on shared axes.

    report.py RUN_ROOT [--arms native-bf16,isoexec,native-fq] [--output-dir DIR] [--wandb]
        RUN_ROOT/<arm>/{steps.jsonl, coordinator.log, skyrl.log, sampler.jsonl, gate.json, acceptance.json}
        -> DIR/report.md, steps.csv, summary.csv, memory.csv, foreign.csv, curves.png, curves.csv, host-memory.json

Per step: generate / score (fwd_logprobs_values_reward) / train forward-backward / optimizer / weight-sync / step
seconds, rollout tok/s, trainer-vs-rollout logprob mismatch (mean |d|, max, tokens differing of audited), loss, grad
norm, reward, entropy, response length. Phases (from SkyRL's Started/Finished timer lines): init (before the first
step), generate, score, train, sync; per phase the peak card memory (the arm's own processes and the card total) and
the peak host memory (the arm's PSS, the host's lowest MemAvailable), and every process on the cards that is neither
the arm's nor the coordinator's hold (5 s samples). Host memory: the engines' Engram copies (native vLLM's per-rank pinned
offload from its log lines, IsoExec's shared /dev/shm or memfd segments from the sampler) over one copy's size. --wandb logs the tables and the figure to one W&B run (the key
comes from ~/.config/isoexec/wandb.env or WANDB_API_KEY; it is never printed).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spec  # noqa: E402


def dig(d, path, default=None):
    for part in path.split("."):
        if not isinstance(d, dict) or part not in d:
            return default
        d = d[part]
    return d

COLUMNS = [  # (column, steps.jsonl key or callable)
    ("generate_s", "timing/generate"),
    ("score_s", "timing/fwd_logprobs_values_reward"),
    ("train_fwd_bwd_s", "timing/policy_forward_backward"),
    ("optimizer_s", "timing/policy_optim_step"),
    ("train_other_s", lambda d: _minus(d.get("timing/train_critic_and_policy"), d.get("timing/policy_train"))),
    ("sync_s", "timing/sync_weights"),
    ("sync_transfer_s", "timing/sync_weights_only_transfer"),
    ("step_s", "timing/step"),
    ("rollout_tok_s", "generate/tokens_per_second"),
    ("mismatch_mean", "policy/rollout_train_logprobs_abs_diff_mean"),
    ("mismatch_max", "policy/rollout_train_logprobs_abs_diff_max"),
    ("tokens_differing", "policy/rollout_train_mismatched_tokens"),
    ("tokens_audited", "policy/rollout_train_audited_tokens"),
    ("loss", "policy/final_loss"),
    ("grad_norm", "policy/grad_norm"),
    ("reward", "reward/avg_raw_reward"),
    ("pass_at_k", "reward/avg_pass_at_4"),
    ("advantage_abs", "loss/avg_raw_advantages_abs"),
    ("policy_loss", "policy/policy_loss"),
    ("responses_at_cap", "generate/responses_at_length_cap"),
    ("responses", "generate/returned_response_count"),
    ("entropy", "policy/policy_entropy"),
    ("response_length", "generate/avg_num_tokens"),
    ("trainer_peak_alloc_gb", "policy/peak_mem_allocated_gb_max"),
    ("foreign_churn_per_min", lambda d: None),     # from the sampler (contamination): filled per step
    ("nvml_s_max", lambda d: None),
    ("contaminated", lambda d: None),
]
CURVES = [("loss", "loss"), ("grad_norm", "grad norm"), ("reward", "reward"), ("entropy", "entropy"),
          ("mismatch_mean", "logprob mismatch mean |d|"), ("step_s", "step time (s)")]
ANSI = re.compile(r"\x1b\[[0-9;]*m")
TIMER = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+) \|.*?(Started|Finished): '([^']+)'")
AUDIT = re.compile(r"Rollout audit step (\d+): (\d+) of (\d+) differ; mean=(\S+) max=(\S+)")
PHASES = {"generate": "generate", "fwd_logprobs_values_reward": "score", "train_critic_and_policy": "train",
          "sync_weights": "sync"}


def _minus(a, b):
    return a - b if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None


def learning_signal(arm: str, steps: list[dict]) -> str | None:
    """A plain statement when the updates carried no reward signal (GRPO advantages all zero)."""
    if not steps:
        return None
    zero = [r for r in steps if r.get("reward") == 0 and r.get("advantage_abs") == 0]
    if len(zero) != len(steps):
        return None
    capped = sum(r.get("responses_at_cap") or 0 for r in steps)
    total = sum(r.get("responses") or 0 for r in steps)
    return (f"{arm}: in all {len(steps)} updates the reward is 0 for every response ({capped} of {total} responses "
            "stopped at max_generate), so every GRPO advantage is 0 and policy_loss is 0: the update trains only the "
            "entropy term (loss = -entropy coefficient x entropy). Losses, gradients and step times are those of an "
            "entropy-only update; reward curves carry no information.")


MISMATCH_BINS = [("bitwise equal", None), ("<= 1e-6", 1e-6), ("<= 1e-4", 1e-4), ("<= 1e-2", 1e-2), ("<= 0.1", 0.1),
                 ("<= 1", 1.0), ("> 1", math.inf)]


def rollouts(run: Path) -> dict:
    """RUN/rollouts (the probe's per-step dumps): per-token |trainer - rollout| log-prob histogram over loss-mask tokens,
    the writer's cost, and decoded samples of the first and last step."""
    import gzip

    d = run / "rollouts"
    steps = sorted(int(p.name[5:8]) for p in d.glob("step_*.npz")) if d.is_dir() else []
    hist = {label: 0 for label, _ in MISMATCH_BINS}
    tokens = 0
    try:
        import numpy as np

        for s in steps:
            z = np.load(d / f"step_{s:03d}.npz")
            m = z["loss_mask"] > 0
            tr, ro = z["trainer_logprobs"], z["rollout_logprobs"]
            if tr.shape != m.shape or ro.shape != m.shape:
                continue
            tr, ro = tr[m], ro[m]
            same = tr.view(np.int32) == ro.view(np.int32)
            diff = np.abs(tr.astype(np.float64) - ro.astype(np.float64))[~same]
            hist["bitwise equal"] += int(same.sum())
            lo = 0.0
            for label, hi in MISMATCH_BINS[1:]:
                hist[label] += int(((diff > lo) & (diff <= hi)).sum())
                lo = hi
            tokens += int(m.sum())
    except ImportError:
        pass
    workload = {}
    try:
        import hashlib

        import numpy as np

        for s in steps:
            z = np.load(d / f"step_{s:03d}.npz")
            with gzip.open(d / f"step_{s:03d}.jsonl.gz", "rt") as f:
                rows = sorted((json.loads(x) for x in f), key=lambda r: r.get("i", 0))
            # the prompts in batch order: their uids and token ids (the digest every arm must share at a step)
            h = hashlib.sha256(json.dumps([r.get("uid") for r in rows]).encode())
            h.update(z["prompt_offsets"].astype(np.int64).tobytes())
            h.update(z["prompt_ids"].astype(np.int32).tobytes())
            lens = np.diff(z["response_offsets"])
            if rows and all("response_tokens" in r for r in rows):
                lens = np.array([r["response_tokens"] for r in rows])
            workload[s] = dict(digest=h.hexdigest()[:16], prompts=len({r.get("uid") for r in rows}),
                               responses=int(lens.size), resp_min=int(lens.min()), resp_avg=float(lens.mean()),
                               resp_max=int(lens.max()), prompt_tokens=int(z["prompt_ids"].size),
                               packed=int(z["prompt_ids"].size + lens.sum()))
    except ImportError:
        pass
    timing = []
    if (d / "timing.jsonl").is_file():
        timing = [json.loads(x) for x in (d / "timing.jsonl").read_text().splitlines() if x.strip()]
    samples = {}
    for s in sorted({steps[0], steps[-1]}) if steps else []:
        with gzip.open(d / f"step_{s:03d}.jsonl.gz", "rt") as f:
            rows = [json.loads(x) for x in f]
        seen, pick = set(), []
        for r in rows:                      # one response of each of the first two prompts
            if r.get("uid") not in seen:
                seen.add(r.get("uid"))
                pick.append(r)
            if len(pick) == 2:
                break
        samples[s] = pick
    return dict(steps=steps, hist=hist, tokens=tokens, timing=timing, samples=samples, workload=workload,
                errors=[t["error"] for t in timing if "error" in t])


def checkpoint_of(run: Path) -> dict:
    prov = json.loads((run / "provenance.json").read_text()) if (run / "provenance.json").is_file() else {}
    ck = prov.get("checkpoint") or {}
    return dict(path=ck.get("path"), manifest=ck.get("manifest_sha256"))


def read_steps(run: Path) -> list[dict]:
    path = run / "steps.jsonl"
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            row = {"step": int(d.get("step", d.get("trainer/global_step", len(rows) + 1)))}
            for col, key in COLUMNS:
                row[col] = key(d) if callable(key) else d.get(key)
            rows.append(row)
    audit = {}
    if (run / "coordinator.log").is_file():
        for m in AUDIT.finditer((run / "coordinator.log").read_text(errors="replace")):
            audit[int(m.group(1))] = m.groups()
    for row in rows:
        a = audit.get(row["step"])
        if a and row["tokens_differing"] is None:
            row["tokens_differing"], row["tokens_audited"] = int(a[1]), int(a[2])
            row["mismatch_mean"], row["mismatch_max"] = float(a[3]), float(a[4])
    return rows


def phase_windows(run: Path) -> list[tuple[str, float, float]]:
    """(phase@step, start, end) in epoch seconds from SkyRL's timer lines (local time); init = start of log to step 1."""
    path = run / "skyrl.log"
    if not path.is_file():
        return []
    opened, out = {}, []
    first_t, step = None, 0
    for line in path.read_text(errors="replace").splitlines():
        m = TIMER.search(ANSI.sub("", line))
        if not m:
            continue
        t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").timestamp()
        first_t = first_t or t
        name = m.group(3)
        if name == "step" and m.group(2) == "Started":
            step += 1
            if not any(p == "init" for p, *_ in out):
                out.append(("init", 0.0, t))
        if name not in PHASES:
            continue
        if m.group(2) == "Started":
            opened[name] = t
        elif name in opened:
            out.append((f"{PHASES[name]}@{step}", opened.pop(name), t))     # sync@0: the sync before step 1
    return out


CHURN_FLAG_PER_MIN = 1.0      # foreign CUDA processes newly on one of the cards per minute that flag a step


def step_windows(run: Path) -> dict[int, tuple[float, float]]:
    """step -> (start, end), epoch seconds, from SkyRL's 'step' timer."""
    path = run / "skyrl.log"
    out, step, start = {}, 0, None
    if not path.is_file():
        return out
    for line in path.read_text(errors="replace").splitlines():
        m = TIMER.search(ANSI.sub("", line))
        if not m or m.group(3) != "step":
            continue
        t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").timestamp()
        if m.group(2) == "Started":
            step, start = step + 1, t
        elif start is not None:
            out[step], start = (start, t), None
    return out


def contamination(samples, windows):
    """Per step: the most foreign CUDA processes newly seen on one card per minute (context churn on any card slows the
    driver calls of every rank, e.g. frees and weight transfers), the slowest NVML sample and the highest load."""
    seen, first = {}, {}
    for s in samples:
        for p in s.get("procs", []):
            if p["kind"] == "foreign" and (p["card"], p["pid"]) not in seen:
                seen[(p["card"], p["pid"])] = s["t"]
    t0 = samples[0]["t"] if samples else 0
    for (card, pid), t in seen.items():
        if t > t0:                           # processes present at the arm's start are not churn
            first.setdefault(card, []).append(t)
    out = {}
    for step, (a, b) in windows.items():
        minutes = max((b - a) / 60, 1 / 12)
        rate = max((sum(1 for t in ts if a <= t <= b) / minutes for ts in first.values()), default=0.0)
        inside = [s for s in samples if a <= s["t"] <= b]
        gaps = [y["t"] - x["t"] for x, y in zip(inside, inside[1:])]
        nvml = [s["nvml_s"] for s in inside if "nvml_s" in s] or [max(0.0, g - 5.0) for g in gaps]
        out[step] = dict(churn_per_min=round(rate, 2), nvml_s_max=round(max(nvml, default=0.0), 2),
                         loadavg_max=max((s.get("loadavg", 0.0) for s in inside), default=None),
                         flag=rate > CHURN_FLAG_PER_MIN)
    return out


def read_sampler(run: Path) -> list[dict]:
    return read_jsonl(run / "sampler.jsonl")


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


TIMED_PHASES = [  # (per-step timing column, the SkyRL timer whose windows it measures)
    ("generate_s", "generate"),
    ("score_s", "fwd_logprobs_values_reward"),
    ("train_fwd_bwd_s", "policy_forward_backward"),
    ("optimizer_s", "policy_optim_step"),
    ("sync_s", "sync_weights"),
    ("step_s", "step"),
]
FOREIGN_SM_FLAG = 5.0      # mean SM% of foreign processes on one of the arm's cards over a phase
LOAD_FLAG = 0.75           # host 1-minute load average above this fraction of the CPUs
ANON_FLAG_GIB = 32.0       # foreign anonymous memory grown within a phase
NCPU = os.cpu_count() or 1


def timer_spans(run: Path) -> dict[tuple[int, str], list[tuple[float, float]]]:
    """(step, timer) -> its [start, end] windows (epoch seconds) from SkyRL's timer lines; step 0 is before step 1."""
    path = run / "skyrl.log"
    out, opened, step = {}, {}, 0
    if not path.is_file():
        return out
    for line in path.read_text(errors="replace").splitlines():
        m = TIMER.search(ANSI.sub("", line))
        if not m:
            continue
        t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").timestamp()
        name = m.group(3)
        if m.group(2) == "Started":
            step += name == "step"
            opened[name] = (step, t)
        elif name in opened:
            s, a = opened.pop(name)
            out.setdefault((s, name), []).append((a, t))
    return out


def phase_contamination(spans, side: list[dict], arm: list[dict], cards: list[str]) -> dict:
    """Contamination over a phase's windows. NVML's per-process SM% and the CPU time are rates since the previous
    sample, so the samples covering [a, b] are those in (a, b] and the first after b. From the node-wide sidecar
    (contam_sampler.py): per card the mean SM% of foreign processes and their most at once, the host load average,
    foreign CPU cores and the growth of foreign anonymous memory (largest covering value minus the last value before
    a). A run older than the sidecar has only its own sampler: foreign processes per card, but neither their SM share
    nor foreign memory or CPU (its host AnonPages mixes in the arm's own offloads)."""
    def cover(samples):
        got = []
        for a, b in spans:
            inside = [s for s in samples if a < s["t"] <= b]
            after = next((s for s in samples if s["t"] > b), None)
            got += inside + ([after] if after else [])
        return got

    def before(samples):
        return next((s for s in reversed(samples) if s["t"] <= spans[0][0]), None)

    out = dict(source=None, sm={}, n={}, churn=0, load_mean=None, load_max=None, cpu=None, anon_growth=None)
    cs = cover(side)
    if cs and side[0]["t"] <= spans[0][0]:
        out["source"] = "sidecar"
        for c in cards:
            vals = [s["cards"][c] for s in cs if c in s.get("cards", {})]
            out["sm"][c] = mean([v["foreign_sm"] for v in vals])
            out["n"][c] = max((v["foreign_n"] for v in vals), default=0)
            out["churn"] += sum(v["foreign_new"] for v in vals)
        loads = [s["host"].get("loadavg") for s in cs if s["host"].get("loadavg") is not None]
        out["cpu"] = mean([s.get("foreign_cpu") for s in cs])
        pre = before(side)
        if pre:
            out["anon_growth"] = max(s["foreign_anon_gib"] for s in cs) - pre["foreign_anon_gib"]
    else:
        cs = cover(arm)
        if not cs:
            return out
        out["source"] = "arm sampler"
        for c in cards:
            out["sm"][c] = None
            out["n"][c] = max(sum(1 for p in s.get("procs", []) if p["kind"] == "foreign" and str(p["card"]) == c)
                              for s in cs)
            out["churn"] += sum((s.get("foreign_new") or {}).get(c, 0) for s in cs)
        loads = [s["loadavg"] for s in cs if s.get("loadavg") is not None]
    out["load_mean"], out["load_max"] = mean(loads), max(loads, default=None)
    why = []
    for c in cards:
        if out["sm"][c] is not None and out["sm"][c] >= FOREIGN_SM_FLAG:
            why.append(f"card {c} foreign SM {out['sm'][c]:.0f}%")
        elif out["sm"][c] is None and out["n"][c]:
            why.append(f"card {c} {out['n'][c]} foreign process{'es' if out['n'][c] > 1 else ''} (SM share unknown)")
    if out["churn"]:
        why.append(f"{out['churn']} new foreign process{'es' if out['churn'] > 1 else ''}")
    if out["load_max"] is not None and out["load_max"] > LOAD_FLAG * NCPU:
        why.append(f"load {out['load_max']:.0f}")
    if out["anon_growth"] is not None and out["anon_growth"] >= ANON_FLAG_GIB:
        why.append(f"foreign anon +{out['anon_growth']:.0f} GiB")
    out["why"] = why
    return out


def incomplete_steps(spans, logged: set[int]) -> list[dict]:
    """Rows for steps the timers show but steps.jsonl lacks (a step that failed before its metrics were logged): the
    timings of the phases that finished, every other column empty, marked ``incomplete``. They are shown with their
    contamination and left out of means, medians, curves and the learning-signal statement."""
    rows = []
    for step in sorted({s for s, _ in spans if s >= 1} - logged):
        row = {"step": step, **{col: None for col, _ in COLUMNS}, "incomplete": True}
        for col, timer in TIMED_PHASES:
            if (step, timer) in spans:
                row[col] = sum(b - a for a, b in spans[(step, timer)])
        rows.append(row)
    return rows


def complete(rows: list[dict]) -> list[dict]:
    return [r for r in rows if not r.get("incomplete")]


def flagged_steps(run: Path, side: list[dict]) -> tuple[list[dict], list[dict], list[str]]:
    """The run's steps (incomplete ones labelled), each with its phases' contamination and, in ``contaminated``, why
    the step is flagged (empty: a clean step); with the arm's sampler records and its cards."""
    steps = read_steps(run)
    samples = read_sampler(run)
    dirty = contamination(samples, step_windows(run))
    spans = timer_spans(run)
    steps += incomplete_steps(spans, {r["step"] for r in steps})
    cards = sorted((samples[0].get("gpu_used_mib") or {}) if samples else (side[0]["cards"] if side else {}))
    for row in steps:
        c = dirty.get(row["step"], {})
        row["foreign_churn_per_min"], row["nvml_s_max"] = c.get("churn_per_min"), c.get("nvml_s_max")
        row["phase_contam"] = {col: phase_contamination(spans[(row["step"], timer)], side, samples, cards)
                               for col, timer in TIMED_PHASES if (row["step"], timer) in spans}
        why = list((row["phase_contam"].get("step_s") or {}).get("why") or [])
        if c.get("flag"):
            why.append(f"churn {c['churn_per_min']}/min")
        row["contaminated"] = "; ".join(why)
    return steps, samples, cards


def quantile(vals, q):
    vals = sorted(v for v in vals if isinstance(v, (int, float)))
    if not vals:
        return None
    x = q * (len(vals) - 1)
    lo = int(x)
    return vals[lo] + (vals[min(lo + 1, len(vals) - 1)] - vals[lo]) * (x - lo)


def run_verdict(run: Path) -> list[str]:
    """Why a timed run does not pass (empty: it passed), by the chain driver's rule: rc 0, gate PASS, acceptance PASS
    (isoexec.no_post_seal_compiles judged on the compiled artifacts: every prebuilt store entry but jit_warm's
    signature log unchanged, no seal line), provenance without problems."""
    def load(name):
        return read_json(run / name)
    problems = []
    rc = (run / "rc.txt").read_text().strip() if (run / "rc.txt").is_file() else "missing"
    if rc != "0":
        problems.append(f"rc {rc}")
    if load("gate.json").get("verdict") != "PASS":
        problems.append(f"gate {load('gate.json').get('verdict')}")

    def entries(name):
        f = run / name
        return {l.split("\t")[0]: l for l in f.read_text().splitlines() if l and not l.startswith("dg-shapes.jsonl\t")} \
            if f.is_file() else None

    def artifacts_unchanged(c):
        return c.get("id") == "isoexec.no_post_seal_compiles" and not (c.get("observed") or {}).get("lines") \
            and entries("prebuilt-before.tsv") is not None \
            and entries("prebuilt-before.tsv") == entries("prebuilt-after.tsv")
    acc = load("acceptance.json")
    failed = [c.get("id", "?") for c in acc.get("checks", []) if c.get("status") == "FAIL" and not artifacts_unchanged(c)]
    if not acc or failed:
        problems.append("acceptance " + (", ".join(failed) or "missing"))
    if load("provenance.json").get("problems"):
        problems.append("provenance " + "; ".join(load("provenance.json")["problems"]))
    return problems


CLEAN_COLS = [col for col, _ in TIMED_PHASES] + ["sync_transfer_s", "rollout_tok_s"]


def clean_steps(root: Path, arms: list[str], side: list[dict], first_step: int) -> dict:
    """Per arm, the clean counted steps (step >= first_step, complete, no phase flagged) of its curve run (ROOT/ARM)
    and of every timing-campaign run of it (ROOT's siblings timing-rNN/ARM) that passed: [(run label, row)], and the
    runs considered: [(label, steps, clean, problems)]."""
    out = {}
    for arm in arms:
        runs = [root / arm] + sorted(d / arm for d in root.parent.glob("timing-r*") if (d / arm).is_dir())
        rows, seen = [], []
        for run in runs:
            if not run.is_dir():
                continue
            label = f"{run.parent.name}/{arm}"
            problems = run_verdict(run)
            steps = [] if problems else [r for r in complete(flagged_steps(run, side)[0]) if r["step"] >= first_step]
            clean = [r for r in steps if not r["contaminated"]]
            rows += [(label, r) for r in clean]
            seen.append((label, len(steps), [r["step"] for r in clean], problems))
        out[arm] = dict(rows=rows, runs=seen)
    return out


def clean_timing_section(root: Path, arms: list[str], side: list[dict], first_step: int, out: Path) -> list[str]:
    if root.name.endswith("-preflight"):
        return []
    clean = clean_steps(root, arms, side, first_step)
    with open(out / "clean-timing.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "run", "step"] + CLEAN_COLS)
        for arm in arms:
            for label, r in clean[arm]["rows"]:
                w.writerow([arm, label, r["step"]] + [r.get(c) for c in CLEAN_COLS])
    med = {arm: {c: median([r.get(c) for _, r in clean[arm]["rows"]]) for c in CLEAN_COLS} for arm in arms}
    base = med.get(spec.BASELINE, {})
    L = ["", f"## Clean timing: steps {first_step}.. with no phase flagged, curve and timing-campaign runs", "",
         "Every passed run of an arm counts: its curve run and its timing-campaign runs (timing-rNN, the same launch "
         "at the same pins, --final). A step counts when it is complete, not the warm-up, and none of its phases is "
         "flagged (the flags of the per-step contamination table). Clean counted steps: "
         + ", ".join(f"{arm} {len(clean[arm]['rows'])}" for arm in arms) + ".", "",
         f"| arm | timing | n | median | IQR (q1 - q3) | median / {spec.BASELINE} |", "|---|---|---|---|---|---|"]
    for arm in arms:
        for c in CLEAN_COLS:
            vals = [r.get(c) for _, r in clean[arm]["rows"]]
            n = sum(isinstance(v, (int, float)) for v in vals)
            q1, q3 = quantile(vals, 0.25), quantile(vals, 0.75)
            ratio = f"{med[arm][c] / base[c]:.2f}" if med[arm][c] is not None and base.get(c) else "-"
            L.append(f"| {arm} | {c} | {n} | {fmt(med[arm][c])} | "
                     f"{fmt(q1)} - {fmt(q3)} | {ratio} |" if n else f"| {arm} | {c} | 0 | - | - | - |")
    L += ["", "Runs considered (a run that did not pass contributes nothing):", "",
          "| arm | run | counted steps | clean steps used | not passed |", "|---|---|---|---|---|"]
    for arm in arms:
        for label, n, used, problems in clean[arm]["runs"]:
            L.append(f"| {arm} | `{label}` | {n} | {', '.join(map(str, used)) or '-'} | {'; '.join(problems) or '-'} |")
    return L


def median(vals):
    vals = sorted(v for v in vals if isinstance(v, (int, float)))
    if not vals:
        return None
    k = len(vals) // 2
    return vals[k] if len(vals) % 2 else (vals[k - 1] + vals[k]) / 2


def per_phase(samples, windows):
    mem, foreign = {}, {}
    for s in samples:
        t = s["t"]
        phase = next((p for p, a, b in windows if a <= t <= b), None)
        if phase is None:
            phase = "between" if windows else "run"
        m = mem.setdefault(phase, dict(samples=0, card_used_mib_max=0, ours_mib_max=0, ours_pss_gib_max=0.0,
                                       host_available_gib_min=math.inf))
        m["samples"] += 1
        m["card_used_mib_max"] = max(m["card_used_mib_max"], max(s.get("gpu_used_mib", {}).values() or [0]))
        ours = {}
        for p in s.get("procs", []):
            if p["kind"] == "ours":
                ours[p["card"]] = ours.get(p["card"], 0) + p["mib"]
            elif p["kind"] == "foreign":
                key = (phase, p.get("user"), p["card"], (p.get("cmd") or "")[:80])
                f = foreign.setdefault(key, dict(samples=0, mib_max=0))
                f["samples"] += 1
                f["mib_max"] = max(f["mib_max"], p["mib"])
        m["ours_mib_max"] = max(m["ours_mib_max"], max(ours.values() or [0]))
        m["ours_pss_gib_max"] = max(m["ours_pss_gib_max"], s.get("ours_pss_gib") or 0.0)
        m["host_available_gib_min"] = min(m["host_available_gib_min"], s.get("host", {}).get("MemAvailable", math.inf))
    return mem, foreign


NATIVE_ENGRAM = re.compile(r"pid=(\d+)\)[^\n]*Engram table offloaded to pinned host memory: (\d+) rows x (\d+), "
                           r"([\d.]+) GiB per rank")


def params_of(run: Path) -> dict:
    """Rank 0's parameter census from the probe: trainable and total, and the categories IsoExec lays out differently."""
    for p in sorted((run / "probe").glob("*trainer_built*.json")) if (run / "probe").is_dir() else []:
        e = json.loads(p.read_text())
        par = e.get("params") or {}
        if e.get("role", "policy") == "policy" and par and dig(e, "grid.rank") in (0, None):
            cat = par.get("by_category", {})
            return dict(trainable=par.get("trainable"), total=par.get("total"),
                        embedding=dig(cat, "embedding.trainable"), shared_experts=dig(cat, "shared_experts.trainable"))
    return {}


def host_tables(run: Path, samples: list[dict]) -> dict:
    """Engine Engram host copies: native vLLM's per-rank pinned offload (its log lines, one per engine rank) and the
    arm's shared segments (/dev/shm, memfd: IsoExec's node-shared tables), the largest total over the run, with how
    many processes map each; the arm's PSS and the host's MemAvailable at their extremes."""
    native = {}
    for path in [run / "skyrl.log", *sorted((run / "logs").glob("*.log"))] if (run / "logs").is_dir() else [run / "skyrl.log"]:
        if path.is_file():
            for m in NATIVE_ENGRAM.finditer(path.read_text(errors="replace")):
                native[m.group(1)] = float(m.group(4))
    seg_total, segs = 0.0, {}
    for smp in samples:
        shared = smp.get("shared")
        if shared:
            total = sum(v["gib"] for v in shared.values())
            if total > seg_total:
                seg_total, segs = total, shared
    host = [smp.get("host", {}) for smp in samples]
    launch = json.loads((run / "launch.json").read_text()) if (run / "launch.json").is_file() else {}
    tp = int(launch.get("engine_tp") or 1)
    # IsoExec's node-shared tables: one segment per engine (mapped by its TP ranks) and one per trainer stage
    iso = {k: v for k, v in segs.items() if "isoexec-host-" in k}
    if native:
        copies = [round(sum(native.values()) / max(1, len(native) / tp), 2)] * round(len(native) / tp)
        source = f"vLLM pinned offload: {len(native)} engine ranks x {sorted(set(native.values()))} GiB, one copy per engine"
    else:
        copies = [v["gib"] for v in iso.values()]
        source = ("IsoExec shared segments: " + "; ".join(f"{v['gib']} GiB mapped by {v['processes']} processes"
                                                          for v in iso.values())) if iso else "none seen"
    return dict(native_ranks=len(native), native_gib_per_rank=sorted(set(native.values())), native_gib=sum(native.values()),
                segments_gib=round(seg_total, 2), segments={k: v for k, v in sorted(segs.items(), key=lambda kv: -kv[1]["gib"])[:8]},
                copies_gib=copies, source=source, engram_gib=round(sum(copies), 2),
                full_table_units=round(sum(copies) / spec.ENGRAM_COPY_GIB, 2),
                pinned_anon_gib=round(sum(v["gib"] for k, v in segs.items() if k.startswith("/dev/zero")), 1),
                ours_pss_gib_max=round(max([smp.get("ours_pss_gib") or 0 for smp in samples] or [0]), 1),
                ours_rss_gib_max=round(max([smp.get("ours_rss_gib") or 0 for smp in samples] or [0]), 1),
                host_available_gib_min=round(min([h.get("MemAvailable", math.inf) for h in host] or [math.inf]), 1),
                host_total_gib=round(max([h.get("MemTotal", 0) for h in host] or [0]), 1),
                dev_shm_used_gib_max=round(max([smp.get("dev_shm_used_gib") or 0 for smp in samples] or [0]), 1))


ADAM_BYTES_PER_PARAM = 12   # FP32 master + exp_avg + exp_avg_sq (CPU Adam, FP32 states)


def _role(cmd: str) -> str:
    return "trainer" if ("PolicyWorker" in cmd or "Megatron" in cmd) else "engine" if "RayWorkerProc" in cmd else "other"


def host_breakdown(run: Path, samples: list[dict], host: dict) -> dict:
    """Where the arm's host RAM goes at its largest PSS among the samples that list processes and mappings.

    Measured: PSS, MemAvailable's drop from the first sample to its minimum, per role (trainer ranks, engine workers,
    other) the summed RSS and pinned (/dev/zero, cudaHostAlloc) mapping sizes, the /dev/shm segments (IsoExec's
    node-shared tables, Ray's plasma store) with how many processes map each. Inferred: the Engram copies (vLLM's
    log lines or IsoExec's segments; the native trainer's pinned row shard, one copy over its ranks), the CPU Adam
    state from the trainable parameter count, the rest of each role's pinned and private memory by difference."""
    full = [s for s in samples if s.get("top_rss") and s.get("shared")]
    hosts = [s.get("host", {}) for s in samples if s.get("host")]
    if not full or not hosts:
        return {}
    s = max(full, key=lambda x: x.get("ours_pss_gib") or 0)
    pid_role = {p["pid"]: _role(p["cmd"]) for p in s["top_rss"]}
    roles = {}
    for p in s["top_rss"]:
        r = roles.setdefault(_role(p["cmd"]), dict(processes=0, rss_gib=0.0, pinned_gib=0.0))
        r["processes"] += 1
        r["rss_gib"] += p["rss_gib"]
    shm = {}
    for name, seg in s["shared"].items():
        m = re.match(r"/dev/zero pid (\d+)", name)
        if m:
            r = pid_role.get(int(m.group(1)), "other")
            roles.setdefault(r, dict(processes=0, rss_gib=0.0, pinned_gib=0.0))["pinned_gib"] += seg["gib"]
        elif name.startswith("/dev/shm/") and seg["gib"] >= 1:
            shm[re.sub(r" \(deleted\)$", "", name)] = dict(gib=seg["gib"], processes=seg["processes"])
    census = {}
    for p in sorted((run / "probe").glob("*trainer_built*.json")) if (run / "probe").is_dir() else []:
        e = json.loads(p.read_text())
        if e.get("role", "policy") == "policy" and e.get("params"):
            census[dig(e, "grid.rank")] = e["params"]
    trainable = sum(c.get("trainable") or 0 for c in census.values())
    start = hosts[0].get("MemAvailable", 0)
    low = min(h.get("MemAvailable", math.inf) for h in hosts)
    iso_copies = [v["gib"] for k, v in shm.items() if "isoexec-host-" in k]
    return dict(
        at_min=round((s["t"] - samples[0]["t"]) / 60, 1), pss_gib=s.get("ours_pss_gib"),
        pss_gib_max=host.get("ours_pss_gib_max"), available_drop_gib=round(start - low, 1),
        host_shmem_gib=s.get("host", {}).get("Shmem"),
        roles={k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in roles.items()}, shm_segments=shm,
        engram_engine_gib=host.get("native_gib") or round(sum(v["gib"] for k, v in shm.items()
                                                                 if "isoexec-host-" in k and v["processes"] != 4), 1),
        engram_trainer_gib=(round(sum(v["gib"] for k, v in shm.items() if "isoexec-host-" in k and v["processes"] == 4), 1)
                            if iso_copies else ((host.get("copies_gib") or [None])[0] if host.get("native_gib") else None)),
        trainable_params=trainable, ranks=len(census),
        adam_state_gib=round(trainable * ADAM_BYTES_PER_PARAM / 2**30, 1) if trainable else None)


def mean(vals):
    vals = [v for v in vals if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))]
    return sum(vals) / len(vals) if vals else None


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def code_between_stages(root: Path, arms: list[str]) -> list[str]:
    """The timed arms' IsoExec and SkyRL commits against the preflights' (the validation stage), from each arm's
    provenance, and the diff between them when they moved (from the checkout provenance recorded)."""
    if root.name.endswith("-preflight"):
        return []

    def commits(where: Path) -> dict:
        out = {}
        for arm in arms:
            code = read_json(where / arm / "provenance.json").get("code") or {}
            for key in ("isoexec", "skyrl"):
                if (code.get(key) or {}).get("commit"):
                    out.setdefault(key, set()).add((code[key]["commit"], code[key].get("path", "")))
        return out

    valid, timed = commits(root.with_name(root.name + "-preflight")), commits(root)
    if not valid or not timed:
        return []
    L = ["", "## Code: the validation stage (preflights) against the timed arms", ""]
    for key, name in (("isoexec", "IsoExec"), ("skyrl", "SkyRL")):
        a, b = sorted(valid.get(key, ())), sorted(timed.get(key, ()))
        if len(a) != 1 or len(b) != 1:
            L.append(f"- {name}: preflights at {', '.join(c[:12] for c, _ in a) or '-'}, timed arms at "
                     f"{', '.join(c[:12] for c, _ in b) or '-'} (not one commit per stage)")
            continue
        (old, _), (new, path) = a[0], b[0]
        if old == new:
            L.append(f"- {name}: {new[:12]} in both stages")
            continue

        def git(*args):
            r = subprocess.run(["git", "-C", path, *args], capture_output=True, text=True)
            return r.stdout.rstrip() if r.returncode == 0 else None

        diff = git("diff", old, new)
        stat = git("diff", "--shortstat", old, new)
        line = f"- {name}: preflights at {old[:12]}, timed arms at {new[:12]} ({stat.strip() if stat else 'no diff'})"
        if key == "isoexec":
            same = git("rev-parse", f"{old}:isoexec") == git("rev-parse", f"{new}:isoexec")
            line += "; the isoexec/ tree (the prebuilt store's key) is " + ("unchanged" if same else "CHANGED")
        L.append(line)
        if diff is None:
            L.append(f"  (no diff: {path} does not hold both commits)")
        else:
            lines = diff.splitlines()
            L += ["", "```diff"] + lines[:400] + ([f"... {len(lines) - 400} more lines"] if len(lines) > 400 else []) \
                + ["```", ""]
    return L


def workload_table(arms: list[str], data: dict, out: Path) -> list[str]:
    """Per arm and step, from the rollout dumps: the prompts' digest (uids in batch order and their token ids), the
    response lengths and the packed tokens. Equal digests and lengths at a step mean every arm processed the same
    workload shape there."""
    work = {arm: data[arm]["rollouts"].get("workload") or {} for arm in arms}
    steps = sorted(set().union(*work.values())) if work else []
    if not steps:
        return []
    with open(out / "workload.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "step", "prompts", "responses", "prompt_digest", "resp_min", "resp_avg", "resp_max",
                    "prompt_tokens", "packed_tokens"])
        for arm in arms:
            for s in sorted(work[arm]):
                x = work[arm][s]
                w.writerow([arm, s, x["prompts"], x["responses"], x["digest"], x["resp_min"], x["resp_avg"],
                            x["resp_max"], x["prompt_tokens"], x["packed"]])
    full = [s for s in steps if all(s in work[arm] for arm in arms)]       # steps every arm dumped
    agree = {s: len({work[arm][s]["digest"] for arm in arms}) == 1 for s in full}
    shapes = {s: len({(work[arm][s]["responses"], work[arm][s]["packed"]) for arm in arms}) == 1 for s in full}
    L = ["", "## Workload per step: the same prompts in every arm (RUN/rollouts)", "",
         f"Prompt digest (sha256 of the uids in batch order and the prompt token ids) equal in every arm at "
         f"{sum(agree.values())} of the {len(full)} steps every arm dumped; responses and packed tokens equal at "
         f"{sum(shapes.values())} of {len(full)}. Sampling carries no per-request seed (vLLM's engine seed only), so the response tokens, and "
         "with them the MoE routing balance, differ from run to run in every arm alike: sampling noise, not a bias of "
         "one arm. The comparison reads only the trainer-vs-rollout log-prob mismatch and time.", "",
         "| step | arm | prompts / responses | prompt digest | same in every arm | response tokens min / avg / max | "
         "prompt tokens | packed tokens |", "|---|---|---|---|---|---|---|---|"]
    for s in steps:
        for arm in arms:
            x = work[arm].get(s)
            if x is None:
                L.append(f"| {s} | {arm} | - | - | - | - | - | - |")
                continue
            L.append(f"| {s} | {arm} | {x['prompts']} / {x['responses']} | `{x['digest']}` | "
                     f"{('yes' if agree[s] else 'NO') if s in agree else 'not in every arm'} | {x['resp_min']} / {x['resp_avg']:.0f} / {x['resp_max']} | "
                     f"{x['prompt_tokens']} | {x['packed']} |")
    return L


def fmt(v, digits=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}g}" if abs(v) < 1e5 else f"{v:.0f}"
    return str(v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_root")
    ap.add_argument("--arms", default=",".join(spec.ARMS))
    ap.add_argument("--output-dir")
    ap.add_argument("--first-step", type=int, default=2, help="first step of the means (default 2: step 1 is warm-up)")
    ap.add_argument("--contam", help="the chain's contam_sampler.py output (default RUN_ROOT.contam.jsonl, without a "
                                     "-preflight suffix)")
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()
    root = Path(a.run_root)
    side = read_jsonl(Path(a.contam) if a.contam else root.with_name(root.name.removesuffix("-preflight") + ".contam.jsonl"))
    out = Path(a.output_dir) if a.output_dir else root
    out.mkdir(parents=True, exist_ok=True)
    arms = [x for x in a.arms.split(",") if (root / x).is_dir()]
    data = {}
    for arm in arms:
        run = root / arm
        steps, samples, cards = flagged_steps(run, side)
        mem, foreign = per_phase(samples, phase_windows(run))
        gate = json.loads((run / "gate.json").read_text()) if (run / "gate.json").is_file() else {}
        acc = json.loads((run / "acceptance.json").read_text()) if (run / "acceptance.json").is_file() else {}
        launch = json.loads((run / "launch.json").read_text()) if (run / "launch.json").is_file() else {}
        data[arm] = dict(steps=steps, mem=mem, foreign=foreign, gate=gate.get("verdict"), accept=acc.get("verdict"),
                         final=launch.get("final"), pending=launch.get("pending", []), host=host_tables(run, samples),
                         engines=launch.get("engines"), checkpoint=checkpoint_of(run), rollouts=rollouts(run),
                         params=params_of(run), cards=cards)
        data[arm]["breakdown"] = host_breakdown(run, samples, data[arm]["host"])
    cols = [c for c, _ in COLUMNS]
    with open(out / "steps.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "step"] + cols + ["incomplete"])
        for arm in arms:
            for r in data[arm]["steps"]:
                w.writerow([arm, r["step"]] + [r[c] for c in cols] + [bool(r.get("incomplete"))])
    summary = {}
    for arm in arms:
        rows = [r for r in complete(data[arm]["steps"]) if r["step"] >= a.first_step]
        summary[arm] = {c: mean([r[c] for r in rows]) for c in cols}
        summary[arm]["steps_in_mean"] = len(rows)
    base = summary.get(spec.BASELINE, {})
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "steps_in_mean"] + cols + [f"{c}_vs_{spec.BASELINE}" for c in cols])
        for arm in arms:
            s = summary[arm]
            ratios = [(s[c] / base[c]) if s[c] is not None and base.get(c) not in (None, 0) else None for c in cols]
            w.writerow([arm, s["steps_in_mean"]] + [s[c] for c in cols] + ratios)
    with open(out / "contamination.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "step", "timing", "seconds", "source", "card", "foreign_sm_pct_mean", "foreign_procs_max",
                    "load_mean", "load_max", "foreign_cpu_cores_mean", "foreign_anon_growth_gib", "phase_flag",
                    "step_contaminated"])
        for arm in arms:
            for r in data[arm]["steps"]:
                for col, pc in r["phase_contam"].items():
                    for card in data[arm]["cards"]:
                        w.writerow([arm, r["step"], col, r.get(col), pc["source"], card, pc["sm"].get(card),
                                    pc["n"].get(card), pc["load_mean"], pc["load_max"], pc["cpu"], pc["anon_growth"],
                                    "; ".join(pc["why"]), r["contaminated"]])
    with open(out / "memory.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "phase", "samples", "ours_card_mib_max", "card_used_mib_max", "ours_host_pss_gib_max",
                    "host_available_gib_min"])
        for arm in arms:
            for phase, m in sorted(data[arm]["mem"].items()):
                w.writerow([arm, phase, m["samples"], m["ours_mib_max"], m["card_used_mib_max"],
                            round(m["ours_pss_gib_max"], 2), round(m["host_available_gib_min"], 1)])
    with open(out / "foreign.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "phase", "user", "card", "command", "samples", "mib_max"])
        for arm in arms:
            for (phase, user, card, cmd), v in sorted(data[arm]["foreign"].items(), key=str):
                w.writerow([arm, phase, user, card, cmd, v["samples"], v["mib_max"]])
    # curves on shared axes
    with open(out / "curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "step"] + [c for c, _ in CURVES])
        for arm in arms:
            for r in complete(data[arm]["steps"]):
                w.writerow([arm, r["step"]] + [r[c] for c, _ in CURVES])
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        colors = {"native-bf16": "#1f77b4", "isoexec": "#d62728", "native-fq": "#2ca02c"}
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
        for ax, (col, title) in zip(axes.flat, CURVES):
            for arm in arms:
                xs = [r["step"] for r in complete(data[arm]["steps"]) if r[col] is not None]
                ys = [r[col] for r in complete(data[arm]["steps"]) if r[col] is not None]
                ax.plot(xs, ys, marker="o", ms=3, label=arm, color=colors.get(arm))
            ax.set_title(title)
            ax.set_xlabel("update")
            ax.grid(alpha=0.3)
        axes.flat[0].legend()
        fig.suptitle(f"DeepSeek-V4.1-Flash low-bit slice, GSM8K, 4x B200: {root.name}")
        fig.tight_layout()
        fig.savefig(out / "curves.png", dpi=120)
    except Exception as exc:  # noqa: BLE001
        print(f"no figure: {exc!r}", file=sys.stderr)
    # markdown
    L = [f"# Three-arm comparison {root.name}", ""]
    L += ["| arm | gate | acceptance | final | pending relaxations |", "|---|---|---|---|---|"]
    for arm in arms:
        d = data[arm]
        L.append(f"| {arm} | {d['gate']} | {d['accept']} | {d['final']} | {', '.join(d['pending']) or '-'} |")
    L += code_between_stages(root, arms)
    aside = sorted(d for d in root.iterdir() if d.is_dir() and d.name.split(".", 1)[0] in spec.ARMS and "." in d.name)
    if aside:
        L += ["", "## Runs set aside", "", "Step 1 of each (its first update: warm-up, not in any mean); mismatch is "
              "tokens differing of audited, mean |d|.", "",
              "| run | IsoExec / SkyRL | updates | step 1 s | fwd-bwd s | sync s | mismatch | cause |",
              "|---|---|---|---|---|---|---|---|"]
        for d in aside:
            cause = (d / "CAUSE.txt").read_text().strip() if (d / "CAUSE.txt").is_file() else "no CAUSE.txt"
            code = (read_json(d / "provenance.json").get("code") or {})
            pins = " / ".join((code.get(k) or {}).get("commit", "?")[:8] for k in ("isoexec", "skyrl"))
            steps = read_steps(d)
            s1 = next((r for r in steps if r["step"] == 1), {})
            mm = (f"{s1['tokens_differing']}/{s1['tokens_audited']}, {fmt(s1.get('mismatch_mean'))}"
                  if s1.get("tokens_audited") is not None else "-")
            L.append(f"| `{d.name}` | {pins} | {len(steps)} | {fmt(s1.get('step_s'))} | "
                     f"{fmt(s1.get('train_fwd_bwd_s'))} | {fmt(s1.get('sync_s'))} | {mm} | {' '.join(cause.split())} |")
    L += ["", "## Model slice", "", spec.SLICE_NOTE, "",
          f"Pinned: `{spec.CHECKPOINT}`, manifest `{spec.CHECKPOINT_MANIFEST}`.", "",
          "| arm | checkpoint | manifest | pinned |", "|---|---|---|---|"]
    for arm in arms:
        ck = data[arm]["checkpoint"]
        L.append(f"| {arm} | `{ck['path']}` | `{(ck['manifest'] or '?')[:16]}` | "
                 f"{'yes' if ck['manifest'] == spec.CHECKPOINT_MANIFEST else '**NO**'} |")
    L += ["", "## Settings an arm realizes with its own mechanism (same behaviour; diff class a)", "",
          "| arm | override | why | asserted by |", "|---|---|---|---|"]
    for name, (owner, overrides, reason, checks) in spec.OWN.items():
        if owner in arms:
            L.append(f"| {owner} | {'<br>'.join(f'`{o}`' for o in overrides)} | {reason} | "
                     f"{', '.join(f'`{c}`' for c in checks)} |")
    flagged = {arm: [r["step"] for r in data[arm]["steps"] if r.get("contaminated")] for arm in arms}
    L += ["", "## Contamination", "",
          "Other users' work shares the arms' cards and the host (the user's rule: run on the cards available and record "
          "it, rather than wait for clean ones). Every timing below carries its phase's contamination, from the "
          "node-wide sidecar (contam_sampler.py, 5 s: NVML's per-process SM utilization, so the foreign share of each "
          "card; foreign CPU time and anonymous memory from /proc) or, for runs older than the sidecar, the arm's own "
          "sampler (foreign processes per card, but neither their SM share nor foreign CPU or memory). A phase "
          f"is flagged when a foreign process averaged >= {FOREIGN_SM_FLAG:g}% SM on one of the arm's cards (without the "
          "sidecar: any foreign compute process on one), a foreign CUDA process appeared on one of the cards (context "
          "churn slows every rank's driver calls: native-bf16 smoke2 step 2 spent 644 s in weight sync instead of 30 s "
          f"under such churn), the host's 1-minute load average exceeded {LOAD_FLAG:g} x {NCPU} CPUs, or foreign "
          f"anonymous memory grew >= {ANON_FLAG_GIB:g} GiB within the phase; a step is contaminated when its whole "
          "window (step_s) is, or under the per-step churn rule (> "
          f"{CHURN_FLAG_PER_MIN:g} new foreign CUDA process per minute). Contaminated steps: "
          + "; ".join(f"{arm} {flagged[arm] or 'none'}" for arm in arms) + ".", "",
          "Contamination changes timings only. It does not change what any kernel computes, so the curves (loss, grad "
          "norm, reward, entropy, response length) and the trainer-vs-rollout log-prob mismatch are unaffected by it; "
          "the native arms' run-to-run nondeterminism is there with or without foreign load."]
    signals = [x for x in (learning_signal(arm, complete(data[arm]["steps"])) for arm in arms) if x]
    L += ["", "## Learning signal", ""] + ([f"- {x}" for x in signals] or
                                          ["Every arm had a non-zero reward (and advantage) in some update."])
    L += ["", "## Per step", "", "| arm | step | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for arm in arms:
        for r in data[arm]["steps"]:
            step = f"{r['step']} (incomplete)" if r.get("incomplete") else r["step"]
            L.append(f"| {arm} | {step} | " + " | ".join(fmt(r[c]) for c in cols) + " |")
    L += ["", "## Per-step timings and their contamination", "",
          "Per timing: seconds; per card the foreign processes' mean SM% / most foreign processes at once over the "
          "phase (SM '?' without the sidecar); the host load average mean / max; foreign CPU cores (mean); foreign "
          "anonymous memory growth; the phase's flags. step_s covers the whole step.", ""]
    for arm in arms:
        cs = data[arm]["cards"]
        head = ["step", "timing", "s"] + [f"card {c} fSM% / n" for c in cs] + ["load mean / max", "foreign CPU",
                                                                              "foreign anon GiB", "flags"]
        L += [f"### {arm}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for r in data[arm]["steps"]:
            for col, _ in TIMED_PHASES:
                pc = r["phase_contam"].get(col)
                label = f"{r['step']} (incomplete)" if r.get("incomplete") else r["step"]
                if not pc or not pc["source"]:
                    L.append("| " + " | ".join([str(label), col, fmt(r.get(col))] + ["-"] * (len(cs) + 3)
                                               + ["no samples" if pc else "not run"]) + " |")
                    continue
                sm = {c: "?" if pc["sm"][c] is None else f"{pc['sm'][c]:.0f}" for c in cs}
                anon = "-" if pc["anon_growth"] is None else f"{pc['anon_growth']:+.1f}"
                L.append("| " + " | ".join([str(label), col, fmt(r.get(col))]
                                           + [f"{sm[c]} / {pc['n'][c]}" for c in cs]
                                           + [f"{fmt(pc['load_mean'])} / {fmt(pc['load_max'])}", fmt(pc["cpu"]), anon,
                                              "; ".join(pc["why"]) or "clean"]) + " |")
        L.append("")
    timing_cols = [col for col, _ in TIMED_PHASES] + ["sync_transfer_s"]
    L += [f"## Medians over steps {a.first_step}..: clean steps vs all steps", "",
          "| arm | timing | median clean (steps) | median all (steps) | clean / all |", "|---|---|---|---|---|"]
    for arm in arms:
        rows = [r for r in complete(data[arm]["steps"]) if r["step"] >= a.first_step]
        clean = [r for r in rows if not r["contaminated"]]
        for col in timing_cols:
            mc, ma = median([r[col] for r in clean]), median([r[col] for r in rows])
            ratio = f"{mc / ma:.2f}" if mc is not None and ma else "-"
            L.append(f"| {arm} | {col} | {fmt(mc)} ({len(clean)}) | {fmt(ma)} ({len(rows)}) | {ratio} |")
    L += clean_timing_section(root, arms, side, a.first_step, out)
    L += ["", f"## Means over steps {a.first_step}.. and ratio to {spec.BASELINE}", "",
          "| arm | steps | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for arm in arms:
        s = summary[arm]
        cells = []
        for c in cols:
            ratio = (s[c] / base[c]) if s[c] is not None and base.get(c) not in (None, 0) else None
            cells.append(fmt(s[c]) + (f" ({ratio:.2f}x)" if ratio is not None and arm != spec.BASELINE else ""))
        L.append(f"| {arm} | {s['steps_in_mean']} | " + " | ".join(cells) + " |")
    L += ["", "## Peak memory per phase", "", "| arm | phase | samples | arm's card MiB max | card used MiB max | "
          "arm's host PSS GiB max | host MemAvailable GiB min |", "|---|---|---|---|---|---|---|"]
    for arm in arms:
        for phase, m in sorted(data[arm]["mem"].items()):
            L.append(f"| {arm} | {phase} | {m['samples']} | {m['ours_mib_max']} | {m['card_used_mib_max']} | "
                     f"{m['ours_pss_gib_max']:.1f} | {m['host_available_gib_min']:.0f} |")
    L += ["", f"## Host memory: Engram table copies (the release's two tables: {spec.ENGRAM_COPY_GIB} GiB)", "",
          "| arm | engines | copies (GiB each) | Engram GiB | in release-table units | source | arm's pinned anonymous "
          "GiB | arm's PSS GiB max | /dev/shm used GiB max | host MemAvailable GiB min (of total) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        h = data[arm]["host"]
        L.append(f"| {arm} | {data[arm]['engines']} | {len(h['copies_gib'])} ({h['copies_gib']}) | {h['engram_gib']} | "
                 f"{h['full_table_units']} | {h['source']} | {h['pinned_anon_gib']} | {h['ours_pss_gib_max']} | "
                 f"{h['dev_shm_used_gib_max']} | {h['host_available_gib_min']} ({h['host_total_gib']}) |")
    L += ["", "## Host memory: where each arm's RAM goes (at its largest PSS among samples listing processes)", "",
          "Measured: PSS, MemAvailable's drop over the run, per role the summed RSS and the pinned (/dev/zero) "
          "mapping sizes, the /dev/shm segments. Inferred (*): the Engram copies (vLLM's log lines; IsoExec's "
          "segments, the trainer's being the one its 4 ranks map; the native trainer's pinned row shard, one copy over "
          f"its ranks), the CPU Adam state = trainable parameters x {ADAM_BYTES_PER_PARAM} B, and what is left of "
          "each role's pinned memory (SkyRL's colocate offload buffers; native's pinned allocations round to powers of "
          "two, e.g. a 47.2 GiB Engram shard takes a 64 GiB block). MemAvailable's drop beyond PSS is kernel and "
          "driver memory (page tables and bookkeeping of the pinned pages, slab) plus any foreign drift.", "",
          "| arm | at min | PSS GiB | MemAvailable drop GiB | trainer RSS / pinned GiB | engine RSS / pinned GiB | "
          "/dev/shm segments GiB (mappers) | Engram engine / trainer GiB* | CPU Adam GiB* (trainable params, all ranks) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        b = data[arm].get("breakdown") or {}
        if not b:
            L.append(f"| {arm} | - | - | - | - | - | - | - | - |")
            continue
        ro = b["roles"]
        tr, en = ro.get("trainer", {}), ro.get("engine", {})
        segs = "; ".join(f"{v['gib']:.1f} ({v['processes']})" for v in b["shm_segments"].values()) or "-"
        L.append(f"| {arm} | {b['at_min']} | {b['pss_gib']:.0f} (max {b['pss_gib_max']}) | {b['available_drop_gib']:.0f} | "
                 f"{tr.get('rss_gib', 0):.0f} / {tr.get('pinned_gib', 0):.0f} ({tr.get('processes', 0)}) | "
                 f"{en.get('rss_gib', 0):.0f} / {en.get('pinned_gib', 0):.0f} ({en.get('processes', 0)}) | {segs} | "
                 f"{b['engram_engine_gib']} / {b['engram_trainer_gib']} | {b['adam_state_gib']} "
                 f"({b['trainable_params']:,}) |")
    L += ["", "## Trainable parameters per trainer rank (diff class a)", "",
          "IsoExec replicates the word embedding and the shared experts over the TP group where native megatron-core "
          "shards them (vocab-parallel embedding, TP-sharded shared experts), so it trains more parameters per rank: "
          "more CPU Adam state and a longer optimizer step. Optimizer-step time is the mean of timing/policy_optim_step "
          f"over steps {a.first_step}.. (all steps if fewer).", "",
          "| arm | trainable per rank | vs native-bf16 | embedding | shared experts | total per rank | optimizer step s |",
          "|---|---|---|---|---|---|---|"]
    base = (data.get("native-bf16") or {}).get("params") or {}
    for arm in arms:
        pr = data[arm].get("params") or {}
        opt = [r["optimizer_s"] for r in complete(data[arm]["steps"]) if r["step"] >= a.first_step
               and r["optimizer_s"] is not None] \
            or [r["optimizer_s"] for r in complete(data[arm]["steps"]) if r["optimizer_s"] is not None]
        ratio = f"{pr['trainable'] / base['trainable']:.2f}x" if pr.get("trainable") and base.get("trainable") else "-"
        L.append(f"| {arm} | {pr.get('trainable', 0):,} | {ratio} | {pr.get('embedding', 0):,} | "
                 f"{pr.get('shared_experts', 0):,} | {pr.get('total', 0):,} | "
                 f"{(sum(opt) / len(opt)) if opt else float('nan'):.1f} |")
    with open(out / "host-memory.json", "w") as f:
        json.dump({arm: dict(data[arm]["host"], breakdown=data[arm].get("breakdown")) for arm in arms}, f, indent=1)
    L += ["", "## Foreign processes on the cards per phase (5 s samples)", "",
          "| arm | phase | user | card | command | samples | MiB max |", "|---|---|---|---|---|---|---|"]
    for arm in arms:
        for (phase, user, card, cmd), v in sorted(data[arm]["foreign"].items(), key=str):
            L.append(f"| {arm} | {phase} | {user} | {card} | `{cmd[:60]}` | {v['samples']} | {v['mib_max']} |")
    L += workload_table(arms, data, out)
    L += ["", "## Per-token log-prob mismatch, trainer vs rollout (RUN/rollouts, loss-mask tokens, all steps)", "",
          "| arm | steps dumped | tokens | " + " | ".join(label for label, _ in MISMATCH_BINS) + " |",
          "|---|---|---|" + "---|" * len(MISMATCH_BINS)]
    with open(out / "mismatch-hist.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "steps", "tokens"] + [label for label, _ in MISMATCH_BINS])
        for arm in arms:
            r = data[arm]["rollouts"]
            w.writerow([arm, len(r["steps"]), r["tokens"]] + [r["hist"][label] for label, _ in MISMATCH_BINS])
            pct = lambda n: f"{n} ({100 * n / r['tokens']:.1f}%)" if r["tokens"] else str(n)
            L.append(f"| {arm} | {len(r['steps'])} | {r['tokens']} | "
                     + " | ".join(pct(r["hist"][label]) for label, _ in MISMATCH_BINS) + " |")
    L += ["", "Rollout dumps are logging only, alike in every arm: the driver captures the generator output, the scoring "
              "forward's log-probs and the advantages (capture_s, inside the step) and a writer thread decodes and "
              "writes them (write_s, concurrent with the next phase).", "",
          "| arm | steps | capture_s max | write_s max | MB per step | errors |", "|---|---|---|---|---|---|"]
    for arm in arms:
        t = [x for x in data[arm]["rollouts"]["timing"] if "error" not in x]
        e = data[arm]["rollouts"]["errors"]
        L.append(f"| {arm} | {len(t)} | {fmt(max((x['capture_s'] for x in t), default=None))} | "
                 f"{fmt(max((x['write_s'] for x in t), default=None))} | "
                 f"{fmt(max((x['bytes'] for x in t), default=0) / 1e6)} | {'; '.join(e) or '-'} |")
    L += ["", "## Decoded samples (first and last dumped step; one response of each of the first two prompts)", ""]
    clip = lambda text, n: (text if len(text) <= n else text[:n] + f" [... {len(text) - n} more chars]")
    fence = "~~~"
    for arm in arms:
        for step, rows in data[arm]["rollouts"]["samples"].items():
            for r in rows:
                L += [f"**{arm}, step {step}, response {r['i']}** (prompt {r.get('uid')}; finish {r.get('finish_reason')}; "
                      f"{r.get('response_tokens')} tokens; reward {r.get('reward')})", "",
                      fence + "text", clip(r.get("prompt", ""), 400).replace(fence, "~ ~ ~"), "--- response ---",
                      clip(r.get("response", ""), 1200).replace(fence, "~ ~ ~"), fence, ""]
    L += ["", "Figures: curves.png (curves.csv). Tables: steps.csv, summary.csv, memory.csv, foreign.csv, "
              "mismatch-hist.csv."]
    (out / "report.md").write_text("\n".join(L) + "\n")
    print(f"report: {out / 'report.md'}")
    if a.wandb:
        log_wandb(root, out, arms, data)
    return 0


def log_wandb(root, out, arms, data):
    if not os.environ.get("WANDB_API_KEY"):
        cred = Path(os.environ.get("WANDB_ENV_FILE", Path.home() / ".config/isoexec/wandb.env"))
        if cred.is_file():
            for line in cred.read_text().splitlines():
                line = line.strip().removeprefix("export ").strip()
                if "=" in line and not line.startswith("#"):
                    k, _, v = line.partition("=")
                    os.environ.setdefault(k.strip(), v.strip().strip("'\""))
    if not os.environ.get("WANDB_API_KEY"):
        print("W&B: no key available; skipped")
        return
    import wandb

    run = wandb.init(project=os.environ.get("WANDB_PROJECT", "v41-3arm-4xb200"), name=f"{root.name}-report",
                     group=root.name, job_type="report", dir=str(out))
    for name in ("steps", "summary", "memory", "foreign"):
        with open(out / f"{name}.csv") as f:
            rows = list(csv.reader(f))
        if rows:
            run.log({name: wandb.Table(columns=rows[0], data=rows[1:])})
    if (out / "curves.png").is_file():
        run.log({"curves": wandb.Image(str(out / "curves.png"))})
    run.finish()
    print(f"W&B: logged {root.name}-report")


if __name__ == "__main__":
    sys.exit(main())
