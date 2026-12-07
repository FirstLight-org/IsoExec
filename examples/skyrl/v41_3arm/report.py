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
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spec  # noqa: E402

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


def read_sampler(run: Path) -> list[dict]:
    path = run / "sampler.jsonl"
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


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


def mean(vals):
    vals = [v for v in vals if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))]
    return sum(vals) / len(vals) if vals else None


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
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()
    root = Path(a.run_root)
    out = Path(a.output_dir) if a.output_dir else root
    out.mkdir(parents=True, exist_ok=True)
    arms = [x for x in a.arms.split(",") if (root / x).is_dir()]
    data = {}
    for arm in arms:
        run = root / arm
        steps = read_steps(run)
        windows = phase_windows(run)
        samples = read_sampler(run)
        mem, foreign = per_phase(samples, windows)
        gate = json.loads((run / "gate.json").read_text()) if (run / "gate.json").is_file() else {}
        acc = json.loads((run / "acceptance.json").read_text()) if (run / "acceptance.json").is_file() else {}
        launch = json.loads((run / "launch.json").read_text()) if (run / "launch.json").is_file() else {}
        data[arm] = dict(steps=steps, mem=mem, foreign=foreign, gate=gate.get("verdict"), accept=acc.get("verdict"),
                         final=launch.get("final"), pending=launch.get("pending", []), host=host_tables(run, samples),
                         engines=launch.get("engines"), checkpoint=checkpoint_of(run))
    cols = [c for c, _ in COLUMNS]
    with open(out / "steps.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "step"] + cols)
        for arm in arms:
            for r in data[arm]["steps"]:
                w.writerow([arm, r["step"]] + [r[c] for c in cols])
    summary = {}
    for arm in arms:
        rows = [r for r in data[arm]["steps"] if r["step"] >= a.first_step]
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
            for r in data[arm]["steps"]:
                w.writerow([arm, r["step"]] + [r[c] for c, _ in CURVES])
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        colors = {"native-bf16": "#1f77b4", "isoexec": "#d62728", "native-fq": "#2ca02c"}
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
        for ax, (col, title) in zip(axes.flat, CURVES):
            for arm in arms:
                xs = [r["step"] for r in data[arm]["steps"] if r[col] is not None]
                ys = [r[col] for r in data[arm]["steps"] if r[col] is not None]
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
    L += ["", "## Model slice", "", spec.SLICE_NOTE, "",
          f"Pinned: `{spec.CHECKPOINT}`, manifest `{spec.CHECKPOINT_MANIFEST}`.", "",
          "| arm | checkpoint | manifest | pinned |", "|---|---|---|---|"]
    for arm in arms:
        ck = data[arm]["checkpoint"]
        L.append(f"| {arm} | `{ck['path']}` | `{(ck['manifest'] or '?')[:16]}` | "
                 f"{'yes' if ck['manifest'] == spec.CHECKPOINT_MANIFEST else '**NO**'} |")
    signals = [x for x in (learning_signal(arm, data[arm]["steps"]) for arm in arms) if x]
    L += ["", "## Learning signal", ""] + ([f"- {x}" for x in signals] or
                                          ["Every arm had a non-zero reward (and advantage) in some update."])
    L += ["", "## Per step", "", "| arm | step | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for arm in arms:
        for r in data[arm]["steps"]:
            L.append(f"| {arm} | {r['step']} | " + " | ".join(fmt(r[c]) for c in cols) + " |")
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
    with open(out / "host-memory.json", "w") as f:
        json.dump({arm: data[arm]["host"] for arm in arms}, f, indent=1)
    L += ["", "## Foreign processes on the cards per phase (5 s samples)", "",
          "| arm | phase | user | card | command | samples | MiB max |", "|---|---|---|---|---|---|---|"]
    for arm in arms:
        for (phase, user, card, cmd), v in sorted(data[arm]["foreign"].items(), key=str):
            L.append(f"| {arm} | {phase} | {user} | {card} | `{cmd[:60]}` | {v['samples']} | {v['mib_max']} |")
    L += ["", "Figures: curves.png (curves.csv). Tables: steps.csv, summary.csv, memory.csv, foreign.csv."]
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
