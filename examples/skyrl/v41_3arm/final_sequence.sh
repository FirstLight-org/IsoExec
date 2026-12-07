#!/usr/bin/env bash
# The comparison end to end, unattended: a one-update preflight of every arm at the final pins, then the three timed
# ten-update arms back to back, stopping at the first failure.
#
#   ISOEXEC_PIN=<40 hex> SKYRL_PIN=<40 hex> SKYRL_SRC=<checkout at SKYRL_PIN> \
#     final_sequence.sh --name NAME [--from preflight|timed] [--wandb]
#
# Rerunning with the same NAME resumes: an arm whose run directory passed is kept, a failed one must be set aside.
#
#   1. preflight  run_v41_3arm.sh ARM --name NAME-preflight --steps 1 for isoexec, native-fq, native-bf16 (this order:
#                 isoexec is the engine's first load of the slice; native-fq warms the FlashInfer autotune cache if the
#                 pins moved it). Each needs rc 0, gate PASS, acceptance PASS (for the preflight a native arm may
#                 autotune), provenance at the pins with no problem. Then config_diff over the three: PASS (no c/d).
#   (between)     while $V41_3ARM_ROOT/prep/sweep.running exists (a prebuilt sweep of this tree writing the store), wait;
#                 its prep/sweep.rc must then read 0.
#   2. timed      run_v41_3arm.sh ARM --name NAME --final for isoexec, native-fq, native-bf16: rc 0, gate PASS,
#                 acceptance PASS. Nothing may change between arms: each arm's provenance (IsoExec and SkyRL commits and
#                 trees, harness, venv, checkpoint, runtime, cards) must equal the phase's first arm's
#                 (provenance.py compare). Then config_diff --final and the report over the three.
#
# Host RAM: before every arm the driver waits, without a timeout, until MemAvailable has stayed >= the arm's host-
# memory peak + HOSTMEM_MARGIN_GIB (150) for ADMIT_WINDOW_S (120) seconds in a row and, at the moment of admission, no
# other user's process has FOREIGN_RSS_GIB (600) GiB RSS or more: short foreign runs of a few hundred GiB stay under
# Ray's threshold next to an arm, only the long TB-sized ones do not (a status line every 10 min; every check, with
# the largest foreign processes, in NAME.hostmem.log). Peaks (GiB): HOSTMEM_PEAK_<ARM> (isoexec 900, native-fq 811, native-bf16
# 806: the MemAvailable drop of each smoke; isoexec's is an estimate, its smoke was killed at Ray's threshold by a
# foreign 1 TB process). Ray's memory threshold is left alone.
#
# Card holds: between arms (and while an arm waits for host RAM) hold_card.sh holds HOLD_GIB (150) GiB of each card
# under its lane lock (a card another user is on is taken when they leave); right before an arm launches the driver
# releases every hold and waits for the holders to exit, so a hold and an arm never share a card. HOLD=0 disables.
#
# Status: $V41_3ARM_ROOT/runs/NAME.status.json (phase, arm, state, the verdicts so far; rewritten at every change) and
# NAME.status.log (one line per event). Exit 0 when all six arms passed, 1 at the first failure, 2 on bad usage.
set -uo pipefail
# HARNESS: the pinned checkout's harness directory, when this driver runs from a copy outside it (so a driver change
# does not move the pin); default this script's directory.
here=$(cd "${HARNESS:-$(dirname "$0")}" && pwd)
# ANALYSIS: where config_diff.py and report.py come from (default the harness); they only read the run directories, so
# a newer committed copy may classify and report the pinned runs.
analysis=$(cd "${ANALYSIS:-$here}" && pwd)
root=$(cd "$here/../../.." && pwd)
source "$here/env.sh"
name="" from=preflight wandb=()
while (($#)); do
  case $1 in
    --name) name=$2; shift 2;;
    --from) from=$2; shift 2;;
    --wandb) wandb=(--wandb); shift;;
    *) echo "unexpected argument $1" >&2; exit 2;;
  esac
done
[[ -n $name ]] || { echo "--name is required" >&2; exit 2; }
[[ $from == preflight || $from == timed ]] || { echo "--from preflight|timed" >&2; exit 2; }
for v in ISOEXEC_PIN SKYRL_PIN; do
  [[ ${!v:-} =~ ^[0-9a-f]{40}$ ]] || { echo "$v must be a full 40-hex commit" >&2; exit 2; }
done
[[ $(git -C "$root" rev-parse HEAD) == "$ISOEXEC_PIN" ]] || { echo "$root is not at ISOEXEC_PIN" >&2; exit 2; }
[[ $(git -C "$SKYRL_SRC" rev-parse HEAD) == "$SKYRL_PIN" ]] || { echo "$SKYRL_SRC is not at SKYRL_PIN" >&2; exit 2; }
export ISOEXEC_PIN SKYRL_PIN SKYRL_SRC
ARMS=(isoexec native-fq native-bf16)
runs="$V41_3ARM_ROOT/runs"
status="$runs/$name.status.json"
log="$runs/$name.status.log"
mkdir -p "$runs"
declare -A verdict=()

note() {   # note PHASE ARM STATE [DETAIL]: append a line, rewrite the status file
  local phase=$1 arm=$2 state=$3 detail=${4:-}
  echo "$(date +%FT%T) $phase $arm $state${detail:+ $detail}" | tee -a "$log"
  verdict["$phase/$arm"]="$state${detail:+: $detail}"
  local items=""
  for k in "${!verdict[@]}"; do items+="$k"$'\t'"${verdict[$k]}"$'\n'; done
  NAME=$name PHASE=$phase ARM=$arm STATE=$state DETAIL=$detail ITEMS=$items "$PY" - "$status" <<'EOF'
import json, os, sys, time
items = dict(line.split("\t", 1) for line in os.environ["ITEMS"].splitlines() if "\t" in line)
out = dict(name=os.environ["NAME"], updated=time.strftime("%Y-%m-%dT%H:%M:%S"), phase=os.environ["PHASE"],
           arm=os.environ["ARM"], state=os.environ["STATE"], detail=os.environ["DETAIL"],
           pins=dict(isoexec=os.environ["ISOEXEC_PIN"], skyrl=os.environ["SKYRL_PIN"]), arms=dict(sorted(items.items())))
tmp = sys.argv[1] + ".tmp"
with open(tmp, "w") as f:
    json.dump(out, f, indent=1)
os.replace(tmp, sys.argv[1])
EOF
}

fail() { note "$1" "$2" FAILED "$3"; echo "STOPPED at $1 $2: $3" | tee -a "$log" >&2; exit 1; }

check_arm() {   # check_arm PHASE ARM RUN: the arm's verdicts; prints the reason and returns 1 on a failure
  "$PY" - "$1" "$2" "$3" <<'EOF'
import json, sys
from pathlib import Path
phase, arm, run = sys.argv[1], sys.argv[2], Path(sys.argv[3])
def load(name):
    p = run / name
    return json.loads(p.read_text()) if p.is_file() else {}
problems = []
rc = (run / "rc.txt").read_text().strip() if (run / "rc.txt").is_file() else "missing"
if rc != "0":
    problems.append(f"rc {rc}")
gate = load("gate.json")
if gate.get("verdict") != "PASS":
    problems.append(f"gate {gate.get('verdict')}: " + ", ".join(c.get("id", "?") for c in gate.get("checks", [])
                                                                 if c.get("status") == "FAIL")[:300])
acc = load("acceptance.json")
failed = [c for c in acc.get("checks", []) if c.get("status") == "FAIL"]
if phase == "preflight":
    # A preflight may warm what the sealed timed arm only reads: native's autotune cache, IsoExec's prebuilt store
    # (unsealed outside --final, so it compiles into the store rather than refusing; a seal line still fails).
    def warmed(c):
        if c.get("id") == "native.autotune_cache_warm":
            return True
        return c.get("id") == "isoexec.no_post_seal_compiles" and not (c.get("observed") or {}).get("lines")
    failed = [c for c in failed if not warmed(c)]
def artifacts_unchanged(c):
    # isoexec.no_post_seal_compiles judged on the compiled artifacts: every prebuilt store entry except jit_warm's
    # signature log (dg-shapes.jsonl, appended by any process running without ISOEXEC_PREBUILT_ONLY) unchanged, and
    # no seal line
    if c.get("id") != "isoexec.no_post_seal_compiles" or (c.get("observed") or {}).get("lines"):
        return False
    def entries(name):
        p = run / name
        return {l.split("\t")[0]: l for l in p.read_text().splitlines() if l and not l.startswith("dg-shapes.jsonl\t")} \
            if p.is_file() else None
    before, after = entries("prebuilt-before.tsv"), entries("prebuilt-after.tsv")
    return before is not None and before == after
failed = [c for c in failed if not artifacts_unchanged(c)]
if not acc or failed:
    problems.append("acceptance " + (", ".join(c.get("id", "?") for c in failed) or "missing"))
prov = load("provenance.json")
if prov.get("problems"):
    problems.append("provenance " + "; ".join(prov["problems"])[:300])
print("; ".join(problems))
sys.exit(1 if problems else 0)
EOF
}

declare -A PEAK=([isoexec]=${HOSTMEM_PEAK_ISOEXEC:-900} [native-fq]=${HOSTMEM_PEAK_NATIVE_FQ:-811}
                 [native-bf16]=${HOSTMEM_PEAK_NATIVE_BF16:-806})
MARGIN=${HOSTMEM_MARGIN_GIB:-150}
ADMIT_WINDOW_S=${ADMIT_WINDOW_S:-120}
FOREIGN_RSS_GIB=${FOREIGN_RSS_GIB:-600}

avail_gib() { awk '/^MemAvailable:/ {printf "%d", $2 / 1048576}' /proc/meminfo; }

foreign_big() {   # other users' processes at or above FOREIGN_RSS_GIB of RSS: user:pid:GiB
  ps -eo user:20,pid,rss --no-headers --sort=-rss | head -n 20 | awk -v me="$(id -un)" -v t="$FOREIGN_RSS_GIB" \
    '$1 != me && $3 / 1048576 >= t {printf "%s:%s:%.0fGiB ", $1, $2, $3 / 1048576}'
}

foreign_top() {   # the largest processes of other users: user pid rss_gib etime command
  ps -eo user:20,pid,rss,etime,args --sort=-rss --no-headers | awk -v me="$(id -un)" \
    '$1 != me {printf "%s %s %.0fGiB %s %s; ", $1, $2, $3 / 1048576, $4, substr($5, 1, 60); if (++n == 3) exit}'
}

admit() {   # admit PHASE ARM: MemAvailable >= the arm's peak + margin for the window, no huge foreign process now
  local phase=$1 arm=$2 need=$(( ${PEAK[$2]} + MARGIN )) since="" start=$SECONDS last=$SECONDS avail big
  while :; do
    avail=$(avail_gib)
    big=$(foreign_big)
    echo "$(date +%FT%T) $phase $arm need $need avail $avail big [$big] | $(foreign_top)" >> "$runs/$name.hostmem.log"
    if (( avail >= need )); then
      since=${since:-$SECONDS}
      if (( SECONDS - since >= ADMIT_WINDOW_S )) && [[ -z $big ]]; then
        note "$phase" "$arm" ADMITTED "host RAM: MemAvailable ${avail} GiB >= ${need} for ${ADMIT_WINDOW_S} s, no foreign process >= ${FOREIGN_RSS_GIB} GiB RSS now (waited $((SECONDS - start)) s); top foreign: $(foreign_top)"
        return 0
      fi
    else
      since=""
    fi
    if (( SECONDS - last >= 600 )); then
      last=$SECONDS
      note "$phase" "$arm" WAITING "host RAM: MemAvailable ${avail} GiB (need ${need} = peak ${PEAK[$arm]} + ${MARGIN}), foreign >= ${FOREIGN_RSS_GIB} GiB: [${big}]; window $((since ? SECONDS - since : 0))/${ADMIT_WINDOW_S} s; top foreign: $(foreign_top)"
    fi
    sleep 10
  done
}

HOLD=${HOLD:-1}
HOLD_GIB=${HOLD_GIB:-150}
HOLD_CARDS=${HOLD_CARDS:-1 2 4 5}
export HOLD_DIR=${HOLD_DIR:-$V41_3ARM_ROOT/holds}
hold_script=$(cd "$(dirname "$0")" && pwd)/hold_card.sh
[[ -x $hold_script ]] || hold_script=$here/hold_card.sh

holds_up() {   # (re)start a holder on every card that has none
  ((HOLD)) || return 0
  local c pidf
  for c in $HOLD_CARDS; do
    pidf=$HOLD_DIR/gpu$c/daemon.pid
    rm -f "$HOLD_DIR/gpu$c/release"
    if [[ -f $pidf ]] && kill -0 "$(cat "$pidf")" 2>/dev/null; then continue; fi
    mkdir -p "$HOLD_DIR/gpu$c"
    setsid -f bash "$hold_script" "$c" "$HOLD_GIB" > /dev/null 2>&1 < /dev/null
  done
  note holds - UP "cards $HOLD_CARDS, $HOLD_GIB GiB each (holders take a card when it is free)"
}

holds_down() {   # release every hold and wait for its holder (and the memory and lock it held) to go
  ((HOLD)) || return 0
  local c pidf t=0 left
  for c in $HOLD_CARDS; do mkdir -p "$HOLD_DIR/gpu$c"; touch "$HOLD_DIR/gpu$c/release"; done
  while :; do
    left=""
    for c in $HOLD_CARDS; do
      pidf=$HOLD_DIR/gpu$c/daemon.pid
      if [[ -f $pidf ]] && kill -0 "$(cat "$pidf")" 2>/dev/null; then left+=" $c"; fi
    done
    [[ -z $left ]] && break
    ((t < 300)) || fail holds - "holders on cards$left did not exit within 300 s"
    sleep 2; t=$((t + 2))
  done
  if pgrep -u "$(id -un)" -f "hold.py $HOLD_GIB $HOLD_DIR/" > /dev/null; then fail holds - "a hold.py of $HOLD_DIR is still running"; fi
  note holds - RELEASED "after ${t} s"
}

same_as_first() {   # same_as_first RUN FIRST_RUN: what every arm must share with the first, unchanged
  "$PY" "$here/provenance.py" compare "$2" "$1" > "$1.provenance-compare.txt" 2>&1
}

run_phase() {   # run_phase PHASE
  local phase=$1 arm run rc why first="" args
  local where=$name
  [[ $phase == preflight ]] && where=$name-preflight
  for arm in "${ARMS[@]}"; do
    run="$runs/$where/$arm"
    if [[ -e $run ]]; then
      # a rerun of the driver resumes: an arm that already passed is kept, a failed one must be set aside first
      if why=$(check_arm "$phase" "$arm" "$run") && { [[ -z $first ]] || same_as_first "$run" "$first"; }; then
        first=${first:-$run}
        note "$phase" "$arm" PASSED "kept from an earlier pass of this driver ($run)"
        continue
      fi
      fail "$phase" "$arm" "$run exists and did not pass ($why): set it aside (rename it ARM.<cause>, CAUSE.txt) to rerun it"
    fi
    admit "$phase" "$arm"
    holds_down
    args=(--name "$where" --wait-locks 3600 "${wandb[@]}")
    if [[ $phase == preflight ]]; then args+=(--steps 1 --hard-timeout 5400); else args+=(--final --hard-timeout 16200); fi
    note "$phase" "$arm" RUNNING "$run"
    "$here/run_v41_3arm.sh" "$arm" "${args[@]}" > "$runs/$where.$arm.launcher.log" 2>&1
    rc=$?
    holds_up
    why=$(check_arm "$phase" "$arm" "$run") || fail "$phase" "$arm" "launcher rc $rc; $why"
    if [[ -z $first ]]; then
      first=$run
    elif ! same_as_first "$run" "$first"; then
      fail "$phase" "$arm" "provenance differs from $first ($run.provenance-compare.txt)"
    fi
    note "$phase" "$arm" PASSED "rc $rc, gate PASS, acceptance PASS"
  done
  local diff_args=()
  [[ $phase == timed ]] && diff_args=(--final)
  if ! "$PY" "$analysis/config_diff.py" "$runs/$where" --arms "$(IFS=,; echo "${ARMS[*]}")" "${diff_args[@]}" \
      > "$runs/$where.config-diff.log" 2>&1; then
    fail "$phase" config-diff "$(tail -n 1 "$runs/$where.config-diff.log")"
  fi
  note "$phase" config-diff PASSED "$(tail -n 1 "$runs/$where.config-diff.log")"
  "$PY" "$analysis/report.py" "$runs/$where" --arms "$(IFS=,; echo "${ARMS[*]}")" "${wandb[@]}" \
    > "$runs/$where.report.log" 2>&1 || true
  note "$phase" report DONE "$runs/$where/report.md"
}

wait_sweep() {   # the sealed timed arms read the store: no sweep may still be writing it, and the last one passed
  local flag="$V41_3ARM_ROOT/prep/sweep.running" rcf="$V41_3ARM_ROOT/prep/sweep.rc" waited=0
  [[ -e $flag ]] && note sweep - WAITING "$flag"
  while [[ -e $flag ]]; do
    sleep 30; waited=$((waited + 30))
    ((waited < 14400)) || fail sweep - "still running after 4 h ($flag)"
  done
  if [[ -e $rcf ]]; then
    [[ $(cat "$rcf") == 0 ]] || fail sweep - "prebuilt sweep rc $(cat "$rcf") (prep/prepare-prebuilt-sp.log)"
    note sweep - PASSED "rc 0 after ${waited} s"
  fi
}

note start - RUNNING "IsoExec $ISOEXEC_PIN, SkyRL $SKYRL_PIN, from $from; harness $here; analysis $analysis"
holds_up
[[ $from == preflight ]] && run_phase preflight
wait_sweep
run_phase timed
note done - PASSED "six arms passed; report $runs/$name/report.md"
exit 0
