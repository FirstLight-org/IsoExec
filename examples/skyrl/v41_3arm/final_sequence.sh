#!/usr/bin/env bash
# The comparison end to end, unattended: a one-update preflight of every arm at the final pins, then the three timed
# ten-update arms back to back, stopping at the first failure.
#
#   ISOEXEC_PIN=<40 hex> SKYRL_PIN=<40 hex> SKYRL_SRC=<checkout at SKYRL_PIN> \
#     final_sequence.sh --name NAME [--from preflight|timed] [--wandb]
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
# Status: $V41_3ARM_ROOT/runs/NAME.status.json (phase, arm, state, the verdicts so far; rewritten at every change) and
# NAME.status.log (one line per event). Exit 0 when all six arms passed, 1 at the first failure, 2 on bad usage.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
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
if not acc or failed:
    problems.append("acceptance " + (", ".join(c.get("id", "?") for c in failed) or "missing"))
prov = load("provenance.json")
if prov.get("problems"):
    problems.append("provenance " + "; ".join(prov["problems"])[:300])
print("; ".join(problems))
sys.exit(1 if problems else 0)
EOF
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
    if [[ -e $run ]]; then fail "$phase" "$arm" "$run exists (one directory per arm run: pick another --name)"; fi
    args=(--name "$where" --wait-locks 3600 "${wandb[@]}")
    if [[ $phase == preflight ]]; then args+=(--steps 1 --hard-timeout 5400); else args+=(--final --hard-timeout 16200); fi
    note "$phase" "$arm" RUNNING "$run"
    "$here/run_v41_3arm.sh" "$arm" "${args[@]}" > "$runs/$where.$arm.launcher.log" 2>&1
    rc=$?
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
  if ! "$PY" "$here/config_diff.py" "$runs/$where" --arms "$(IFS=,; echo "${ARMS[*]}")" "${diff_args[@]}" \
      > "$runs/$where.config-diff.log" 2>&1; then
    fail "$phase" config-diff "$(tail -n 1 "$runs/$where.config-diff.log")"
  fi
  note "$phase" config-diff PASSED "$(tail -n 1 "$runs/$where.config-diff.log")"
  "$PY" "$here/report.py" "$runs/$where" --arms "$(IFS=,; echo "${ARMS[*]}")" "${wandb[@]}" \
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

note start - RUNNING "IsoExec $ISOEXEC_PIN, SkyRL $SKYRL_PIN, from $from"
[[ $from == preflight ]] && run_phase preflight
wait_sweep
run_phase timed
note done - PASSED "six arms passed; report $runs/$name/report.md"
exit 0
