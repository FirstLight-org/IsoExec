#!/bin/bash
# Run every ready case of one phase and one GPU count, in cases.py order, inside one hold job:
#
#   PM_MODE=enabled|native phase.sh HOLD_JOB STAGE RUN inference|scoring GPUS ATTEMPT_ID [--dry-run]
#
# PM_MODE selects one mode (default: both). Run order (README section 6): Enabled inference
# 1, 2, 4, 8 -> Enabled scoring 1, 2, 4, 8 -> plan.py consistency -> the same for Native -> plan.py pairs.
# A failed case is recorded and the phase continues with the next case; nothing is retried here.
set -euo pipefail
hold=${1:?}; stage=${2:?}; run=${3:?}; phase=${4:?}; gpus=${5:?}; attempt=${6:?}; dry=${7:-}
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env.sh"   # host python3 >= 3.8
[[ -z $dry || $dry == --dry-run ]] || { echo "unknown option: $dry" >&2; exit 2; }
mode_args=()
[[ -z ${PM_MODE:-} ]] || mode_args=(--mode "$PM_MODE")
case_lines=$(python3 "$stage/harness/cases.py" --json --phase "$phase" "${mode_args[@]}" --runnable-only | python3 -c '
import json, sys
for c in json.load(sys.stdin):
    if c["gpus"] == int(sys.argv[1]):
        print(c["case_id"])
' "$gpus")
ids=()
if [[ -n $case_lines ]]; then
  while IFS= read -r id; do ids+=("$id"); done <<<"$case_lines"
fi
(( ${#ids[@]} > 0 )) || { echo "no runnable cases for $phase/$gpus" >&2; exit 2; }
echo "[phase] $phase gpus=$gpus cases=${#ids[@]}: ${ids[*]}"
summary="$run/logs/phase-$phase-$gpus-$attempt.tsv"
mkdir -p "$run/logs"
failed=0
for id in "${ids[@]}"; do
  if [[ $dry == --dry-run ]]; then
    printf -v dry_command '%q ' "$here/run_case.sh" "$hold" "$stage" "$run" "$id" "$attempt"
    printf 'would run: %s\n' "$dry_command"
    continue
  fi
  rc=0
  "$here/run_case.sh" "$hold" "$stage" "$run" "$id" "$attempt" || rc=$?
  printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$id" "$attempt" "$rc" | tee -a "$summary"
  if (( rc != 0 )); then failed=1; fi
done
exit "$failed"
