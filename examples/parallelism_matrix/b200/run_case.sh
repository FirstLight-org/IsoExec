#!/bin/bash
# Run one case attempt on one 8xB200 node (no Slurm). The caller picks the GPUs:
#
#   CUDA_VISIBLE_DEVICES=0,1 run_case.sh STAGE RUN CASE_ID ATTEMPT_ID
#
# Same contract as deltaai/run_case.sh: a fresh RUN/<phase>/<case_id>.<attempt>/, Megatron inputs
# from `plan.py inputs`, and launch.json written last from the step exit code and the receipts.
set -euo pipefail
stage=${1:?stage dir}; run=${2:?run dir}; case_id=${3:?case id}; attempt=${4:?attempt id}
source "$(dirname "$0")/env.sh"
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to the GPUs this case may use}"
host_py() { env -u PYTHONPATH PYTHONPATH="$stage/harness" "$PM_PY" "$@"; }
info=$(host_py "$stage/harness/cases.py" --json | host_py -c '
import json, sys
case = next((c for c in json.load(sys.stdin) if c["case_id"] == sys.argv[1]), None)
if case is None:
    sys.exit("unknown case " + sys.argv[1])
p = case["parallel"]
print(case["phase"], case["runtime"], case["mode"], case["gpus"], case["nodes"], p["dp"],
      ",".join(case["missing"]) or "-")
' "$case_id")
read -r phase runtime mode gpus nodes dp missing <<<"$info"
[[ $missing == - ]] || { echo "$case_id is blocked by: $missing" >&2; exit 2; }
(( nodes == 1 )) || { echo "$case_id needs $nodes node(s); this launcher runs one node" >&2; exit 2; }
IFS=, read -r -a visible <<<"$CUDA_VISIBLE_DEVICES"
(( ${#visible[@]} == gpus )) || { echo "$case_id needs $gpus GPUs, CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2; exit 2; }
out="$run/$phase/$case_id.$attempt"
[[ ! -e $out ]] || { echo "$out exists; use a new attempt id" >&2; exit 2; }
mkdir -p "$out" "$run/logs"
log="$run/logs/$case_id.$attempt.log"
echo "[run_case] $case_id attempt=$attempt phase=$phase gpus=$gpus devices=$CUDA_VISIBLE_DEVICES log=$log"
set +e
case $runtime in
  vllm)
    if (( dp == 1 )); then
      pm_exec "$stage" "$mode" "$PM_PY" "$stage/harness/infer_vllm.py" --case "$case_id" \
        --fixture "$PM_FIXTURE" --model-path "$PM_MODEL" --out "$out" >"$log" 2>&1
    else
      # vLLM offline data parallelism (examples/offline_inference/data_parallel.py): one process per DP
      # rank, each seeing every GPU of the case; vLLM places rank k's TP x PP workers at device offset
      # k x TP x PP. Every rank gets the same prompt; rank 0 publishes, rank k writes dp-rank-k/.
      port=$(( 20000 + RANDOM % 20000 ))
      pids=()
      for (( r = 0; r < dp; r++ )); do
        VLLM_DP_RANK=$r VLLM_DP_RANK_LOCAL=$r VLLM_DP_SIZE=$dp VLLM_DP_MASTER_IP=127.0.0.1 VLLM_DP_MASTER_PORT=$port \
          pm_exec "$stage" "$mode" "$PM_PY" "$stage/harness/infer_vllm.py" --case "$case_id" \
          --fixture "$PM_FIXTURE" --model-path "$PM_MODEL" --out "$out" >"$log.dp$r" 2>&1 &
        pids+=($!)
      done
      step_rc=0
      for pid in "${pids[@]}"; do wait "$pid" || step_rc=$?; done
      cat "$log".dp* > "$log"
      (exit $step_rc)
    fi
    ;;
  megatron)
    inputs=()
    input_text=$(host_py "$stage/harness/plan.py" inputs "$run" "$case_id")
    [[ -n $input_text ]] || { echo "no inputs for $case_id" >&2; exit 2; }
    while IFS= read -r input; do inputs+=("$input"); done <<<"$input_text"
    pm_exec "$stage" "$mode" "$PM_PY" -m torch.distributed.run --standalone --nproc-per-node="$gpus" \
      "$stage/harness/score_megatron.py" --case "$case_id" --model-path "$PM_MODEL" --out "$out" \
      -- "${inputs[@]}" >"$log" 2>&1
    ;;
  *) echo "unsupported runtime: $runtime" >&2; false ;;
esac
rc=$?
host_py - "$stage/harness" "$out" "$case_id" "$rc" <<'PY'
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import plan

out = Path(sys.argv[2])
step_rc = int(sys.argv[4])
rc = step_rc
if rc == 0 and not plan._receipt_ok(out, require_launch=False):
    rc = 3
record = {"case": sys.argv[3], "status": "ok" if rc == 0 else "failed",
          "step_exit_code": step_rc, "exit_code": rc, "finished_at": time.time()}
tmp = out / "launch.json.tmp"
tmp.write_text(json.dumps(record, indent=2))
tmp.replace(out / "launch.json")
sys.exit(rc)
PY
rc=$?
set -e
echo "[run_case] $case_id attempt=$attempt exit=$rc"
exit "$rc"
