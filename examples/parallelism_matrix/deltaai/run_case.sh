#!/bin/bash
# Run one case attempt inside a held allocation (login node):
#
#   run_case.sh HOLD_JOB STAGE RUN CASE_ID ATTEMPT_ID
#
# RUN is the results directory of this formal run. The attempt writes a fresh
# RUN/<phase>/<case_id>.<attempt>/ and never reuses an earlier attempt's output. Megatron cases
# take their inputs from `plan.py inputs`. Blocked cases are refused by the Python scripts too.
set -euo pipefail
hold=${1:?hold job id}; stage=${2:?stage dir}; run=${3:?run dir}; case_id=${4:?case id}; attempt=${5:?attempt id}
source "$(dirname "$0")/env.sh"
mkdir -p "$PM_ROOT/locks"
exec 9>"$PM_ROOT/locks/hold-$hold.lock"
flock -n 9 || { echo "another case is active in hold $hold" >&2; exit 75; }
info=$(python3 "$stage/harness/cases.py" --json | python3 -c '
import json, sys
case = next((c for c in json.load(sys.stdin) if c["case_id"] == sys.argv[1]), None)
if case is None:
    sys.exit("unknown case " + sys.argv[1])
p = case["parallel"]
print(case["phase"], case["runtime"], case["mode"], case["gpus"], case["nodes"], p["tp"], p["dp"],
      ",".join(case["missing"]) or "-")
' "$case_id")
read -r phase runtime mode gpus nodes tp dp missing <<<"$info"
[[ $missing == - ]] || { echo "$case_id is blocked by: $missing" >&2; exit 2; }
held_nodes=$(squeue -h -j "$hold" -o %D)
(( held_nodes >= nodes )) || { echo "hold job $hold has $held_nodes node(s), $case_id needs $nodes" >&2; exit 2; }
out="$run/$phase/$case_id.$attempt"
[[ ! -e $out ]] || { echo "$out exists; use a new attempt id" >&2; exit 2; }
mkdir -p "$out" "$run/logs"
log="$run/logs/$case_id.$attempt.log"
per_node=$(( gpus / nodes ))
master=$(scontrol show hostnames "$(squeue -h -j "$hold" -o %N)" | head -n1)
port=$(( 20000 + RANDOM % 20000 ))
# PM_STEP_OVERLAP=0 drops --overlap (an --overlap step inside a 1-CPU allocation may be refused the
# GPUs it asks for). --gpu-bind=none is used only by the multi-rank paths below: on DeltaAI it makes
# Slurm export a single CUDA_VISIBLE_DEVICES entry for a one-task step that holds several GPUs.
overlap=(--overlap)
[[ ${PM_STEP_OVERLAP:-1} != 0 ]] || overlap=()
step=(srun --jobid="$hold" "${overlap[@]}" --nodes="$nodes" --kill-on-bad-exit=1 --time=02:00:00)
# A step launched from the login node gets one CPU unless it asks; PM_CPUS_PER_GPU gives each
# single-task step GPUS x PM_CPUS_PER_GPU CPUs (IsoExec capture and kernel compilation are CPU-bound).
cpus=()
if [[ -n ${PM_CPUS_PER_GPU:-} ]]; then cpus=(--cpus-per-task=$(( per_node * PM_CPUS_PER_GPU ))); fi

echo "[run_case] $case_id attempt=$attempt phase=$phase gpus=$gpus nodes=$nodes log=$log"
inputs=()
if [[ $runtime == megatron ]]; then
  input_text=$(python3 "$stage/harness/plan.py" inputs "$run" "$case_id")
  [[ -n $input_text ]] || { echo "no inputs for $case_id" >&2; exit 2; }
  while IFS= read -r input; do inputs+=("$input"); done <<<"$input_text"
fi
# Quote each argument once for the shell that will consume it.
printf -v env_source 'source %q\n' "$stage/harness/deltaai/env.sh"
printf -v infer_cmd '%q ' pm_exec "$stage" "$mode" "$PM_PY" /stage/harness/infer_vllm.py \
  --case "$case_id" --fixture "$PM_FIXTURE" --model-path "$PM_MODEL" --out "$out"
set +e  # record the step exit code instead of aborting before it is logged
case $runtime in
  vllm)
    if (( dp > 1 )); then
      # One process per DP rank; each rank sees every allocated GPU on its node.
      printf -v dp_env 'export VLLM_DP_RANK=$SLURM_PROCID VLLM_DP_RANK_LOCAL=$SLURM_LOCALID VLLM_DP_SIZE=%q VLLM_DP_MASTER_IP=%q VLLM_DP_MASTER_PORT=%q\n' \
        "$dp" "$master" "$port"
      "${step[@]}" --gpu-bind=none --ntasks="$dp" --ntasks-per-node=$(( dp / nodes )) --gpus-per-node="$per_node" \
        bash -euo pipefail -c "$dp_env$env_source$infer_cmd" >"$log" 2>&1
    elif (( nodes > 1 )); then
      # TP across two nodes; the Ray driver runs on the first node.
      # Ray's default node IP is the source address of the default route. On DeltaAI that is the
      # public VLAN address (hsn*.561), and a TCP connection from a node to its own public address
      # times out, so the head could not reach its own GCS. Each node therefore uses the lowest of
      # its HSN addresses for Ray (--node-ip-address) and vLLM (VLLM_HOST_IP). A node name resolves
      # to its four HSN addresses in rotating order; the lowest is the same on every node.
      ray_body='
        py=$1; master=$2; port=$3; per_node=$4; case_id=$5; fixture=$6; model=$7; out=$8
        lowest_ipv4() {
          "$py" -c "import socket, sys; print(min({a[4][0] for a in socket.getaddrinfo(sys.argv[1], None, socket.AF_INET)}, key=socket.inet_aton))" "$1"
        }
        head_ip=$(lowest_ipv4 "$master")
        if [[ $SLURM_PROCID == 0 ]]; then node_ip=$head_ip; else node_ip=$(lowest_ipv4 "$SLURMD_NODENAME"); fi
        # Binding fails unless node_ip belongs to this node (on the head: the task runs on $master).
        "$py" -c "import socket, sys; socket.socket().bind((sys.argv[1], 0))" "$node_ip" \
          || { echo "$node_ip is not an address of $SLURMD_NODENAME" >&2; exit 2; }
        export VLLM_HOST_IP=$node_ip  # inherited by the Ray workers started on this node
        if [[ $SLURM_PROCID == 0 ]]; then
          "$py" -m ray.scripts.scripts start --head --node-ip-address="$head_ip" --port="$port" \
            --num-gpus="$per_node"
          sleep 30
          rc=0
          RAY_ADDRESS="$head_ip:$port" "$py" /stage/harness/infer_vllm.py --case "$case_id" \
            --fixture "$fixture" --model-path "$model" --out "$out" || rc=$?
          touch "$out/ray-driver.done"
          cleanup_rc=0
          "$py" -m ray.scripts.scripts stop || cleanup_rc=$?
          if (( rc == 0 )); then rc=$cleanup_rc; fi
          exit "$rc"
        else
          sleep 10
          "$py" -m ray.scripts.scripts start --address="$head_ip:$port" --node-ip-address="$node_ip" \
            --num-gpus="$per_node"
          while [[ ! -f $out/ray-driver.done ]]; do sleep 1; done
          "$py" -m ray.scripts.scripts stop
        fi'
      printf -v ray_cmd '%q ' pm_exec "$stage" "$mode" bash -euo pipefail -c "$ray_body" bash \
        "$PM_PY" "$master" "$port" "$per_node" "$case_id" "$PM_FIXTURE" "$PM_MODEL" "$out"
      "${step[@]}" --gpu-bind=none --ntasks="$nodes" --ntasks-per-node=1 --gpus-per-node="$per_node" \
        bash -euo pipefail -c "$env_source$ray_cmd" >"$log" 2>&1
    else
      "${step[@]}" "${cpus[@]}" --ntasks=1 --gpus-per-task="$per_node" \
        bash -euo pipefail -c "$env_source$infer_cmd" >"$log" 2>&1
    fi
    ;;
  megatron)
    if (( nodes == 1 )); then
      # One task holds every GPU; torchrun starts one rank per GPU (RANK, LOCAL_RANK, WORLD_SIZE).
      printf -v score_cmd '%q ' pm_exec "$stage" "$mode" "$PM_PY" -m torch.distributed.run --standalone \
        --nproc-per-node="$gpus" /stage/harness/score_megatron.py \
        --case "$case_id" --model-path "$PM_MODEL" --out "$out" -- "${inputs[@]}"
      "${step[@]}" "${cpus[@]}" --ntasks=1 --gpus-per-task="$gpus" \
        bash -euo pipefail -c "$env_source$score_cmd" >"$log" 2>&1
    else
    printf -v rank_env 'export RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS MASTER_ADDR=%q MASTER_PORT=%q\n' \
      "$master" "$port"
    printf -v score_cmd '%q ' pm_exec "$stage" "$mode" "$PM_PY" /stage/harness/score_megatron.py \
      --case "$case_id" --model-path "$PM_MODEL" --out "$out" -- "${inputs[@]}"
    "${step[@]}" --gpu-bind=none --ntasks="$gpus" --ntasks-per-node="$per_node" --gpus-per-node="$per_node" \
      bash -euo pipefail -c "$rank_env$env_source$score_cmd" >"$log" 2>&1
    fi
    ;;
  *)
    echo "unsupported runtime: $runtime" >&2; false
    ;;
esac
rc=$?
python3 - "$stage/harness" "$out" "$case_id" "$rc" <<'PY'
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
