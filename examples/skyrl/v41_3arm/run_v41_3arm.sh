#!/usr/bin/env bash
# One arm of the four-B200 three-arm DeepSeek-V4.1-Flash low-bit comparison (GSM8K, 10 GRPO updates), on cards 1, 2, 4
# and 5 of this host. Every arm gets the same SkyRL overrides (spec.py launch_overrides) and the same environment; the
# arm switch selects only the stack: native-bf16 (stock SkyRL, BF16 Megatron, the release's FP8/FP4 vLLM rollout),
# isoexec (IsoExec engine + trainer), native-fq (native-bf16 with SKYRL_DSV41_FAKE_QUANT=vllm_sm100).
#
#   run_v41_3arm.sh ARM [--name NAME] [--steps N] [--final] [--pending KEY,...] [--dry] [--wandb]
#                       [--wait-locks SECONDS] [--reserve SECONDS] [--hard-timeout SECONDS] [--gate-deadlines JSON]
#
#   --final       the timed arm: 10 updates, nothing relaxed, IsoExec and SkyRL at the pinned commits (ISOEXEC_PIN,
#                 SKYRL_PIN: full SHAs) with clean trees; refused otherwise
#   --pending K   (non-final only) relax a setting a dev lane has not landed yet (spec.PENDING); the gate reports the
#                 checks it excuses as PENDING. Unknown or final: refused.
#   --dry         validate the arm's SkyRL configuration on the CPU (IsoExec's admission included) and stop
#   --verify-sync (non-final, isoexec) the IsoExec engines compare every synced Parameter with the trainer's copy and
#                 print [ISOEXEC-WEIGHT-SYNC] PASS per engine rank (isoexec.full_logprob_comparison=true: slower)
#
# Order of a run: launch record (RUN/launch.json) -> provenance (RUN/provenance.json) -> the four card locks -> wait
# for leftovers of the previous holder on the cards -> SkyRL under setsid with the resolved-value probe in every process
# -> sampler (RUN/sampler.jsonl, 5 s) and start-up gate (RUN/gate.json; a FAIL kills the arm) -> watchdog (60 s after
# the last update's metrics line, or the hard timeout) -> rc.txt -> acceptance (RUN/acceptance.json) -> locks released.
# Environment: env.sh (V41_3ARM_ROOT scratch, RUNTIME venv, CKPT, DATA_DIR, SKYRL_SRC, caches). IsoExec only:
# ISOEXEC_PREBUILT_DIR (the swept store; default the store prepare.sh built for this IsoExec commit).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
arm=${1:?expected native-bf16, isoexec or native-fq}
shift
case "$arm" in native-bf16|isoexec|native-fq) ;; *) echo "expected native-bf16, isoexec or native-fq" >&2; exit 2;; esac
name="" steps=10 final=0 pending="" dry=0 wandb=0 wait_locks=0 reserve=1800 hard=14400 deadlines="" verify_sync=0
while (($#)); do
  case "$1" in
    --name) name=$2; shift 2;;
    --steps) steps=$2; shift 2;;
    --final) final=1; shift;;
    --pending) pending=$2; shift 2;;
    --dry) dry=1; shift;;
    --wandb) wandb=1; shift;;
    --verify-sync) verify_sync=1; shift;;
    --wait-locks) wait_locks=$2; shift 2;;
    --reserve) reserve=$2; shift 2;;
    --hard-timeout) hard=$2; shift 2;;
    --gate-deadlines) deadlines=$2; shift 2;;
    *) echo "unexpected argument $1" >&2; exit 2;;
  esac
done
source "$here/env.sh"
LOCK_DIR=/raid/user_data/akj2/glm53-attn/runs
name=${name:-$(date +%Y%m%dT%H%M%S)}
run="$V41_3ARM_ROOT/runs/$name/$arm"
[[ -e $run ]] && { echo "$run exists: one directory per arm run" >&2; exit 2; }
adam=${V41_ADAM:-cpu}
adam_dir="$V41_3ARM_ROOT/adam/$name/$arm"
venv_site=$("$PY" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
flags=()
((final)) && flags+=(--final)
spec_flags=()
((verify_sync)) && spec_flags+=(--verify-sync)
mapfile -t overrides < <("$PY" "$here/spec.py" launch --arm "$arm" --run "$run" --steps "$steps" --adam "$adam" \
  --adam-dir "$adam_dir" --pending "$pending" --isoexec-root "$root" --skyrl-src "$SKYRL_SRC" --python "$PY" \
  --venv-site "$venv_site" "${flags[@]}" "${spec_flags[@]}")
((${#overrides[@]} > 10)) || { echo "no launch overrides (spec.py refused)" >&2; rm -rf "$run"; exit 2; }
run_id=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["run_id"])' "$run/launch.json")
echo "arm $arm -> $run (run id $run_id)"

# ---------------------------------------------------------------------------------------------- the arm's environment
# Identical in every arm unless named below under the arm switch.
export PYTHONPATH="$here/probe:$root:$SKYRL_SRC:$SKYRL_SRC/skyrl-gym"
export V41_3ARM_PROBE_DIR="$run/probe" V41_3ARM_RUN_ID="$run_id" V41_3ARM_LAUNCHER_PID=$$
export CUDA_VISIBLE_DEVICES=1,2,4,5 RAY_ADDRESS=local RAY_DEDUP_LOGS=0
export SKYRL_PYTHONPATH_EXPORT=1 SKYRL_LD_LIBRARY_PATH_EXPORT=1 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_MAX_CONNECTIONS=1 NVTE_TENSOR_HANDLE_POOL_SIZE_MB=512
export VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
export SKYRL_DSV41_ENGRAM_TABLE_DEVICE=cpu SKYRL_OPTIMIZER_OFFLOAD_TO_DISK_CHUNK_NUMEL=16000000
export SKYRL_WAIT_UNTIL_INFERENCE_SERVER_HEALTHY_TIMEOUT_S=7200 SKYRL_WORKER_NCCL_TIMEOUT_IN_S=5400
export SKYRL_STEP_METRICS_JSONL="$run/steps.jsonl" SKYRL_ROLLOUT_AUDIT_LOG="$run/coordinator.log"
export SKYRL_VLLM_STEPS_DIR="$run/vllm-steps"
# Frozen parameters (IsoExec's codes, native's indexer) leave the GPU for pinned host memory between phases in every
# arm (the slice's frozen bytes are a few GB; /raid has no room to spare).
export SKYRL_FROZEN_OFFLOAD_DIR=0
unset SKYRL_DSV41_FAKE_QUANT VLLM_USE_V2_MODEL_RUNNER VLLM_USE_BREAKABLE_CUDAGRAPH VLLM_USE_AOT_COMPILE
unset VLLM_ISOEXEC_REGISTERED VLLM_BATCH_INVARIANT VLLM_PLUGINS ISOEXEC_DG_JIT_SEAL ISOEXEC_PREBUILT_ONLY
entry=("$PY" -u "$root/examples/run_v41_gsm8k.py" --checkpoint "$CKPT" --data "$DATA_DIR")
arm_overrides=()
# provenance checks the pinned IsoExec commit in every arm, after the native arms drop every ISOEXEC_ variable
isoexec_pin=${ISOEXEC_PIN:-}
case "$arm" in
  native-bf16|native-fq)
    while IFS= read -r v; do unset "$v"; done < <(compgen -e | grep '^ISOEXEC_' || true)
    entry+=(--native)
    if [[ $arm == native-fq ]]; then export SKYRL_DSV41_FAKE_QUANT=vllm_sm100; fi;;
  isoexec)
    export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=1 VLLM_USE_AOT_COMPILE=0
    export ISOEXEC_DS_FREEZE_ROUTED_EXPERTS=0 ISOEXEC_LOAD_TIMERS_DIR="$run/load-timers" ISOEXEC_RUN_RECEIPTS="$run/receipts"
    # prepare.sh's store for this isoexec/ tree (its keys cover each kernel's sources and the toolkit)
    isoexec_tree=$(git -C "$root" rev-parse HEAD:isoexec)
    export ISOEXEC_PREBUILT_DIR=${ISOEXEC_PREBUILT_DIR:-$V41_3ARM_ROOT/prebuilt/tree-${isoexec_tree:0:12}}
    if ((final)); then export ISOEXEC_DG_JIT_SEAL=serve,train; fi
    capture=$("$PY" -c 'import sys; from isoexec.models.deepseek_v4_1_flash import deployment as D
print(D.load(sys.argv[1]).trainer_max_tokens)' "$root/isoexec/models/deepseek_v4_1_flash/deploy/node1x4_gsm8k_lowbit.json")
    arm_overrides+=("isoexec.trainer_capture_max_tokens=$capture")
    ((verify_sync)) && arm_overrides+=(isoexec.full_logprob_comparison=true);;
esac
tracking=(trainer.logger=console trainer.project_name=v41-3arm-4xb200 "trainer.run_name=$name-$arm")
if ((wandb)); then
  credentials=${WANDB_ENV_FILE:-$HOME/.config/isoexec/wandb.env}
  if [[ -z ${WANDB_API_KEY:-} && -r $credentials ]]; then set -a; source "$credentials"; set +a; fi
  if [[ -n ${WANDB_API_KEY:-} ]]; then
    export WANDB_RUN_GROUP=$name WANDB_DIR="$run"
    tracking=(trainer.logger=wandb "trainer.project_name=${WANDB_PROJECT:-v41-3arm-4xb200}" "trainer.run_name=$name-$arm")
  else
    echo "no W&B key in $credentials: console logging only" >&2
  fi
fi
# Tests of the gate itself only (never in a final arm): V41_3ARM_GATE_TEST=override:KEY=VALUE appends an override the
# launch record does not hold; =pythonpath:DIR puts DIR first on every process's PYTHONPATH. The gate must FAIL both.
gate_test=()
case "${V41_3ARM_GATE_TEST:-}" in
  "") ;;
  override:*) gate_test=("${V41_3ARM_GATE_TEST#override:}");;
  pythonpath:*) export PYTHONPATH="${V41_3ARM_GATE_TEST#pythonpath:}:$PYTHONPATH";;
  *) echo "V41_3ARM_GATE_TEST must be override:KEY=VALUE or pythonpath:DIR" >&2; exit 2;;
esac
if [[ -n ${V41_3ARM_GATE_TEST:-} ]]; then
  ((final)) && { echo "a final arm takes no gate test" >&2; exit 2; }
  echo "GATE TEST: deliberately misaligned launch ($V41_3ARM_GATE_TEST)" | tee "$run/gate-test.txt"
fi
cmd=("${entry[@]}" --record-config "$run/resolved-config.json" "${overrides[@]}" "${arm_overrides[@]}" "${tracking[@]}"
     "${gate_test[@]}")
printf '%s\n' "${cmd[@]}" > "$run/command.txt"
if ((dry)); then
  set +e
  "${entry[@]}" --validate-only --record-config "$run/resolved-config.json" "${overrides[@]}" "${arm_overrides[@]}" \
    "${tracking[@]}" > "$run/validate.log" 2>&1
  rc=$?
  set -e
  tail -n 5 "$run/validate.log"
  echo "dry validation of $arm: rc $rc ($run/validate.log)"
  exit $rc
fi

# ---------------------------------------------------------------------------------------------- provenance
pins=()
[[ -n $isoexec_pin ]] && pins+=(--expect-isoexec "$isoexec_pin")
[[ -n ${SKYRL_PIN:-} ]] && pins+=(--expect-skyrl "$SKYRL_PIN")
pins+=(--expect-manifest "${CKPT_MANIFEST:?env.sh sets the expected checkpoint manifest}")
CUDA_VISIBLE_DEVICES= "$PY" "$here/provenance.py" record --run "$run" --arm "$arm" --root "$root" --skyrl "$SKYRL_SRC" \
  --python "$PY" --checkpoint "$CKPT" --data "$DATA_DIR" "${pins[@]}" "${flags[@]}" > "$run/provenance.log" 2>&1 \
  || { cat "$run/provenance.log" >&2; echo "provenance refused the arm" >&2; exit 1; }
tail -n 1 "$run/provenance.log"

# ---------------------------------------------------------------------------------------------- the four cards
# Cards are taken as they free up; a card already taken is held for at most RESERVE seconds (--reserve, default 1800:
# longer than the other lanes' single-card jobs) while the rest free up, then everything is released for a minute so
# a lane waiting on one of ours can run.
deadline=$(( $(date +%s) + wait_locks ))
declare -A held=()
reserve_since=0
while :; do
  for n in 1 2 4 5; do
    [[ -n ${held[$n]:-} ]] && continue
    exec {fd}>"$LOCK_DIR/.gpu$n.lock"
    if flock -n "$fd"; then held[$n]=$fd; ((reserve_since)) || reserve_since=$(date +%s); else exec {fd}>&-; fi
  done
  ((${#held[@]} == 4)) && break
  now=$(date +%s)
  if ((reserve_since && now - reserve_since > reserve)); then
    for n in "${!held[@]}"; do fd=${held[$n]}; flock -u "$fd"; exec {fd}>&-; done
    held=() reserve_since=0
    echo "$(date +%FT%T) released cards after ${reserve}s without all four" >> "$run/locks.txt"
    sleep 60
  fi
  if ((now >= deadline)); then
    for n in "${!held[@]}"; do fd=${held[$n]}; flock -u "$fd"; exec {fd}>&-; done
    echo "cards $(for n in 1 2 4 5; do [[ -n ${held[$n]:-} ]] || printf '%s ' "$n"; done)are locked by another lane (waited ${wait_locks}s)" | tee "$run/rc.txt" >&2
    exit 75
  fi
  sleep 10
done
locks=("${held[@]}")
echo "$(date +%FT%T) took the locks of cards 1 2 4 5" | tee "$run/locks.txt"
# The previous holder's trainer (DeepGEMM's MPS daemon) can hold a card for minutes after it exits.
"$PY" "$here/cards.py" wait-leftovers --cards 1,2,4,5 --timeout 600 >> "$run/locks.txt" 2>&1 || true
"$PY" "$here/cards.py" snapshot --cards 1,2,4,5 > "$run/cards-start.json" 2>&1 || true

# ---------------------------------------------------------------------------------------------- run
mkdir -p "$V41_3ARM_PROBE_DIR"
if [[ $arm == isoexec ]]; then
  touch "$run/arm-start"
  (cd "$ISOEXEC_PREBUILT_DIR" && find . -type f ! -name '*.lock' -printf '%P\t%s\n' | LC_ALL=C sort) > "$run/prebuilt-before.tsv"
fi
start=$(date +%s)
setsid "${cmd[@]}" > "$run/skyrl.log" 2>&1 < /dev/null &
pid=$!
# The arm runs in its own session: if this launcher is stopped, it ends the arm (and the cards' holders) with it.
on_signal() {
  echo "$(date +%FT%T) launcher stopped by a signal: ending the arm" >> "$run/watchdog.log"
  "$PY" "$here/gate.py" kill --pid "$pid" --run-id "$run_id" --reason "launcher stopped" >> "$run/watchdog.log" 2>&1
  kill "${sampler:-}" "${gate:-}" 2>/dev/null
  echo 143 > "$run/rc.txt"
  exit 143
}
trap on_signal TERM INT HUP
echo "$pid" > "$run/pid.txt"
"$PY" "$here/sampler.py" --root "$pid" --cards 1,2,4,5 --period 5 > "$run/sampler.jsonl" 2> "$run/sampler.err" &
sampler=$!
gate_args=(live --run "$run" --pid "$pid")
[[ -n $deadlines ]] && gate_args+=(--deadlines "$deadlines")
"$PY" "$here/gate.py" "${gate_args[@]}" > "$run/gate.out" 2>&1 &
gate=$!
marker_at=0 reason=""
while kill -0 "$pid" 2>/dev/null; do
  now=$(date +%s)
  if ((marker_at == 0)) && [[ -f $SKYRL_STEP_METRICS_JSONL ]] && (( $(grep -c . "$SKYRL_STEP_METRICS_JSONL") >= steps )); then
    marker_at=$now
    echo "$(date +%FT%T) the last update's metrics are in; 60 s to exit" >> "$run/watchdog.log"
  fi
  if ((marker_at && now - marker_at > 60)); then reason="60 s after the last update"; break; fi
  if ((now - start > hard)); then reason="hard timeout ${hard}s"; break; fi
  sleep 5 || true
done
if [[ -n $reason ]]; then
  echo "$(date +%FT%T) watchdog: $reason" >> "$run/watchdog.log"
  "$PY" "$here/gate.py" kill --pid "$pid" --run-id "$run_id" --reason "$reason" >> "$run/watchdog.log" 2>&1
fi
set +e
wait "$pid"
rc=$?
wait "$gate"
gate_rc=$?
set -e
if [[ $reason == "60 s after the last update" && $(grep -c . "$SKYRL_STEP_METRICS_JSONL") -ge $steps ]]; then rc=0; fi
echo "$rc" > "$run/rc.txt"
echo "$(date +%FT%T) SkyRL rc $rc, gate rc $gate_rc (${reason:-exited})" | tee -a "$run/watchdog.log"
# Anything the arm left behind (orphaned Ray workers, the MPS daemon) ends before the cards go to the next holder.
"$PY" "$here/gate.py" kill --pid "$pid" --run-id "$run_id" --reason "end of arm" >> "$run/watchdog.log" 2>&1 || true
kill "$sampler" 2>/dev/null || true
if [[ -f $run/prebuilt-before.tsv ]]; then
  (cd "$ISOEXEC_PREBUILT_DIR" && find . -type f ! -name '*.lock' -printf '%P\t%s\n' | LC_ALL=C sort) > "$run/prebuilt-after.tsv"
fi
"$PY" "$here/cards.py" wait-leftovers --cards 1,2,4,5 --timeout 600 --run-id "$run_id" >> "$run/locks.txt" 2>&1 || true
rm -rf "$adam_dir"
for fd in "${locks[@]}"; do flock -u "$fd"; exec {fd}>&-; done
echo "$(date +%FT%T) released the locks" >> "$run/locks.txt"
"$PY" "$here/gate.py" accept --run "$run" > "$run/acceptance.log" 2>&1 || true
tail -n 1 "$run/acceptance.log"
exit "$rc"
