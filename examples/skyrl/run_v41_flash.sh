#!/usr/bin/env bash
# One arm (native SkyRL or IsoExec) of the multi-node V4.1 Flash low-bit GSM8K comparison; run on the Ray head.
#   run_v41_flash.sh native|isoexec [--rehearsal] [--validate-only] [--wandb]
# --rehearsal: two short updates that fill native's FlashInfer autotune cache and run IsoExec sealed (no late JIT).
# Environment: CKPT, DATA_DIR, RUN_ROOT, ADAM_ROOT (node-local), RUNTIME, SKYRL_SRC, CUDA_HOME (13.0 or 13.2);
# IsoExec: ISOEXEC_PREBUILT_DIR. Timed arms: CHECKPOINT_MANIFEST, PINNED_ISOEXEC_COMMIT, PINNED_SKYRL_COMMIT.
# Site overrides: V41_DEPLOYMENT (default deploy/node3x8_gsm8k_lowbit.json), V41_TRAIN_PROMPTS, V41_ENGINE_UTIL,
# V41_HOST_BUFFERS (shm|memfd), V41_NODE_LOCAL_RUN_ROOT=1, V41_STEPS, V41_NATIVE_PRECISION (fake_quant|bf16).
# After both arms: v41_flash_gate/config_diff.py RUN_ROOT --arms native,isoexec (docs/v41-flash-lowbit.md).
set -euo pipefail
mode=${1:?expected native or isoexec}
shift
case "$mode" in native|isoexec) ;; *) echo "expected native or isoexec" >&2; exit 2;; esac
validate=()
wandb=0
rehearsal=0
for option in "$@"; do
  case "$option" in
    --rehearsal) rehearsal=1;;
    --validate-only) validate=(--validate-only);;
    --wandb) wandb=1;;
    *) echo "unexpected argument $option" >&2; exit 2;;
  esac
done
root=$(cd "$(dirname "$0")/../.." && pwd)
: "${CKPT:?release-format checkpoint}" "${DATA_DIR:?GSM8K parquet directory}" "${RUN_ROOT:?new shared directory}"
: "${ADAM_ROOT:?node-local optimizer storage}" "${RUNTIME:?IsoExec runtime}" "${SKYRL_SRC:?IsoExec-enabled SkyRL}"
# CUDA_HOME must be the prebuilt store's toolkit (the store is keyed by nvcc's version).
: "${CUDA_HOME:?the cluster CUDA toolkit}"
case $("$CUDA_HOME/bin/nvcc" --version 2>/dev/null) in
  *"release 13.0,"*|*"release 13.2,"*) ;;
  *) echo "CUDA_HOME=$CUDA_HOME is not CUDA 13.0 or 13.2 (the supported toolkits)" >&2; exit 2;;
esac
dep=${V41_DEPLOYMENT:-$root/isoexec/models/deepseek_v4_1_flash/deploy/node3x8_gsm8k_lowbit.json}
for name in CKPT DATA_DIR RUN_ROOT ADAM_ROOT RUNTIME SKYRL_SRC CUDA_HOME dep CHECKPOINT_MANIFEST ISOEXEC_PREBUILT_DIR; do
  if [[ -n ${!name:-} && ${!name} != /* ]]; then echo "$name must be an absolute path" >&2; exit 2; fi
done
# The GLM-5.3-Flash multi-node recipe; response length and token budget come from the declaration's workload.
prompts=${V41_TRAIN_PROMPTS:-96}
samples=4
steps=${V41_STEPS:-10}
util=${V41_ENGINE_UTIL:-0.8}
# Native precision: SkyRL's fake quant at vLLM SM100's quantization points, BF16 straight-through backward.
native_fake_quant=vllm_sm100
# V41_NATIVE_PRECISION=bf16 trains native's BF16 decode without fake quant (a labelled stock baseline).
native_precision=${V41_NATIVE_PRECISION:-fake_quant}
case $native_precision in fake_quant|bf16) ;; *) echo "V41_NATIVE_PRECISION must be fake_quant or bf16" >&2; exit 2;; esac
py="$RUNTIME/venv/bin/python"
export PYTHONPATH="$root:$SKYRL_SRC:$SKYRL_SRC/skyrl-gym${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
# The declaration's placement and engine switches (a refused declaration stops here).
overrides=$("$py" -m isoexec.models.deepseek_v4_1_flash.deployment overrides "$dep")
mapfile -t placement <<< "$overrides"
# trainer_max_tokens is the one source of the IsoExec capture bound and the sweep's --trainer-max-tokens; it covers
# the token budget plus TP - 1 pad rows per packed sequence.
read -r trainer_tp trainer_dp capture response token_budget workload < <("$py" -c 'import sys
from isoexec.models.deepseek_v4_1_flash import deployment as D
d = D.load(sys.argv[1]); w = D.workload(d)
print(d.trainer.tp, d.trainer.dp, d.trainer_max_tokens, w["max_generate_length"], w["max_tokens_per_microbatch"],
      w["label"] or "recipe")' "$dep")
: "${workload:?could not read the declaration $dep}"
profile=lowbit
run="$RUN_ROOT/$mode"
if ((rehearsal)); then
  profile=rehearsal
  prompts=$("$py" -c 'import math, sys; dp, n = map(int, sys.argv[1:]); print(math.lcm(dp, n) // n)' "$trainer_dp" "$samples")
  steps=2
  run="$RUN_ROOT/rehearsal-$mode"
fi
if (((prompts * samples) % trainer_dp)); then
  echo "$prompts prompts x $samples samples do not split over the trainer's $trainer_dp data-parallel ranks" >&2; exit 2
fi
validating=$(( ${#validate[@]} > 0 ))
if [[ $mode == native ]]; then
  # Stock SkyRL and vLLM defaults: no IsoExec setting reaches this process or its children.
  while IFS= read -r name; do unset "$name"; done < <(compgen -e | grep '^ISOEXEC_' || true)
  unset VLLM_ISOEXEC_REGISTERED VLLM_BATCH_INVARIANT VLLM_PLUGINS
  unset VLLM_USE_V2_MODEL_RUNNER VLLM_USE_BREAKABLE_CUDAGRAPH VLLM_USE_AOT_COMPILE
  extra=(--native)
  # Megatron's fused wgrad accumulation in both native precisions, as IsoExec fuses its own (ISOEXEC_WGRAD_FUSION).
  arm_overrides=(trainer.policy.megatron_config.transformer_config_kwargs.gradient_accumulation_fusion=true)
  if [[ $native_precision == bf16 ]]; then
    unset SKYRL_DSV41_FAKE_QUANT
  else
    export SKYRL_DSV41_FAKE_QUANT=$native_fake_quant
  fi
else
  unset SKYRL_DSV41_FAKE_QUANT
  export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=1 VLLM_USE_AOT_COMPILE=0
  export ISOEXEC_DS_FREEZE_ROUTED_EXPERTS=0
  # Per-process cold-start records (builds, compiles) and per-rank EP gradient-sum receipts.
  export ISOEXEC_LOAD_TIMERS_DIR="$run/load-timers" ISOEXEC_RUN_RECEIPTS="$run/receipts"
  unset ISOEXEC_DG_JIT_SEAL
  if ((rehearsal)); then export ISOEXEC_DG_JIT_SEAL=serve,train; fi
  # V41_HOST_BUFFERS=memfd keeps the node-shared Engram segments in memfds (for a /dev/shm smaller than two copies).
  unset ISOEXEC_HOST_BUFFERS
  case ${V41_HOST_BUFFERS:-shm} in
    shm) ;;
    memfd) export ISOEXEC_HOST_BUFFERS=memfd;;
    *) echo "V41_HOST_BUFFERS must be shm or memfd" >&2; exit 2;;
  esac
  if ((! validating)); then : "${ISOEXEC_PREBUILT_DIR:?the swept and replayed prebuilt kernel store (see the runbook)}"; fi
  extra=()
  arm_overrides=("isoexec.trainer_capture_max_tokens=$capture")
fi
group=$(basename "$RUN_ROOT")
label=$(basename "$run")                    # native, isoexec, rehearsal-native, rehearsal-isoexec
tracking=(trainer.logger=console "trainer.project_name=v41-flash-lowbit" "trainer.run_name=$group-$label")
if ((wandb)); then
  credentials=${WANDB_ENV_FILE:-$HOME/.config/isoexec/wandb.env}
  if [[ -z ${WANDB_API_KEY:-} && -r $credentials ]]; then
    set -a
    source "$credentials"
    set +a
  fi
  : "${WANDB_API_KEY:?export WANDB_API_KEY from your private credential file}"
  shape=$(basename "$dep" .json)
  shape=${shape%%_*}
  shape=${shape#node}
  if [[ -n ${WANDB_ENTITY:-} ]]; then export WANDB_ENTITY; fi
  export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-$group} WANDB_DIR="$run"
  tracking=(trainer.logger=wandb "trainer.project_name=${WANDB_PROJECT:-isoexec-v41-flash-lowbit-$shape}"
            "trainer.run_name=$WANDB_RUN_GROUP-$label")
fi
export SKYRL_PYTHONPATH_EXPORT=1 SKYRL_LD_LIBRARY_PATH_EXPORT=1 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export RAY_ADDRESS=${RAY_ADDRESS:-auto} RAY_DEDUP_LOGS=0
# Ray counts every /dev/vfio group as a TPU chip; every node exports the same before its ray start.
export TPU_VISIBLE_CHIPS=
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_MAX_CONNECTIONS=1 NVTE_TENSOR_HANDLE_POOL_SIZE_MB=512
export VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
export SKYRL_DSV41_ENGRAM_TABLE_DEVICE=cpu SKYRL_OPTIMIZER_OFFLOAD_TO_DISK_CHUNK_NUMEL=16000000
# A first engine start loads the full checkpoint and, in the native rehearsal, autotunes FlashInfer; timed native
# engines reuse that cache from $XDG_CACHE_HOME/vllm.
export SKYRL_WAIT_UNTIL_INFERENCE_SERVER_HEALTHY_TIMEOUT_S=7200 SKYRL_WORKER_NCCL_TIMEOUT_IN_S=5400
export SKYRL_STEP_METRICS_JSONL="$run/steps.jsonl" SKYRL_ROLLOUT_AUDIT_LOG="$run/coordinator.log"
export SKYRL_VLLM_STEPS_DIR="$run/vllm-steps"
arm_disk="$ADAM_ROOT/$group/$(basename "$run")"
export SKYRL_FROZEN_OFFLOAD_DIR="$arm_disk/frozen"
record=("$py" "$root/examples/skyrl/v41_flash_run_record.py")
if ((validating)); then
  # Of the checks before a real arm, the one on native's SkyRL commit also runs here: it needs no pin, node or GPU.
  if [[ $mode == native ]]; then "${record[@]}" skyrl --root "$root" --deployment "$dep"; fi
  mkdir -p "$RUN_ROOT"
  config="$RUN_ROOT/validated-config-$label.json"
else
  # Record the arm's inputs and refuse a mismatched input or host; a refused arm's directory is moved aside.
  mkdir -p "$RUN_ROOT"
  mkdir "$run"
  reject() {
    local aside
    aside="$run.rejected-$(date +%Y%m%dT%H%M%S)"
    mv "$run" "$aside"
    echo "the $mode arm did not start; its checks are in $aside" >&2
    exit 1
  }
  config="$run/resolved-config.json"
  settings=$(printf '{"seed":42,"steps":%d,"max_prompt_length":512,"train_batch_size":%d,"samples_per_prompt":%d,"max_generate_length":%d,"max_tokens_per_microbatch":%d,"engine_gpu_memory_utilization":%s,"native_precision":"%s","workload":"%s"}' \
    "$steps" "$prompts" "$samples" "$response" "$token_budget" "$util" "$native_precision" "$workload")
  pinned=(--expect-isoexec-commit "${PINNED_ISOEXEC_COMMIT:-}" --expect-skyrl-commit "${PINNED_SKYRL_COMMIT:-}")
  if [[ -n ${CHECKPOINT_MANIFEST:-} ]]; then pinned+=(--checkpoint-manifest "$CHECKPOINT_MANIFEST"); fi
  "${record[@]}" inputs --run "$run" --arm "$mode" --profile "$profile" --root "$root" --checkpoint "$CKPT" \
    --data "$DATA_DIR" --deployment "$dep" --settings "$settings" "${pinned[@]}" || reject
  if [[ $mode == isoexec ]]; then
    # The store must hold every extension and DeepGEMM kernel this declaration needs; the run only loads them.
    labels=$("$py" -c 'from isoexec.models.deepseek_v4_1_flash.deployment import PREBUILT_LABELS
print(",".join(PREBUILT_LABELS))')
    "$py" -m isoexec.ops.prebuilt verify --dir "$ISOEXEC_PREBUILT_DIR" --only "$labels" > "$run/prebuilt-verify.txt" 2>&1 \
      || { tail -5 "$run/prebuilt-verify.txt" >&2; echo "the prebuilt store lacks extensions; run the build" >&2; reject; }
    sweep_args=$("$py" -m isoexec.models.deepseek_v4_1_flash.deployment sweep-args "$dep") || reject
    mapfile -t sweep <<< "$sweep_args"
    "$py" -m isoexec.models.deepseek_v4_1_flash.prebuilt_sweep --config "$CKPT/config.json" "${sweep[@]}" \
      --dir "$ISOEXEC_PREBUILT_DIR" > "$run/prebuilt-check.txt" 2>&1 \
      || { tail -5 "$run/prebuilt-check.txt" >&2; echo "the prebuilt store lacks kernels; run the sweep" >&2; reject; }
    touch "$run/arm-start"
    (cd "$ISOEXEC_PREBUILT_DIR" && find . -type f ! -name '*.lock' -printf '%P\t%s\n' | LC_ALL=C sort) > "$run/prebuilt-before.tsv"
  fi
  # A previous trainer can hold its GPU for minutes after its last output (DeepGEMM's MPS daemon teardown).
  hosts=(--adam-root "$ADAM_ROOT" --wait-idle 600)
  if ((wandb)); then hosts+=(--wandb); fi
  if [[ -n ${CHECKPOINT_MANIFEST:-} ]]; then hosts+=(--checkpoint-manifest "$CHECKPOINT_MANIFEST"); fi
  "${record[@]}" cluster --run "$run" --arm "$mode" --checkpoint "$CKPT" --data "$DATA_DIR" --deployment "$dep" \
    "${hosts[@]}" || reject
fi
overrides=("${placement[@]}" "${arm_overrides[@]}"
  trainer.seed=42 "trainer.max_training_steps=$steps" trainer.eval_interval=-1 trainer.ckpt_interval=-1
  "trainer.train_batch_size=$prompts" "trainer.policy_mini_batch_size=$prompts"
  trainer.micro_train_batch_size_per_gpu=1 trainer.micro_forward_batch_size_per_gpu=1
  trainer.max_prompt_length=512 "trainer.max_tokens_per_microbatch=$token_budget"
  trainer.algorithm.policy_loss_type=dppo trainer.algorithm.use_entropy_loss=true trainer.policy.optimizer_config.lr=1e-6
  "generator.n_samples_per_prompt=$samples" "generator.sampling_params.max_generate_length=$response"
  generator.sampling_params.temperature=1.0 generator.sampling_params.top_p=1.0
  "generator.inference_engine.gpu_memory_utilization=$util"
  generator.inference_engine.engine_init_kwargs.cudagraph_metrics=true
  generator.inference_engine.engine_init_kwargs.enable_logging_iteration_details=true
  trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_cpu_offload=false
  trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_offload_fraction=0.0
  trainer.policy.megatron_config.ddp_config.grad_reduce_in_fp32=true
  "trainer.policy.megatron_config.optimizer_offload_to_disk.dir=$arm_disk/optimizer"
  trainer.policy.megatron_config.optimizer_offload_to_disk.moment_storage_dtype=fp32
  trainer.policy.megatron_config.optimizer_offload_to_disk.staging_buffer_mb=64
  "trainer.ckpt_path=$run/checkpoints" "trainer.log_path=$run/logs" "trainer.export_path=$run/exports"
  "${tracking[@]}")
cmd=("$py" -u "$root/examples/run_v41_gsm8k.py" --checkpoint "$CKPT" --data "$DATA_DIR" "${extra[@]}" "${validate[@]}"
  --record-config "$config" "${overrides[@]}")
if ((validating)); then exec "${cmd[@]}"; fi
# RUN/launch.json (for the gate and the cross-arm diff) and the run id every process of the arm carries.
launched=(launch --run "$run" --arm "$mode" --native-precision "$native_precision" --profile "$profile"
  --deployment "$dep" --checkpoint "$CKPT" --root "$root" --skyrl "$SKYRL_SRC" --steps "$steps" --engine-util "$util")
if [[ -n ${CHECKPOINT_MANIFEST:-} ]]; then launched+=(--checkpoint-manifest "$CHECKPOINT_MANIFEST"); fi
run_id=$("${record[@]}" "${launched[@]}" -- "${overrides[@]}") || reject
# Per-node memory, the arm's processes and probe records until the arm ends; started before the run id is exported
# so the watcher is not one of the arm's processes.
mkdir -p "$run/probe"
"${record[@]}" watch --run "$run" > "$run/watch.log" 2>&1 &
watcher=$!
export PYTHONPATH="$root/examples/skyrl/v41_flash_gate/probe:$PYTHONPATH"
export V41_PROBE_DIR="$run/probe" V41_RUN_ID="$run_id" V41_LAUNCHER_PID=$$
set +e
"${cmd[@]}" > >(tee "$run/skyrl.log") 2>&1 &
pid=$!
# The engine deadline covers a first start's full checkpoint load and native FlashInfer autotune.
"$py" "$root/examples/skyrl/v41_flash_gate/gate.py" live --run "$run" --pid "$pid" \
  --deadlines '{"config": 1800, "engine": 7500, "sleep": 1800, "trainer": 5400, "runtime": 5400}' \
  > "$run/gate.out" 2>&1 &
gate=$!
wait "$pid"
rc=$?
wait "$gate"
gate_rc=$?
set -e
echo "$rc" > "$run/rc.txt"
echo "gate: $(tail -n 1 "$run/gate.out") (rc $gate_rc)"
mkdir -p "$run/memory"
touch "$run/memory/stop"
wait "$watcher" || echo "the node watcher failed; see $run/watch.log" >&2
if [[ -f $run/prebuilt-before.tsv ]]; then
  # Any kernel the run compiled instead of loading appears here (the report counts them).
  (cd "$ISOEXEC_PREBUILT_DIR" && find . -type f ! -name '*.lock' -printf '%P\t%s\n' | LC_ALL=C sort) > "$run/prebuilt-after.tsv"
fi
# SkyRL leaves the disk-offloaded optimizer state and the frozen-tensor files behind; the next arm needs the space.
"${record[@]}" release --run "$run" --adam-root "$ADAM_ROOT" --dir "$arm_disk" \
  || echo "remove $arm_disk on every node before the next arm" >&2
exit "$rc"
