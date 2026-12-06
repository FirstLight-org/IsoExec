#!/usr/bin/env bash
# Run on the Ray head. The default preserves the FP8 IsoExec / BF16 native control.
set -euo pipefail
mode=${1:?expected native or isoexec}
shift
case "$mode" in native|isoexec) ;; *) echo "expected native or isoexec" >&2; exit 2;; esac
recipe=fp8-control
validate=()
wandb=0
for option in "$@"; do
  case "$option" in
    --bf16|--bf16-smoke)
      [[ $recipe == fp8-control ]] || { echo "choose one BF16 workload" >&2; exit 2; }
      recipe=${option#--};;
    --validate-only) validate=(--validate-only);;
    --wandb) wandb=1;;
    *) echo "unexpected argument $option" >&2; exit 2;;
  esac
done
root=$(cd "$(dirname "$0")/../.." && pwd)
: "${DATA_DIR:?GSM8K parquet directory}" "${RUN_ROOT:?new shared output directory per comparison}"
: "${ADAM_ROOT:?absolute node-local or shared optimizer storage}" "${RUNTIME:?managed IsoExec runtime}"
extra=()
if [[ $mode == native || $recipe != fp8-control ]]; then
  checkpoint=${BF16_MODEL:?official BF16 release checkpoint}
else
  checkpoint=${FP8_MODEL:?official FP8 release checkpoint}
fi
if [[ $mode == native ]]; then extra+=(--native); fi
for name in checkpoint DATA_DIR RUN_ROOT ADAM_ROOT RUNTIME CHECKPOINT_MANIFEST ISOEXEC_PREBUILT_DIR GLM53_DEPLOYMENT; do
  if [[ -n ${!name:-} && ${!name} != /* ]]; then echo "$name must be an absolute path" >&2; exit 2; fi
done
dep="$root/isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k.json"
prompts=32
samples=2
response=64
token_budget=1024
cache=(generator.inference_engine.engine_init_kwargs.kv_cache_memory_bytes=2147483648)
util=0.8
if [[ $recipe != fp8-control ]]; then
  dep="$root/isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k_bf16.json"
  # A 2 GiB slice cache can be smaller than a single full-model context.
  # Both full BF16 engines size KV to their remaining memory at the same utilization.
  util=0.88
  cache=('generator.inference_engine.engine_init_kwargs.compilation_config.cudagraph_capture_sizes=[1,2,4,8,16,32,64,128,256]'
         'generator.inference_engine.engine_init_kwargs.compilation_config.max_cudagraph_capture_size=256')
  if [[ $recipe == bf16 ]]; then
    prompts=128
    samples=4
    response=1024
    token_budget=1536
  fi
  # Site override (e.g. a 3x8 allocation): another BF16 declaration and a prompt count its DP degree divides.
  # The declaration's shared part, and so the IsoExec program digest, is the same as the 4x8 one.
  if [[ -n ${GLM53_DEPLOYMENT:-} ]]; then dep=$GLM53_DEPLOYMENT; fi
  if [[ -n ${GLM53_TRAIN_PROMPTS:-} ]]; then prompts=$GLM53_TRAIN_PROMPTS; fi
  # Site override: engine memory utilization for both arms (the native trainer keeps more GPU memory resident
  # at the post-sync KV-cache wake than the 0.88 recipe leaves free on 3x8).
  if [[ -n ${GLM53_ENGINE_UTIL:-} ]]; then util=$GLM53_ENGINE_UTIL; fi
fi
# Site override: number of GRPO updates per arm (the recipe's five by default). Both arms must use the same value.
steps=${GLM53_STEPS:-5}
[[ $steps =~ ^[1-9][0-9]*$ ]] || { echo "GLM53_STEPS must be a positive integer" >&2; exit 2; }
run="$RUN_ROOT/$mode"
validating=$(( ${#validate[@]} > 0 ))
py="$RUNTIME/venv/bin/python"
if [[ $mode == native ]]; then
  # Stock SkyRL: no IsoExec setting reaches this process or anything it starts (the Ray daemons' own environment is
  # checked by the cluster record below).
  while IFS= read -r name; do unset "$name"; done < <(compgen -e | grep '^ISOEXEC_' || true)
  unset VLLM_ISOEXEC_REGISTERED VLLM_BATCH_INVARIANT VLLM_PLUGINS
else
  export ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS=0 ISOEXEC_GLM53_OPERAND_DIGEST=0
  # Each IsoExec engine and trainer process writes its cold-start record here (extension builds, DeepGEMM and
  # Triton compiles), so the report can show that the run loaded its kernels.
  export ISOEXEC_LOAD_TIMERS_DIR="$run/load-timers"
  if [[ $recipe != fp8-control ]]; then
    # The BF16 engine MoE configuration of every serving measurement (bench_glm53_bf16_rollout.configure_arm).
    if [[ ${ISOEXEC_GLM53_EP_OVERLAP:-replicated_direct} != replicated_direct ]]; then
      echo "the BF16 recipe runs ISOEXEC_GLM53_EP_OVERLAP=replicated_direct, not $ISOEXEC_GLM53_EP_OVERLAP" >&2; exit 2
    fi
    export ISOEXEC_GLM53_EP_OVERLAP=replicated_direct
    # The BF16 trainer sums the router / shared-expert gradients over EP once per optimizer step (it refuses a
    # configuration that cannot) and receipts the mode it resolved in $run/receipts.
    export ISOEXEC_RUN_RECEIPTS="$run/receipts"
    if [[ $recipe == bf16 ]] && ((! validating)); then
      : "${ISOEXEC_PREBUILT_DIR:?the swept and replayed prebuilt kernel store (see the runbook)}"
    fi
  fi
fi
tracking=()
if ((wandb)); then
  credentials=${WANDB_ENV_FILE:-$HOME/.config/isoexec/wandb.env}
  if [[ -z ${WANDB_API_KEY:-} && -r $credentials ]]; then
    set -a
    source "$credentials"
    set +a
  fi
  : "${WANDB_API_KEY:?export WANDB_API_KEY from your private credential file}"
  export WANDB_ENTITY=${WANDB_ENTITY:-zander-jiang}
  export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-$(basename "$RUN_ROOT")}
  export WANDB_DIR="$run"
  tracking=(trainer.logger=wandb "trainer.project_name=${WANDB_PROJECT:-osdi-isoexec-glm53-flash-bf16-4x8}"
            "trainer.run_name=$WANDB_RUN_GROUP-$mode")
fi
export PYTHONPATH="$root/examples/skyrl/glm53_flash_observer:$root${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
export SKYRL_ROLLOUT_AUDIT_LOG="$run/coordinator.log" SKYRL_STEP_METRICS_JSONL="$run/steps.jsonl" GLM_VLLM_EVENTS="$run/events"
export SKYRL_WORKER_NCCL_TIMEOUT_IN_S=5400
export SKYRL_PYTHONPATH_EXPORT=1 SKYRL_LD_LIBRARY_PATH_EXPORT=1 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export RAY_ADDRESS=${RAY_ADDRESS:-auto} RAY_DEDUP_LOGS=0
# Ray counts every /dev/vfio/<N> group as a TPU chip and takes the first accelerator family it finds in a set whose order
# changes with the process's hash seed. On a GPU host with a VFIO group, about one start in three then registers TPU: 1
# and no GPU, and the placement group never forms. No TPU chips are visible to this run, including a Ray instance the
# driver starts itself (RAY_ADDRESS=local); a running cluster keeps the resources its `ray start` detected.
export TPU_VISIBLE_CHIPS=${TPU_VISIBLE_CHIPS-}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=1 VLLM_USE_AOT_COMPILE=0 FLA_TILELANG=0
export CUDA_DEVICE_MAX_CONNECTIONS=1 NVTE_TENSOR_HANDLE_POOL_SIZE_MB=512
export SKYRL_OPTIMIZER_OFFLOAD_TO_DISK_CHUNK_NUMEL=16000000
export SKYRL_FROZEN_OFFLOAD_DIR="$ADAM_ROOT/$(basename "$RUN_ROOT")/$mode/frozen"
export SKYRL_WAIT_UNTIL_INFERENCE_SERVER_HEALTHY_TIMEOUT_S=3600
record=("$py" "$root/examples/skyrl/glm53_flash_run_record.py")
if ((validating)); then
  mkdir -p "$RUN_ROOT"
  config="$RUN_ROOT/validated-config-$mode.json"
else
  # Each arm records what it ran beside its results, and refuses to start on a mismatched input or host. A refused
  # arm moves its directory aside, so the same command runs again once the cause is fixed.
  mkdir -p "$RUN_ROOT"
  mkdir "$run" "$run/events"
  reject() {
    local aside
    aside="$run.rejected-$(date +%Y%m%dT%H%M%S)"
    mv "$run" "$aside"
    echo "the $mode arm did not start; its checks are in $aside" >&2
    exit 1
  }
  config="$run/resolved-config.json"
  settings=$(printf '{"seed":42,"steps":%d,"max_prompt_length":512,"train_batch_size":%d,"samples_per_prompt":%d,"max_generate_length":%d,"max_tokens_per_microbatch":%d}' \
    "$steps" "$prompts" "$samples" "$response" "$token_budget")
  pinned=(--expect-isoexec-commit "${PINNED_ISOEXEC_COMMIT:-}" --expect-skyrl-commit "${PINNED_SKYRL_COMMIT:-}")
  if [[ -n ${CHECKPOINT_MANIFEST:-} ]]; then pinned+=(--checkpoint-manifest "$CHECKPOINT_MANIFEST"); fi
  "${record[@]}" inputs --run "$run" --arm "$mode" --profile "$recipe" --root "$root" --checkpoint "$checkpoint" \
    --data "$DATA_DIR" --deployment "$dep" --settings "$settings" "${pinned[@]}" || reject
  if [[ $mode == isoexec && -n ${ISOEXEC_PREBUILT_DIR:-} ]]; then
    # The store must hold every IsoExec torch extension for this checkout and toolchain (the trainer loads ones the
    # engine sweep never touches) and every DeepGEMM kernel this declaration derives; the run then only loads them.
    labels=$("$py" -c 'from isoexec.models.glm5_3_flash.preflight import PREBUILT_LABELS; print(",".join(PREBUILT_LABELS))')
    "$py" -m isoexec.ops.prebuilt verify --dir "$ISOEXEC_PREBUILT_DIR" --only "$labels" > "$run/prebuilt-verify.txt" 2>&1 \
      || { tail -5 "$run/prebuilt-verify.txt" >&2; echo "the prebuilt store lacks extensions; run the build" >&2; reject; }
    "$py" -m isoexec.models.glm5_3_flash.prebuilt_sweep --deployment "$dep" --config "$checkpoint/config.json" \
      --dir "$ISOEXEC_PREBUILT_DIR" > "$run/prebuilt-check.txt" 2>&1 \
      || { tail -5 "$run/prebuilt-check.txt" >&2; echo "the prebuilt store lacks kernels; run the sweep" >&2; reject; }
    (cd "$ISOEXEC_PREBUILT_DIR" && find . -type f ! -name '*.lock' -printf '%P\t%s\n' | LC_ALL=C sort) > "$run/prebuilt-before.tsv"
  fi
  hosts=(--adam-root "$ADAM_ROOT")
  if ((wandb)); then hosts+=(--wandb); fi
  "${record[@]}" cluster --run "$run" --arm "$mode" --checkpoint "$checkpoint" --data "$DATA_DIR" --deployment "$dep" \
    "${hosts[@]}" || reject
fi
cmd=("$py" -u "$root/examples/run_glm53_flash_gsm8k.py"
  --checkpoint "$checkpoint" --data "$DATA_DIR" --deployment "$dep" --gpus 8 "${extra[@]}" "${validate[@]}"
  --record-config "$config"
  trainer.seed=42 trainer.max_training_steps="$steps" trainer.eval_interval=-1 trainer.ckpt_interval=-1
  trainer.train_batch_size="$prompts" trainer.policy_mini_batch_size="$prompts"
  trainer.micro_train_batch_size_per_gpu=1 trainer.micro_forward_batch_size_per_gpu=1
  trainer.max_prompt_length=512 trainer.max_tokens_per_microbatch="$token_budget" trainer.algorithm.use_entropy_loss=true
  generator.n_samples_per_prompt="$samples" generator.sampling_params.max_generate_length="$response"
  generator.inference_engine.gpu_memory_utilization="$util" "${cache[@]}"
  generator.inference_engine.engine_init_kwargs.cudagraph_metrics=true
  trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_cpu_offload=false
  trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_offload_fraction=0.0
  trainer.policy.megatron_config.ddp_config.grad_reduce_in_fp32=true
  "trainer.policy.megatron_config.optimizer_offload_to_disk.dir=$ADAM_ROOT/$(basename "$RUN_ROOT")/$mode/optimizer"
  trainer.policy.megatron_config.optimizer_offload_to_disk.moment_storage_dtype=fp32
  trainer.policy.megatron_config.optimizer_offload_to_disk.staging_buffer_mb=64
  "trainer.ckpt_path=$run/checkpoints" "trainer.log_path=$run/logs" "trainer.export_path=$run/exports"
  "${tracking[@]}")
if ((validating)); then exec "${cmd[@]}"; fi
set +e
"${cmd[@]}" 2>&1 | tee "$run/skyrl.log"
codes=("${PIPESTATUS[@]}")
set -e
rc=${codes[0]}
if ((rc == 0)); then rc=${codes[1]}; fi
echo "$rc" > "$run/rc.txt"
if [[ -f $run/prebuilt-before.tsv ]]; then
  # Any kernel the run compiled instead of loading appears here (the report counts them).
  (cd "$ISOEXEC_PREBUILT_DIR" && find . -type f ! -name '*.lock' -printf '%P\t%s\n' | LC_ALL=C sort) > "$run/prebuilt-after.tsv"
fi
# SkyRL leaves the disk-offloaded optimizer state (about 1 TB per node) behind; the next arm needs the space.
"${record[@]}" release --run "$run" --adam-root "$ADAM_ROOT" --dir "$ADAM_ROOT/$(basename "$RUN_ROOT")/$mode" \
  || echo "remove $ADAM_ROOT/$(basename "$RUN_ROOT")/$mode on every node before the next arm" >&2
exit "$rc"
