#!/usr/bin/env bash
# One arm of the multi-node DeepSeek-V4.1-Flash low-bit GSM8K comparison, native SkyRL (Megatron through
# megatron-bridge, vLLM's own V4.1 model, fake quant at the engine's quantization points) or IsoExec, on the
# release-format checkpoint, with the GLM-5.3-Flash multi-node recipe (docs/v41-flash-lowbit-multinode.md), on the
# shape the declaration gives (3x8 by default). Run on the Ray head; run the two arms back to back.
#   run_v41_flash.sh native|isoexec [--rehearsal] [--validate-only] [--wandb]
# --rehearsal: two updates at the fewest sequences that split over the trainer's DP ranks (lcm(DP, 4) / 4 prompts x
# 4 samples) into RUN_ROOT/rehearsal-<arm>, with the engine
# configuration of the timed arm: it fills the native engines' FlashInfer autotune cache, and the IsoExec arm runs
# sealed (ISOEXEC_DG_JIT_SEAL=serve,train: an engine compile after vLLM's warm-up and capture, or a trainer compile
# after its preparation, fails naming the kernel). The timed arms run unsealed.
# Environment: CKPT (release-format checkpoint whose config.json declares isoexec_recipe), DATA_DIR (GSM8K Parquet),
# RUN_ROOT (new shared directory per comparison), ADAM_ROOT (node-local disk for the optimizer and frozen tensors),
# RUNTIME (the IsoExec runtime with its venv), SKYRL_SRC (the IsoExec-enabled SkyRL checkout), CUDA_HOME (the
# cluster's CUDA 13.0 or 13.2 toolkit, the one the prebuilt store was built with). IsoExec: ISOEXEC_PREBUILT_DIR.
# Timed arms: CHECKPOINT_MANIFEST, PINNED_ISOEXEC_COMMIT (at or after v4.1_lowbit_e2e 111b46fb: the offload fix
# 5424ce84, the CUDA 13.0 DSA builds and the trainer that keeps no derived copies), PINNED_SKYRL_COMMIT
# (v41-lowbit-e2e-skyrl at or after 5b52cc05: the native engines' three level-2 sleep fixes, b2e5cf2d's MegaAttn host
# perm and MXFP4 permute-cache clear and 5b52cc05's record / rebind of the MoE kernel constants the FULL decode graphs
# captured). Both arms sleep at level 2, SkyRL's default for a full-weight sync, as for GLM.
# Site overrides: V41_DEPLOYMENT (default deploy/node3x8_gsm8k_lowbit.json, TP4 / DP6 / EP24; node4x8_gsm8k_lowbit.json
# is TP4 / DP8 / EP32; node3x8_gsm8k_lowbit_reduced.json and its _fallback are the 3x8 shape with a labelled reduced
# workload, both arms without recomputation and packed), V41_TRAIN_PROMPTS (default 96: 384 sequences split over DP6 and DP8), V41_ENGINE_UTIL
# (default 0.8, both arms), V41_HOST_BUFFERS (shm or memfd, IsoExec's Engram segments), V41_NODE_LOCAL_RUN_ROOT=1
# (no shared storage: each node writes RUN_ROOT on its own disk; gather the other nodes' arm directories afterwards).
# V41_STEPS (default 10, both arms): fewer updates for a profile run, whose report is not a timed comparison.
# Every process of an arm runs the three-arm harness's probe (examples/skyrl/v41_3arm/probe: what each process built,
# into RUN/probe), one watcher per node hands the head its processes' environments and libraries, its probe records
# and its contamination, and the live gate (v41_3arm/gate.py) checks them beside the arm and ends an arm that runs
# anything but its launch (RUN/gate.json). After both arms: v41_3arm/config_diff.py RUN_ROOT --arms native,isoexec.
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
# CUDA_HOME is the toolkit of the arms and of the prebuilt store (keyed by nvcc's version): CUDA 13.0 or 13.2.
: "${CUDA_HOME:?the cluster CUDA toolkit}"
case $("$CUDA_HOME/bin/nvcc" --version 2>/dev/null) in
  *"release 13.0,"*|*"release 13.2,"*) ;;
  *) echo "CUDA_HOME=$CUDA_HOME is not CUDA 13.0 or 13.2 (the supported toolkits)" >&2; exit 2;;
esac
dep=${V41_DEPLOYMENT:-$root/isoexec/models/deepseek_v4_1_flash/deploy/node3x8_gsm8k_lowbit.json}
for name in CKPT DATA_DIR RUN_ROOT ADAM_ROOT RUNTIME SKYRL_SRC CUDA_HOME dep CHECKPOINT_MANIFEST ISOEXEC_PREBUILT_DIR; do
  if [[ -n ${!name:-} && ${!name} != /* ]]; then echo "$name must be an absolute path" >&2; exit 2; fi
done
# The GLM-5.3-Flash multi-node recipe. The response length limit and token_budget (SkyRL's max_tokens_per_microbatch
# in both arms, real tokens) are the declaration's workload: the recipe's 1,024 and 1,536, or its labelled deviation.
prompts=${V41_TRAIN_PROMPTS:-96}
samples=4
steps=${V41_STEPS:-10}
util=${V41_ENGINE_UTIL:-0.8}
# Native's precision recipe: native SkyRL's fake quantization at the engine's quantization points with a BF16
# straight-through backward (SKYRL_DSV41_FAKE_QUANT=vllm_sm100: vLLM 0.33's SM100 formats, blocks and scale rules at
# every quantization point, zanderjiang/SkyRL v41-lowbit-e2e-skyrl at or after 6639a4dc).
native_fake_quant=vllm_sm100
# Site override V41_NATIVE_PRECISION: fake_quant (default: the recipe above) or bf16 (native trains its BF16 decode of
# the release without fake quantization, a plain stock baseline: its trainer log probabilities then do not follow the
# engine's low-bit formats, and Megatron's fused wgrad accumulation, which the fake quantization's straight-through
# weights forbid, is on as in the GLM pair). Both arms record it in their settings; the report labels the comparison.
native_precision=${V41_NATIVE_PRECISION:-fake_quant}
case $native_precision in fake_quant|bf16) ;; *) echo "V41_NATIVE_PRECISION must be fake_quant or bf16" >&2; exit 2;; esac
py="$RUNTIME/venv/bin/python"
export PYTHONPATH="$root:$SKYRL_SRC:$SKYRL_SRC/skyrl-gym${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
# The declaration's placement and engine switches (a refused declaration stops here).
overrides=$("$py" -m isoexec.models.deepseek_v4_1_flash.deployment overrides "$dep")
mapfile -t placement <<< "$overrides"
# The trainer's rows per launch have one source, the declaration's trainer_max_tokens: the IsoExec trainer's capture
# bound (isoexec.trainer_capture_max_tokens) and the prebuilt sweep's --trainer-max-tokens. SkyRL pads each packed
# sequence to a multiple of TP, so it covers the token budget plus TP - 1 rows per packed sequence (the inputs check).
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
  # Stock SkyRL and stock vLLM's runner and compile defaults: no IsoExec setting reaches this process or anything it
  # starts (the Ray daemons' own environment is checked by the cluster record below).
  while IFS= read -r name; do unset "$name"; done < <(compgen -e | grep '^ISOEXEC_' || true)
  unset VLLM_ISOEXEC_REGISTERED VLLM_BATCH_INVARIANT VLLM_PLUGINS
  unset VLLM_USE_V2_MODEL_RUNNER VLLM_USE_BREAKABLE_CUDAGRAPH VLLM_USE_AOT_COMPILE
  extra=(--native)
  # Megatron's fused wgrad accumulation in both native precisions (SkyRL 51beca54 runs it without apex and under the
  # fake quantization's straight-through weights), as IsoExec fuses its own (ISOEXEC_WGRAD_FUSION).
  arm_overrides=(trainer.policy.megatron_config.transformer_config_kwargs.gradient_accumulation_fusion=true)
  if [[ $native_precision == bf16 ]]; then
    unset SKYRL_DSV41_FAKE_QUANT
  else
    if [[ $native_fake_quant == PLACEHOLDER* && ${#validate[@]} -eq 0 ]]; then
      echo "native_fake_quant is still the placeholder: fill in native SkyRL's SKYRL_DSV41_FAKE_QUANT recipe value" >&2
      exit 2
    fi
    export SKYRL_DSV41_FAKE_QUANT=$native_fake_quant
  fi
else
  unset SKYRL_DSV41_FAKE_QUANT
  export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=1 VLLM_USE_AOT_COMPILE=0
  export ISOEXEC_DS_FREEZE_ROUTED_EXPERTS=0
  # Each IsoExec engine and trainer process writes its cold-start record here (extension builds, DeepGEMM and
  # Triton compiles), and each trainer rank the EP gradient-sum mode it resolved.
  export ISOEXEC_LOAD_TIMERS_DIR="$run/load-timers" ISOEXEC_RUN_RECEIPTS="$run/receipts"
  unset ISOEXEC_DG_JIT_SEAL
  if ((rehearsal)); then export ISOEXEC_DG_JIT_SEAL=serve,train; fi
  # Site override: V41_HOST_BUFFERS=memfd keeps the node-shared Engram segments in memfds instead of /dev/shm files
  # (hosts whose /dev/shm mount is smaller than the two copies); the same shmem pages and bytes.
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
  export WANDB_ENTITY=${WANDB_ENTITY:-zander-jiang}
  export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-$group} WANDB_DIR="$run"
  tracking=(trainer.logger=wandb "trainer.project_name=${WANDB_PROJECT:-osdi-isoexec-v41-flash-lowbit-$shape}"
            "trainer.run_name=$WANDB_RUN_GROUP-$label")
fi
export SKYRL_PYTHONPATH_EXPORT=1 SKYRL_LD_LIBRARY_PATH_EXPORT=1 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export RAY_ADDRESS=${RAY_ADDRESS:-auto} RAY_DEDUP_LOGS=0
# Ray counts every /dev/vfio/<N> group as a TPU chip (one start in three registers TPU: 1 and no GPU). This covers the
# driver; every node exports the same before its own ray start (the runbook).
export TPU_VISIBLE_CHIPS=
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_MAX_CONNECTIONS=1 NVTE_TENSOR_HANDLE_POOL_SIZE_MB=512
export VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
export SKYRL_DSV41_ENGRAM_TABLE_DEVICE=cpu SKYRL_OPTIMIZER_OFFLOAD_TO_DISK_CHUNK_NUMEL=16000000
# An engine's first start on a node loads 476 GB and, in the native rehearsal, autotunes FlashInfer's kernels (about
# 30 min in the four-card lane); a hang still ends here. The timed native engines then load the rehearsal's results
# from $XDG_CACHE_HOME/vllm, which they inherit from the Ray daemons (the runbook, step 1).
export SKYRL_WAIT_UNTIL_INFERENCE_SERVER_HEALTHY_TIMEOUT_S=7200 SKYRL_WORKER_NCCL_TIMEOUT_IN_S=5400
export SKYRL_STEP_METRICS_JSONL="$run/steps.jsonl" SKYRL_ROLLOUT_AUDIT_LOG="$run/coordinator.log"
export SKYRL_VLLM_STEPS_DIR="$run/vllm-steps"
arm_disk="$ADAM_ROOT/$group/$(basename "$run")"
export SKYRL_FROZEN_OFFLOAD_DIR="$arm_disk/frozen"
record=("$py" "$root/examples/skyrl/v41_flash_run_record.py")
if ((validating)); then
  mkdir -p "$RUN_ROOT"
  config="$RUN_ROOT/validated-config-$label.json"
else
  # Each arm records what it ran beside its results, and refuses to start on a mismatched input or host. A refused
  # arm moves its directory aside, so the same command runs again once the cause is fixed.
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
    # The store must hold every IsoExec torch extension (digest_sm100 among them) built with this checkout and
    # toolkit, and every DeepGEMM kernel both sides of this declaration derive; the run then only loads them.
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
  # A trainer process of the previous phase holds its card for about four minutes after its last output (DeepGEMM's
  # MLOPart MPS daemon teardown, uninterruptible): the check waits up to ten minutes for busy GPUs to free.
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
# What the arm must build (RUN/launch.json, for the gate and the cross-arm diff) and its run id, which every process of
# the arm carries (the probe's records, the watchers' and the gate's process reads, the contamination sampler).
launched=(launch --run "$run" --arm "$mode" --native-precision "$native_precision" --profile "$profile"
  --deployment "$dep" --checkpoint "$CKPT" --root "$root" --skyrl "$SKYRL_SRC" --steps "$steps" --engine-util "$util")
if [[ -n ${CHECKPOINT_MANIFEST:-} ]]; then launched+=(--checkpoint-manifest "$CHECKPOINT_MANIFEST"); fi
run_id=$("${record[@]}" "${launched[@]}" -- "${overrides[@]}") || reject
# Every node's host and GPU memory, the arm's processes, probe records and contamination, until the arm ends (started
# before the run id is exported: the watcher is not one of the arm's processes).
mkdir -p "$run/probe"
"${record[@]}" watch --run "$run" > "$run/watch.log" 2>&1 &
watcher=$!
export PYTHONPATH="$root/examples/skyrl/v41_3arm/probe:$PYTHONPATH"
export V41_3ARM_PROBE_DIR="$run/probe" V41_3ARM_RUN_ID="$run_id" V41_3ARM_LAUNCHER_PID=$$
set +e
"${cmd[@]}" > >(tee "$run/skyrl.log") 2>&1 &
pid=$!
# A full-model engine's first start loads 476 GB and, natively, autotunes FlashInfer (the 7200 s health timeout).
"$py" "$root/examples/skyrl/v41_3arm/gate.py" live --run "$run" --pid "$pid" \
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
