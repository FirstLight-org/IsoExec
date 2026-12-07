#!/usr/bin/env bash
# One arm of the DeepSeek V4.1 Flash low-bit GRPO comparison on GSM8K: native SkyRL (Megatron through megatron-bridge,
# vLLM's own V4.1 model) or IsoExec, both on the release-format checkpoint (FP8 32x32 / FP4 1x32, native vLLM 0.33's
# precision), colocated, on one node's GPUs or on a Ray cluster (NODES > 1, run on the head). Run the two arms one after
# the other on the same GPUs.
#   run_v41_lowbit.sh native|isoexec [--validate-only] [--wandb]
# Environment: CKPT (release-format checkpoint), DATA_DIR (GSM8K train/validation Parquet), RUN_ROOT (new output
# directory per comparison), ADAM_ROOT (disk for the optimizer state: 12 bytes per trained parameter), RUNTIME (the
# IsoExec runtime with its venv), SKYRL_SRC (the IsoExec-enabled SkyRL checkout), CUDA_VISIBLE_DEVICES (one node: the
# run's GPUs), FROZEN_ROOT (optional: disk for frozen-parameter offload, default ADAM_ROOT). On a cluster every path is
# the same on every node; ADAM_ROOT and FROZEN_ROOT are node-local. IsoExec only: ISOEXEC_PREBUILT_DIR (the swept
# prebuilt kernel store), ISOEXEC_DG_JIT_SEAL (rehearsal only).
# Layout: NODES (default 1), GPUS_PER_NODE (default 8, or the visible GPUs on one node), one engine per node at TP =
# GPUS_PER_NODE with expert parallelism, trainer TP1 and EP over every GPU. Both arms run this layout: native SkyRL's
# V4.1 attention admits TP1 only. TRAINER_TP > 1 runs IsoExec alone (the sealed rehearsal).
# Workload (defaults are the four-GPU rehearsal): PROMPTS, SAMPLES, RESPONSE, STEPS, TRAINER_TP, TRAINER_EP, ENGINES,
# ENGINE_TP, KV_BYTES, MAX_BATCHED_TOKENS. The KV cache is KV_BYTES whatever GPU_MEMORY_UTILIZATION (default 0.8) is;
# vLLM refuses to start an engine on a card with less free memory than that fraction of it.
set -euo pipefail
mode=${1:?expected native or isoexec}
shift
case "$mode" in native|isoexec) ;; *) echo "expected native or isoexec" >&2; exit 2;; esac
validate=()
wandb=0
for option in "$@"; do
  case "$option" in
    --validate-only) validate=(--validate-only);;
    --wandb) wandb=1;;
    *) echo "unexpected argument $option" >&2; exit 2;;
  esac
done
root=$(cd "$(dirname "$0")/../.." && pwd)
: "${CKPT:?release-format checkpoint}" "${DATA_DIR:?GSM8K parquet directory}" "${RUN_ROOT:?new output directory}"
: "${ADAM_ROOT:?disk for the optimizer state}" "${RUNTIME:?IsoExec runtime}" "${SKYRL_SRC:?IsoExec-enabled SkyRL}"
nodes=${NODES:-1}
if ((nodes == 1)); then
  : "${CUDA_VISIBLE_DEVICES:?GPUs of this run}"
  per_node=${GPUS_PER_NODE:-$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)}
  export RAY_ADDRESS=${RAY_ADDRESS:-local}
else
  per_node=${GPUS_PER_NODE:-8}
  export RAY_ADDRESS=${RAY_ADDRESS:-auto}
fi
prompts=${PROMPTS:-16} samples=${SAMPLES:-4} response=${RESPONSE:-256} steps=${STEPS:-5}
ttp=${TRAINER_TP:-1} tep=${TRAINER_EP:-$((nodes * per_node))} engines=${ENGINES:-$nodes} etp=${ENGINE_TP:-$per_node}
if [[ $mode == native ]] && ((ttp != 1)); then
  echo "native SkyRL's DeepSeek-V4.1 attention runs at TP1 only (TRAINER_TP=$ttp)" >&2; exit 2
fi
kv=${KV_BYTES:-8589934592} batched=${MAX_BATCHED_TOKENS:-4096} util=${GPU_MEMORY_UTILIZATION:-0.8}
run="$RUN_ROOT/$mode"
py="$RUNTIME/venv/bin/python"
if [[ $mode == isoexec ]]; then
  export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=1 VLLM_USE_AOT_COMPILE=0
  export ISOEXEC_DS_FREEZE_ROUTED_EXPERTS=0
  export ISOEXEC_LOAD_TIMERS_DIR="$run/load-timers"
  if ((${#validate[@]} == 0)); then : "${ISOEXEC_PREBUILT_DIR:?the swept prebuilt kernel store}"; fi
fi
tracking=()
if ((wandb)); then
  credentials=${WANDB_ENV_FILE:-$HOME/.config/isoexec/wandb.env}
  if [[ -z ${WANDB_API_KEY:-} && -r $credentials ]]; then set -a; source "$credentials"; set +a; fi
  : "${WANDB_API_KEY:?export WANDB_API_KEY from your private credential file}"
  export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-$(basename "$RUN_ROOT")} WANDB_DIR="$run"
  tracking=(trainer.logger=wandb "trainer.project_name=${WANDB_PROJECT:-isoexec-v41-lowbit}"
            "trainer.run_name=$WANDB_RUN_GROUP-$mode")
fi
export PYTHONPATH="$root:$SKYRL_SRC:$SKYRL_SRC/skyrl-gym${PYTHONPATH:+:$PYTHONPATH}"
export SKYRL_PYTHONPATH_EXPORT=1 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 RAY_DEDUP_LOGS=0
# Ray counts every /dev/vfio/<N> group as a TPU chip and takes the first accelerator family it finds in a set whose order
# changes with the process's hash seed. On a GPU host with a VFIO group, about one start in three then registers TPU: 1
# and no GPU, and the placement group never forms. No TPU chips are visible to this run.
export TPU_VISIBLE_CHIPS=${TPU_VISIBLE_CHIPS-}
export RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES=${RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES:-2147483648}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=1
export NVTE_TENSOR_HANDLE_POOL_SIZE_MB=512 VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
export SKYRL_DSV41_ENGRAM_TABLE_DEVICE=cpu SKYRL_OPTIMIZER_OFFLOAD_TO_DISK_CHUNK_NUMEL=16000000
export SKYRL_WAIT_UNTIL_INFERENCE_SERVER_HEALTHY_TIMEOUT_S=3600 SKYRL_WORKER_NCCL_TIMEOUT_IN_S=5400
export SKYRL_STEP_METRICS_JSONL="$run/steps.jsonl" SKYRL_ROLLOUT_AUDIT_LOG="$run/coordinator.log"
# vLLM's per-iteration stats (iteration details, CUDA-graph mode) of the engines, for the runtime-stall rule
export SKYRL_VLLM_STEPS_DIR="$run/vllm-steps"
# Frozen parameters (the IsoExec codes, the native indexer) leave the GPU for unlinked files here between phases.
export SKYRL_FROZEN_OFFLOAD_DIR="${FROZEN_ROOT:-$ADAM_ROOT}/$(basename "$RUN_ROOT")/$mode/frozen"
adam="$ADAM_ROOT/$(basename "$RUN_ROOT")/$mode/optimizer"
extra=() arm_overrides=()
if [[ $mode == native ]]; then
  # Stock vLLM's runner and compile defaults.
  unset VLLM_USE_V2_MODEL_RUNNER VLLM_USE_BREAKABLE_CUDAGRAPH VLLM_USE_AOT_COMPILE
  extra+=(--native)
  # native SkyRL's V4.1 MLP chunk count, which this four-card lane ran with (docs/v41-lowbit-e2e.md)
  arm_overrides+=(trainer.policy.megatron_config.transformer_config_kwargs.mlp_chunks_for_training=64)
fi
if ((${#validate[@]})); then mkdir -p "$RUN_ROOT"; config="$RUN_ROOT/validated-config-$mode.json"
else mkdir -p "$RUN_ROOT"; mkdir "$run"; mkdir -p "$adam" "$SKYRL_FROZEN_OFFLOAD_DIR"; config="$run/resolved-config.json"; fi
if [[ $mode == isoexec && -z ${validate[*]} ]]; then
  touch "$run/arm-start"
  (cd "$ISOEXEC_PREBUILT_DIR" && find . -type f ! -name '*.lock' -printf '%P\t%s\n' | LC_ALL=C sort) > "$run/prebuilt-before.tsv"
fi
cmd=("$py" -u "$root/examples/run_v41_gsm8k.py" --checkpoint "$CKPT" --data "$DATA_DIR" "${extra[@]}" "${validate[@]}"
  --record-config "$config" "${arm_overrides[@]}"
  trainer.seed=42 "trainer.max_training_steps=$steps" trainer.eval_interval=-1 trainer.ckpt_interval=-1
  "trainer.placement.policy_num_nodes=$nodes" "trainer.placement.policy_num_gpus_per_node=$per_node"
  "trainer.policy.megatron_config.tensor_model_parallel_size=$ttp"
  "trainer.policy.megatron_config.expert_model_parallel_size=$tep"
  "trainer.train_batch_size=$prompts" "trainer.policy_mini_batch_size=$prompts"
  trainer.micro_train_batch_size_per_gpu=1 trainer.micro_forward_batch_size_per_gpu=4
  trainer.max_prompt_length=512 trainer.algorithm.use_entropy_loss=true
  "generator.n_samples_per_prompt=$samples" "generator.sampling_params.max_generate_length=$response"
  "generator.inference_engine.num_engines=$engines" "generator.inference_engine.tensor_parallel_size=$etp"
  generator.inference_engine.pipeline_parallel_size=1 generator.inference_engine.expert_parallel_size=1
  "generator.inference_engine.gpu_memory_utilization=$util" "generator.inference_engine.max_num_batched_tokens=$batched"
  generator.inference_engine.enable_prefix_caching=true
  "generator.inference_engine.engine_init_kwargs.kv_cache_memory_bytes=$kv"
  generator.inference_engine.engine_init_kwargs.max_num_seqs=128
  'generator.inference_engine.engine_init_kwargs.compilation_config.max_cudagraph_capture_size=128'
  generator.inference_engine.engine_init_kwargs.cudagraph_metrics=true
  generator.inference_engine.engine_init_kwargs.enable_logging_iteration_details=true
  trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_cpu_offload=false
  trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_offload_fraction=0.0
  trainer.policy.megatron_config.ddp_config.grad_reduce_in_fp32=true
  "trainer.policy.megatron_config.optimizer_offload_to_disk.dir=$adam"
  trainer.policy.megatron_config.optimizer_offload_to_disk.moment_storage_dtype=fp32
  trainer.policy.megatron_config.optimizer_offload_to_disk.staging_buffer_mb=64
  trainer.logger=console trainer.project_name=v41-lowbit-e2e "trainer.run_name=$mode"
  "trainer.ckpt_path=$run/checkpoints" "trainer.log_path=$run/logs" "trainer.export_path=$run/exports"
  "${tracking[@]}" ${EXTRA_OVERRIDES:-})
if ((${#validate[@]})); then exec "${cmd[@]}"; fi
set +e
"${cmd[@]}" 2>&1 | tee "$run/skyrl.log"
codes=("${PIPESTATUS[@]}")
set -e
rc=${codes[0]}
if ((rc == 0)); then rc=${codes[1]}; fi
echo "$rc" > "$run/rc.txt"
if [[ -f $run/prebuilt-before.tsv ]]; then
  # Any kernel the run compiled instead of loading appears here.
  (cd "$ISOEXEC_PREBUILT_DIR" && find . -type f ! -name '*.lock' -printf '%P\t%s\n' | LC_ALL=C sort) > "$run/prebuilt-after.tsv"
fi
# SkyRL leaves the disk-offloaded optimizer state (12 bytes per trained parameter) behind; the next arm needs the space.
rm -rf "$ADAM_ROOT/$(basename "$RUN_ROOT")/$mode" "${FROZEN_ROOT:-$ADAM_ROOT}/$(basename "$RUN_ROOT")/$mode"
if ((nodes > 1)); then
  echo "remove $ADAM_ROOT/$(basename "$RUN_ROOT")/$mode and ${FROZEN_ROOT:-$ADAM_ROOT}/$(basename "$RUN_ROOT")/$mode on every other node before the next arm" >&2
fi
exit "$rc"
