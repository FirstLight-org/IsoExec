#!/usr/bin/env bash
# Run on the Ray head after installing the same runtime on all four nodes.
set -euo pipefail
mode=${1:?expected native or isoexec}
shift
case "$mode" in native|isoexec) ;; *) echo "expected native or isoexec" >&2; exit 2;; esac
root=$(cd "$(dirname "$0")/../.." && pwd)
: "${FP8_MODEL:?release checkpoint}" "${DATA_DIR:?GSM8K parquet directory}" "${RUN_ROOT:?new shared output directory per comparison}"
: "${ADAM_ROOT:?absolute node-local or shared optimizer storage}" "${RUNTIME:?managed IsoExec runtime}"
for name in FP8_MODEL DATA_DIR RUN_ROOT ADAM_ROOT RUNTIME; do
  if [[ ${!name} != /* ]]; then echo "$name must be an absolute path" >&2; exit 2; fi
done
extra=()
if [[ $mode == native ]]; then extra+=(--native-checkpoint "${BF16_MODEL:?matching BF16 checkpoint}"); fi
validate=()
if [[ ${1:-} == --validate-only ]]; then validate+=(--validate-only); shift; fi
if (($#)); then echo "unexpected argument $1" >&2; exit 2; fi
dep="$root/isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k.json"
run="$RUN_ROOT/$mode"
if [[ ${#validate[@]} -eq 0 ]]; then
  "$RUNTIME/venv/bin/python" - "$FP8_MODEL" "${BF16_MODEL:-}" "$mode" <<'PYCHK'
import json, sys
from pathlib import Path
for raw in ([sys.argv[1], sys.argv[2]] if sys.argv[3] == "native" else [sys.argv[1]]):
    path = Path(raw)
    cfg = json.loads((path / "config.json").read_text())
    if cfg.get("text_config", cfg).get("num_hidden_layers") != 45 or "Glm5NextForConditionalGeneration" not in cfg["architectures"]:
        raise SystemExit(f"{path}: full 45-layer GLM-5.3-Flash is required")
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    if not index or any(not (path / shard).is_file() for shard in set(index.values())):
        raise SystemExit(f"{path}: incomplete safetensors checkpoint")
PYCHK
  mkdir -p "$RUN_ROOT"
  mkdir "$run"
fi
export PYTHONPATH="$root/examples/skyrl/glm53_flash_observer:$root${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
export SKYRL_ROLLOUT_AUDIT_LOG="$run/coordinator.log"
export GLM_VLLM_EVENTS="$run/events"
export SKYRL_WORKER_NCCL_TIMEOUT_IN_S=5400
if [[ ${#validate[@]} -eq 0 ]]; then mkdir "$GLM_VLLM_EVENTS"; fi
export SKYRL_PYTHONPATH_EXPORT=1 SKYRL_LD_LIBRARY_PATH_EXPORT=1 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export RAY_ADDRESS=${RAY_ADDRESS:-auto} RAY_DEDUP_LOGS=0
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=1 FLA_TILELANG=0
export CUDA_DEVICE_MAX_CONNECTIONS=1 NVTE_TENSOR_HANDLE_POOL_SIZE_MB=512
export ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS=0 ISOEXEC_GLM53_OPERAND_DIGEST=0
export SKYRL_OPTIMIZER_OFFLOAD_TO_DISK_CHUNK_NUMEL=16000000
export SKYRL_FROZEN_OFFLOAD_DIR="$ADAM_ROOT/$(basename "$RUN_ROOT")/$mode/frozen"
export SKYRL_WAIT_UNTIL_INFERENCE_SERVER_HEALTHY_TIMEOUT_S=3600
cmd=("$RUNTIME/venv/bin/python" -u "$root/examples/run_glm53_flash_gsm8k.py"
  --checkpoint "$FP8_MODEL" --data "$DATA_DIR" --deployment "$dep" --gpus 8 "${extra[@]}" "${validate[@]}"
  trainer.seed=42 trainer.max_training_steps=5 trainer.eval_interval=-1 trainer.ckpt_interval=-1
  trainer.train_batch_size=32 trainer.policy_mini_batch_size=32
  trainer.micro_train_batch_size_per_gpu=1 trainer.micro_forward_batch_size_per_gpu=1
  trainer.max_prompt_length=512 trainer.max_tokens_per_microbatch=1024 trainer.algorithm.use_entropy_loss=true
  generator.n_samples_per_prompt=2 generator.sampling_params.max_generate_length=64
  generator.inference_engine.gpu_memory_utilization=0.8
  generator.inference_engine.engine_init_kwargs.kv_cache_memory_bytes=2147483648
  generator.inference_engine.engine_init_kwargs.cudagraph_metrics=true
  trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_cpu_offload=false
  trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_offload_fraction=0.0
  trainer.policy.megatron_config.ddp_config.grad_reduce_in_fp32=true
  "trainer.policy.megatron_config.optimizer_offload_to_disk.dir=$ADAM_ROOT/$(basename "$RUN_ROOT")/$mode/optimizer"
  trainer.policy.megatron_config.optimizer_offload_to_disk.moment_storage_dtype=fp32
  trainer.policy.megatron_config.optimizer_offload_to_disk.staging_buffer_mb=64
  "trainer.ckpt_path=$run/checkpoints" "trainer.log_path=$run/logs" "trainer.export_path=$run/exports")
if [[ ${#validate[@]} -gt 0 ]]; then exec "${cmd[@]}"; fi
set +e
"${cmd[@]}" 2>&1 | tee "$run/skyrl.log"
codes=("${PIPESTATUS[@]}")
set -e
rc=${codes[0]}
if ((rc == 0)); then rc=${codes[1]}; fi
echo "$rc" > "$run/rc.txt"
exit "$rc"
