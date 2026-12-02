#!/usr/bin/env bash
# Local rehearsal of run_glm53_flash_4x8.sh on ONE host with four B200s and the official BF16 four-layer slice
# (layers 0-2 KDA + dense MLP, layer 3 sparse attention + 288-expert MoE). Everything but the placement is the
# 4x8 launcher's: same SkyRL overrides, environment, recipes (--bf16 / --bf16-smoke), seed and step count.
# Placement (deploy/slice_1x4_gsm8k_bf16.json): one TP4/EP4 engine (4x8: four TP8/EP8), trainer TP2/DP2/EP4/ETP1
# (4x8: TP4/DP8/EP32/ETP1). Ray: RAY_ADDRESS defaults to "local" (a private single-host cluster on the visible GPUs).
#   bash examples/skyrl/run_glm53_flash_slice_1x4.sh {native|isoexec} {--bf16|--bf16-smoke} [--validate-only]
set -euo pipefail
mode=${1:?expected native or isoexec}
shift
case "$mode" in native|isoexec) ;; *) echo "expected native or isoexec" >&2; exit 2;; esac
recipe=fp8-control
validate=()
export RAY_ADDRESS=${RAY_ADDRESS:-local}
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
# The slice has no FP8 release; only the BF16 recipes apply.
[[ $recipe != fp8-control ]] || { echo "choose --bf16 or --bf16-smoke" >&2; exit 2; }
: "${DATA_DIR:?GSM8K parquet directory}" "${RUN_ROOT:?new shared output directory per comparison}"
: "${ADAM_ROOT:?absolute node-local or shared optimizer storage}" "${RUNTIME:?managed IsoExec runtime}"
extra=()
if [[ $mode == native || $recipe != fp8-control ]]; then
  checkpoint=${BF16_MODEL:?official BF16 release checkpoint}
else
  checkpoint=${FP8_MODEL:?official FP8 release checkpoint}
fi
if [[ $mode == native ]]; then extra+=(--native); fi
# The IsoExec engines' routed-expert path for colocated TP = EP engines (the measured serving configuration).
# run_glm53_flash_gsm8k.py forwards it to every Ray worker; native has no such setting.
if [[ $mode == isoexec ]]; then
  export ISOEXEC_GLM53_EP_OVERLAP=replicated_direct
else
  # Stock engines and trainer: no IsoExec setting reaches the Ray workers, and vLLM loads every general
  # plugin except IsoExec's (its entry points import the isoexec package).
  unset $(compgen -e | grep '^ISOEXEC_' || true)
  VLLM_PLUGINS=$("$RUNTIME/venv/bin/python" -c 'from importlib.metadata import entry_points
print(",".join(sorted({e.name for e in entry_points(group="vllm.general_plugins") if not e.value.startswith("isoexec")})))')
  export VLLM_PLUGINS
fi
for name in checkpoint DATA_DIR RUN_ROOT ADAM_ROOT RUNTIME; do
  if [[ ${!name} != /* ]]; then echo "$name must be an absolute path" >&2; exit 2; fi
done
dep="$root/isoexec/models/glm5_3_flash/deploy/slice_1x4_gsm8k_bf16.json"
prompts=32
samples=2
response=64
token_budget=1024
cache=(generator.inference_engine.engine_init_kwargs.kv_cache_memory_bytes=2147483648)
util=0.8
if [[ $recipe != fp8-control ]]; then
  dep="$root/isoexec/models/glm5_3_flash/deploy/slice_1x4_gsm8k_bf16.json"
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
fi
run="$RUN_ROOT/$mode"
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
if [[ ${#validate[@]} -eq 0 ]]; then
  # Keep the resolved comparison inputs with each arm so the report can reject a mismatched pair.
  mkdir -p "$RUN_ROOT"
  mkdir "$run"
  "$RUNTIME/venv/bin/python" - "$checkpoint" "$dep" "$DATA_DIR" "$recipe" "$run" "$prompts" "$samples" "$response" "$token_budget" "$root" <<'PYCHK'
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys

model, deployment, data = map(Path, sys.argv[1:4])
profile, run = sys.argv[4], Path(sys.argv[5])
cfg = json.loads((model / "config.json").read_bytes())
if (cfg.get("text_config", cfg).get("num_hidden_layers") != 4 or "Glm5NextForConditionalGeneration" not in cfg["architectures"]
        or not (model / "official-slice-receipt.json").is_file()):
    raise SystemExit(f"{model} requires the official BF16 four-layer GLM-5.3-Flash slice")
index = (model / "model.safetensors.index.json").read_bytes()
names = json.loads(index)["weight_map"]
if not names or any(not (model / shard).is_file() for shard in set(names.values())):
    raise SystemExit(f"incomplete safetensors checkpoint at {model}")
def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()
root = Path(sys.argv[10])
settings = dict(seed=42, steps=5, max_prompt_length=512, train_batch_size=int(sys.argv[6]),
                samples_per_prompt=int(sys.argv[7]), max_generate_length=int(sys.argv[8]),
                max_tokens_per_microbatch=int(sys.argv[9]))
manifest = dict(profile=profile, settings=settings, launcher_sha256=digest(root / "examples/skyrl/run_glm53_flash_slice_1x4.sh"),
                model_index_sha256=sha256(index).hexdigest(), model_config_sha256=digest(model / "config.json"),
                deployment=json.loads(deployment.read_bytes()),
                engine_env={k: os.environ.get(k) for k in ("ISOEXEC_GLM53_EP_OVERLAP", "VLLM_PLUGINS")},
                data_sha256={name: digest(data / name) for name in ("train.parquet", "validation.parquet")})
(run / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
PYCHK
  mkdir "$run/events"
fi
export PYTHONPATH="$root/examples/skyrl/glm53_flash_observer:$root${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
export SKYRL_ROLLOUT_AUDIT_LOG="$run/coordinator.log" GLM_VLLM_EVENTS="$run/events"
# One JSON record per completed step (the tracker payload; SkyRL fix/glm53-four-node-step-metrics).
export SKYRL_STEP_METRICS_JSONL="$run/step-metrics.jsonl"
export SKYRL_WORKER_NCCL_TIMEOUT_IN_S=5400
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
  --checkpoint "$checkpoint" --data "$DATA_DIR" --deployment "$dep" --gpus 4 "${extra[@]}" "${validate[@]}"
  trainer.seed=42 trainer.max_training_steps=5 trainer.eval_interval=-1 trainer.ckpt_interval=-1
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
if [[ ${#validate[@]} -gt 0 ]]; then exec "${cmd[@]}"; fi
set +e
"${cmd[@]}" 2>&1 | tee "$run/skyrl.log"
codes=("${PIPESTATUS[@]}")
set -e
rc=${codes[0]}
if ((rc == 0)); then rc=${codes[1]}; fi
echo "$rc" > "$run/rc.txt"
exit "$rc"
