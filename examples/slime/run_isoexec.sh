#!/usr/bin/env bash
# slime GRPO on GSM8K with IsoExec's models: the native Megatron trainer model and the native SGLang
# engine model, inside slime's own training loop (isoexec.integrations.slime).
#
# Every rollout, the trainer recomputes the sampled tokens' log probabilities and compares them with
# the engines' before the optimizer steps; receipts are written to $RUN_DIR/receipts.
#
# Required environment:
#   SLIME_ROOT    checkout of https://github.com/FirstLight-org/slime/tree/isoexec-integration
#   MODEL_PATH    local Hugging Face snapshot directory of the checkpoint
#   TRAIN_FILE    train.parquet written by make_gsm8k_data.py
#   RUN_DIR       directory for this run's receipts and log
#   RAY_ADDRESS   address of a running Ray cluster that owns the GPUs (see README.md)
# Optional environment:
#   ISOEXEC_MODEL_PACKAGE   author package of the model (default isoexec.models.qwen3_5)
#   MAX_RUNNING_REQUESTS    SGLang request bound per engine; it sizes the GDN state pools (default 64)
#   CONTEXT_LENGTH          SGLang context length (default 4096)
#   CHECK=1                 also compare every full-vocabulary row and every applied weight byte
#   MAX_OPTIMIZER_STEPS     with CHECK=1: later rollouts only compare (default: no bound)
#   DRY_RUN=1               print the command and start nothing
#   and the layout variables of args.sh (NUM_GPUS, TRAINER_TP, TRAINER_PP, ENGINE_GPUS, ...)
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ISOEXEC_ROOT="$(cd "$HERE/../.." && pwd)"
: "${RUN_DIR:?directory for this run}"
# shellcheck disable=SC1091
source "$HERE/args.sh"

ISOEXEC_ARGS=(
  --sglang-max-running-requests "${MAX_RUNNING_REQUESTS:-64}"
  --sglang-context-length "${CONTEXT_LENGTH:-4096}"
  --isoexec-model-package "${ISOEXEC_MODEL_PACKAGE:-isoexec.models.qwen3_5}"
  --isoexec-gate-dir "$RUN_DIR/receipts"
  --isoexec-overlap                 # SGLang's default scheduler
)
if [[ "${CHECK:-0}" == 1 ]]; then
  ISOEXEC_ARGS+=(--isoexec-full-logprobs --isoexec-verify-weights)
  if [[ -n "${MAX_OPTIMIZER_STEPS:-}" ]]; then
    ISOEXEC_ARGS+=(--isoexec-max-optimizer-steps "$MAX_OPTIMIZER_STEPS")
  fi
fi

# IsoExec, then the slime tree (its actors import slime and the top-level train.py), then the reward module.
export PYTHONPATH="$ISOEXEC_ROOT:$SLIME_ROOT:$HERE${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 PYTHONUNBUFFERED=1
COMMAND=(python -m isoexec.integrations.slime.train "${COMMON_ARGS[@]}" "${ISOEXEC_ARGS[@]}")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${COMMAND[@]}"; printf '\n'
  exit 0
fi
: "${RAY_ADDRESS:?address of the Ray cluster for this run}"
mkdir -p "$RUN_DIR/receipts"
cd "$SLIME_ROOT"                    # the entry imports slime's train.py from the working directory
"${COMMAND[@]}" 2>&1 | tee "$RUN_DIR/train.log"
