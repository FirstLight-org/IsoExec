#!/usr/bin/env bash
# The same slime GRPO run as run_isoexec.sh with slime's own Megatron model and SGLang's own model
# class, for comparison. It shares args.sh; only the IsoExec options are absent.
#
# Required environment: SLIME_ROOT, MODEL_PATH, TRAIN_FILE, RUN_DIR, RAY_ADDRESS (as in run_isoexec.sh).
# Optional: DRY_RUN=1 and the layout variables of args.sh.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${RUN_DIR:?directory for this run}"
# shellcheck disable=SC1091
source "$HERE/args.sh"

NATIVE_ARGS=(
  --update-weight-use-session   # SGLang 0.5.23 requires a session for the initial sync and every update
  --sglang-mamba-radix-cache-strategy extra_buffer   # the strategy the IsoExec engines run with
)

export PYTHONPATH="$SLIME_ROOT:$HERE${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 PYTHONUNBUFFERED=1
COMMAND=(python train.py "${COMMON_ARGS[@]}" "${NATIVE_ARGS[@]}")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${COMMAND[@]}"; printf '\n'
  exit 0
fi
: "${RAY_ADDRESS:?address of the Ray cluster for this run}"
mkdir -p "$RUN_DIR"
cd "$SLIME_ROOT"
"${COMMAND[@]}" 2>&1 | tee "$RUN_DIR/train.log"
