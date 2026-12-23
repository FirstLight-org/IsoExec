# Sourced by run_isoexec.sh and run_native.sh: the slime arguments both launchers share (COMMON_ARGS).
#
# Required: SLIME_ROOT, MODEL_PATH, TRAIN_FILE. Everything else has a default below; the defaults are a
# one-GPU GRPO run of Qwen3.5-0.8B on GSM8K. Set the layout for a larger model, for example
#   MODEL_ARGS_SCRIPT=$SLIME_ROOT/scripts/models/qwen3.5-27B.sh NUM_GPUS=8 TRAINER_TP=4 TRAINER_PP=2 ENGINE_GPUS=2

: "${SLIME_ROOT:?a slime checkout}" "${MODEL_PATH:?local Hugging Face snapshot directory}"
: "${TRAIN_FILE:?training data with messages and label columns}"
MODEL_ARGS_SCRIPT="${MODEL_ARGS_SCRIPT:-$SLIME_ROOT/scripts/models/qwen3.5-0.8B.sh}"
NUM_GPUS="${NUM_GPUS:-1}"
TRAINER_TP="${TRAINER_TP:-1}"
TRAINER_PP="${TRAINER_PP:-1}"
TRAINER_CP="${TRAINER_CP:-1}"
TRAINER_EP="${TRAINER_EP:-1}"
TRAINER_ETP="${TRAINER_ETP:-1}"
ENGINE_GPUS="${ENGINE_GPUS:-1}"                 # GPUs (SGLang TP ranks) of each rollout engine
ENGINE_EP="${ENGINE_EP:-1}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-64}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-4096}"
NUM_ROLLOUT="${NUM_ROLLOUT:-2}"
NUM_STEPS_PER_ROLLOUT="${NUM_STEPS_PER_ROLLOUT:-2}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}"   # prompts per rollout
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-5}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-1024}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-8192}"
ENGINE_MEM_FRACTION="${ENGINE_MEM_FRACTION:-0.4}"   # trainer and engines share every GPU

# shellcheck disable=SC1090
source "$MODEL_ARGS_SCRIPT"   # MODEL_ARGS: the Megatron model description slime's parser requires

if [[ ! $CONTEXT_LENGTH =~ ^[1-9][0-9]*$ ]]; then
  echo "CONTEXT_LENGTH must be a positive integer." >&2
  exit 2
fi
if [[ -n "${RM_TYPE:-}" && -n "${CUSTOM_RM_PATH:-}" ]]; then
  echo "Set either RM_TYPE or CUSTOM_RM_PATH, not both." >&2
  exit 2
fi
if [[ -n "${RM_TYPE:-}" ]]; then
  REWARD_ARGS=(--rm-type "$RM_TYPE")
else
  REWARD_ARGS=(--custom-rm-path "${CUSTOM_RM_PATH:-gsm8k_reward.gsm8k_reward}")
fi

PARALLEL_ARGS=(
  --tensor-model-parallel-size "$TRAINER_TP"
  --pipeline-model-parallel-size "$TRAINER_PP"
  --context-parallel-size "$TRAINER_CP"
  --expert-model-parallel-size "$TRAINER_EP"
  --expert-tensor-parallel-size "$TRAINER_ETP"
)
if (( TRAINER_TP > 1 )); then PARALLEL_ARGS+=(--sequence-parallel); fi

# Match the server settings that IsoExec's prepare_args pins, including on native runs.
SGLANG_ARGS=(
  # SGLang 0.5.23 resolves ServerArgs in the server. Run the registration hook there,
  # since a spawned server does not inherit its parent's linear-attention registry.
  --sglang-python-executable "${SGLANG_PYTHON_EXECUTABLE:-$(command -v python)}"
  --rollout-num-gpus-per-engine "$ENGINE_GPUS"
  --sglang-ep-size "$ENGINE_EP"
  --sglang-mem-fraction-static "$ENGINE_MEM_FRACTION"
  --sglang-max-running-requests "$MAX_RUNNING_REQUESTS"
  --sglang-context-length "$CONTEXT_LENGTH"
  --sglang-max-prefill-tokens "$((2 * CONTEXT_LENGTH))"
  --sglang-chunked-prefill-size 8192
  --sglang-page-size 16
  --sglang-mamba-radix-cache-strategy extra_buffer
  --sglang-attention-backend triton
  --sglang-sampling-backend pytorch
  --sglang-dtype bfloat16
  --sglang-cuda-graph-backend-decode full
  --sglang-cuda-graph-backend-prefill disabled
  --sglang-cuda-graph-max-bs-decode "$MAX_RUNNING_REQUESTS"
)

COMMON_ARGS=(
  --actor-num-nodes 1
  --actor-num-gpus-per-node "$NUM_GPUS"
  --num-gpus-per-node "$NUM_GPUS"
  --colocate
  --seed 42
  ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"}
  --qwen-gdn-implementation "${QWEN_GDN_IMPLEMENTATION:-replicated}"
  --qwen-gdn-backend "${QWEN_GDN_BACKEND:-fla}"
  --hf-checkpoint "$MODEL_PATH"
  --load "$MODEL_PATH"              # both sides start from the Hugging Face weights
  --ref-load "$MODEL_PATH"          # the KL reference is the same checkpoint

  --prompt-data "$TRAIN_FILE"
  --input-key messages
  --label-key label
  --apply-chat-template
  --apply-chat-template-kwargs '{"enable_thinking": false}'
  "${REWARD_ARGS[@]}"
  --num-rollout "$NUM_ROLLOUT"
  --rollout-batch-size "$ROLLOUT_BATCH_SIZE"
  --n-samples-per-prompt "$SAMPLES_PER_PROMPT"
  --num-steps-per-rollout "$NUM_STEPS_PER_ROLLOUT"
  --rollout-max-context-len "$CONTEXT_LENGTH"
  --rollout-max-response-len "$MAX_RESPONSE_LEN"
  --rollout-temperature 1.0         # the integration compares at temperature 1 without top-p/top-k
  --balance-data
  --force-recompute-log-probs
  --update-weight-use-session
  --flush-cache-interval 1

  "${PARALLEL_ARGS[@]}"
  --use-dynamic-batch-size
  --max-tokens-per-gpu "$MAX_TOKENS_PER_GPU"
  --calculate-per-token-loss

  --advantage-estimator grpo
  --use-kl-loss
  --kl-loss-coef 0.01
  --kl-loss-type low_var_kl
  --kl-coef 0.00
  --entropy-coef 0.00
  --eps-clip 0.2
  --eps-clip-c 3

  --optimizer adam
  --lr 1e-6
  --lr-decay-style constant
  --weight-decay 0.01
  --adam-beta1 0.9
  --adam-beta2 0.999
  --clip-grad 1.0

  "${SGLANG_ARGS[@]}"

  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
)

# Colocation defaults to offloading both sides in slime. Keep both resident unless requested.
for side in train rollout; do
  for arg in "$@"; do
    case "$arg" in
      --offload|--offload-"$side"|--no-offload-"$side") continue 2 ;;
    esac
  done
  COMMON_ARGS+=("--no-offload-$side")
done
