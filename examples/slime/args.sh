# Sourced by run_isoexec.sh and run_native.sh: the slime arguments both launchers share (COMMON_ARGS).
#
# Required: SLIME_ROOT, MODEL_PATH, TRAIN_FILE. Everything else has a default below; the defaults are a
# one-GPU GRPO run of Qwen3.5-0.8B on GSM8K. Set the layout for a larger model, for example
#   MODEL_ARGS_SCRIPT=$SLIME_ROOT/scripts/models/qwen3.5-27B.sh NUM_GPUS=8 TRAINER_TP=4 TRAINER_PP=2 ENGINE_GPUS=2

: "${SLIME_ROOT:?a slime checkout}" "${MODEL_PATH:?local Hugging Face snapshot directory}"
: "${TRAIN_FILE:?train.parquet written by make_gsm8k_data.py}"
MODEL_ARGS_SCRIPT="${MODEL_ARGS_SCRIPT:-$SLIME_ROOT/scripts/models/qwen3.5-0.8B.sh}"
NUM_GPUS="${NUM_GPUS:-1}"
TRAINER_TP="${TRAINER_TP:-1}"
TRAINER_PP="${TRAINER_PP:-1}"
ENGINE_GPUS="${ENGINE_GPUS:-1}"                 # GPUs (SGLang TP ranks) of each rollout engine
NUM_ROLLOUT="${NUM_ROLLOUT:-2}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}"   # prompts per rollout
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-5}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-1024}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-8192}"
ENGINE_MEM_FRACTION="${ENGINE_MEM_FRACTION:-0.4}"   # trainer and engines share every GPU

# shellcheck disable=SC1090
source "$MODEL_ARGS_SCRIPT"   # MODEL_ARGS: the Megatron model description slime's parser requires

PARALLEL_ARGS=(
  --tensor-model-parallel-size "$TRAINER_TP"
  --pipeline-model-parallel-size "$TRAINER_PP"
  --context-parallel-size 1
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
)
if (( TRAINER_TP > 1 )); then PARALLEL_ARGS+=(--sequence-parallel); fi

COMMON_ARGS=(
  --actor-num-nodes 1
  --actor-num-gpus-per-node "$NUM_GPUS"
  --colocate
  --no-offload-train                # trainer and engines both stay on the GPUs
  --no-offload-rollout
  --seed 42
  "${MODEL_ARGS[@]}"
  --hf-checkpoint "$MODEL_PATH"
  --load "$MODEL_PATH"              # both sides start from the Hugging Face weights
  --ref-load "$MODEL_PATH"          # the KL reference is the same checkpoint

  --prompt-data "$TRAIN_FILE"
  --input-key messages
  --label-key label
  --apply-chat-template
  --apply-chat-template-kwargs '{"enable_thinking": false}'
  --custom-rm-path gsm8k_reward.gsm8k_reward
  --num-rollout "$NUM_ROLLOUT"
  --rollout-batch-size "$ROLLOUT_BATCH_SIZE"
  --n-samples-per-prompt "$SAMPLES_PER_PROMPT"
  --num-steps-per-rollout 2
  --rollout-max-response-len "$MAX_RESPONSE_LEN"
  --rollout-temperature 1.0         # the integration compares at temperature 1 without top-p/top-k
  --balance-data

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

  --rollout-num-gpus-per-engine "$ENGINE_GPUS"
  --sglang-mem-fraction-static "$ENGINE_MEM_FRACTION"

  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
)
