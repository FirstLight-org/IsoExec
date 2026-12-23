# slime example: GRPO on GSM8K

`run_isoexec.sh` runs [slime](https://github.com/FirstLight-org/slime/tree/main)'s GRPO
loop with IsoExec's models: the Megatron trainer model (`isoexec.runtimes.megatron`) and the SGLang
engine model (`isoexec.runtimes.sglang`). slime keeps its rollout, loss, batching, optimizer and weight
transport. `run_native.sh` is the same run with slime's and SGLang's own models.

See [STATUS.md](../../STATUS.md) for what is qualified. These scripts have not been run on a GPU in this
form.

## Requirements

- The `main` branch of FirstLight-org/slime with its Megatron and SGLang 0.5.23 environment. The
  integration uses that branch's hooks: the actor class passed to `train.main`, the overridable model,
  optimizer and weight-updater construction, the optimizer-step callbacks, `--force-recompute-log-probs`,
  `--rollout-env-vars` and `--custom-sglang-init-path`.
- IsoExec installed in the same environment (`uv pip install --no-deps -e .`). GDN checkpoints need SM90
  GPUs: the SGLang runtime binds the SM90 GDN state families only.
- A local snapshot of the checkpoint and a model package for it (`isoexec.models.qwen3_5` for Qwen3.5
  dense checkpoints).
- Optional: `isoexec/runtimes/sglang/sampler_temperature.patch` applied to SGLang lets the engine skip the
  division by a unit temperature. Without it SGLang's division stays; outputs are the same.

## Run

From the IsoExec directory, clone the fork once. If you already have FirstLight-org/slime on `main`,
set `SLIME_ROOT` to that checkout instead.

```bash
git clone --branch main https://github.com/FirstLight-org/slime.git ../slime
export SLIME_ROOT="$(cd ../slime && pwd)"
```

Prepare GSM8K and start Ray from the IsoExec directory.

```bash
python examples/slime/make_gsm8k_data.py /path/to/gsm8k/main /path/to/gsm8k-slime

export PYTHONPATH="$PWD:$SLIME_ROOT:$PWD/examples/slime${PYTHONPATH:+:$PYTHONPATH}"
# Start Ray after setting the worker import paths. Use --num-gpus 4 for the MoE example below.
ray start --head --num-gpus 1 --disable-usage-stats

export MODEL_PATH=/path/to/Qwen3.5-0.8B
export TRAIN_FILE=/path/to/gsm8k-slime/train.parquet
export RUN_DIR=/path/to/run
export RAY_ADDRESS=127.0.0.1:6379
DRY_RUN=1 bash examples/slime/run_isoexec.sh   # print the command
bash examples/slime/run_isoexec.sh
```

Both launchers use [args.sh](args.sh). The defaults run two rollouts with two optimizer steps per
rollout. For a single update, set both `NUM_ROLLOUT=1` and `NUM_STEPS_PER_ROLLOUT=1`. Extra command-line
arguments go to slime. Both models stay resident by default. Pass `--offload-train` or
`--offload-rollout` to offload one side, or `--offload` for both.

### Compare the four-GPU Qwen3.5 MoE commands

Using the same `SLIME_ROOT` and `TRAIN_FILE` as above, inspect the launch commands without starting Ray.
Megatron uses TP2 with sequence parallelism, CP2 and EP4. One SGLang engine spans the same four GPUs
with TP4 and EP4. `MAX_RUNNING_REQUESTS` sizes the engine's GDN state pools and decode graph batch limit.

```bash
export MODEL_PATH=/path/to/Qwen3.5-35B-A3B
export MODEL_ARGS_SCRIPT="$SLIME_ROOT/scripts/models/qwen3.5-35B-A3B.sh"
export ISOEXEC_MODEL_PACKAGE=isoexec.models.qwen3_5_moe
export NUM_GPUS=4 TRAINER_TP=2 TRAINER_PP=1 TRAINER_CP=2 TRAINER_EP=4 TRAINER_ETP=1
export ENGINE_GPUS=4 ENGINE_EP=4 MAX_RUNNING_REQUESTS=48 CONTEXT_LENGTH=4096
export QWEN_GDN_IMPLEMENTATION=megatron QWEN_GDN_BACKEND=fla
export NUM_ROLLOUT=1 NUM_STEPS_PER_ROLLOUT=1 MAX_TOKENS_PER_GPU=4096
DRY_RUN=1 RUN_DIR=/path/to/native bash examples/slime/run_native.sh
DRY_RUN=1 RUN_DIR=/path/to/isoexec bash examples/slime/run_isoexec.sh
```

These commands print the arguments only. For GPU runs, size `ENGINE_MEM_FRACTION` and optimizer memory
for the node. Use separate run directories and the same extra optimizer arguments for both commands.
Both runs recompute policy log probabilities before the update and use SGLang weight-update sessions.
Set `SGLANG_PYTHON_EXECUTABLE` to select another server interpreter. The default is the launcher's
Python, so the server registers the model before resolving its SGLang settings. IsoExec uses its own
model kernels even when both servers have the same attention backend setting.

### Set the number of optimizer updates

Use the same input and topology on both sides. Start from the same checkpoint and use a fresh Ray
runtime and run directory for each launcher. Use the regular slime checkout without the one-step
experiment's patch that drops the actor and reference snapshots. The launchers forward
`NUM_ROLLOUT` and `NUM_STEPS_PER_ROLLOUT` to slime. Set `NUM_STEPS_PER_ROLLOUT=1` and
`NUM_ROLLOUT=1` for one optimizer update or `NUM_ROLLOUT=50` for 50 optimizer updates.
Slime synchronizes weights after each rollout. Check the final `perf/successful_updates`
metric for the number of completed updates.

```bash
# Set ARM=native or ARM=isoexec. See the four-GPU configuration above.
# Set STEPS to the number of optimizer updates to schedule.
NUM_ROLLOUT="$STEPS" NUM_STEPS_PER_ROLLOUT=1 RUN_DIR="/path/to/${ARM}-${STEPS}" \
  bash "examples/slime/run_${ARM}.sh" --offload-rollout
```

The launchers pass optimizer options through to slime. The command above uses the default Adam
optimizer with persistent moments. To use slime's `StatelessAdam`, pass
`--use-stateless-adam --no-save-optim` to either launcher. It starts each update with zero moments.
Use the same optimizer arguments for the two runs when comparing them. Size GPU and host memory
for the optimizer you select.

For a different dataset, supply `TRAIN_FILE` with `messages` and `label` columns and select one reward
function. Set `CUSTOM_RM_PATH` for an importable custom function or `RM_TYPE` for a built-in reward.
For example, `RM_TYPE=dapo` requires passing `--reward-key score` to each launcher because that reward
returns a dictionary. With neither set, both launchers use `gsm8k_reward.gsm8k_reward`.

## What the IsoExec run checks

- Every rollout, the trainer recomputes the sampled tokens' log probabilities and compares them bit for
  bit with the values the engines reported, before the optimizer steps. The result is written to
  `$RUN_DIR/receipts/sampled_logprob_rollout<N>.json` (`different` is the number of unequal elements);
  slime's `train/rollout_train_logprobs_abs_diff_*` metrics report the same quantity.
- `CHECK=1` adds `--isoexec-full-logprobs` (every full-vocabulary FP32 row is compared bit for bit, and any
  difference stops the run before the update) and `--isoexec-verify-weights` (each engine rank compares its
  applied parameter bytes with the trainer's on a second pass of every weight sync). Full rows are large:
  use a small `ROLLOUT_BATCH_SIZE`.

## Settings the integration pins or refuses

`isoexec.integrations.slime.config.prepare_args` pins the SGLang server settings (radix cache with the
`extra_buffer` mamba strategy, chunked prefill 8192, PyTorch sampling, page size 16), forces log-prob
recomputation and flushes the engines' caches at every weight sync. It refuses, by name, settings it does
not run: rollout temperature other than 1, top-p/top-k, `--use-rollout-logprobs`, partial rollouts,
routing replay, SGLang DP attention, virtual pipeline stages, context parallelism above 2, disk or
non-full weight sync, and a `--load`/`--ref-load` other than `--hf-checkpoint`.
