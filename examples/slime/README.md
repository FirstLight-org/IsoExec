# slime example: GRPO on GSM8K

`run_isoexec.sh` runs [slime](https://github.com/FirstLight-org/slime/tree/isoexec-integration)'s GRPO
loop with IsoExec's models: the Megatron trainer model (`isoexec.runtimes.megatron`) and the SGLang
engine model (`isoexec.runtimes.sglang`). slime keeps its rollout, loss, batching, optimizer and weight
transport. `run_native.sh` is the same run with slime's and SGLang's own models.

See [STATUS.md](../../STATUS.md) for what is qualified. These scripts have not been run on a GPU in this
form.

## Requirements

- slime from the `isoexec-integration` branch, with its Megatron and SGLang 0.5.23 environment. The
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

```bash
python examples/slime/make_gsm8k_data.py /path/to/gsm8k/main /path/to/gsm8k-slime

# A Ray cluster for this run; the launchers connect to it and never start or stop one.
ray start --head --num-gpus 1 --disable-usage-stats

export SLIME_ROOT=/path/to/slime
export MODEL_PATH=/path/to/Qwen3.5-0.8B
export TRAIN_FILE=/path/to/gsm8k-slime/train.parquet
export RUN_DIR=/path/to/run
export RAY_ADDRESS=127.0.0.1:6379
DRY_RUN=1 bash examples/slime/run_isoexec.sh   # print the command
bash examples/slime/run_isoexec.sh
```

`args.sh` lists the layout variables (`MODEL_ARGS_SCRIPT`, `NUM_GPUS`, `TRAINER_TP`, `TRAINER_PP`,
`ENGINE_GPUS`, batch sizes, `ENGINE_MEM_FRACTION`). `MAX_RUNNING_REQUESTS` must be pinned because it sizes
the engines' GDN state pools.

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
