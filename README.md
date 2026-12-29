# IsoExec: A Cross-Framework Abstraction for Training-Inference Determinism

**arXiv Paper:** [IsoExec: Eliminating Training-Inference Mismatch in LLM Reinforcement Learning Systems](https://arxiv.org/pdf/2612.27534v1)

> One model. One numerical path. Same bits.

IsoExec is a cross-framework execution layer that enables RL trainers and rollout engines to compute bit-identical
execution. It eliminates training-inference mismatch by introducing:

- **One model definition.** An `nn.Module` built from `isoexec.nn` components and shared between the trainer and rollout
  engine.
- **One numerical path.** Operations bind to architecture-specific kernels with matching numerical behavior across
  runtimes.
- **Bit-identical verification.** Trainer and inference compare full-vocabulary
  logprobs and ensure zero mismatch.

DeepSeek-V4.1-Flash text training and inference on B200 are available in the
[V4.1 model package](isoexec/models/deepseek_v4_1_flash/README.md). GLM-5.3-Flash is available in the
[GLM-5.3-Flash model package](isoexec/models/glm5_3_flash/README.md), and the
[four-node B200 runbook](docs/glm53-flash-bf16-four-node.md) runs its BF16 GSM8K GRPO comparison with native SkyRL.

## Quickstart

Run GRPO on GSM8K with Qwen3.5-0.8B on one H100 or H200. Choose
[SkyRL](#skyrl-example) or [verl](#verl-example). Both examples use Megatron for training and
vLLM Model Runner V2 for rollout. Both log locally by default.

### Shared setup

Start on a Linux x86_64 GPU host with CUDA 13 and the [host requirements](#host-requirements).
Build the editable IsoExec checkout so the examples and integration code come from the same revision.
Run the following commands in Bash, then stay in the IsoExec directory.

```bash
git clone https://github.com/FirstLight-org/IsoExec.git
cd IsoExec
export ISOEXEC_ROOT="$HOME/.isoexec-dev"
make setup-dev ISOEXEC_ROOT="$ISOEXEC_ROOT"
source "$ISOEXEC_ROOT/venv/bin/activate"
```

### SkyRL example

Install the `main` branch of [FirstLight-org/SkyRL](https://github.com/FirstLight-org/SkyRL/tree/main)
and its `skyrl-gym` package. The managed runtime already provides their dependencies.

```bash
git clone --branch main https://github.com/FirstLight-org/SkyRL.git ../SkyRL
uv pip install --python "$ISOEXEC_ROOT/venv/bin/python" --no-deps -e ../SkyRL -e ../SkyRL/skyrl-gym
python examples/run_tiny.py --root "$ISOEXEC_ROOT"
```

[The launcher](examples/run_tiny.py) downloads the checkpoint and prepares GSM8K. Before the update,
it checks the full vocabulary of log-probabilities for every trainable response token. A mismatch stops the run.

### verl example

Use a veRL checkout with IsoExec activation, external trainer registration and custom vLLM server
selection. On upstream veRL with these hooks, use cases 1 and 2; case 3 additionally requires
vLLM rollout pipeline parallelism. The [FirstLight fork](https://github.com/FirstLight-org/verl/tree/main)
is another option for the examples.
Install the extra packages in a separate directory to preserve the managed runtime's package list.

```bash
git clone --branch main https://github.com/FirstLight-org/verl.git ../verl
export VERL_ROOT="$(cd ../verl && pwd)"
uv pip install --python "$ISOEXEC_ROOT/venv/bin/python" --no-deps --target "$ISOEXEC_ROOT/verl-deps" \
    codetiming==1.4.0 pylatexenc==2.11 TransferQueue==0.1.12
export PYTHONPATH="$VERL_ROOT:$ISOEXEC_ROOT/verl-deps${PYTHONPATH:+:$PYTHONPATH}"

export MODEL_PATH="$ISOEXEC_ROOT/models/Qwen3.5-0.8B"
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir "$MODEL_PATH"
export FIXTURE_DIR="$ISOEXEC_ROOT/data/verl-gsm8k"
python examples/verl_mrv2/make_fixture.py --out "$FIXTURE_DIR" --tokenizer "$MODEL_PATH"
```

Case 1 uses four prompts and five responses per prompt. The example below runs two training steps.
Each attempt needs a fresh local directory. The launcher reserves 32 GiB for Ray's object
store by default. Set `RAY_OBJECT_STORE_BYTES` to adjust it for your host.

```bash
export CASE=1
export TRAINING_STEPS=2
export RUN_DIR="$(mktemp -d /tmp/isoexec-verl.XXXXXX)"
export ATTEMPT_ID="$(basename "$RUN_DIR")"
DRY_RUN=1 RUN_DIR="$RUN_DIR/check" bash examples/verl_mrv2/run_case.sh
bash examples/verl_mrv2/run_case.sh
grep 'step_complete' "$RUN_DIR/logs/main_ppo.log"
```

The dry run prints `"dry_check": "PASS"`. Each training step compares sampled-token logprobs
before the actor updates and records a `step_complete` event after weight sync.

`TRAIN_BATCH_SIZE` defaults to four prompts. `PPO_MINI_BATCH_SIZE` defaults to the training batch
size. Set `PPO_MINI_BATCH_SIZE=2` in the example above for two optimizer updates per training step.
verl pads batches when the prompt count does not divide evenly into mini-batches. The number of
responses per mini-batch (`ppo_mini_batch_size * rollout.n`) must still divide evenly across the
actor's data-parallel workers. Use a dataset large enough to fill a training batch.

For an existing synchronous Megatron/vLLM recipe, add only `isoexec.enable=true`. The task runner
selects the IsoExec package from `model_type` in `actor_rollout_ref.model.path/config.json` and
shares that configuration with the trainer and rollout workers. The checkpoint must be readable
by the task runner and workers. For full-vocabulary diagnostics, set `ISOEXEC_VERL_FULL_ROWS=1`
before launching veRL. An explicit Ray job environment value takes precedence over the driver.
Qualification always compares full rows; enabling diagnostics alone does not add a rollout.

Leave `TRAINING_STEPS` unset or set it to `null` to let verl calculate the step count from the
dataloader and `trainer.total_epochs`. A one-step budget runs one ordinary step, without another
rollout. Workers report schedules and weight acknowledgements to a Ray collector. No shared mount is needed.
Full-vocabulary comparisons transfer rows over Ray and use temporary space on the collector node.
`collect_receipt.py` reads `[ISOEXEC-VERL-RECEIPT]` events from the launcher's logs.

For a one-update check, set `QUALIFY=1 TRAINING_STEPS=1` and leave `PPO_MINI_BATCH_SIZE` unset. This selects
`trainer.total_training_steps=1` and adds a second rollout and comparison after the update.
Run the following command instead of checking `step_complete` and look for `"passed": true`.

```bash
python examples/verl_mrv2/collect_receipt.py --run-dir "$RUN_DIR" --case "$CASE" --out "$RUN_DIR/receipt.json"
```

## Supported Models and Hardware

| Model | NVIDIA GPUs | Package | Checkpoints |
| --- | --- | --- | --- |
| DeepSeek V4.1 Flash (text) | Blackwell | `isoexec.models.deepseek_v4_1_flash` | `deepseek-ai/DeepSeek-V4.1-Flash` |
| GLM-5.3-Flash | Blackwell | `isoexec.models.glm5_3_flash` | `zai-org/GLM-5.3-Flash-BF16` |
| Qwen3.8 | Hopper, Blackwell | `isoexec.models.qwen3_5` | `Qwen/Qwen3.8-27B` |
| Qwen3.6 | Hopper, Blackwell | `isoexec.models.qwen3_5` | `Qwen/Qwen3.6-27B` |
| Qwen3.6 MoE | Hopper, Blackwell | `isoexec.models.qwen3_5_moe` | `Qwen/Qwen3.6-35B-A3B` |
| Qwen3.5 | Hopper, Blackwell | `isoexec.models.qwen3_5` | `Qwen/Qwen3.5-0.8B`<br>`Qwen/Qwen3.5-2B`<br>`Qwen/Qwen3.5-9B` |
| Qwen3.5 MoE | Hopper, Blackwell | `isoexec.models.qwen3_5_moe` | `Qwen/Qwen3.5-35B-A3B`<br>`Qwen/Qwen3.5-35B-A3B-Base` |
| Qwen2 MoE | Hopper, Blackwell | `isoexec.models.qwen2_moe` | `Qwen/Qwen1.5-MoE-A2.7B` |
| Qwen3 | Hopper | `isoexec.models.qwen3` | `Qwen/Qwen3-8B` |
| Qwen3 MoE | Hopper | `isoexec.models.qwen3_moe` | `Qwen/Qwen3-30B-A3B` |

### End-to-End RL Validation

Each framework and model pair below passes end-to-end RL training steps. Rollout and trainer logprobs match bit
for bit on each token position.

| Framework | Model |
| --- | --- |
| verl | Qwen1.5-MoE-A2.7B, Qwen3.5-0.8B, Qwen3.8-27B |
| slime | Qwen3.5-35B-A3B, Qwen3.8-27B |
| SkyRL | Qwen1.5-MoE-A2.7B, Qwen3.5-0.8B, Qwen3.5-35B-A3B-Base, Qwen3.8-27B, GLM-5.3-Flash-BF16, DeepSeek-V4.1-Flash |

## Integrations

- **[verl](#verl-example).** `isoexec.enable=true` on verl's Megatron/vLLM GRPO trainer selects IsoExec's Megatron
  engine, its vLLM Model Runner V2 rollout server and its trainer lifecycle together
  (`isoexec.integrations.verl`). `examples/verl_mrv2/run_case.sh` is the launcher for the
  qualification cases.
- **[SkyRL](#skyrl-example).** IsoExec runs inside SkyRL through SkyRL's `isoexec` config field, as below.
- **[slime](examples/slime/README.md).** Use the `main` branch of
  [FirstLight-org/slime](https://github.com/FirstLight-org/slime/tree/main).
  `examples/slime/run_isoexec.sh` calls `python -m isoexec.integrations.slime.train` to run slime's training
  loop with IsoExec's Megatron trainer model and SGLang engine model (`isoexec.runtimes.sglang`, SGLang 0.5.23).
  This integration has not been run on a GPU at this revision (see [STATUS.md](STATUS.md)).

Both integrations reject vLLM's `use_fp64_gumbel=True` before starting workers. Leave it unset or
set it to `False` for FP32 Gumbel sampling. Disabling the fused sampler does not lift this restriction.

## SkyRL

IsoExec runs inside [SkyRL](https://github.com/FirstLight-org/SkyRL/tree/main), installed as in the
Quickstart, through SkyRL's `isoexec` config field. Add one argument to a SkyRL Megatron/vLLM
recipe:

```sh
python -m skyrl.train.entrypoints.main_base \
    'isoexec={"model_package":"isoexec.models.qwen3_5"}' \
    trainer.strategy=megatron trainer.remove_microbatch_padding=true ...
```

`isoexec.model_package` selects the model; `examples/run_tiny.py` is a complete one-GPU recipe. The
policy and reference run on IsoExec's Megatron workers and the policy's vLLM engines serve the same
model on vLLM Model Runner V2, with `FULL_AND_PIECEWISE` CUDA graphs by default (`NONE` and
`FULL_DECODE_ONLY` are also accepted through `engine_init_kwargs.compilation_config.cudagraph_mode`).
Everything else (data, generator, PPO loop, placement, colocation, weight-sync transport) is SkyRL's.
Settings the IsoExec model cannot honor (LoRA, MTP, FP8, fused LM-head logprobs, sample-support
replay, torch.compile, checkpoint save/restore and HF export) are refused before any worker starts.

Every step, before the policy update, the trainer's logprob of each trainable response token is
compared bit for bit with the logprob the engine sampled it with; the step fails on the first token
that differs (`isoexec/rollout_train_logprob_mismatches` is 0 otherwise). With
`isoexec.full_logprob_comparison=true` the engine also returns each response token's full-vocabulary
row, and during the same forward the trainer compares every entry of every trainable row
(`policy/full_logprobs_verified_rows` counts them).

With the full comparison and colocated (CUDA IPC) weight sync, each sync sends every Parameter twice
and each engine rank compares the second copy with the bytes the first one wrote
(`[ISOEXEC-WEIGHT-SYNC] PASS`); non-colocated (NCCL) syncs are not checked this way.

### SkyRL Tinker API

SkyRL's Tinker API server builds IsoExec's backend when `backend_config` has the `isoexec`
mapping as one entry (dotted `isoexec.*` keys are refused). Use `backend=megatron` and a
full-parameter client (`rank=0`); the full comparison needs `runtime_role=combined`. LoRA, critic
models, multimodal inputs, sample-support replay/score centering, external inference servers,
training-checkpoint save/restore and persistent HF sampler export are refused.

```yaml
backend: megatron
runtime_role: combined
backend_config:
  isoexec:
    model_package: isoexec.models.qwen3_5
    full_logprob_comparison: true
  generator.inference_engine.engine_init_kwargs:
    max_model_len: 2048
```

A finite `trainer.algorithm.max_seq_len` or engine `max_model_len` bounds training inputs and
packed capture. The full comparison requires equal forward and training microbatch sizes and
sampling at temperature 1. Use `save_weights_and_get_sampling_client()` to acknowledge the current
weights, then sample and submit the exact prompt and response as next-token training data, with
prompt-token loss weights zero. The backend keeps each sample's full FP32 rows on the server,
compares every loss-active response position in a policy forward before the backward, and admits
`optim_step` only after a compared backward. Forward-only requests can score other text; they do not
authorize an update. Pending rows are bounded to 8 GiB and released at update and unload. After an
update, synchronize again and sample with the new client. A failed model pass or update requires
unloading and recreating the model.

Without `full_logprob_comparison`, Tinker requests run on IsoExec's workers and engine but nothing
compares the trainer with the engine.

With a preinstalled environment, start the API with
`uv run --isolated --no-project -- /path/to/python -m skyrl.tinker.api ...`; the engine subprocess
uses that same interpreter.

See [STATUS](https://github.com/FirstLight-org/IsoExec/blob/HEAD/STATUS.md) for what is natively qualified.

## Optional Weights & Biases logging

The quickstart examples log to the console. The GLM-5.3-Flash and DeepSeek-V4.1-Flash launchers also
save metrics locally in `steps.jsonl`. To send metrics to [Weights & Biases (W&B)](https://wandb.ai/),
add `--wandb` and provide all three settings on the launch host.

- `WANDB_API_KEY` authenticates the run. Enter it in the prompt below or load it from a private environment file.
- `WANDB_ENTITY` is your W&B username or team.
- `WANDB_PROJECT` is the destination project. Use a private project with access limited to your team.

Both frameworks send the training configuration to W&B. It can contain local paths. Omit `--wandb` to keep
these runs local, and keep raw logs and run directories out of the repository.

```bash
printf 'W&B API key: '
IFS= read -r -s WANDB_API_KEY
printf '\n'
export WANDB_API_KEY
export WANDB_ENTITY='your-user-or-team'
export WANDB_PROJECT='your-project'
```

After setup, use the command for the run you want to track.

| Example | Launch with W&B |
| --- | --- |
| SkyRL | `python examples/run_tiny.py --root "$ISOEXEC_ROOT" --wandb` |
| verl | `bash examples/verl_mrv2/run_case.sh --wandb` |
| [GLM-5.3-Flash](docs/glm53-flash-bf16-four-node.md) | `bash examples/skyrl/run_glm53_flash_4x8.sh isoexec --bf16 --wandb` |
| [DeepSeek-V4.1-Flash](docs/v41-flash-lowbit.md#reproducing-the-3x8-comparison) | `bash examples/skyrl/run_v41_flash.sh isoexec --wandb` |

## Host Requirements

- Linux x86_64 (glibc 2.28 or newer)
- NVIDIA driver 580.65.06 or newer (the CUDA 13.0 minimum)
- CUDA 13 toolkit; setup uses `$CUDA_HOME`, else `$CUDA_PATH`, else the toolkit whose `nvcc` is on `PATH`
- `gcc`, `g++`, `git`, `make`, `uv`, and `libnuma` (Debian/Ubuntu: `libnuma1`)
- On SM100, a host compiler with C++20 `<format>` (GCC 13 or newer); set `CXX` if it is not the default `c++`

## Installing the release

```sh
pip install isoexec
isoexec-setup
```

`isoexec-setup` builds the release runtime in `~/.isoexec` (or `--root`) with the SkyRL lock, CUTLASS
headers and overrides in `environments/default.toml`. From a checkout, `make setup` uses the release
wheel. Install the SkyRL checkout and `skyrl-gym` into that runtime before using `make run-tiny`.
The [quickstart](#quickstart) uses the editable source checkout in a separate runtime.

## Development

```sh
make setup-dev
```

After changing the SkyRL lock or `[overrides]` in `environments/default.toml`, run `make setup-dev` with a new 
`ISOEXEC_ROOT`: only this path checks `[[metadata_conflicts]]` against the installed lock; `make setup` does not rerun
this check.

## Documentation

- [Reproduce the paper's experiments](docs/paper-experiments.md)
- [Support a new model](https://github.com/FirstLight-org/IsoExec/blob/HEAD/docs/support-new-model.md)
- [GDN modes: CPR and recurrent](https://github.com/FirstLight-org/IsoExec/blob/HEAD/docs/gdn-modes.md)
- [Compiler design](https://github.com/FirstLight-org/IsoExec/blob/HEAD/isoexec/compiler/DESIGN.md)
- [Status and limits](https://github.com/FirstLight-org/IsoExec/blob/HEAD/STATUS.md)

## Acknowledgements

IsoExec builds on the work of these projects:

- [FlashMLA](https://github.com/deepseek-ai/FlashMLA) (DeepSeek): the SM90 and SM100 MLA kernels
  are derived from it.
- [FlashAttention](https://github.com/Dao-AILab/flash-attention) (Tri Dao): FA3 (vendored in
  `isoexec/ops/attention/gqa_sm90/fa3`) is the SM90 GQA attention kernel for trainer and engine, and an
  FA3 helper is used in the MLA kernels. FA4's SM100 backward (vendored in
  `isoexec/ops/_vendor/flash_attn_cute`) is the SM100 GQA backward, and the SM100 GQA forward's
  execution is derived from FA4's forward.
- [QuACK](https://github.com/Dao-AILab/quack) (Tri Dao and contributors): the CuTe DSL helpers FA4's
  backward imports, vendored beside it.
- [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (Songlin Yang, Yu
  Zhang and contributors) and [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) (Tri Dao):
  the GDN kernels. The forward and convolution kernels are vendored by way of vLLM; the trainer's GDN
  backward is vendored directly from flash-linear-attention 0.5.2 (`isoexec/ops/gdn/shared/vendored_fla_bwd`).
- [vLLM](https://github.com/vllm-project/vllm): the inference runtime, and the source of the vendored
  GDN, convolution and batch-invariant GEMM kernels.
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) (NVIDIA): the training runtime, and the source
  of the vendored RoPE and attention output-gate references.
- [CUTLASS](https://github.com/NVIDIA/cutlass) (NVIDIA): CuTe/CUTLASS headers for the native kernels,
  fetched at a pinned commit by `make setup`.
- [verl](https://github.com/volcengine/verl): an RL integration.
- [SkyRL](https://github.com/skyrl-project/SkyRL): an RL integration.
- [slime](https://github.com/THUDM/slime): an RL integration.
- [SGLang](https://github.com/sgl-project/sglang): an inference runtime.
- [torchtitan](https://github.com/pytorch/torchtitan): the varlen attention code adapted from it.

## License

[Apache-2.0](https://github.com/FirstLight-org/IsoExec/blob/HEAD/LICENSE). Third-party code included in this repository keeps its own license; see
[NOTICE](https://github.com/FirstLight-org/IsoExec/blob/HEAD/NOTICE) for the files, copyright holders and full license texts.
