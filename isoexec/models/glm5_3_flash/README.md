# GLM-5.3-Flash on SM100

The package binds Megatron and vLLM to the same pooled-key selector, absorbed sparse attention, KDA,
FP8 projections and MoE reductions. Select it with `isoexec.models.glm5_3_flash`. The trainer updates
BF16 master weights. Both runtimes start with the checkpoint codes. After each optimizer step the trainer
requantizes changed masters and sends the updated codes and block exponents to the engines.

For a BF16 rollout or benchmark, load the official `zai-org/GLM-5.3-Flash-BF16` weights directly.
The model reads the checkpoint's BF16 tensors without allocating FP8 operands. In the FP8 training
recipe, the optimizer updates a BF16 copy of each trainable projection and the engine receives FP8
operands. The native four-node recipe accepts the official BF16 release as its sole model input.

## Deployment

The JSON files in `deploy/` specify the engine and trainer placements separately. Schedules and identity
digests depend on the shared declaration, including the latent-cache format and target batch.

| File | Engine | Trainer |
| --- | --- | --- |
| `slice_1gpu.json` | TP 1, EP 1 | TP 1, EP 1 |
| `slice_4gpu.json` | TP 4, EP 4 | TP 2, EP 4, DP 2 |
| `node4x8_gsm8k.json` | One TP 8, EP 8 engine per node | TP 4, EP 32, DP 8 |
| `node8x8.json` | One TP 8, EP 8 engine per node | TP 4, EP 64, DP 16 |

These placements use UE8M0-scaled FP8 checkpoint operands and BF16 latent records. CUDA graphs cover uniform
one-token decode batches. Prefill uses the same absorbed attention expression. Within a rank, all MoE
layers share one exchange graph pool. The memory check includes that pool and counts master weights only
on trainer ranks. The eight-node placement is a deployment target pending a full cluster run. The GSM8K example
keeps its slice defaults for every placement, including a 512-token prompt limit, 1,024 generated
tokens, and disabled gradient checkpointing. Selecting the eight-node JSON does not load the
native DAPO recipe. The prebuilt sweep uses `trainer_max_tokens` to size the kernel cache.
The example uses sample-based microbatches, so its actual trainer row count also depends on
sequence lengths and the number of samples in each microbatch.

## Run a slice

Use the runtime pinned in `environments/default.toml`. Give every process access to the same deployment,
checkpoint, tokenizer and GSM8K train and validation Parquet files. Prepare a reduced-depth checkpoint
from the release, preserving each selected tensor's bytes.

```bash
python examples/prepare_glm53_slice.py --source "$RELEASE" --layers 0,1,2,3 --out "$CHECKPOINT"
DEPLOY=isoexec/models/glm5_3_flash/deploy/slice_4gpu.json
python examples/run_glm53_flash_gsm8k.py --checkpoint "$CHECKPOINT" --data "$DATA" --deployment "$DEPLOY" --gpus 4 --validate-only
```

For the six-layer slice select layers `0,1,2,3,4,7`. The single-GPU six-layer training check freezes
routed experts to fit optimizer state. The launcher prints the trained parameter set.

The prebuilt store is specific to the GPU and toolchain. Build extensions and warm the kernels for
the declaration on SM100. A fresh store also needs the runtime's first-use Triton kernels before
enabling prebuilt-only mode. The verifier reports missing keys by name.

```bash
export ISOEXEC_PREBUILT_DIR="$STORE"
python -m isoexec.ops.prebuilt build --dir "$STORE"
python -m isoexec.models.glm5_3_flash.prebuilt_sweep --deployment "$DEPLOY" --config "$CHECKPOINT" --dir "$STORE" --sweep
python -m isoexec.ops.prebuilt verify --dir "$STORE" --load
export ISOEXEC_PREBUILT_ONLY=1
python -m isoexec.models.glm5_3_flash.preflight --deployment "$DEPLOY" --checkpoint "$CHECKPOINT" --prebuilt "$STORE" --only
torchrun --standalone --nproc-per-node=4 -m isoexec.models.glm5_3_flash.preflight --deployment "$DEPLOY" --checkpoint "$CHECKPOINT" --ranks --skip prebuilt
python examples/run_glm53_flash_gsm8k.py --checkpoint "$CHECKPOINT" --data "$DATA" --deployment "$DEPLOY" --gpus 4
```

The launcher accepts SkyRL `key=value` overrides. In particular, adjust the optimizer offload destination,
batch sizes and training steps for the available memory and storage. For a cluster run, launch inside the
site's Ray cluster and use the site's NCCL interfaces. The four-card collective preflight checks the TP
and EP process groups before model weights are allocated.

## Verification and limits

The FP8 projection and MoE tests verify release-weight kernels separately. Package tests cover the schedule
identity, reduced-depth checkpoint mapping, shared graph pools, expert ownership, weight loading and sync.
Set `ISOEXEC_GLM53_SLICE` and `ISOEXEC_GLM53_XSLICE` to the four- and six-layer checkpoint directories
to enable the tests that require their contents. Whole-runtime GPU tests live under `tests/`.

The SkyRL log reports how many sampled token log probabilities differ between rollout and trainer at each
step. To audit weight updates, set `ISOEXEC_GLM53_OPERAND_DIGEST=1` and run
`python examples/check_glm53_operands.py RUN_LOG` on the collected worker output. For multi-rank logs,
disable Ray log deduplication and include every trainer and engine rank. The diagnostic hashes common
TP slices and expert IDs, so differing engine and trainer shard boundaries are comparable.

Gradient rounding can depend on batch or parallel placement. The engine retains separate buffers for model
state indexed by vLLM block IDs. The Flash prefix/piecewise deployments publish immutable recurrent state at cache boundaries. The hosted trainer supports TP and EP, and sequence parallelism on the BF16 checkpoint at EP > 1 (`trainer.sequence_parallel`). Under it the residual streams hold each TP rank's contiguous chunk of the packed rows. mHC and the norms run on the chunk, the attention and the dense MLP gather the normed rows as bytes, and their TP reduction keeps the rank's rows of the same fixed tree. The MoE's home rows are the chunk. Each rank's rows are therefore the bits of the replicated program, and only the gradients of the row-wise tensors (the mHC mixers and the norms) become per-chunk partials, which Megatron's finalize sums over TP. Context and pipeline parallelism and native selective recomputation fall outside this configuration.

[Full-model four-node instructions](../../../docs/glm53-flash-four-node-gsm8k.md) · [Kernel timings and numerical schedules](../../../docs/glm53-flash-regions.md)
