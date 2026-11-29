# GLM checkpoint FP8 projection

The GLM-5.3-Flash checkpoint stores E4M3 codes and one FP32 multiplier per 128 × 128 weight block. This package
executes its projections on SM100 with the reducer `mxchain32.e4m3_e4m3.ue8m0`: power-of-two (UE8M0) block scales
and one chain of block-scaled tensor-core steps per policy segment.

- `ue8m0.py`: the kernel path. Weights are requantized once at load to power-of-two block scales (`requantize`, the
  bytes native vLLM computes for DeepGEMM on SM100), activations are quantized per row per 128 channels with
  power-of-two scales (`quantize`), and a policy segment is one chain of block-scaled tensor-core steps in a
  tensor-memory accumulator (the vendored DeepGEMM SM100 FP8 kernel with the IsoExec segment tree, see
  `_vendor/deep_gemm/PROVENANCE.md`). Segments merge by the adjacent-pair FP32 tree, lower K on the left. A K shard
  returns its FP32 root; the caller gathers the shards in K order and merges them with `merge_partials`
  (`tp_merge` across a TP group). The complete projection can round to BF16 at the root. The module docstring states
  every step.
- `reference_ue8m0.py`: every step without a tensor core (binary64 with explicit rounding).
- `deployment.py`: the deployment declaration (8 x 8 B200, EP <= 64, `d_max`) and the schedule of every projection,
  derived from the schedule policy (`isoexec/ops/schedule_policy.py`).

Interface (stable): `ue8m0.requantize(w, s) -> Ue8m0Weight`, `ue8m0.quantize(x, rows=None)`,
`ue8m0.project(x, weight, schedule=, tp_degree=1, dtype=)`, `ue8m0.project_codes(a, sa, weight, schedule=, ...)`,
`Ue8m0Weight.k_shard(rank, degree)`, `ops.merge_partials`, `deployment.projection_schedule(deployment, name, n, k,
d_max=None)`, `deployment.PRODUCTION`, `ue8m0.tp_merge(local_root, group)` (complete the tree across K shards).

Training (master weights): the trainer holds BF16 / FP32 masters; `ue8m0.requantize_master(master)` is the single
function that derives the forward's FP8 operands from them (trainer after an optimizer step, engine after a weight
sync: equal masters give equal bytes, so the trainer's forward bits are the engine's).
`ue8m0.project_train(x, master, weight, schedule=...)` is `project` with autograd; `ue8m0.project_backward(dy, weight,
x)` returns `dX = dY @ Wq` and `dW = dY^T @ Xq` on the forward's dequantized BF16 operands (straight through the
quantizers, `dY` rounded once to BF16, FP32 accumulation on `mm_sm100/general`). `dX` rows are batch-invariant; `dW`
reduces over the batch in row order. The MoE has the same contract in `moe/glm_checkpoint_sm100`:
`PackedExperts.from_masters`, `ue8m0.expert_rows_backward`, `ep.ep_moe_train` (gradients of x, the router, and the
routed + shared experts' `gate_up` / `down` masters; EP through `ep_fixed_order`).

## Checks

    pytest isoexec/ops/mm/glm_fp8_sm100/tests isoexec/ops/moe/glm_checkpoint_sm100/tests

`tests/test_ue8m0_reference_cpu.py` gates the reference against a rational statement of the same arithmetic and the
deployment's schedules (no GPU); the `_gpu` tests compare the kernel with the reference on one B200.

On released weights (the four-layer GLM-5.3-Flash FP8 slice):

    python examples/glm53_fp8_inputs.py CHECKPOINT --geometries GEOMETRIES --epilogues EPILOGUES
    torchrun --standalone --nproc-per-node=4 examples/check_glm53_fp8_ue8m0.py CHECKPOINT GEOMETRIES OUTPUT_DIR --d-max 1,4,8 --all-weights
    torchrun --standalone --nproc-per-node=4 examples/check_glm53_fp8_moe_ue8m0.py CHECKPOINT EPILOGUES OUT
    torchrun --standalone --nproc-per-node=8 examples/check_glm53_fp8_ep.py CHECKPOINT OUT

The first writes the two input files of the checks from the checkpoint (shapes from the safetensors headers, the
expert-combine shape from `config.json`; no GPU). The second compares the kernel with the reference on every output, the same rows at batch 1, 64 and inside a
1024-row batch, the BF16 root, K shards on distinct GPUs against one card, and a captured CUDA graph replayed with
every released FP8 weight. The third checks the MoE (all 288 experts routed, batch composition, token tiles, CUDA
graph replay, EP over NCCL and multiplexed on one card, the training hook). The fourth checks EP over NCCL against
EP = 1 at any group size, also across hosts. Each script's docstring states its inputs.
`examples/prebuild_glm53_fp8.py` records and verifies the prebuilt keys of the deployment.
