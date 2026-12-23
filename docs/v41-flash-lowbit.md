# DeepSeek-V4.1-Flash low-bit recipe

The recipe `sm100_lowbit_native` runs DeepSeek-V4.1-Flash on the release's FP8 and FP4 weights (E4M3 in 32x32
blocks, E2M1 in 1x32 blocks, UE8M0 scales) for rollout and training. A checkpoint selects it with a root
`isoexec_recipe` key in `config.json` (`config.recipe_of`); without the key IsoExec runs the BF16 recipe
`sm100_bf16_actor`. Both recipes share the CED definition, the placements and the prefill program `bounded_replay`.
They differ in the forward program (`config.PROGRAMS`), which engine and trainer compare through `program_identity()`.

## Precision rule

IsoExec uses the storage formats, quantization points, scale rules and rounding points of vLLM 0.33's default SM100
backend for the release checkpoint, and differs from it only in the reduction schedule, which is IsoExec's (Policy
7.4). Keeping more precision than native counts as a difference. The contract is native's program at TP 1 and EP 1:
native's per-rank BF16 partial sums at TP > 1 and its call-dependent key order in prefill and decode belong to the
schedule, and IsoExec replaces them.

Every quantization block lies inside one token, and inside one head where heads exist. No site uses a batch-wide
scale, so each quantizer is a pure function of its block and keeps batch, TP, EP and prefill/decode invariance.

## Precision points

Rows number the sites in forward order; N names the change IsoExec made to reach native's point. The CPU
statement of every quantizer is `isoexec/ops/quant/deepseek_v41_native/reference.py`; each kernel family has its own
CPU reference.

| Rows | N | Site | Native precision, which IsoExec runs | IsoExec |
| --- | --- | --- | --- | --- |
| 2 | N1 | mHC mix GEMM | `fn` (FP32) read as TF32, RN-even; BF16 `x` exact; FP32 accumulation | `residual/deepseek_mhc_sm100` feeds TF32 `fn` as two exact BF16 pieces |
| 6, 9 | N2 | activation quantization before every MXFP8 GEMM (`q_fi`) | FlashInfer `mxfp8_quantize`: E4M3 codes, UE8M0 scale per 1x32 = exponent of `fl(amax * fl(1/448))` rounded up, no amax floor; `q_norm` output rounded to BF16 first | `quant/deepseek_v41_native`, fused into the producing row kernels |
| 7, 8, 10, 11, 24, 34, 36, 39 | N3, N8 | dense projections (`fused_wqa_wkv`, `wq_b`, indexer `wq_b`, `wo_b`, shared expert, Engram `wkv`) | E4M3 x E4M3, 1x32 activation and 32x32 weight UE8M0 scales, FP32 accumulation, BF16 once | `mm/deepseek_fp8_sm100` on the vendored DeepGEMM `sm100_fp8_fp4_gemm_1d1d` with IsoExec's segment tree; `wo_b` reads the exact BF16 decode of its MXFP8 input in the BF16 recipe's leaf tree |
| 13-15 | N4 | compressor | the `[wkv, wgate]` GEMM root stays FP32 into the RMSNorm and the ratio-2 softmax pool; the latent rounds to BF16 once | `attention/deepseek_v41_cache_sm100` with an FP32 root and pool |
| 16 | N5 | compressed KV record | NVFP4, 288 bytes: E2M1 codes, E4M3 scale per 16 dims `s = e4m3_rn(clamp(fl(amax * fl(1/6)), 2^-9, 448))`, no global scale; RoPE dims FP32 | the cache writer's `nvfp4_ds_mla` record; the window KV keeps the FP8 528-byte record |
| 22a-22i | N6 | sparse attention | BF16 Q after FP32 RoPE (FMA form); exact KV decode; dual-rail QK in FP32; P in BF16 against a lazily updated running max (threshold 6.0 per 64-key block); FP32 O; inverse RoPE in FP32 on unnormalized O; FP8 per 32 dims with the softmax normalization in the scale (amax floor 1e-4, IEEE divide by 448); O never rounds to BF16 | `attention/sparse_sm100` dual-rail leaf, `LOWBIT` template (`sm100_sparse_dualrail_lowbit_v1`); keys ordered [window ; compressed] in prefill, decode and the trainer |
| 23 | N7 | `wo_a` | DeepGEMM `fp8_einsum` recipe (1, 1, 32) on the FP8 attention output, FP32 accumulation, BF16, then the `QuantizeToFP8` epilogue (exponent floor 2^-22) as `wo_b`'s MXFP8 input | the vendored `fp8_einsum` with that epilogue |
| 26 | N9 | router weights | `w_k = s_k * fl(1.5 / sum)` over the six selected scores, `div.full.f32`, no epsilon | `router_sm100` with `ROUTER_RENORM`; the sum is the Policy 7.4 rule 2 chain in ascending expert id from +0 |
| 27-33 | N10 | routed experts | `q_fi` on the BF16 row; FC1 E4M3 x E2M1 in FP32, unrounded; clamped SwiGLU in FP32, unweighted; FC2 input by `q_fi`'s rule on the FP32 values; FC2 to BF16 per (token, expert); routing weight applied in the finalize, an FP32 FMA chain over the six BF16 rows, rounded once | the vendored `sm100_fp8_fp4_mega_moe` (`kRoutedActNative`) via `moe/deepseek_v41_sm100/mega_lowbit.py`; the finalize chain runs in ascending expert id |
| 34-36 | N11 | shared expert | the dense MXFP8 chain; its SwiGLU rounds to BF16 twice | the MegaMoE shared slot with native's casts |
| 37 | N12 | MoE output | `bf16(bf16(routed) + bf16(shared))` | the combine rounds the routed sum, then adds the shared output |
| 42 | N13 | head | BF16 logits; the sampler takes FP32 log-probabilities of them | the head GEMM under Policy 7.4, rounded once to BF16 (`LMHead(logits_dtype="bf16")`) |

All other sites (embedding, mHC coefficients and post, norms, window KV record, indexer key, query and logits, top-k,
router logits, Engram tables and gate, final collapse) already match native in the BF16 recipe.

## Training

The trainer's forward is the engine's program on the same codes. The backward is straight-through at every quantizer
and BF16 rounding, on the exact decode of the codes the forward read, with the BF16 recipe's backward kernels
(`moe/deepseek_v41_sm100/lowbit_training.py`, `attention/deepseek_v41_cache_sm100` `_LowbitOutFn`). The optimizer
updates BF16 masters; after each step a layer requantizes its moved masters by native SkyRL's export rule
(megatron-bridge's 32x32 FP8 and 1x32 MXFP4 quantizers, restated in `quant/deepseek_v41_native/requant.py`), so an
untouched weight keeps the release's bytes. The trainer decodes codes per call and keeps no derived copy.
Expert-parallel gradients are summed once per step in a fixed order (`ep_step_sum`).

## Weight sync

The stream carries the forward-program identity, then every engine parameter in checkpoint layout with FP8 and E8M0
dtypes kept, and refuses stale masters before yielding anything. The engine writes the bytes in place at fixed
addresses (routed experts at their packed MegaMoE rows, `mega_lowbit.RoutedSlot`) and never quantizes.
`finish_weight_update` re-derives the shared expert's packed operands, the dense FP8 providers and the EP workspaces,
and refuses to finish if any derived weight is stale. An in-place update equals a fresh load of the same bytes.

## Deployments

Declared in `isoexec/models/deepseek_v4_1_flash/deploy/`. `deployment.admit` refuses a declaration the comparison
does not run; given the checkpoint's `config.json` it also admits both placements and checks the recipe. All files
declare the low-bit recipe and name one program digest.

| File | Shape | Responses / token budget / trainer rows |
| --- | --- | --- |
| `node3x8_gsm8k_lowbit.json` | 3 nodes, engines TP8/EP8, trainer TP4/DP6/EP24 with SP | 1,024 / 1,536 / 1,728 |
| `node3x8_gsm8k_lowbit_reduced.json` | as above, no recomputation, packed microbatches | 512 / 1,024 / 1,216 |
| `node3x8_gsm8k_lowbit_reduced_fallback.json` | as above | 384 / 768 / 960 |
| `node4x8_gsm8k_lowbit.json` | 4 nodes, trainer TP4/DP8/EP32 | 1,024 / 1,536 / 1,680 |
| `node1x4_gsm8k_lowbit.json` | 1 node of 4 GPUs, two TP2/EP2 engines, trainer TP4/EP4 | the recipe's |

The full 3x8 workload does not fit IsoExec's activations at trainer TP4 without recomputation. The reduced
declarations keep the placement and program, label the workload deviation, and turn recomputation off in both arms.
The reported 3x8 run uses the fallback.

## Reproducing the 3x8 comparison

`examples/skyrl/run_v41_flash.sh native|isoexec [--validate-only] [--rehearsal] [--wandb]` runs one arm from the Ray
head with the declaration in `V41_DEPLOYMENT`. The launcher records each arm's inputs and cluster and refuses
mismatched pins, checkpoints, nodes or settings (`examples/skyrl/v41_flash_run_record.py`). Every process loads the
probe in `examples/skyrl/v41_flash_gate/probe`, and the live gate (`v41_flash_gate/gate.py`) ends an arm that runs
anything but its launch.

Set the node environment, fetch and pin both sources and install the runtime as in steps 1 to 3 of the
[GLM-5.3-Flash runbook](glm53-flash-bf16-four-node.md), with this comparison's paths. The V4.1 launcher takes two more
variables, both absolute paths: the checkpoint, and the SkyRL checkout, which it puts on `PYTHONPATH` itself and
without which it does not start, `--validate-only` included.

```bash
export CKPT=/shared/models/DeepSeek-V4.1-Flash-lowbit   # the checkpoint directory of step 1 below
export SKYRL_SRC="$CODE/SkyRL"                          # the checkout at PINNED_SKYRL_COMMIT
```

1. Stage a checkpoint directory that links every release file and carries a `config.json` with
   `"isoexec_recipe": "sm100_lowbit_native"`, then hash it with
   `v41_flash_run_record.py checkpoint-manifest $CKPT --output $CHECKPOINT_MANIFEST`.
2. Build the prebuilt store under the cluster's `CUDA_HOME` (CUDA 13.0 or 13.2) at the pinned commit. On node 0 run
   `python -m isoexec.ops.prebuilt build --only <labels>` with `deployment.PREBUILT_LABELS`, then
   `prebuilt_sweep --config $CKPT/config.json <args> --sweep` with the arguments
   `python -m isoexec.models.deepseek_v4_1_flash.deployment sweep-args $DEP` prints. Copy the store to every node and
   there run `prebuilt verify` and the sweep's `--replay` with `ISOEXEC_PREBUILT_ONLY=1`.
3. Validate both arms on the CPU with `--validate-only`. With packed microbatches (the reduced declarations) the native
   arm also checks here that the SkyRL checkout runs V4.1 attention on them, as it does before a real launch: its
   history must include the packed-attention change on
   [FirstLight-org/SkyRL's `main` branch](https://github.com/FirstLight-org/SkyRL/tree/main)
   or one of the earlier revisions listed in `NATIVE_THD_SKYRL`. Use a full clone for the ancestry check.
4. Rehearse both arms with `--rehearsal`. The IsoExec rehearsal runs with `ISOEXEC_DG_JIT_SEAL=serve,train`, so a
   kernel missing from the store fails by name; the native rehearsal fills FlashInfer's autotune cache under
   `XDG_CACHE_HOME` for the timed native arm.
5. Run the timed IsoExec arm, then the native arm, each on its own Ray cluster.
6. Compare with `python examples/skyrl/v41_flash_gate/config_diff.py $RUN_ROOT --arms native,isoexec` and
   `python examples/skyrl/report_v41_flash_gsm8k.py $RUN_ROOT --csv paper-table.csv --markdown paper-table.md`. The
   report accepts the comparison only if both gates and the diff pass, IsoExec has zero differing log-probability
   tokens at every step, and the step, generation and policy-training ratios meet their targets.

Both arms use the pinned IsoExec and SkyRL checkouts. The native arm uses SkyRL with Megatron-Bridge and
vLLM's own V4.1 model. The pinned SkyRL integration adds V4.1 level-2 sleep fixes, trainer TP over V4.1
attention heads and packed microbatches.
`V41_NATIVE_PRECISION` selects its trainer precision: `bf16` or `fake_quant` at the engine's quantization points.

The launcher logs to the console and to the local run directory by default. To enable W&B, add
`--wandb` and provide `WANDB_API_KEY`, `WANDB_ENTITY` and `WANDB_PROJECT` as shown in the
[README](../README.md#optional-weights--biases-logging).

Results of the reported run: `docs/results/v41-lowbit-3x8-reduced-run06/`.
