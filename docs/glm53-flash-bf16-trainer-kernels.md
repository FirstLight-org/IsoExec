# GLM-5.3-Flash BF16 training kernels

The public four-node recipe uses the 45-layer official BF16 text checkpoint, hidden width 4096, four residual streams and vocabulary 154,880. Its large-batch GSM8K profile permits up to 1,536 tokens per microbatch. Both trainers use TP4, DP8, EP32 and ETP1. The native trainer enables sequence parallelism and deterministic mode and disables gradient accumulation fusion. IsoExec keeps replicated TP token rows. Local operand shapes can therefore differ at the same global token count. The launch wrapper enables FP32 DDP reduction and separate sampled-token scoring. [Production launcher](../examples/skyrl/run_glm53_flash_4x8.sh) and [model overrides](../examples/run_glm53_flash_gsm8k.py)

| Training boundary | Stock Megatron / SkyRL | IsoExec | Gradients and placement |
| --- | --- | --- | --- |
| Embedding, including repeated IDs | Megatron `VocabParallelEmbedding.forward` selects indexed weight lookup in deterministic mode. It masks rows outside the local vocabulary range and reduce-scatters embeddings in the sequence-parallel recipe. `HyperConnectionModule.input_expand` replicates each row into four streams. | `GlmEmbed` holds the full table. `layers.embed` gathers token rows and expands the four streams. The integrated training operator stably sorts IDs, assigns one writer per ID and hidden tile, then folds occurrences in packed order in FP32. A dense BF16 gradient is returned with zero rows for untouched tokens. | Full table is [154880,4096], versus native [38720,4096] per TP4 rank. An empty microbatch returns a zero gradient. The benchmark exercises repeated IDs across all vocabulary shards. |
| Final four-stream mean | Megatron `HyperConnectionModule.output_contract` calls `mean(dim=2)` on [T,1,4,4096]. | `layers.hyperhead` adds stream 0 through 3 in FP32, divides by 4 and rounds once. The integrated operator reuses the archived CUDA forward and backward, with one element owner and vectorized loads. | There is one activation gradient per stream, BF16(dY/4). This mean has no trainable weight. The directly divided gradient retains the sign of a negative zero. |
| Learned mHC mapping and mix, twice per layer | SkyRL `RMSNormInputHyperConnectionModule` registers the released BF16 mapping in FP32, then computes its projection and RMS factor. Megatron supplies the mixing weights, Sinkhorn and residual sum. Its mapping parameters remain FP32 after optimizer updates. | SM100 `mhc_split` / `mhc_merge` use checkpoint BF16 mapping weights and FP32 base/scale. The split adjoint differentiates the mapped projection, RMS normalization and 20 Sinkhorn iterations. | Read dX, dFn for [24,16384], dBase for [24] and dScale for [3]. Native stores the three scales as separate parameters. The microbenchmark connects split and merge through the collapsed row, so the middle has an identity derivative and the three branches receive gradients. |
| Final RMSNorm | The stock GLM layer specification selects Megatron `TENorm`, which binds Transformer Engine RMSNorm for this configuration. | `layers.rms` calls the fixed SM100 RMSNorm with a unit weight then scales the BF16-normalized output by the released BF16 weight. | Compare dX and the full 4,096-element dW with the analytic RMS derivatives. The repeated hidden-width layer norms use the same IsoExec primitive. Native dense pre-MLP normalization can be fused into the first projection. |
| LM head | Megatron `ColumnParallelLinear` holds [V/TP,H], gathers sequence-parallel inputs, performs the local projection and combines dX with sequence-parallel reduce-scatter. The recipe disables fused wgrad accumulation. | Placed `isoexec.nn.LMHead` holds the same vocabulary slice, binds the SM100 BF16 GEMM and uses its TP input-copy adjoint to combine vocabulary-shard dX partials. The host widens the logits to FP32. | Both dX and dW are computed. At TP4 each rank produces 38,720 logits per token. The benchmark checks selected logits, two complete local dX columns after a separate FP64 vocabulary sum, and three dW rows against FP64 products. |
| Sampled logprob | SkyRL `DistributedLogprob` normalizes with native MAX and SUM over vocabulary shards, gathers the target, and sums the selected value. Backward uses saved probabilities and adds the selected cotangent. | The SM100 sampled op gathers per-leaf FP32 maxima and sums, transports the one owner's selected logit, merges the declared leaves and computes the local logit gradient from saved log-sum-exp. | Each rank keeps [T,38720] dlogits. The benchmark compares selected and other entries against an independent FP64 distributed softmax. It times the unchunked scoring kernel. SkyRL also performs target shifting, padding-mask restoration, PPO and entropy in the full step. |
| Expert and optimizer communication | Megatron `MoEAlltoAllTokenDispatcher` permutes, exchanges token rows and probabilities across EP, evaluates owned experts, performs the return exchange and unpermutes. Its DDP/AdamW path handles the configured parameter replicas and optimizer state. | BF16 expert forward and reverse travel through the model's actual EP group. The owner computes the nine locally held experts. Only the home rank folds the top-8 expert contributions. The ordered gradient sum handles the router and shared expert exactly once per EP group. | TP4 is host-local and EP32 spans four nodes. Physical topology, per-role byte widths, Gloo timings and the production NCCL command are in the [communication ledger](glm53-flash-bf16-communications.md). |

The native implementations above were identified against SkyRL `2a736b05d00627d31abec33c288bd5f68bbb32f2`, Megatron-Core `0.21.0+ed9c2c8c1` and Transformer Engine `2.19.0`. The host check resolved the pinned providers and instantiated matching TP1, TP2 and TP4 training configurations. The fused training candidates compiled to SM100a SASS with CUDA 13.2. Their CPU oracles cover empty, repeated and cancellation-sensitive embedding rows, irregular hidden widths, and the stream gradient at negative zero. GPU boundary timings and full-model training require allocation. [SkyRL GLM source](https://github.com/zanderjiang/SkyRL/tree/2a736b05d00627d31abec33c288bd5f68bbb32f2/skyrl/backends/skyrl_train/patches/megatron) and [SkyRL scoring source](https://github.com/zanderjiang/SkyRL/blob/2a736b05d00627d31abec33c288bd5f68bbb32f2/skyrl/backends/skyrl_train/distributed/megatron/model_utils.py)

## Full decoder operator coverage

The released text configuration specifies 34 KDA layers with 64 heads of dimension 128 and a four-tap convolution, plus 11 pooled sparse attention layers with pool size 4 and top-k 2048. The MLP partition is 3 dense layers and 42 sparse layers. Each sparse MLP routes top-8 across 288 experts and evaluates one shared expert. The two partitions overlap along the same 45 decoder layers. Vision and MTP are outside the text actor recipe. [Model geometry](../isoexec/models/glm5_3_flash/config.py) and [hosted model](../isoexec/models/glm5_3_flash/runtime.py)

| Scope | Sites in one policy forward | Which backward evidence to collect |
| --- | --- | --- |
| Embedding, residual streams and decoder normalization | One embedding expansion, 90 learned mHC split/merge pairs, 90 decoder-input norms and one final stream mean and norm. Each learned mHC boundary has a BF16 checkpoint mapping and FP32 bias and scale. | Repeated token dW, dStreams, dFn, dBase, dScale and RMS dX/dW on loaded parameters. Repeat with actual TP rank membership. |
| KDA | 34 Q/K/V, F and B, and G projections, causal convolution, normalized Q/K, gated delta recurrence, gated output norm and row-parallel output projections. Packed training resets recurrence and convolution on request boundaries. | Parameter and input gradients through projection, taps, recurrence and output projections. Check ragged cumulative lengths and lengths crossing recurrent chunk boundaries under TP4. |
| Pooled sparse attention | 11 Q-A/Q-B and KV-A projection and normalization sites, token indexer projections, key/gate pooling, causal selection, latent sparse attention, and TP output projection. | Compare token-list membership separately from differentiable outputs. Check latent, head, projector, norm and gate gradients, explicit missing gradients for discrete selection, and the released trainability of indexer parameters. Include multi-request ragged boundaries and long enough contexts to trigger top-k. |
| Dense feed-forward | 3 gate/up projections, SwiGLU with the checkpoint limit, and the row-parallel down projection. | Check dInput, dGate, dUp and dDown at deployed TP; isolate their collectives and clipped activation cases. |
| Routed and shared feed-forward | 42 sigmoid routers with correction bias and normalized selected weights, EP dispatch, per-expert gate/up, clipped SwiGLU and down, shared expert, reverse exchange, home combination and backward transport. | Route probabilities, masks, dInput, dRouter and named held/shared expert dW; include uneven or empty routes, hot experts, remote-only ranks and actual cross-host EP32. |
| Output, objective and systems | One vocabulary head, TP sampled logprob and entropy on action positions; loss masking, ratio/clipping, GRPO policy loss, grad reductions/clipping, AdamW, trainer-to-engine sync and rollout refresh each step according to the recipe. | Record action logprobs, reward/advantages, actor loss, gradients, update/refresh digests, tokens, useful step times and physical membership on both arms. |

The shared-boundary benchmark times embedding, stream mean, learned mixing, final RMS, LM head and sampled-logprob gradient pairs. Attention and FFN have dedicated local harnesses. A complete 32-rank actor backward, optimizer, and the subsequent rollout require the four-node SkyRL run. A local operator check by itself cannot establish multi-host end-to-end parity. [Training layer implementation](../isoexec/models/glm5_3_flash/layers.py), [sparse attention](../isoexec/models/glm5_3_flash/attention.py) and [communication ledger](glm53-flash-bf16-communications.md)

## Measuring single and dual B200

Use the pinned checkout and runtime from the production runbook. Set `GPUS=1` or `GPUS=2` on the allocated host. Run each provider in a fresh torchrun process so its placement and kernel registrations are isolated. The smoke covers one full training forward and backward at each shared boundary before the production-shaped matrix. Preserve both JSON files per arm.

```bash
cd "$CODE/IsoExec"
export CUDA_DEVICE_MAX_CONNECTIONS=1
for arm in native isoexec; do
  "$RUNTIME/venv/bin/torchrun" --standalone --nproc-per-node="$GPUS" \
    scripts/bench_glm_flash_bf16_trainer_common.py --arm "$arm" --checkpoint "$BF16_MODEL" \
    --rows 8 --rounds 1 --output "$RUN_ROOT/bf16-trainer-common-${arm}-tp${GPUS}-smoke.json"
done
for arm in native isoexec; do
  "$RUNTIME/venv/bin/torchrun" --standalone --nproc-per-node="$GPUS" \
    scripts/bench_glm_flash_bf16_trainer_common.py --arm "$arm" --checkpoint "$BF16_MODEL" \
    --rows 32 128 512 1536 --rounds 5 --output "$RUN_ROOT/bf16-trainer-common-${arm}-tp${GPUS}.json"
done
```

TP1 and TP2 each completed an eight-token forward and backward for all six boundaries in both providers. The larger TP1 runs exercise 32, 128, 512 and 1,536 tokens per input. Each JSONL record includes the physical card set, commit, reference errors and individual forward and backward times. Checks against a floating-point equation have a numerical tolerance. Exact schedule tests at other call boundaries are identified separately. The following synchronized M128 medians come from separate provider processes on the shared host. The mHC measurements here use the earlier fixed 32-slice implementation. [B200 trainer measurements](glm53-flash-bf16-trainer-ops.jsonl)

| Boundary at TP1, M128 | IsoExec forward / backward, µs | Native forward / backward, µs |
| --- | ---: | ---: |
| Embedding with duplicate IDs | 71.8 / 477.8 | 80.6 / 582.4 |
| Four-stream mean | 36.0 / 316.2 | 52.2 / 140.1 |
| Learned mHC split and merge | 228.7 / 605.3 | 1468.6 / 2403.8 |
| Final RMSNorm | 135.4 / 211.5 | 285.1 / 288.8 |
| Vocabulary projection | 356.2 / 646.2 | 438.2 / 631.7 |

Each row uses release weights where the boundary owns parameters and seeded BF16 activations and cotangents. The harness records host/UUID membership, weight-index and config hashes, input gradient shapes, reference error, wall time for each synchronized forward and full backward, and the maximum rank latency in each round. Setup, checkpoint I/O, validation, DP accumulation, optimizer updates and weight refresh run outside those timed spans. The reciprocal times for a complete GRPO update come from the five-step SkyRL run. [Trainer benchmark](../scripts/bench_glm_flash_bf16_trainer_common.py) and [four-node handoff](glm53-flash-bf16-four-node.md)

## Native and IsoExec common training boundaries

The paired trainer receipts cover all six sites at TP1 with 8, 32, 128, 512 and 1,536 packed tokens and at TP2 with 8 tokens. The M128 table gives isolated forward and backward medians in microseconds. Each arm used its registered provider. An optimizer update, accumulated data-parallel gradients and the full model forward/backward are outside this measurement. [All 72 per-site receipts with source SHA, rank count, operand shapes, reference errors and per-round samples](glm53-flash-bf16-trainer-ops.jsonl)

| M128, TP1 | Native forward | IsoExec forward | Native backward | IsoExec backward |
| --- | ---: | ---: | ---: | ---: |
| Embedding and stream expansion | 80.62 | 71.84 | 582.44 | 477.82 |
| Stream collapse | 52.17 | 36.02 | 140.08 | 316.18 |
| mHC pre-split | 1468.58 | 228.67 | 2403.84 | 605.30 |
| RMSNorm | 285.08 | 135.40 | 288.84 | 211.49 |
| Vocabulary projection | 438.20 | 356.24 | 631.65 | 646.17 |
| Sampled log probability | 346.18 | 117.29 | 855.35 | 274.49 |

The individual measurements include their source revisions. The latest policy-correct mHC inference optimizations have a separate forward-only receipt and were not applied retroactively to these training times. [Policy-derived mHC serving measurements](glm53-flash-bf16-mhc-policy.md)

## Trainer mHC with the concurrent policy-derived forward

The current-version control ran both implementations at TP1 on the same B200 after an independent synchronized smoke, using the official H4096 layer-zero weights, four residual streams and target batch 128. The isolated training site performs the split and merge with an identity operation between them. Every shape checked the output, input gradient and all three weight gradients against the common high-precision reference. The timer measures the trainer's ordinary forward/autograd calls. Serving CUDA-graph replay measures a different path. [Raw samples, source revisions, device ID and per-tensor errors](glm53-flash-bf16-mhc-trainer-current.jsonl)

| Packed tokens | Native forward µs | IsoExec forward µs | Native backward µs | IsoExec backward µs | IsoExec / native paired F+B |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 947.38 | 310.89 | 2,478.60 | 734.15 | 0.311× |
| 128 | 1,112.98 | 245.31 | 2,703.68 | 310.73 | 0.147× |
| 512 | 1,074.97 | 248.59 | 2,669.61 | 310.22 | 0.145× |
| 1,536 | 1,263.25 | 256.68 | 2,667.30 | 327.29 | 0.149× |

The ratio uses the median of each arm’s five paired forward-plus-backward samples. The native path is the pinned SkyRL Megatron mHC module. This measurement excludes optimizer and communication and does not predict a whole-actor speed ratio.
