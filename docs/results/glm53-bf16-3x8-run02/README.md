# GLM-5.3-Flash BF16 GRPO on 3x8 B200, native and IsoExec with trainer sequence parallelism

Run group `glm53-bf16-3x8-run02`, recorded December 6, 2026. Both arms ran ten GSM8K GRPO updates on three nodes with eight B200 GPUs each, from the same IsoExec and SkyRL commits, runtime and declaration. This directory keeps the run chart `curves.png`, the comparison report `comparison.json`, the per-step tables `paper-table.md` and `paper-table.csv`, the justified configuration differences `config-differences.json`, and each arm's `inputs.json` and `cluster.json`. The raw per-arm records (coordinator logs, resolved configurations, `steps.jsonl`, EP-sum receipts, observed placement, prebuilt listings) and the first native run are kept at git tag `results/glm53-bf16-3x8-run02`. The report and tables here are the current report's output on those records.

## Pins

| | |
| --- | --- |
| IsoExec | `0a16e6202f98946d75807b408b38c934aa0734c6`, both arms |
| SkyRL | `b3f1dcfa1166a1a067dbd94a6b5ae967d053915a` (`zanderjiang/SkyRL` tag `results/glm53-bf16-3x8-run02`) |
| Checkpoint | `zai-org/GLM-5.3-Flash-BF16@f9fed3bb`, 130 files, 598.54 GiB, manifest verified |
| Runtime | CUDA 13.0.2 (nvcc 13.0.88), torch 2.14.0+cu130, vLLM 0.33.0, Megatron-Core 0.21.0+ed9c2c8c1, Megatron-Bridge 0.8.0, TransformerEngine 2.19.0, FlashInfer 0.7.2.post1, Triton 3.8.0, NCCL 2.30.7, transformers 5.22.0, Ray 2.57.0, CPython 3.12.13 |
| Hardware | 3 GKE A4 nodes with 8 B200 each, RoCE through the gIB NCCL plugin, driver 580.126.09, Adam state offloaded to local NVMe |

## Setup

- Both arms use the declaration `isoexec/models/glm5_3_flash/deploy/node3x8_gsm8k_bf16_sp.json`.
- The trainer runs TP4/DP6/EP24/ETP1 with sequence parallelism in both arms.
- Rollout uses three vLLM engines, each TP8/EP8 on one host, with GPU memory utilization 0.8, 128 sequences, a 4,096-token chunk budget, prefix caching, chunked prefill and FULL_AND_PIECEWISE CUDA graphs with capture sizes 1 to 256.
- GRPO uses the `dppo` loss with lr 1e-6, weight decay 0.01, grad clip 1.0, seed 42 and the entropy loss. Each of the ten updates has 96 prompts × 4 samples, prompts up to 512 tokens, responses up to 1,024 tokens and packed microbatches up to 1,536 tokens. Both arms run the old-logprob forward that the audit compares.
- The native arm is stock SkyRL, Megatron and vLLM with gradient accumulation fusion, MoE permute fusion, vLLM's default torch.compile, no deterministic mode and a frozen DSA indexer.

The arms follow the [four-node runbook](../../glm53-flash-bf16-four-node.md) with these launcher settings. Without shared storage each node writes its own `RUN_ROOT`, and the other nodes' arm directories are gathered into node 0 before the report.

```bash
export GLM53_DEPLOYMENT="$CODE/IsoExec/isoexec/models/glm5_3_flash/deploy/node3x8_gsm8k_bf16_sp.json"
export GLM53_TRAIN_PROMPTS=96 GLM53_ENGINE_UTIL=0.8 GLM53_STEPS=10 GLM53_NODE_LOCAL_RUN_ROOT=1
"$PY" examples/skyrl/report_glm53_flash_gsm8k.py "$RUN_ROOT" --require-profile bf16
```

## W&B runs

Project `zander-jiang/osdi-isoexec-glm53-flash-bf16-4x8` on `https://app.forge.coreweave.com`, group `glm53-bf16-3x8-run02`.

| Arm | Run id | Role |
| --- | --- | --- |
| native | [`xvhvwpv5`](https://app.forge.coreweave.com/zander-jiang/osdi-isoexec-glm53-flash-bf16-4x8/runs/xvhvwpv5) | Baseline of the comparison |
| isoexec | [`kefjulpq`](https://app.forge.coreweave.com/zander-jiang/osdi-isoexec-glm53-flash-bf16-4x8/runs/kefjulpq) | IsoExec arm |
| native, first run | [`qhq8o5ok`](https://app.forge.coreweave.com/zander-jiang/osdi-isoexec-glm53-flash-bf16-4x8/runs/qhq8o5ok) | Same native code path at IsoExec `e4887afe`, kept at the tag as run-to-run variance and not used for the ratios |

## Results

![](curves.png)

The first table compares the rollout and trainer FP32 log probabilities of every audited response token.

| Arm | Steps with 0 differing tokens | Differing / audited tokens per step |
| --- | --- | --- |
| isoexec | 10 / 10 | 0 / 73,912 to 0 / 98,647, max abs diff 0 |
| native | 0 / 10 | 82% to 87% of tokens, max abs diff up to 4.8 |

All 24 IsoExec trainer ranks resolved the per-step EP sum, and both arms' observed placement matches the declaration.

The second table gives the means over steps 2 to 10 from `paper_means` in `comparison.json`. Step 1 includes warm-up.

| | native | isoexec | isoexec / native |
| --- | ---: | ---: | ---: |
| Step | 273.7 | 267.5 | 0.977 |
| Generate | 13.9 | 16.4 | 1.177 |
| Old-logprob forward | 13.7 | 10.7 | 0.78 |
| Forward/backward | 39.4 | 25.4 | 0.64 |
| Optimizer step (NVMe offload) | 169.3 | 191.8 | 1.13 |
| Policy train (forward/backward and optimizer) | 208.8 | 217.2 | 1.040 |
| Weight sync | 35.4 | 21.1 | 0.60 |
| Step excluding optimizer | 104.4 | 75.7 | 0.725 |
| Generated response tokens | 88,891 | 91,388 | 1.03 |
| Generation tokens/s | 6,422 | 5,619 | 0.875 |
| Policy-train tokens/s | 582 | 572 | 0.98 |

`comparison.json` reports a valid measurement with the same comparison inputs and every configuration difference justified. It is not accepted because the generation ratio of 1.177 exceeds the 1.10 gate, while the step and policy-train ratios are below it. The optimizer step streams Adam state from local NVMe and varies run to run. The first native run spent 207.6 s per step on it against 169.3 s in the baseline, so the step-excluding-optimizer and per-phase ratios are the more robust comparison.
