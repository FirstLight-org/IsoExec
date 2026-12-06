# GLM-5.3-Flash BF16 GRPO on 3x8 B200: native vs IsoExec (SP), 10 updates

Run group `glm53-bf16-3x8-run02`, recorded December 6, 2026. This directory holds the per-arm records (the
launcher's `inputs.json`, `cluster.json`, `resolved-config.json`, `steps.jsonl`, `coordinator.log`, `rc.txt`,
EP-sum `receipts/`, observed placement `actual-ranks.json`), the comparison report, and the validated config
differences. It is the reference for the paper's evaluation section.

## W&B runs

Project `zander-jiang/osdi-isoexec-glm53-flash-bf16-4x8` on `https://app.forge.coreweave.com` (group `glm53-bf16-3x8-run02`):

| Arm | Run id | Role |
| --- | --- | --- |
| native (rerun) | [`xvhvwpv5`](https://app.forge.coreweave.com/zander-jiang/osdi-isoexec-glm53-flash-bf16-4x8/runs/xvhvwpv5) | **Baseline of the comparison** (`native/`). Same IsoExec commit and declaration as the IsoExec arm. |
| isoexec | [`kefjulpq`](https://app.forge.coreweave.com/zander-jiang/osdi-isoexec-glm53-flash-bf16-4x8/runs/kefjulpq) | IsoExec arm (`isoexec/`), trainer sequence parallelism on. |
| native (first run) | [`qhq8o5ok`](https://app.forge.coreweave.com/zander-jiang/osdi-isoexec-glm53-flash-bf16-4x8/runs/qhq8o5ok) | Same settings, earlier IsoExec commit (`native-r1/`). Kept as run-to-run variance evidence; not used for the ratios. |

Earlier 5-update pair on another site (CUDA 13.2, before the fair-baseline changes and before trainer SP), for context only:
native `u1zf2rqb`, isoexec `top5mbnv`.

## Setup

- Hardware: 3 GKE A4 nodes x 8 B200 (`ray-worker-0/1/3`), RoCE fabric through the gIB NCCL plugin, driver 580.126.09.
  Each node has local NVMe: 32 local SSDs in RAID0, 12 TiB. The optimizer state is offloaded there.
- Software: CUDA 13.0.2 (nvcc 13.0.88), torch 2.14.0+cu130, vLLM 0.33.0, Megatron-Core 0.21.0+ed9c2c8c1,
  Megatron-Bridge 0.8.0, TransformerEngine 2.19.0, FlashInfer 0.7.2.post1, Triton 3.8.0, NCCL 2.30.7,
  transformers 5.22.0, Ray 2.57.0, CPython 3.12.13. Both arms use one runtime, and every recorded package is
  identical between the arms (`*/inputs.json`).
- Code: IsoExec `0a16e6202f98946d75807b408b38c934aa0734c6` (`glm5.3-trainer-sp`, which includes `glm5.3-3node-site`)
  for both `native/` and `isoexec/`. SkyRL `b3f1dcfa1166a1a067dbd94a6b5ae967d053915a` (`zanderjiang/SkyRL` `fl-integration`).
  `native-r1/` ran at `e4887afe`. That commit is the same launcher and native code path; it lacks only the IsoExec SP commits.
- Checkpoint: `zai-org/GLM-5.3-Flash-BF16@f9fed3bb`, manifest verified, 130 files, 598.54 GiB. Data: SkyRL GSM8K
  parquet; the hashes are in `inputs.json`.

### Workload and parallelism (identical in both arms)

- Declaration `isoexec/models/glm5_3_flash/deploy/node3x8_gsm8k_bf16_sp.json`.
- Trainer: TP4 / DP6 / EP24 / ETP1, PP1, CP1, **sequence parallelism on in both arms**.
- Rollout: 3 vLLM engines, each TP8/EP8 on one host. GPU memory utilization 0.8, max_num_seqs 128,
  max_num_batched_tokens 4096, prefix caching, chunked prefill, FULL_AND_PIECEWISE CUDA graphs with capture sizes 1-256.
- GRPO with the `dppo` loss: lr 1e-6, Adam betas (0.9, 0.999), weight decay 0.01, grad clip 1.0, constant LR, seed 42,
  entropy loss on.
  - 10 updates of 96 prompts x 4 samples; prompt length up to 512 and response length up to 1024.
  - Packed microbatches of up to 1536 tokens.
  - FP32 gradient reduce with no overlap, no recompute.
  - Adam state offloaded to local NVMe; SkyRL's default `empty_cuda_cache`.
- Both arms run the old-logprob forward, because the rollout/trainer audit needs it. The table reports step time with and without it.

### Native baseline: stock SkyRL + Megatron + vLLM

An audit of hidden defaults turned up settings that slowed native relative to stock, or that differed from what
IsoExec effectively does. The launcher now sets the following for native:

- gradient accumulation fusion **on**. IsoExec fuses wgrad accumulation itself (`ISOEXEC_WGRAD_FUSION`). Megatron's
  `ColumnParallelLinear` needs APEX `fused_weight_gradient_mlp_cuda` for this, so that one extension was built from
  APEX `4db54036` with APEX's flags.
- `moe_permute_fusion` on. Both arms dispatch with NCCL all-to-all; DeepEP is not installed.
- vLLM's **default torch.compile**, with the same CUDA graph mode and capture sizes and the default model runner.
- `deterministic_mode` **off**.
- DSA indexer **frozen**. IsoExec never trains it, so both arms now train the same set of parameters.

### Remaining configuration differences

All of these are intrinsic to IsoExec, and the report checks a justification for each. See `config-differences.json`.

- IsoExec's own model, kernels, weight source and expert exchange.
- IsoExec's vLLM engines run compile mode 0 on Model Runner V2's breakable piecewise graphs.
- IsoExec's bitwise contract adds batch-invariant kernels (`VLLM_BATCH_INVARIANT=1`), torch deterministic algorithms,
  cuBLAS workspace limits, and the per-step ordered EP sum of the router and shared-expert gradients. These costs are IsoExec's.
- Stock-only flags that IsoExec replaces: language-only, BF16 KV dtype / 64-token prefix unit, router score
  function, and the recompute fields (neither arm recomputes).

## Results

### Correctness: rollout vs trainer FP32 log-probs on every audited response token

| Arm | Steps with 0 differing tokens | Differing / audited tokens per step |
| --- | --- | --- |
| isoexec | **10 / 10** | 0 / 73,912 to 0 / 98,647 (max abs diff 0) |
| native (rerun) | 0 / 10 | about 82-87% of tokens differ (for example 76,710 / 92,711 at step 2; max abs diff up to 4.8) |

All 24 IsoExec trainer ranks wrote a `per_step` EP-sum receipt. The observed placement of both arms matches the
declaration (`*/actual-ranks.json`).

### Performance: mean over steps 2-10 (step 1 includes warm-up)

| Seconds per update | native (rerun) | isoexec | iso / native | native first run |
| --- | ---: | ---: | ---: | ---: |
| Step | 273.7 | 267.5 | **0.977** | 318.7 |
| Generate | 13.9 | 16.4 | **1.177** | 18.9 |
| Old-logprob forward | 13.7 | 10.7 | 0.78 | 13.5 |
| Forward/backward | 39.4 | 25.4 | 0.64 | 40.4 |
| Optimizer step (NVMe offload) | 169.3 | 191.8 | 1.13 | 207.6 |
| Policy train (fwd/bwd + optimizer) | 208.8 | 217.2 | **1.040** | 248.0 |
| Weight sync | 35.4 | 21.1 | 0.60 | 36.3 |
| Step excluding optimizer | 104.4 | 75.7 | 0.73 | 111.1 |
| Generated response tokens | 88,891 | 91,388 | 1.03 | 93,643 |
| Generation tokens/s | 6,422 | 5,619 | 0.875 (i.e. 1.14x slower) | 5,344 |
| Policy-train tokens | 121,527 | 124,024 | 1.02 | 126,279 |
| Policy-train tokens/s | 582 | 572 | 0.98 | 510 |

The report (`comparison.json`) gives **`valid_measurement: true` and `same_comparison_inputs: true`**, with every
input check and every config difference justified. It ends **`accepted: false`** because one performance gate fails:
the generation ratio is 1.177. The step ratio (0.977) and the policy-train ratio (1.040) are below 1.10.
Per-step tables are in `paper-table.md` / `paper-table.csv`. The "mean 2-5" rows there are empty because the report
fills them only for an accepted pair; the means above are computed from `*/steps.jsonl`.

## Analysis for the evaluation section

- **Overall the step time is at parity (0.977).** The pieces do not all move the same way:
  - IsoExec is faster on the trainer compute: forward/backward 0.64 and old-logprob forward 0.78. This holds
    against both native runs, whose forward/backward times were steady (39.4 s and 40.4 s).
  - IsoExec is faster on weight sync (0.60). This is an architectural effect, not a kernel effect. Both arms send
    over the same SkyRL NCCL path, but IsoExec streams its parameters in the engine's own layout
    (`isoexec/integrations/skyrl/weight_source.py`). Native exports through Megatron-Bridge (gathering TP/EP shards
    into HF names) and vLLM then converts again in its weight loader. Transfer-only time at step 1: 29.1 s native, 16.4 s IsoExec.
    The earlier site showed the same gap (about 31 s vs 19 s).
  - IsoExec is slower on generation (1.18 in wall time, about 1.14x in tokens/s). Likely causes are its
    batch-invariant kernels and mode-0 graphs against native vLLM's torch.compile. On B200 the vLLM batch-invariant
    mode also falls back from FA4 to FA2 for any stock attention path. This is the cost of a bitwise rollout and
    fails the 1.10 gate. Generation is about 5-6% of the step.
  - IsoExec is slower on the optimizer step (1.13). That is expected: its Adam state is larger (977 vs 877 GiB per
    node before alignment, because the router and shared experts are whole on every EP rank) and it adds the
    per-step ordered EP sum.
- **The optimizer step is I/O-bound and noisy run to run.** It dominates the step (about 60-70%) because Adam state
  is streamed from local NVMe every update. With identical settings, the two native runs differ by 38 s per step on
  the optimizer alone (207.6 s vs 169.3 s), and the first native run's generation was also slower (18.9 s vs 13.9 s,
  likely torch.compile still compiling new shapes in early steps). The first native run therefore made IsoExec look
  16% faster overall. The clean rerun is the baseline. Report the optimizer separately with this caveat. The
  "step excluding optimizer" ratio (0.73) and the per-phase ratios are the more robust performance comparison.
- The workloads are comparable: generated and trained token counts are within 2-3%. Generation wall time also
  follows the longest responses, so the tokens/s rows give the length-normalized view.
- Only one IsoExec run was recorded. There is no IsoExec run-to-run variance; the native variance above bounds the noise.

## Deviations from the four-node runbook

- 3 nodes instead of 4 (the fourth is broken), and 10 updates instead of 5. Both are set with the
  `GLM53_DEPLOYMENT` / `GLM53_TRAIN_PROMPTS=96` / `GLM53_ENGINE_UTIL=0.8` / `GLM53_STEPS=10` site overrides.
- There is no shared storage. `GLM53_NODE_LOCAL_RUN_ROOT=1`: every node writes its own `RUN_ROOT`, the other nodes'
  arm directories were gathered into node 0 afterwards, and the prebuilt store was built on node 0 and copied to the
  other nodes. Each node verified and replayed it with compilation forbidden.
- CUDA 13.0.2 toolkit, extracted locally because the installer needs libxml2, which the pods lack. The site's driver
  supports CUDA 13.0.
- APEX `fused_weight_gradient_mlp_cuda` was built separately for the native arm's gradient accumulation fusion. It is
  not part of the locked runtime.
- IsoExec's vendored DeepGEMM reports `MLOPart is unavailable; localization has been disabled` in these GKE pods. This
  affects only IsoExec kernels, so it can only work against IsoExec.
- A private Ray instance (port 6390, temp dir `/tmp/ray_glm53`) ran beside the site's shared Ray cluster. The GPUs were
  idle at each arm's cluster check, but the hosts were not otherwise reserved, so CPU and disk could be shared with
  other tenants. That is a plausible source of the optimizer-time variance.
- `report_glm53_flash_gsm8k.py` takes `GLM53_STEPS` (this PR) so it can compare 10-update arms. Run it with
  `GLM53_STEPS=10 python examples/skyrl/report_glm53_flash_gsm8k.py <RUN_ROOT> --require-profile bf16`.
