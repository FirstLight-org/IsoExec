# GLM-5.3-Flash BF16 on four B200 nodes: instructions for the operating agent

You run the paper's training comparison on a four-node allocation (4 hosts × 8 B200): five GSM8K GRPO updates with native SkyRL (stock vLLM + Megatron), then the same five updates with SkyRL + IsoExec, on the same hosts. Afterwards, on four GPUs of one host, you run the full-model rollout serving comparison. Results are for a paper, so a run either meets every criterion below or is reported as failed with its evidence. Do not weaken a check to get a run through.

## Pinned sources

| Source | Repository and branch | Run everything at |
| --- | --- | --- |
| IsoExec | [FirstLight-org/IsoExec](https://github.com/FirstLight-org/IsoExec/tree/glm5.3) `glm5.3` | `2c3430bf5e35ae4013d76a512ad7bc4dde1dc905` |
| SkyRL integration and both launchers | [zanderjiang/SkyRL](https://github.com/zanderjiang/SkyRL/tree/fl-integration) `fl-integration` | `b3f1dcfa1166a1a067dbd94a6b5ae967d053915a` |

This file sits on `glm5.3` after the IsoExec pin and changes no code. Read it at the branch tip, then use `PINNED_ISOEXEC_COMMIT=2c3430bf5e35ae4013d76a512ad7bc4dde1dc905` and `PINNED_SKYRL_COMMIT=b3f1dcfa1166a1a067dbd94a6b5ae967d053915a` wherever the runbook asks for the pins.

## Procedure

1. Follow the [four-node runbook](glm53-flash-bf16-four-node.md) steps 1–11 in order. They cover the node environment, the pinned runtime, staging and recording the checkpoint and data, launcher validation, the fabric and placement check, the EP preflight (step 7), the prebuilt kernel store, the IsoExec arm, the native arm and the comparison. The [handoff summary](glm53-flash-bf16-skyrl-handoff.md) gives the same flow in one page.
2. Then run the [four-GPU serving comparison](glm53-flash-bf16-skyrl-serving.md) and its threshold check (the last block of the handoff summary). Rollout performance comes last, after the training comparison.

## Acceptance

- Both arms exit 0 after five updates (`{native,isoexec}/rc.txt`).
- IsoExec: at every step the rollout and trainer FP32 log probabilities are equal on every audited response token (`coordinator.log`, and `isoexec/rollout_train_logprob_mismatches` = 0 in W&B). The trainer logs `[ISOEXEC-EP-SUM] mode=per_step` and all 32 ranks write a `per_step` receipt.
- `report_glm53_flash_gsm8k.py … --require-profile bf16` gives `accepted: true` and `same_inputs: true`. The IsoExec/native ratios of the step-2–5 means for the step, generation and policy training are each below 1.10.
- Serving: the BS128 time-per-generated-token ratio from `compare_glm53_bf16_serving.py --require-under-10-percent` is below 1.10.

## Verified before the handoff (December 2, 2026)

- On one host with four B200s, the official four-layer slice ran both arms through this launcher path with `--wandb`. That was 5 updates per arm, trainer TP2/DP2/EP4 and engine TP4/EP4, at a revision whose code equals the pin. The IsoExec audit found 0 differing tokens at each of the 5 steps (about 522k audited tokens per step), with per-step EP sums on every rank and no weight-stream or replica refusal. Both W&B runs synced. The comparison report rejected the pair only for the slice's own checkpoint index and manifest and for the shared host's GPU count, foreign processes and optimizer disk. With exactly those neutralized it accepted the pair, every input and environment check passing.
- Both four-node launchers pass `--validate-only` at the pins with the official checkpoint.
- The full 45-layer model served on four B200s (TP4/EP4) at code equal to the pin, with a BS128 time-per-token ratio of 1.086. That was measured beside other users' jobs.
- Since `87068d1a` (December 3) the pin adds three commits, and the checks above ran at `87068d1a`. Capture now exports only the component state that authored code reads and builds its input guard from a user-input view, so the full model's engine capture takes 10 s instead of 48 s on one host's CPU, with an identical execution graph (as for the four-layer slice). The engine registers vLLM's sampler Triton kernels with vLLM's JIT warm-up, so SkyRL's first rollout token no longer compiles one, and a cold-cache probe compiled none after the warm-up. The runbook now says that the `load` seal refuses DeepGEMM compiles only, while its Triton half is under investigation. On the FP8 six-layer slice, `87068d1a` and this pin gave identical token ids and log-probability bits.
- Not yet exercised anywhere: EP32 across hosts, the 45-layer trainer, the optimizer disk at full size, and this site's fabric. Steps 6–8 of the runbook exist for these.

## Environment

Use the pinned runtime the runbook installs (`make setup-dev`), and start Ray from it on every node. If the site's nodes run SkyRL's own environment instead, follow "The runtime relative to SkyRL's own environment" in step 3 of the runbook. The allocation must be exclusive. The cluster record and the report reject GPU processes of other users, and a colocated engine that wakes beside a foreign job runs out of memory.

## When something fails

You may fix site and environment problems yourself. Fix code as new commits on `glm5.3` (IsoExec) or `fl-integration` (SkyRL). Then rerun both arms at the new pins, because the report compares only arms of one commit and launcher. Record every commit and every deviation from the runbook.

| Signal | Meaning and action |
| --- | --- |
| `Refusal` after `[ISOEXEC-SKYRL] trainer vs rollout logprobs` with a `mismatch profile` line | The audit stopped the IsoExec arm by design. Keep the logs, rerun the arm with `ISOEXEC_AUDIT_DUMP=<dir>` to save the tensors, and report both. |
| `weight stream layout differs across trainer ranks` | The trainer ranks stream different tensor lists to the engines. This is a code bug. Report it. |
| `ReplicaDivergence` after an optimizer step | A replicated parameter differs across ranks. This is a code bug. Report it. |
| `ISOEXEC_EP_GRAD_SUM_REFUSED` | The DDP settings no longer allow the per-step EP sum (`grad_reduce_in_fp32` must be true, `overlap_grad_reduce` false). Do not override the launcher's trainer settings. |
| EP preflight `FABRIC` (exit 1) | NCCL is not using the inter-node fabric. Fix the NCCL/InfiniBand settings and repeat runbook steps 6–7. |
| EP preflight `REVIEW` | Continue and keep `ep-preflight.json`. Its native baseline uses equal all-to-all splits, so it overstates IsoExec's relative cost. |
| A kernel compiled during a run (`prebuilt-after.tsv`, or a refusal that names the kernel) | A DeepGEMM kernel or a torch extension means the prebuilt store is incomplete. Repeat runbook step 8. Triton kernels of vLLM's own (its model runner, attention metadata and sampler kernels) are expected under `triton/` after the first IsoExec arm on a fresh store, because the engines compile them in their warm-up and the sweep runs no vLLM engine. |
| CUDA out of memory at engine wake-up | Another process used the GPU memory. Make sure the hosts are exclusive and rerun the arm. |

## Report back

- `$RUN_ROOT/comparison.json` and the report's Markdown and CSV tables, and `ep-preflight.json`
- For each arm: `rc.txt`, `coordinator.log`, `steps.jsonl`, `receipts/`, the W&B run URL
- `$RUN_ROOT/serving-comparison.json` and both serving output directories
- Every commit you made, every deviation from the runbook, and the hosts and GPU UUIDs used
