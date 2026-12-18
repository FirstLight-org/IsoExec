# DeepSeek-V4.1-Flash low-bit GRPO on 3x8 B200: native BF16 vs IsoExec

Run group `v41-lowbit-3x8-reduced-run06`, recorded December 8, 2026. These are the paper's V4.1 numbers. This
directory keeps the comparison report (`comparison.json`), the paper table (`paper-table.md`, `paper-table.csv`), the
classified cross-arm configuration differences (`config-diff.md`), and each arm's `inputs.json` and `cluster.json`
under `native/` and `isoexec/`. The raw records (per-step logs, gates, resolved configurations, the EP gradient-sum
receipts, the prebuilt-store listings, `config-diff.json` and the dropped arm's records) are kept at git tag
`results/v41-lowbit-3x8-reduced-run06`.

## W&B runs

Project `zander-jiang/osdi-isoexec-v41-flash-lowbit-3x8-reduced` on `https://app.forge.coreweave.com`, group
`v41-lowbit-3x8-reduced-run06`.

| Arm | Run id | Role |
| --- | --- | --- |
| native, BF16 | `a2y6wgh9` | baseline |
| IsoExec | `nn0wldnp` | unsealed, after a sealed two-step rehearsal (`stdtf1yu`, 0 differing tokens) |

![Reward, logprob mismatch and time per update, native vs IsoExec](curves.png)

## Setup

- **Hardware.** Three GKE A4 nodes with 8 B200 each, RoCE through the gIB NCCL plugin, driver 580.126.09. The Adam
  state is offloaded to each node's local NVMe.
- **Software.** One runtime for both arms, with every recorded package identical. It has CUDA 13.0 (nvcc 13.0.88),
  torch 2.14.0+cu130, vLLM 0.33.0, Megatron-Core 0.21.0+ed9c2c8c1, Megatron-Bridge 0.8.0+7171584b, TransformerEngine 2.19.0,
  FlashInfer 0.7.2.post1, Triton 3.8.0, NCCL 2.30.7, transformers 5.22.0, Ray 2.57.0 and CPython 3.12.13.
- **Pins.** IsoExec `a3aa88ec2b9bcb0affd576517284279d4e73b725` and SkyRL `235d5702aa7b9ada5c0cc3927f36b4de0f7114a5`
  (`zanderjiang/SkyRL` tag `results/v41-lowbit-3x8-reduced-run06`) for both arms. Since then the router sum and the
  head matmul follow Policy 7.4, so the current V4.1 program differs from the pinned one at those two ops.
- **Checkpoint and data.** The IsoExec release of DeepSeek-V4.1-Flash (FP8 32x32 and FP4 1x32 with UE8M0 scales),
  manifest `1a5faa8b…`, 56 files, 475 GiB, verified on every node. SkyRL's GSM8K parquet, hashed in `inputs.json`.
- **Workload.** The declaration `node3x8_gsm8k_lowbit_reduced_fallback.json`, the 3x8 placement with a labelled
  reduced workload of 384-token responses and 768-token packed microbatches (the recipe's are 1,024 and 1,536) and
  960 trainer rows, so that neither arm recomputes activations. GRPO with the `dppo` loss, 10 updates of 96 prompts ×
  4 samples, prompts up to 512 tokens, seed 42.
- **Trainer.** TP4, DP6, EP24, ETP1, PP1, sequence parallelism, one MLP chunk, packed sequences, no recomputation, in
  both arms. Both arms run the old-logprob forward for the audit, keep `empty_cuda_cache=True`, freeze the DSA indexer
  and the router's selection biases, and fuse the wgrad accumulation.
- **Rollout.** Three vLLM engines, each TP8/EP8 on one node, with memory utilization 0.8, 128 sequence slots, a
  4,096-token chunk budget, prefix caching, chunked prefill and FULL_AND_PIECEWISE CUDA graphs up to 128, colocated
  with the trainer under a level-2 sleep.
- **Native baseline.** Stock SkyRL, Megatron and vLLM. Native trains in BF16 (`V41_NATIVE_PRECISION=bf16`) while its
  engines serve the same FP8/FP4 release, with gradient-accumulation fusion, the grouped-GEMM MoE with all-to-all
  dispatch, `deterministic_mode` off and sequences padded per microbatch. vLLM runs compile mode 0 in both arms,
  because V4.1 does not torch.compile under vLLM 0.33.

`config-diff.md` classes every configuration difference between the arms (616 IsoExec mechanisms, 25 with a written
reason, 80 volatile, none unexplained). Two of the written reasons are per-engine asymmetries with a checked condition
each. Node 1's engine workers carry an inert `/usr/local/cuda/compat/lib.real` in `LD_LIBRARY_PATH` in both arms, and
IsoExec's three engines profiled KV capacities within ±0.05% of each other, far above the workload's need.

## Results

### Correctness

The audit compares rollout and trainer FP32 log-probabilities on every response token.

| Arm | Steps with 0 differing tokens | Differing / audited tokens |
| --- | --- | --- |
| IsoExec | **10 / 10** | **0 / 828,689** (max abs diff 0) |
| native BF16 | 0 / 10 | 566,780 / 823,561 (about 69%; mean 0.041–0.047 nats per step, max up to 5.3) |

All 24 IsoExec trainer ranks wrote a `per_step` EP gradient-sum receipt, and IsoExec's prebuilt store gained no
compiled artifact during the arm. The sealed rehearsal verified and replayed 22 extensions and 24 DeepGEMM signatures
on every node with compilation forbidden.

### Performance

The values are means over steps 2–10, in seconds per update unless stated; step 1 includes warm-up.

| | native BF16 | IsoExec | IsoExec / native |
| --- | ---: | ---: | ---: |
| **Step excluding optimizer** (primary) | **274.6** | **130.4** | **0.475** |
| Step | 785.6 | 563.1 | 0.717 |
| Optimizer step (NVMe offload) | 510.9 | 432.6 | 0.847 |
| Generate | 15.8 | 7.6 | 0.484 |
| Old-logprob forward | 28.1 | 20.7 | 0.737 |
| Forward/backward | 136.2 | 69.1 | 0.507 |
| Policy train (forward/backward and optimizer) | 647.1 | 501.7 | 0.775 |
| Weight sync | 91.9 | 30.7 | 0.334 |
| Weight transfer only | 82.8 | 20.9 | 0.252 |
| Generated response tokens / step | 82,203 | 82,678 | 1.006 |
| Generation tokens/s | 5,526 | 11,081 | 2.005 |
| Policy-train tokens/s | 190 | 244 | 1.282 |
| Reward | 0.559 | 0.562 | |
| Trainer peak allocated (GiB) | 149.9 | 160.8 | |
| Node GPU peak (GiB of 179.06) | 174.3 / 173.5 / 172.2 | 174.4 / 174.5 / 174.6 | |

The report gives `valid_measurement`, `same_comparison_inputs` and `accepted` as true. Every input check passes, every
configuration difference is justified, and the step, generation and policy-training gates pass. The per-step values
are in `paper-table.md`.

The optimizer step reads the Adam state from local NVMe every update, and it sped up over the first three or four
steps of both arms as the page cache warmed (native 648 → 495 s, IsoExec 519 → 429 s). It is about two thirds of
native's step and three quarters of IsoExec's, so the primary comparison is the step without the optimizer. Native's
forward/backward also fell during its run, from 206 s at step 1 to 84 s at step 10, while IsoExec's stayed between 59
and 87 s with no trend.

The planned third arm, native with fake quantization at the engine's quantization points (`if3rfi22`), ran out of GPU
memory at step 2 while it decoded the routed-expert weights, and it was dropped from this round.

## Deviations from the runbook

- Three nodes instead of four, with the reduced workload above.
- There was no shared storage. Each node kept its own run directory (`V41_NODE_LOCAL_RUN_ROOT=1`), and after each arm
  the other nodes' arm directories were gathered into node 0.
- `/dev/shm` is capped at 250 GiB, so IsoExec's Engram host buffers lived in memfds (`V41_HOST_BUFFERS=memfd`).
- IsoExec's prebuilt store was built on node 0, copied, and verified and replayed with compilation forbidden on every
  node.
- A private Ray instance ran beside the site's shared cluster, one arm at a time. The GPUs were idle at each arm's
  cluster check; the hosts were not otherwise reserved.

To regenerate the report from the raw records, run
`python examples/skyrl/v41_flash_gate/config_diff.py <RUN_ROOT> --arms native,isoexec` and then
`python examples/skyrl/report_v41_flash_gsm8k.py <RUN_ROOT> --csv paper-table.csv --markdown paper-table.md`.
