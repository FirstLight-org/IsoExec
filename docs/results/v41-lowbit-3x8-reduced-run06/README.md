# DeepSeek-V4.1-Flash low-bit GRPO on 3x8 B200: native (BF16) vs IsoExec, reduced workload, 10 updates

Run group `v41-lowbit-3x8-reduced-run06`, recorded December 8, 2026. This directory holds:
- each arm's records: `inputs.json`, `cluster.json`, `resolved-config.json`, `launch.json`, `gate.{json,log}`, `steps.jsonl`, `coordinator.log`, `rc.txt`, `storage-released.json`;
- IsoExec's EP-sum `receipts/` and prebuilt-store listings;
- the comparison report (`comparison.json`, `paper-table.{md,csv}`);
- the cross-arm resolved-config diff (`config-diff.{json,md}`);
- the records of the dropped native fake-quant arm (`native-fq-dropped/`).

It is the reference for the paper's V4.1 numbers.

## W&B runs

Project `zander-jiang/osdi-isoexec-v41-flash-lowbit-3x8-reduced` on `https://app.forge.coreweave.com` (group `v41-lowbit-3x8-reduced-run06`):

| Arm | Run id | Role |
| --- | --- | --- |
| native, BF16 | [`a2y6wgh9`](https://app.forge.coreweave.com/zander-jiang/osdi-isoexec-v41-flash-lowbit-3x8-reduced/runs/a2y6wgh9) | **Baseline** (`native/`) |
| isoexec | [`nn0wldnp`](https://app.forge.coreweave.com/zander-jiang/osdi-isoexec-v41-flash-lowbit-3x8-reduced/runs/nn0wldnp) | IsoExec arm (`isoexec/`), unsealed, after a sealed 2-step rehearsal (`stdtf1yu`, 0 differing tokens) |
| native, fake quant | [`if3rfi22`](https://app.forge.coreweave.com/zander-jiang/osdi-isoexec-v41-flash-lowbit-3x8-reduced/runs/if3rfi22) | **Not run**: out of memory at step 2 (`native-fq-dropped/`, group `…-run06-nativefq`); dropped for this round |

Earlier attempts in the same project are tagged `failed` in W&B: `71dxth6u`, `8jq9my2r`, `ozvtv9ki`, `pj66z0pe`, `x1i1n468`, `yx41ya5s` (run01–run05: start-up, gate and memory problems fixed before run06), and `if3rfi22`.

## Setup

- **Hardware.** 3 GKE A4 nodes × 8 B200 (`ray-worker-0/1/3`; `ray-worker-2` is broken), RoCE through the gIB NCCL plugin, driver 580.126.09. Each node has 12 TiB of local NVMe (RAID0), which holds the offloaded Adam state.
- **Software, one runtime for both arms.** Every recorded package is identical (`*/inputs.json`):
  - CUDA 13.0 (nvcc 13.0.88), torch 2.14.0+cu130, vLLM 0.33.0;
  - Megatron-Core 0.21.0+ed9c2c8c1, Megatron-Bridge 0.8.0+7171584b, TransformerEngine 2.19.0;
  - FlashInfer 0.7.2.post1, Triton 3.8.0, NCCL 2.30.7, transformers 5.22.0, Ray 2.57.0, CPython 3.12.13.
- **Code.**
  - IsoExec `a3aa88ec2b9bcb0affd576517284279d4e73b725` (`v41-3x8-trainer-mem-fp8-site`: `fbd7746b` plus four site commits) for both arms.
  - SkyRL `235d5702aa7b9ada5c0cc3927f36b4de0f7114a5`.
  - The report and diff commits in this PR (below) change neither arm's execution.
- **Checkpoint and data.** The IsoExec release of DeepSeek-V4.1-Flash, manifest `1a5faa8b…`, 56 files, 475 GiB, verified on every node. SkyRL GSM8K parquet; hashes are in `inputs.json`.

### Workload and parallelism (identical in both arms)

- Declaration `node3x8_gsm8k_lowbit_reduced_fallback.json`. This is the 3x8 shape with a labelled reduced workload:
  - 384-token responses and 768-token packed microbatches instead of the recipe's 1,024 and 1,536;
  - `trainer_max_tokens` 960;
  - chosen so both arms train without activation recomputation at 3x8.
- **Trainer:** TP4 / DP6 / EP24 / ETP1, PP1, sequence parallelism on, one MLP chunk, packed sequences, no recompute.
- **Rollout:** 3 vLLM engines, each TP8/EP8 on one node.
  - GPU memory utilization 0.8, max_num_seqs 128, max_num_batched_tokens 4,096, prefix caching, chunked prefill.
  - FULL_AND_PIECEWISE CUDA graphs up to 128.
  - `colocate_all` with a level-2 sleep.
- **GRPO** with the `dppo` loss: 10 updates of 96 prompts × 4 samples, prompts up to 512 tokens, seed 42. The Adam state is offloaded to local NVMe.
- **Both arms:**
  - run the old-logprob forward (the audit needs it);
  - keep `empty_cuda_cache=True` (native's NCCL needs the headroom);
  - freeze the DSA indexer and the router's selection biases;
  - fuse wgrad accumulation.

### Native baseline: stock SkyRL + Megatron + vLLM, in BF16

- **Precision.** Native trains in BF16 (`V41_NATIVE_PRECISION=bf16`).
  - The recipe's native precision (fake quantization at the engine's quantization points) was dropped for this round: see "Native fake quant: not run".
  - Native's engines serve the same FP8/FP4 release as IsoExec's.
- **Stock settings.**
  - Megatron's gradient accumulation fusion on;
  - the grouped-GEMM MoE with all-to-all dispatch;
  - `deterministic_mode` off;
  - sequences padded per microbatch (stock SkyRL V4.1).
- **vLLM compile mode 0.** V4.1 does not torch.compile in vLLM 0.33 (`rehearsal-native.mode3-no-compile`, PR #16), so native runs the same graph mode as IsoExec.

### Remaining configuration differences

Every difference is justified, and the report checks each one (`config-diff.md`: class a 616, b 25, volatile 80, **no c or d**).
- **IsoExec's own:** program, kernels, weight source, packed THD microbatches, deterministic mode, and its own wgrad fusion.
- **IsoExec's bitwise contract:** batch-invariant vLLM, cuBLAS workspace limits, and the per-step ordered EP sum.
- **Stock-only flags that IsoExec replaces.**
- **Two per-engine asymmetries**, which the comparison's owners accepted (class b, with a checked condition each, `d921bb6`):
  - **Engine library path.** Node 1's engine workers carry an inert `/usr/local/cuda/compat/lib.real` in `LD_LIBRARY_PATH`, in both arms. Node 1 has no such directory, so libcuda is the host's 580.126.09 driver everywhere.
  - **KV capacity.** IsoExec's three engines profiled KV capacities within ±0.05% of each other: 753,826–754,211 blocks, about 4.5 M tokens each, far above the workload's need.

## Results

### Correctness: rollout vs trainer FP32 log-probs on every audited response token

| Arm | Steps with 0 differing tokens | Differing / audited tokens |
| --- | --- | --- |
| isoexec | **10 / 10** | **0 / 828,689** (max abs diff 0) |
| native BF16 | 0 / 10 | 566,780 / 823,561 (about 69%; mean 0.041–0.047 nats per step, max up to 5.3) |

- All 24 IsoExec trainer ranks wrote a `per_step` EP-sum receipt.
- IsoExec's prebuilt store gained no compiled artifact during the arm.
- The sealed rehearsal ran with compilation forbidden: 22/22 extensions and 24 DeepGEMM signatures, verified and replayed on every node.

### Performance: mean over steps 2–10 (step 1 includes warm-up)

| Seconds per update | native BF16 | isoexec | iso / native |
| --- | ---: | ---: | ---: |
| **Step excluding optimizer** (primary) | **274.6** | **130.4** | **0.475** |
| Step | 785.6 | 563.1 | 0.717 |
| Optimizer step (NVMe offload; reported separately) | 510.9 | 432.6 | 0.847 |
| Generate | 15.8 | 7.6 | 0.484 |
| Old-logprob forward | 28.1 | 20.7 | 0.737 |
| Forward/backward | 136.2 | 69.1 | 0.507 |
| Policy train (fwd/bwd + optimizer) | 647.1 | 501.7 | 0.775 |
| Weight sync | 91.9 | 30.7 | 0.334 |
| Weight transfer only | 82.8 | 20.9 | 0.252 |
| Generated response tokens / step | 82,203 | 82,678 | 1.006 |
| Generation tokens/s | 5,526 | 11,081 | 2.005 |
| Policy-train tokens/s | 190 | 244 | 1.282 |
| Reward | 0.559 | 0.562 | |
| Trainer peak allocated (GiB) | 149.9 | 160.8 | |
| Node GPU peak (GiB of 179.06) | 174.3 / 173.5 / 172.2 | 174.4 / 174.5 / 174.6 | |

The report (`comparison.json`) gives **`valid_measurement: true`, `same_comparison_inputs: true` and `accepted: true`**: every input check passes, every config difference is justified, and all three performance gates pass (step 0.717, generate 0.484, policy train 0.775). Per-step tables: `paper-table.md` / `paper-table.csv`.

**The optimizer step sped up during both runs**, and that is why it is reported separately:
- native: 648 → 616 → 529 → 488 → 493 → 492 → 493 → 494 → 499 → 495 s;
- IsoExec: 519 → 461 → 431 → 431 → 429 → 425 → 428 → 429 → 430 → 429 s.

The Adam state streams from local NVMe every update, and the page cache warms over the first three or four steps. The optimizer is about two thirds of native's step and three quarters of IsoExec's, so the primary comparison is the **step excluding the optimizer (0.475)**, with the per-phase ratios.

**Native's forward/backward also falls during its run:** 206 → 186 → 186 → 165 → 186 → 126 → 105 → 103 → 86 → 84 s at steps 1–10. IsoExec's stays at 59–87 s with no trend. The profile below captures native at step 2 and at step 9 to show both regimes.

## Profile (in progress)

An Nsight Systems profile of both arms, at the same pins and configuration, is being recorded in a separate RUN_ROOT (`v41-lowbit-3x8-profile`, no W&B). Capture:
- trainer rank 0 and engine rank 0 of every node;
- CUDA kernels and API, NVTX phase ranges, OS runtime and CPU sampling.

The windows are native at steps 2 and 9 (both regimes of its forward/backward) and IsoExec at step 2. The run is driven by env-gated SkyRL instrumentation (`SKYRL_NSYS_*`, off by default; SkyRL `235d5702` + `c08022bf` + `67a9740c`, applied identically on every node) and the launcher's `V41_STEPS`. Under the profiler, native's step 2 measured forward/backward 186.5 s (run06: 186.0 s). The per-phase analysis will be added here.

## Native fake quant: not run

The confirmed three-arm table included native with fake quantization at the engine's quantization points (`SKYRL_DSV41_FAKE_QUANT=vllm_sm100`, SkyRL `235d5702`). Its `--validate-only` and timed resolved configs differ from native BF16's only by that switch (`native-fq-dropped/config-differences-vs-native-bf16.json`). The arm (`if3rfi22`) ran out of GPU memory at step 2 at 3x8, and **the arm is dropped for this round**.

- **Step 1** (vs native BF16 step 1):
  - step 1,084 s (1,034);
  - old-logprob forward 198 s (73);
  - forward/backward 266 s (206);
  - optimizer 505 s (648);
  - generate 16.5 s (14.4);
  - trainer peak allocated 158.2 GiB (149.9);
  - node GPU peaks 177.3 / 175.4 / 177.3 GiB of 179.06;
  - audit 58,022 / 84,149 tokens differ, mean 0.046 nats (BF16 0.041).
- **Step 2:** `torch.OutOfMemoryError` in `forward_backward` on ray-worker-3 GPU 0 (124 MiB requested, 3.9 MiB free; 154.5 GiB allocated by the trainer, 6.41 GiB by the asleep engine).
  - It happened while materializing the decoded routed-expert weights (`fake_quant.py` `_routed_fc2_input` → `_decode_experts`, `native-fq-dropped/oom-excerpt.txt`).
  - SkyRL `235d5702` has no setting that bounds them.
- Its compile and precision path would not answer the comparison's question anyway: it emulates the engine's formats on BF16 kernels with a BF16 straight-through backward, so it neither runs low-precision GEMMs nor closes the decode-vs-prefill gap (0.046 nats, about BF16's 0.041).

## Deviations from the runbook

- **Scale.** 3 nodes instead of 4 (the fourth is broken), with the declaration's reduced workload (384 / 768 / 960) so that neither arm recomputes.
- **Storage.**
  - There is no shared storage. `V41_NODE_LOCAL_RUN_ROOT=1`; after each arm the other nodes' arm directories were gathered into node 0.
  - Each node's per-process log shares the driver's timestamped name, so a differing same-named file was kept beside the original as `<name>.<node>.log` (every other file was byte-identical).
  - `/dev/shm` is capped at 250 GiB, so IsoExec's Engram host buffers live in memfds (`V41_HOST_BUFFERS=memfd`).
  - IsoExec's prebuilt store was built on node 0, copied, then verified and replayed with compilation forbidden on every node.
- **Toolkit.** The CUDA 13.0 toolkit was extracted locally (`/mnt/local_storage/glm53/cuda-13.0`), with `tileiras` from pip (`nvidia-cuda-tileiras==13.4.92`).
- **Ray and hosts.** A private Ray instance (ports 6400–6408, temp dir `/tmp/ray_v41`) ran beside the site's shared cluster, one arm's Ray at a time. The GPUs were idle at each arm's cluster check; the hosts were not otherwise reserved.
- **Native vLLM compile mode 0.** V4.1 does not compile under vLLM 0.33 (PR #16).
- **Native fake quant not run** (above).
- **Hand-set commit dates.** Four of this PR's tooling commits carry hand-set author and committer dates:
  - `e407967` (05:30 UTC) and `ea9867b` (06:20) were written before the dates they carry;
  - `bdc493a` (08:30) and `dc7f1f5` (08:45) carry dates up to about 30 minutes later than when they were actually made.

  They were applied identically on every node (`git am --committer-date-is-author-date`), and none changes either arm's execution.

## Commits in this PR

| Commit | What |
| --- | --- |
| `e407967` | Launcher: native fake quant runs Megatron's fused wgrad accumulation too (matches the confirmed table; the fake-quant arm was then dropped) |
| `ea9867b` | Report: the three-arm harness's per-arm run id is justified (volatile) |
| `bdc493a` | Cross-arm diff: `provenance.dig` takes no default (it crashed on a multi-node arm) |
| `dc7f1f5` | Cross-arm diff: the trainer worker's copy of the Adam directory is volatile, like the driver's |
| `d921bb6` | Report and diff: the decided engine asymmetries, each under its checked condition |
| `c4d5d97` | Launcher: `V41_STEPS` (default 10) for the profile runs |

Re-run the report with `python examples/skyrl/report_v41_flash_gsm8k.py <RUN_ROOT> --csv paper-table.csv --markdown paper-table.md`, after `python examples/skyrl/v41_3arm/config_diff.py <RUN_ROOT> --arms native,isoexec`.
