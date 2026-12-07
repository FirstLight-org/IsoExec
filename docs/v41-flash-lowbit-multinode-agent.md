# DeepSeek-V4.1-Flash low-bit on three B200 nodes: instructions for the operating agent

You run the paper's V4.1 training comparison on a 3 × 8 B200 allocation. Native SkyRL (stock vLLM V4.1 model + Megatron) runs ten GSM8K GRPO updates, and SkyRL + IsoExec runs the same ten updates on the same hosts, back to back. Both arms use the official FP8/FP4 release and the GLM-5.3-Flash pair's recipe and metrics. The results go into a paper, so a run either meets every criterion below or is reported as failed with its evidence. Do not weaken a check to get a run through.

## Before you start

- **Shape.** V4.1 runs on three nodes at trainer TP4/DP6/EP24/ETP1 in both arms (`deploy/node3x8_gsm8k_lowbit.json`, the launcher's default). At TP1 three nodes fit neither arm ([capacity](v41-flash-lowbit-training-capacity.md)).
- **IsoExec memory.** At 3×8 TP4, the IsoExec trainer has 14.5 GiB of HBM left before activations, against native's 37.4 GiB: it keeps the FP8/FP4 codes beside its masters (but no derived copy of them, `cb77edcf`), and its embedding and shared expert stay whole on every TP rank. The activation peak at 1,728 rows has not been measured at full size yet. Take it from the first step's `policy/peak_mem_allocated_gb_max`, first in the sealed rehearsal.
- **Native at TP4.** The native arm needs the SkyRL pin at or after `6639a4dc` on zanderjiang/SkyRL `v41-lowbit-e2e-skyrl`, which adds trainer TP to native V4.1 attention and fake quantization (runbook, step 2). The launcher sets `SKYRL_DSV41_FAKE_QUANT=vllm_sm100` for native, and the report refuses a native arm without it. Both arms train with sequence parallelism at TP4, from the declaration's `trainer.sequence_parallel` (megatron-core's MoE layer requires it; IsoExec's rows are bitwise those of its TP program without it).
- **Pins.** IsoExec must be at or after the head of `v41-3x8-recipe`, which sits on `v4.1_lowbit_e2e` `111b46fb`. It carries the SkyRL offload fix `5424ce84`, the seal fixes, the CUDA 13.0 DSA builds and the trainer that keeps no derived copies (runbook, step 2). SkyRL must be `v41-lowbit-e2e-skyrl` at or after `5b52cc05`, which carries the native engines' three level-2 sleep fixes (runbook, step 2). Those fixes log nothing, so run their CPU tests at the pin (13 pass). `b2e5cf2d` alone is not enough: with it, the 4-card e2e lane's native gap was 1.5 nats, and with `5b52cc05` it was 0.31 without fake quantization (IsoExec 0). Both arms run at sleep level 2.
- **CUDA toolkit.** Only 13.0 and 13.2 are supported, and the launcher refuses others. Build the prebuilt store under the same `CUDA_HOME` as the arms, with every `dsa_*` extension (runbook, step 6).
- **Rows per microbatch.** SkyRL's token budget is 1,536 real tokens in both arms (the launcher's `token_budget`). At TP4 SkyRL pads each packed sequence to a multiple of 4, so IsoExec's capture bound is the declaration's `trainer_max_tokens`, 1,728 = 1,536 + 64 sequences × 3 rows; the launcher passes it as `trainer_capture_max_tokens` and the sweep as `--trainer-max-tokens`. Change the declaration, never the launcher's copy; the input check refuses a bound below the budget plus that padding.
- **Exclusive hosts.** The cluster check rejects GPUs held by other processes, clock slowdowns and ECC errors. If the nodes may be shared during the runs, see the free-memory row of the triage table.

## Procedure

Follow the [runbook](v41-flash-lowbit-multinode.md) in order:

1. Node environment (step 1). Export `TPU_VISIBLE_CHIPS=` and `RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES=2147483648` before every `ray start`, and keep one persistent per-node `XDG_CACHE_HOME` for the whole comparison, with `VLLM_CACHE_ROOT` and `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` unset.
2. Sources, runtime, checkpoint staging with `isoexec_recipe`, manifest and GSM8K (steps 2–3).
3. `--validate-only` for both arms and `--diff-configs` (step 4).
4. EP preflight on the fabric (step 5).
5. Prebuilt store: build, sweep, verify and replay on every node, then the listing (step 6). Sweep at the pinned commit with the cluster's toolkit into a new directory; no earlier store serves.
6. Rehearsals (step 7): the sealed IsoExec rehearsal first, then the native rehearsal, which fills the FlashInfer autotune cache in about 30 minutes. Run `v41_greps` on both.
7. Timed IsoExec arm (step 8), then the timed native arm right after it (step 9). Each arm gets its own Ray cluster, started from that arm's node environment.
8. The report and greps (step 10).

## Acceptance

- Both timed arms exit 0 after ten updates (`{native,isoexec}/rc.txt`).
- IsoExec, at every step: zero differing rollout/trainer log-probability bits on every audited token (`coordinator.log`, `steps.jsonl`). Every one of the 24 trainer ranks writes a `per_step` EP gradient-sum receipt.
- IsoExec logs: no `WEIGHTS_DISCARDED`, `ISOEXEC_DG_JIT_SEALED`/`JitSealed`, `ISOEXEC_PREBUILT_MISSING` or `ISOEXEC_EP_GRAD_SUM_REFUSED`, and no PIK fallback. `prebuilt-after.tsv` adds no DeepGEMM kernel or extension to `prebuilt-before.tsv`.
- Native logs: the reload patch line from all 24 engine workers (`RayWorkerProc`), no `[ISOEXEC-` line, no IsoExec receipt, and no `Running FlashInfer autotune with` (the rehearsal's cache was reused). Native's workers carry the recorded `SKYRL_DSV41_FAKE_QUANT`. Its mean trainer-against-rollout gap should be about 0.3 nats at every step. That is the engine's own decode-vs-prefill floor, which fake quantization does not remove (0.31 was the gap without it). The report does not gate it.
- `report_v41_flash_gsm8k.py "$RUN_ROOT"` prints `accepted: true`. Its `input_checks` must show one program digest, checkpoint, commit pair, launcher and entry script. The IsoExec/native ratios of the step-2–10 means for the step, generation and policy training must each be below 1.10.

## When something fails

You may fix site and environment problems yourself. Code fixes go in as new commits on the IsoExec or SkyRL branch. Rerun both arms at the new pins, because the report compares only arms of one commit and launcher. Record every commit and every deviation from the runbook.

| Signal | Meaning and action |
| --- | --- |
| `INPUT CHECK FAILED` or `CLUSTER CHECK FAILED`, arm moved to `<arm>.rejected-<time>` | Read the listed problems: pins, manifest, host memory, `/dev/shm`, `ADAM_ROOT` space, GPU processes, a Ray `TPU` registration. Fix them and rerun the same command. |
| Ray shows `TPU: 1` and no GPU on a node | `TPU_VISIBLE_CHIPS=` was not exported before `ray start`. Stop Ray on that node, export it and start again. |
| `ISOEXEC_PREBUILT_MISSING` in the replay or a run | The store lacks a kernel of this declaration. Repeat runbook step 6 with the cluster toolkit. |
| `ISOEXEC_DG_JIT_SEALED …` / `JitSealed` in the IsoExec rehearsal | The derived kernel list misses the named kernel. Keep the log line and the store's `triton/` listing and report them. A refusal naming `_gumbel_sample_kernel` or `topk_topp` is the sampler's warm-up registration. Do not run the timed arm sealed. |
| `WEIGHTS_DISCARDED` | The stale guard fired: an IsoExec engine was asked for a forward after a level-2 sleep discarded its weights and before a complete weight update finished. This is a code or ordering bug. Report it with the engine log. |
| PIK fallback or `unavailable`/`DISABLED` lines | The IsoExec transport fell back, which changes timing and possibly bits. Check P2P and NVLink on that node. Report it, and do not count the run. |
| `ISOEXEC_EP_FORWARD_ROWS` | The EP ranks disagree on forwarded rows. This is a code bug. Report it. |
| IsoExec audit refusal or nonzero differing tokens | By design the audit stops the arm. Keep the logs and rerun it with `ISOEXEC_AUDIT_DUMP=<dir>` to save the tensors. Report both. |
| `ISOEXEC_EP_GRAD_SUM_REFUSED` | The DDP settings no longer allow the per-step EP sum. Do not override the launcher's trainer settings. |
| Native trainer-against-rollout gap far above 0.3 nats from step 1 on (near 10 or near 1.5 nats) | The engines lost load-time device state at a level-2 sleep: near 10 nats, the MegaAttn perm or the MXFP4 permute cache (`b2e5cf2d`); near 1.5, the MoE kernel constants (`5b52cc05`). Check that the SkyRL pin contains `5b52cc05` and that `test_reload_index_tensors.py` passes there. |
| Native engine fails at the first weight-sync chunk | The engine did not go through SkyRL's worker extension (no reload patch line from that worker). Check the SkyRL pin and the native `VLLM_PLUGINS`. |
| Native trainer fails to build or run at TP4 (an assertion in the V4.1 attention, or megatron-core's MoE layer asking for sequence parallelism) | The SkyRL pin lacks the native V4.1 TP port, or the resolved configuration lost `sequence_parallel=true`. Check the pin against the runbook's step 2 and `validated-config-native.json` (both arms' validated configurations carry `sequence_parallel=true`). Do not run native at another TP. |
| `native_fake_quant is still the placeholder` from the launcher, or the report refusing the native arm's fake-quant recipe | The launcher's `native_fake_quant` has not been filled in from the fake-quant lane. Fill it in (a commit) and rerun both arms at that commit. |
| `Running FlashInfer autotune with` in the timed native arm | The rehearsal's cache was not reused: a different or non-persistent `XDG_CACHE_HOME` in some node's Ray daemon, a `VLLM_CACHE_ROOT` or `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` setting, or a different engine setting or vLLM/FlashInfer version. Fix it, rerun the native rehearsal, then the timed native arm. |
| Engine-health timeout (7,200 s) at the first start | Loading 476 GB plus the native autotune took too long. Check checkpoint read bandwidth on each node. |
| CUDA out of memory in the trainer | Keep `steps.jsonl` (`policy/peak_mem_allocated_gb_max`) and `memory/<host>.jsonl` and report them. IsoExec at 3×8 TP4 has 22.9 GiB less room for activations than native (14.5 against 37.4 GiB). Do not lower `max_tokens_per_microbatch`, the batch or the utilization for one arm. |
| A card is still held by the previous phase's process | A process that ran IsoExec's trainer kernels stays in uninterruptible sleep for about four minutes after its last output (DeepGEMM's MLOPart MPS teardown). Wait for it to exit, and do not kill it, because it ignores signals. The launcher's cluster check waits up to ten minutes. |
| vLLM refuses to start (`… on startup is less than desired GPU memory utilization …`) or a level-2 sleep asserts `Memory usage increased after sleeping` (`vllm/v1/worker/gpu_worker.py:334`) | Both checks read the card's free memory, so another process on the card fails them while the run is sound. On a dedicated allocation, find what held the memory and report it. On shared nodes it is host contamination, not a code bug: move the arm's directory aside, make sure `$ADAM_ROOT/<RUN_ROOT basename>/<arm>` is gone on every node, wait 90 s, restart Ray and rerun the same command, up to four tries (runbook, step 9). Retry no other failure this way, record every retry, and never change `V41_ENGINE_UTIL` for one arm: here it also sizes the KV cache. |
| CUDA out of memory at engine wake-up | Another process holds GPU memory, or the trainer left memory on the device. Compare `gpu_used_mib` in the `generate` phase of `memory/<host>.jsonl` with the engine's budget (0.8 × 179 GiB). |
| Host memory near 100% | In `memory/<host>.jsonl`, separate `Cached`/`Dirty` (the Adam files' page cache, reclaimable) from `Shmem` (the Engram segments) and the rest (pinned). Report the peaks with the result. |
| EP preflight `FABRIC` | NCCL is not on the inter-node fabric. Fix the NCCL/InfiniBand settings before starting Ray. |
| GPU clock slowdown in `cluster.json` | A throttled GPU skews the arm. Get a replacement host or wait until it recovers. Never run one arm on different hosts from the other. |

## Report back

- `$RUN_ROOT/comparison.json`, `paper-table.md`, `paper-table.csv`, `config-differences.json`, `ep-preflight.json`.
- For each timed arm and each rehearsal: `inputs.json`, `cluster.json`, `resolved-config.json`, `rc.txt`, `steps.jsonl`, `coordinator.log`, `greps.txt`, `memory/*.jsonl`, `storage-released.json`. IsoExec also: `prebuilt-before.tsv`, `prebuilt-after.tsv`, `receipts/`, `load-timers/`.
- The per-node peaks: host memory in use, Shmem, page cache, and each GPU's peak in generation and in training (from `comparison.json`'s `memory`).
- The W&B URLs (project `osdi-isoexec-v41-flash-lowbit-3x8`, group = `RUN_ROOT` basename).
- Every commit you made, every deviation from the runbook, and the hosts and GPU UUIDs used.
