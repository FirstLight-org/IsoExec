# V4.1-Flash low-bit, four B200 nodes: handoff

This is the entry point for the agent that runs the DeepSeek-V4.1-Flash comparison on 4 × 8 B200. It runs native SkyRL and SkyRL + IsoExec back to back on the same hosts, with the recipe and metrics of the GLM-5.3-Flash four-node pair (W&B `osdi-isoexec-glm53-flash-bf16-4x8`, runs `u1zf2rqb` native and `top5mbnv` IsoExec). The results replace the paper's V4.1 numbers. Read this page, then [the operating agent's instructions](v41-flash-lowbit-multinode-agent.md), then follow [the runbook](v41-flash-lowbit-multinode.md) step by step.

## Code

| Repository | Branch | Commit | Contains |
| --- | --- | --- | --- |
| FirstLight-org/IsoExec | `v41-multinode-recipe` | the branch head (on `111b46fb17158e2e91ee59751dcf6bc534f314df`) | the recipe, launcher, report, this page; `v4.1_lowbit_e2e` up to `111b46fb` |
| Future-Outlier/SkyRL | `v41-lowbit-e2e-skyrl` | `5b52cc0518cc2a4bfa4f991f547049fd79d20061` | the native engines' three level-2 sleep fixes (`b2e5cf2d`, `5b52cc05`) and the V4.1 SkyRL integration |

```bash
git clone https://github.com/FirstLight-org/IsoExec.git "$CODE/IsoExec"
git -C "$CODE/IsoExec" checkout v41-multinode-recipe
git clone https://github.com/Future-Outlier/SkyRL.git "$CODE/SkyRL"
git -C "$CODE/SkyRL" checkout v41-lowbit-e2e-skyrl
export PINNED_ISOEXEC_COMMIT=$(git -C "$CODE/IsoExec" rev-parse HEAD)
export PINNED_SKYRL_COMMIT=$(git -C "$CODE/SkyRL" rev-parse HEAD)   # 5b52cc05… or a later head of the branch
```

`v4.1_lowbit_e2e` is not a separate remote branch; the recipe branch contains it. Pin both repositories by full SHA, and run both arms at the same two commits. If you commit a fix, rerun both arms at the new pins.

## The recipe

| | Native SkyRL | SkyRL + IsoExec |
| --- | --- | --- |
| Checkpoint | official DeepSeek-V4.1-Flash FP8/FP4 release, 40 text layers, 384 routed experts, all trained | same staged directory |
| Rollout engine | stock vLLM 0.33 V4.1 model, vLLM's stock runner | IsoExec's V4.1 program inside vLLM 0.33 (V2 runner) |
| Rollout precision | vLLM's SM100 default: MXFP8 dense projections (E4M3, UE8M0 per 32, FP32 accumulate, BF16 out), MXFP4 routed experts with MXFP8 activations (TRT-LLM-gen), FlashMLA mega attention with NVFP4 compressed KV (288 B), FP8 attention output and FP8 `wo_a`, FP8 Engram tables | the same formats, quantization points and rounding points, op by op ([contract](v41-native-precision.md)); only the reduction schedule differs, which makes it batch- and parallelism-invariant |
| Trainer forward | Megatron decodes the FP8/FP4 release into BF16 parameters and runs a BF16 forward | BF16 masters, but the forward reads the same FP8/FP4 codes with the engine's program, so trainer and rollout log probabilities match bitwise |
| Trainer backward | BF16 Megatron | BF16 straight-through backward at the decoded codes; no atomics |
| Optimizer | FP32 main weights and Adam moments on node-local NVMe (SkyRL disk Adam), FP32 gradient reduction | same, plus one ordered FP32 EP sum per step for routers and shared experts |
| Weight sync | BF16 to vLLM, which requantizes on reload | the trainer re-encodes the codes after each step by native SkyRL's export rule and streams them |
| Expected trainer-vs-rollout gap | about 0.31 nats per token (native's precision gap: BF16 forward against the FP8/FP4 decode) | 0 differing bits on every audited token, every step |

Shared by both arms, as in the GLM pair:

- **Task.** GSM8K GRPO with SkyRL's `dppo` loss, 96 prompts × 4 samples per update (384 sequences), prompts up to 512 tokens, responses up to 1,024, temperature 1, top-p 1, learning rate 1e-6, one mini-batch per update, seed 42.
- **Length.** Five updates per timed arm, preceded by a two-update rehearsal per arm. The gate uses the means over steps 2–5.
- **Layout.** 4 nodes × 8 B200, `colocate_all`, level-2 sleep. Rollout: four TP8/EP8 engines, one per node, chunked prefill with a 4,096-token budget, prefix caching, 128 sequence slots, 2,048-token contexts, FULL_AND_PIECEWISE graphs up to 128, utilization 0.8. Trainer: TP1/DP32/EP32/ETP1, up to 1,536 tokens per microbatch (`trainer_max_tokens` in `isoexec/models/deepseek_v4_1_flash/deploy/node4x8_gsm8k_lowbit.json`, the only source).
- **Gate.** IsoExec 0 differing bits at every step, and the IsoExec/native ratios of the step, generation and policy-training means each below 1.10.

Differences from the GLM pair are forced, and the runbook justifies each ("Forced differences from the GLM pair"):

- trainer TP1 instead of TP4, because native SkyRL's V4.1 attention admits only TP1;
- 96 prompts instead of 128;
- utilization 0.8 instead of 0.88;
- graph sizes up to 128;
- native runs vLLM's stock runner;
- per-arm recomputation (IsoExec full per layer, native selective);
- IsoExec packs sequences where native pads them;
- the 189 GiB Engram tables live in host memory.

Three nodes fit neither arm, and the launcher refuses `node3x8`.

## What to do

1. Follow the agent instructions' "Before you start" and "Procedure", which walk through runbook steps 1–10: node environment, sources, `--validate-only` and `--diff-configs`, EP preflight, prebuilt store, sealed IsoExec rehearsal, native rehearsal (about 30 min of FlashInfer autotune), timed IsoExec arm, timed native arm, then the report.
2. Before the first GPU job, run SkyRL's CPU tests at the pin. They must pass 13 of 13. The native fixes log nothing, so this test and the pin are their evidence.

   ```bash
   cd "$SKYRL_SRC" && CUDA_VISIBLE_DEVICES= PYTHONPATH="$SKYRL_SRC:$SKYRL_SRC/skyrl-gym" \
     "$PY" -m pytest -q tests/backends/skyrl_train/patches/vllm/test_reload_index_tensors.py
   ```
3. Judge the run by the agent instructions' "Acceptance". `report_v41_flash_gsm8k.py "$RUN_ROOT"` must print `accepted: true`. Do not weaken a check to get a run through; a run that misses one is reported as failed with its evidence.

## Pitfalls seen on the 4-card lane

- Export `TPU_VISIBLE_CHIPS=` and `RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES=2147483648` before every `ray start`. A host with VFIO groups otherwise registers as `TPU: 1` with no GPU, and the object store takes `/dev/shm` that the Engram segments need.
- Keep one persistent per-node `XDG_CACHE_HOME` from the native rehearsal to the timed native arm, and leave `VLLM_CACHE_ROOT` and `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` unset. The report rejects a timed native arm that autotuned.
- A process that ran IsoExec's trainer kernels holds its card for about four minutes after it exits (MPS teardown) and ignores signals. Wait for it, and do not kill it.
- A native gap near 10 nats or near 1.5 nats from step 1 means the SkyRL pin lacks `b2e5cf2d` or `5b52cc05`.
- The full-model activation peak at 1,536 tokens is unmeasured. IsoExec has 23.2 GiB of HBM left before activations at 4×8, native 37.9. On a trainer OOM, keep `steps.jsonl` and `memory/*.jsonl` and report; do not shrink the microbatch, batch or utilization for one arm.

## Report back

The agent instructions' "Report back" list:

- the `$RUN_ROOT` result files;
- each arm's and rehearsal's records;
- per-node memory peaks;
- the W&B URLs (project `osdi-isoexec-v41-flash-lowbit-4x8`, group = `RUN_ROOT` basename);
- every commit, deviation and retry;
- the hosts and GPU UUIDs.

Add the first step's `policy/peak_mem_allocated_gb_max` for each arm, and native's per-step trainer-against-rollout gap.
