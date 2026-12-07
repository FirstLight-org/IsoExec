# V4.1-Flash low-bit, three B200 nodes: handoff

This is the entry point for the agent that runs the DeepSeek-V4.1-Flash comparison on 3 × 8 B200. It runs native SkyRL and SkyRL + IsoExec back to back on the same hosts, with the recipe and metrics of the GLM-5.3-Flash four-node pair (W&B `osdi-isoexec-glm53-flash-bf16-4x8`, runs `u1zf2rqb` native and `top5mbnv` IsoExec). The results replace the paper's V4.1 numbers. Read this page, then [the operating agent's instructions](v41-flash-lowbit-multinode-agent.md), then follow [the runbook](v41-flash-lowbit-multinode.md) step by step. Results, questions and updates go through the pull request of branch `v41-3x8-recipe` on FirstLight-org/IsoExec: post your report there as a comment, and we post each new pin there.

## Code

| Repository | Branch | Commit | Contains |
| --- | --- | --- | --- |
| FirstLight-org/IsoExec | `v41-3x8-recipe` | the branch head (on `v41-multinode-recipe`, on `111b46fb17158e2e91ee59751dcf6bc534f314df`) | the 3×8 TP4 recipe, launcher, report, this page; `v4.1_lowbit_e2e` up to `111b46fb` |
| zanderjiang/SkyRL | `v41-lowbit-e2e-skyrl` | at or after `6639a4dca4774972ec20390ea17d917993cb783d` | the native engines' three level-2 sleep fixes (`b2e5cf2d`, `5b52cc05`), the V4.1 SkyRL integration, native V4.1 trainer TP over the attention heads (`72aa9394`, `95515adb`, `d1736a58`) and fake quantization at the engine's quantization points (`86b28c86`, `51612987`, `SKYRL_DSV41_FAKE_QUANT=vllm_sm100`) |

```bash
git clone https://github.com/FirstLight-org/IsoExec.git "$CODE/IsoExec"
git -C "$CODE/IsoExec" checkout v41-3x8-recipe
git clone https://github.com/zanderjiang/SkyRL.git "$CODE/SkyRL"
git -C "$CODE/SkyRL" checkout v41-lowbit-e2e-skyrl
export PINNED_ISOEXEC_COMMIT=$(git -C "$CODE/IsoExec" rev-parse HEAD)
export PINNED_SKYRL_COMMIT=$(git -C "$CODE/SkyRL" rev-parse HEAD)   # 6639a4dc… or a later head of the branch
```

`v4.1_lowbit_e2e` is not a separate remote branch; the recipe branch contains it. Pin both repositories by full SHA, and run both arms at the same two commits. If you commit a fix, rerun both arms at the new pins.

## The recipe

| | Native SkyRL | SkyRL + IsoExec |
| --- | --- | --- |
| Checkpoint | official DeepSeek-V4.1-Flash FP8/FP4 release, 40 text layers, 384 routed experts, all trained | same staged directory |
| Rollout engine | stock vLLM 0.33 V4.1 model, vLLM's stock runner | IsoExec's V4.1 program inside vLLM 0.33 (V2 runner) |
| Rollout precision | vLLM's SM100 default: MXFP8 dense projections (E4M3, UE8M0 per 32, FP32 accumulate, BF16 out), MXFP4 routed experts with MXFP8 activations (TRT-LLM-gen), FlashMLA mega attention with NVFP4 compressed KV (288 B), FP8 attention output and FP8 `wo_a`, FP8 Engram tables | the same formats, quantization points and rounding points, op by op ([contract](v41-native-precision.md)); only the reduction schedule differs, which makes it batch- and parallelism-invariant |
| Trainer forward | Megatron decodes the FP8/FP4 release into BF16 parameters and fake-quantizes at the engine's quantization points (`SKYRL_DSV41_FAKE_QUANT=vllm_sm100`) | BF16 masters, but the forward reads the same FP8/FP4 codes with the engine's program, so trainer and rollout log probabilities match bitwise |
| Trainer backward | BF16 straight-through backward through the fake quantization | BF16 straight-through backward at the decoded codes; no atomics |
| Trainer TP4 | megatron-core with the V4.1 TP port: `wq_b`, `attn_sink`, `wo_a`, `wo_b`, the shared expert, the embedding and the head sharded; sequence parallelism. On a 6-layer slice TP4's weight export equals TP1's on all 775 tensors, its log probabilities and gradients sit within the slice's noise floor (the same as changing only the expert layout), and SkyRL's policy worker trains at TP4 | `wq_b`, `attn_sink`, `wo_a`, `wo_b` (masters, codes, scales) and the head sharded; the embedding and the shared expert whole on every rank; sequence parallelism (fb545c7b: every row bitwise the TP program's without it; each TP rank's chunk is its MoE home rows); trainer log probabilities equal the engine's bit for bit at TP4/EP4 (run twice, same loss and gradient norm), TP2/EP4 and TP1/EP4 on the slice gate |
| Optimizer | FP32 main weights and Adam moments on node-local NVMe (SkyRL disk Adam), FP32 gradient reduction | same, plus one ordered FP32 EP sum per step for routers and shared experts |
| Weight sync | BF16 to vLLM, which requantizes on reload | the trainer re-encodes the codes after each step by native SkyRL's export rule and streams them |
| Expected trainer-vs-rollout gap | about 0.3 nats per token, the engine's own floor. On the 6-layer slice, fake quantization left native's mean gap where it was (0.137 → 0.140 nats) because the engine's decode and its own prefill of the same tokens differ by as much (0.130); on the 4-card lane native's decode-vs-prefill difference was 0.25–0.30 nats against its 0.31 gap | 0 differing bits on every audited token, every step |

Shared by both arms, as in the GLM pair:

- **Task.** GSM8K GRPO with SkyRL's `dppo` loss, 96 prompts × 4 samples per update (384 sequences), prompts up to 512 tokens, responses up to 1,024, temperature 1, top-p 1, learning rate 1e-6, one mini-batch per update, seed 42.
- **Length.** Ten updates per timed arm, preceded by a two-update rehearsal per arm. The gate uses the means over steps 2–10.
- **Layout.** 3 nodes × 8 B200, `colocate_all`, level-2 sleep. Rollout: three TP8/EP8 engines, one per node, chunked prefill with a 4,096-token budget, prefix caching, 128 sequence slots, 2,048-token contexts, FULL_AND_PIECEWISE graphs up to 128, utilization 0.8. Trainer: TP4/DP6/EP24/ETP1, 1,536 real tokens per microbatch; IsoExec captures up to 1,728 rows, the budget plus TP4's alignment padding (`trainer_max_tokens` in `isoexec/models/deepseek_v4_1_flash/deploy/node3x8_gsm8k_lowbit.json`).
- **Gate.** IsoExec 0 differing bits at every step, and the IsoExec/native ratios of the step, generation and policy-training means each below 1.10.

Differences from the GLM pair are forced, and the runbook justifies each ("Forced differences from the GLM pair"):

- three nodes, so DP6/EP24 instead of DP8/EP32 (TP4 in both);
- 96 prompts instead of 128;
- utilization 0.8 instead of 0.88;
- graph sizes up to 128;
- native runs vLLM's stock runner;
- native freezes the router's selection biases (no aux-loss-free update), as IsoExec's trained set does;
- site variant `V41_NATIVE_PRECISION=bf16` (recorded in both arms' settings, labelled by the report): native trains without fake quantization and with Megatron's fused wgrad accumulation (APEX `fused_weight_gradient_mlp_cuda`), so its log probabilities do not follow the engine's low-bit formats;
- native fake-quantizes at the engine's quantization points (`SKYRL_DSV41_FAKE_QUANT=vllm_sm100`). Each fake-quantized point equals vLLM's own quantizer bit for bit (FlashInfer MXFP8, the NVFP4 compressed-KV writer, the window-KV writer, the indexer query). Its quantizers are separate kernels; on the 6-layer slice they cost 40% of the step, so report native's policy-training time with that in mind;
- both arms train with sequence parallelism at TP4 (the declaration's `trainer.sequence_parallel`);
- per-arm recomputation (IsoExec full per layer, native none) until the static-memory work (lane L7) lands; the target is none in both;
- one MLP chunk in both arms (the declaration's `trainer.mlp_chunks_for_training`; the cross-arm diff counts any other value as class c);
- IsoExec packs sequences where native pads them, still forced at TP4;
- the 189 GiB Engram tables live in host memory.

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
- The full-model activation peak at 1,728 rows is unmeasured. IsoExec has 14.5 GiB of HBM left before activations at 3×8 TP4, native 37.4. On a trainer OOM, keep `steps.jsonl` and `memory/*.jsonl` and report; do not shrink the microbatch, batch or utilization for one arm.

## Report back

The agent instructions' "Report back" list:

- the `$RUN_ROOT` result files;
- each arm's and rehearsal's records;
- per-node memory peaks;
- the W&B URLs (project `osdi-isoexec-v41-flash-lowbit-3x8`, group = `RUN_ROOT` basename);
- every commit, deviation and retry;
- the hosts and GPU UUIDs.

Add the first step's `policy/peak_mem_allocated_gb_max` for each arm, and native's per-step trainer-against-rollout gap.
