# Prebuild the JIT kernels of the DeepSeek V4.1 low-bit run

A DeepGEMM kernel that compiles inside a step stalls the step for about two seconds. In the four-card serving comparison of December 3, such compiles stalled each affected wave of the low-bit recipe by 4 to 15 seconds. IsoExec therefore launches every JIT kernel that its placement can form before it serves or trains. Each engine launches its list while it prepares its loaded rows, before vLLM's memory profile, warm-up and graph capture (`prebuilt_sweep.warm_engine`). The trainer launches its list once its rows are placed, before the checkpoint load and the first step (`prebuilt_sweep.warm_trainer`).

Both lists are derived from the checkpoint's config, the recipe and each side's placement and row bound, by the same rules the layers use to choose their kernels. They cover:

- the MXFP8 projections and their activation quantizer;
- wo_a's FP8 einsum, and wo_b on wo_a's codes;
- the BF16 decode-row GEMMs of the compressor and the indexer;
- the router at every row count.

The experts' MegaMoE kernels are not in the lists. The engine's workspace preparation compiles them itself, during the same preparation, at every tile geometry of the workspaces it places. On one host these are the dispatch workspace and, for steps of up to 128 rows, the replicated-input workspace. On an EP group that spans hosts they are the fixed-order path's single-rank workspaces. The trainer's experts must likewise be warmed while the trainer prepares, before the `train` seal point that follows its checkpoint load.

At TP4/EP4 with 4,096 rows per launch, the engine's list holds 15 signatures and 209 DeepGEMM kernels. One GPU sweeps them into an empty store in about seven and a half minutes, and the replay of the swept store takes a few seconds. In the sealed acceptance run on four B200 cards (December 3, empty store, then the sweep), each engine was ready about 1,100 seconds after it started and compiled nothing after the `serve` point. The model capture (`model_init.capture` in the cold-start record) took about 660 seconds of that on every rank. That was host CPU time spent on the 93,000 parameters export lifted, and two capture changes have since removed nearly all of it. The export's input guard no longer unlifts the parameters, and export no longer lifts the parameters the components own. Timed on one host's CPU, the release config's capture went from 716 seconds to 452 seconds with the first change and to 17 seconds with both. On the four cards, the next launch from the swept store (December 3) spent 21 seconds in the capture, and its engine was ready about 390 seconds after it started. Of that cold start, the warm of the swept list took 47 to 50 seconds on a busy host (20 to 23 seconds on a quiet one) and compiled nothing. The MegaMoE workspace preparation compiled its 7 tile geometries in about 21 seconds, and vLLM compiled about 135 Triton kernels in about 10 seconds during its warm-up and capture. Both write into the store, so a later launch on the same store loads them. Run steps 1 to 3 once per store before the first IsoExec launch on the four nodes. Run the rehearsal of step 4 once before the real run.

## 1. Set the environment

Add these exports to the IsoExec node environment on every node, and substitute the run's values. The engine values are the engines' `tensor_parallel_size`, EP degree, `max_num_batched_tokens` and `max_num_seqs`. The store is keyed by toolchain and source bytes, never by host or path, so the four nodes share one store on the shared mount.

**The trainer's side.** The trainer values are the trainer's Megatron TP and EP degrees and the bound the trainer runs with, which is the largest number of rows it warms its kernels to. On the four nodes the bound has one source, the deployment declaration's `trainer_max_tokens` (1,536). The recipe's launcher passes it as SkyRL's `trainer.max_tokens_per_microbatch` and as `isoexec.trainer_capture_max_tokens`, and `deployment sweep-args` passes it to the sweep as `--trainer-max-tokens`. Take the four-node sweep arguments from that declaration, as the recipe's runbook does (`docs/v41-flash-lowbit-multinode.md` on `v41-multinode-recipe`). They are `--engine 8:8 --max-num-batched-tokens 4096 --max-num-seqs 128 --trainer 1:32 --trainer-max-tokens 1536`, and the trainer runs at TP1 because TP1 is native's limit. At a trainer TP above 1, SkyRL pads each packed sequence to its THD alignment, align(tp, cp), which is 4 at TP4 without context parallelism. A bound must then be at least the budget plus (align − 1) times the largest number of sequences in a microbatch, or the trainer's export guard refuses a full microbatch. For example, at TP4 with a budget of 1,536 tokens, SkyRL's own derivation, max(budget × align, longest), gives 6,144 rows. The trainer's attention projections run on the right-padded view of a microbatch (its sequences times the longest of them), which the budget does not cap. A view above the bound attends in contiguous runs of its sequences, each within the bound and with the same bits, so no microbatch that SkyRL forms compiles after the warm.

```bash
export CODE=/shared/project/v41-code/IsoExec PY=/local/isoexec-runtime/venv/bin/python
export CKPT=/shared/models/DeepSeek-V4.1-Flash RUN_ROOT=/shared/results/v41-lowbit-run-01
export ISOEXEC_PREBUILT_DIR="$RUN_ROOT/prebuilt"
SWEEP=(-m isoexec.models.deepseek_v4_1_flash.prebuilt_sweep --config "$CKPT/config.json"
       --recipe sm100_lowbit_native --dir "$ISOEXEC_PREBUILT_DIR"
       --engine 8:8 --max-num-batched-tokens 4096 --max-num-seqs 128)    # engine TP:EP and its step bound
# the trainer's TP:EP and its bound, the declaration's trainer_max_tokens (the four-node recipe: TP1/EP32, 1,536)
SWEEP+=(--trainer 1:32 --trainer-max-tokens 1536)
# the torch extensions the V4.1 engine and trainer load (python -m isoexec.ops.prebuilt list: every label)
LABELS=deep_gemm_C,deepgemm_mega_ep_io,deepseek_v41_rows,detreduce_sm100,digest_sm100,dsa_attn,dsa_bwd,dsa_dualrail,dsa_indexer
LABELS=$LABELS,dsa_mqa,dsa_prims,dsa_topk,engram_sm100,fused_sm100,logprobs_sm100,logprobs_sm100_sampler,mhc_sm100
LABELS=$LABELS,mm_sm100,mmgen_sm100,moe_sm100,norms_sm100,router_sm100
```

## 2. Build the store on node 0

The extension build runs on CPUs. A process that loads an extension outside the list builds it into the store itself, which takes minutes. The rehearsal's seal refuses such a build after its seal point and names the extension. The sweep compiles both sides' lists on one GPU, because every kernel in the lists is local to its rank and compiles without peers.

```bash
cd "$CODE"
"$PY" -m isoexec.ops.prebuilt build --dir "$ISOEXEC_PREBUILT_DIR" --only "$LABELS"
CUDA_VISIBLE_DEVICES=0 "$PY" "${SWEEP[@]}" --sweep
```

The sweep writes `v41_sweep.json` into the store. For each signature, the record holds the largest row count it covers.

## 3. Verify the store on every node

Run the first two commands on every node after node 0 has finished. The replay launches every grid point again with compilation forbidden. If the store lacks a kernel, the replay fails with `ISOEXEC_PREBUILT_MISSING` and names the kernel. Last, the listing on node 0 prints every signature that the store's record lacks. It exits with 1 if any is missing.

```bash
"$PY" -m isoexec.ops.prebuilt verify --dir "$ISOEXEC_PREBUILT_DIR" --only "$LABELS"
CUDA_VISIBLE_DEVICES=0 ISOEXEC_PREBUILT_ONLY=1 "$PY" "${SWEEP[@]}" --replay
# node 0, last
"$PY" "${SWEEP[@]}"
```

## 4. Rehearse with the JIT seal, once

Before the real run, export `ISOEXEC_DG_JIT_SEAL=serve,train` in the IsoExec node environment before `ray start`. Then run one short IsoExec launch of the recipe, for example one update at a small batch, and remove the export afterwards. The seal sets two points:

- **`serve`:** an engine refuses any DeepGEMM or Triton compile after vLLM's warm-up and graph capture.
- **`train`:** a trainer refuses any compile after its preparation, that is, after its kernel warm and its checkpoint load.

A refused compile fails with `ISOEXEC_DG_JIT_SEALED` and names the kernel. Such a failure means the derived lists miss that kernel: report it, with the log line, before the real run.

On GLM-5.3 a sealed TP2 trainer found a TP merge whose first call is admitted by a compare against pik's P2P tree, which compiled that tree's FP32 kernels after the `train` point. This is not applicable to the four-node V4.1 trainer, which runs at TP1, and at a higher TP V4.1 completes its attention output on the prebuilt tree reducer and sums input gradients with `ordered_sum`, so it has no such admission path.

The engine seal point `load` is stricter. It refuses compiles from the end of `load_model`, so it also covers vLLM's profile, warm-up and capture. On a fresh store, however, it stops at vLLM's own Triton kernels, the model runner's and the attention metadata builders', which vLLM compiles during its JIT warm-up and capture in both arms. The V4.1 engine registers the builders' kernels with vLLM's JIT warm-up (`engine.register_metadata_warmups`), so none of them waits for the first prefill. Use `serve` unless the store's Triton cache already holds vLLM's kernels from an earlier launch.

vLLM's own sampler kernels are registered the same way. The IsoExec decode sampler serves plain decode steps, so vLLM's warm-up never draws through Model Runner V2's Gumbel-max kernel, and the warm-up's other sampling passes carry top-k/top-p without a seed, which V2 hands to FlashInfer. V2 samples a step itself when a request carries a per-request seed, when a logits processor rewrites its row (SkyRL asks for `min_tokens=1`, so the first token of every rollout), or when it uses min_p or more than one logprob. Such a step draws with `_gumbel_sample_kernel`. With top-k/top-p beside a seed or a greedy row, it first masks with vLLM's Triton top-k/top-p kernels, which vLLM itself registers only on ROCm and under speculative decoding. The engine's head registers both with vLLM's JIT warm-up (`vllm_patches.register_v2_sampler_warmups`). Without that registration, a cold Triton cache compiled them in the first such step, and the `serve` seal stopped there.

The real run does not set the seal. The replay has already shown that the store holds every derived kernel, and a seal would turn a kernel the lists missed into a failed run instead of a slower step. To see what an arm compiled, list the kernels written during it:

```bash
find "$ISOEXEC_PREBUILT_DIR/dg-jit/cache" -name kernel.cubin -newer "$RUN_ROOT/arm-start"
```

Here `arm-start` is a file touched when the arm starts. Every IsoExec engine also prints its cold-start record (`ISOEXEC_LOAD_TIMERS`). The record gives the warm's time (`dg_jit.warm.engine`), the DeepGEMM kernels committed since the process started (`dg_jit.compile`) and its Triton compiles (`triton.compile`).
