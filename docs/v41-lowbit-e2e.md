# DeepSeek V4.1 Flash low-bit GRPO: the one-node rehearsal

This is the dress rehearsal for the four-node paper run, whose launcher and runbook are the four-node recipe (`docs/v41-flash-lowbit-multinode.md` on branch `v41-multinode-recipe`). Both arms train DeepSeek V4.1 Flash in its release format, FP8 32x32 for the dense projections and FP4 1x32 for the routed experts, which is the precision native vLLM 0.33 serves. Native SkyRL pairs a Megatron BF16 trainer with native vLLM's low-bit rollout. IsoExec serves the same low-bit rollout and runs a trainer forward that is bitwise equal to it. The rehearsal runs the four-node driver, `examples/skyrl/run_v41_lowbit.sh`, on four B200s of one host, with a reduced-depth slice of the release checkpoint in place of the full model.

## Slice, layout and workload

The slice keeps the release's first three decoder layers at full width (hidden size 5,120, 64 heads, 384 routed experts of intermediate size 2,304, 6 per token), with the release embedding, head and Engram tables. `make_slice.py` builds it from the release shards, symlinking every shard it does not rename, so its codes and scales are the release's bytes. Three layers is as deep as the host allows. The optimizer state goes to disk in FP32 at 12 bytes per trained parameter, and the three layers already hold 40.8 billion routed parameters, so one arm's state is about 500 GB against the 570 GB free on `/raid`. A fourth layer adds 13.6 billion parameters and 163 GB and no longer fits.

Both arms run the four-node layout scaled to one node. One vLLM engine runs at TP4 with expert parallelism, and the Megatron trainer runs at TP1/EP4, because native SkyRL's V4.1 attention admits TP1 only. Training is colocated, the engine sleeps at level 2 between rollouts, and the optimizer state is on disk. The workload is 16 GSM8K prompts with 4 samples each and 256 generated tokens per sample, seed 42. The sealed rehearsal runs the IsoExec arm alone at trainer TP4/EP4 with `ISOEXEC_DG_JIT_SEAL=serve,train`.

The native runs with the fixes and the sealed rehearsal start their engines with `GPU_MEMORY_UTILIZATION=0.65` rather than the driver's 0.8 (the IsoExec TP1/EP4 run and the native run before the fixes used 0.8). Another user's RL job swings to 48 GB on one card, and vLLM refuses to start an engine on a card with less free memory than that fraction. The KV cache is `KV_BYTES` (8 GiB) either way, and no run preempted a request.

## Memory per GPU and phase

Peak GPU memory of the arm's own processes on each card, in GiB (process samples every 5 seconds), over every step. The native column is the run with all three native fixes. The four cards of a run agree to within 2 GB in each phase, so the table gives the range over cards and steps.

| Phase | IsoExec, trainer TP1/EP4 | Native, trainer TP1/EP4 | IsoExec sealed, trainer TP4/EP4 |
|---|---|---|---|
| init (load, warmup) | 112.9-114.5 | 97.2-99.0 | 112.9-113.5 |
| first sync | 52.1-52.4 | 51.7-52.1 | 40.3-42.5 |
| generate | 35.7-44.6 | 33.1-35.9 | 36.5-37.3 |
| score (old logprobs) | 45.4-95.7 | 44.4-89.2 | 45.7-51.5 |
| train | 112.5-117.5 | 98.2-105.1 | 108.2-111.6 |
| sync after a step | 92.9-98.8 | 51.4-89.3 | 84.7-89.8 |

The level-2 sleep frees 15.29 GiB per rank. IsoExec's exact sleep keeps 241 MiB of non-Parameter weights-pool bytes on the host across it.

## Results

Times are seconds. "Score" is the trainer's forward over the rollouts (old log-probs, the rollout audit), "train" the forward-backward plus the optimizer step against the on-disk state, and "sync" SkyRL's whole weight sync (trainer offload, engine wake, the transfer and the reload). The logprob difference is the mean absolute trainer-against-rollout log-prob gap over all 16,384 generated tokens.

**IsoExec** (trainer TP1/EP4, IsoExec commits through 4720d839, cards 5, 2, 3 and 0). The engine started from the swept prebuilt store in 6.4 minutes, the first sync included. Every step's rollout matched the trainer bit for bit, across three level-2 sleeps and three weight syncs.

| Step | Rollout tok/s | Generate | Score | Train (fwd-bwd + optim) | Sync (of it transfer) | Logprob diff | Tokens that differ | Loss | Grad norm |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 8,566 | 1.9 | 12.5 | 209.5 (31.3 + 178.2) | 21.0 (11.4) | 0 | 0 of 16,384 | -0.0600 | 0.412 |
| 2 | 6,379 | 2.6 | 6.8 | 190.0 (45.1 + 144.9) | 18.8 (10.9) | 0 | 0 of 16,384 | -0.0621 | 0.434 |
| 3 | 10,173 | 1.6 | 6.3 | 160.4 (23.7 + 136.7) | 130.2 (10.2) | 0 | 0 of 16,384 | -0.0589 | 0.416 |

The trainers' host memory did not grow over the steps. At the end of every step the four trainer processes together held 539.8 GB resident (523.1 GB of it shared, the file-backed frozen-parameter offload; 12.8 GB anonymous), with no locked or pinned pages.

**Native** (trainer TP1/EP4, SkyRL commit 5b52cc05, cards 5, 0, 3 and 4). The engine loaded its FlashInfer autotune cache (below) and the run reached its first rollout in 9.1 minutes, the first sync included.

| Step | Rollout tok/s | Generate | Score | Train (fwd-bwd + optim) | Sync (of it transfer) | Logprob diff | Tokens that differ | Loss | Grad norm |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1,737 | 9.4 | 27.4 | 217.6 (77.0 + 140.7) | 7.7 (5.5) | 0.312 | 16,384 of 16,384 | -0.0610 | 0.399 |
| 2 | 8,085 | 2.0 | 1.8 | 115.8 (46.6 + 69.2) | 65.6 (46.5) | 0.310 | 16,384 of 16,384 | -0.0616 | 0.389 |
| 3 | 2,837 | 5.8 | 10.9 | 194.8 (68.6 + 126.2) | 15.3 (9.8) | 0.305 | 16,384 of 16,384 | -0.0590 | 0.420 |

The gap holds at 0.31 across the level-2 sleeps and weight syncs, and the largest single-token gaps are 3.2, 3.0 and 3.4. That is native's trainer-against-rollout gap, a BF16 Megatron forward against the engine's FP8 and FP4 decode with its NVFP4 KV cache. Two measurements on the same slice show where it comes from. A fresh native engine's prefill scores a native run's step-1 rollouts 0.295 from that run's trainer, and the same engine's decode differs from its own prefill by 0.25 (0.247 at TP1, 0.298 at TP4/EP4; see the third native fix below). The trainers' host memory did not grow over the steps. At the ends of steps 2 and 3 the four trainer processes together held 376.0 GB resident (291.7 GB of it shared, 42.1 GB anonymous and 42.2 GB file-backed), with no locked or pinned pages. The step-2 sync's transfer took 46.5 seconds against 5.5 and 9.8 at the other steps. This run did not sample the host's page cache, so that sync is not attributed (the co-tenants of its cards are in the host notes).

**Native noise floor.** The native engine does not reproduce itself, and its own spread sets the floor any native-against-native comparison sits on. With byte-identical watched weights, its prefill scoring of the same 4,096 rollout tokens moved by 0.0 to 0.15 nats between sleep cycles (see the index fixes below). Its decode of a sequence differs from its prefill of the same sequence by 0.25 on average on a fresh engine. Neither number is a trainer-against-rollout gap.

**Native with the index fixes only** (SkyRL commit b2e5cf2d, cards 5, 4, 0 and 3). The engine's decode read a garbage SwiGLU clamp limit after every level-2 sleep (the third native fix below), so this run is not a valid training run either. Its gap was 1.501, 1.527 and 1.452 at steps 1 to 3 (largest single-token gaps 9.3, 10.3 and 8.1), with rollout rates of 1,961, 2,290 and 3,636 tokens per second.

**Native before the fixes** (cards 3, 4, 1 and 2). Every weight sync after a level-2 sleep served a permutation of the trained weights (see the next section), so this run records only the cost of the native path, not a valid training run.

| Step | Rollout tok/s | Generate | Score | Train (fwd-bwd + optim) | Sync (of it transfer) | Logprob diff | Tokens that differ | Loss | Grad norm |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1,532 | 10.7 | 289.7 | 463.8 (310.5 + 153.3) | 48.3 (28.7) | 10.05 | 16,384 of 16,384 | -0.0643 | 0.791 |
| 2 | 2,193 | 7.5 | 4.5 | 281.6 (127.8 + 153.8) | 150.9 (15.5) | 9.96 | 16,384 of 16,384 | -0.0650 | 0.709 |
| 3 | 12,571 | 1.3 | 19.7 | 231.3 (76.2 + 155.1) | 77.8 (31.4) | 10.06 | 16,384 of 16,384 | -0.0654 | 0.647 |

**IsoExec, sealed** (trainer TP4/EP4, `ISOEXEC_DG_JIT_SEAL=serve,train`, IsoExec commits through b0c6f4ec, cards 5, 4, 3 and 0). The run reached its first rollout in 6.5 minutes, the first sync included. Both steps matched bit for bit, no process refused a compile after its seal point, and no pik collective fell back.

| Step | Rollout tok/s | Generate | Score | Train (fwd-bwd + optim) | Sync (of it transfer) | Logprob diff | Tokens that differ | Loss | Grad norm |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 10,722 | 1.5 | 6.1 | 261.9 (89.9 + 172.0) | 15.2 (8.3) | 0 | 0 of 16,384 | -0.0608 | 0.405 |
| 2 | 9,927 | 1.7 | 8.4 | 161.9 (56.2 + 105.6) | 16.7 (8.9) | 0 | 0 of 16,384 | -0.0624 | 0.396 |

The prebuilt store gained 436 files during the run, and their write times place them against the seal points. The engines compiled vLLM's sampler kernels (top-k/top-p, Gumbel sampling) and the indexer's decode metadata kernel during their warmup, before the `serve` seal. The trainers compiled five Triton kernels and recorded their DeepGEMM shapes while loading, before the `train` seal. The one write after a seal point was not a compile. At the first training forward, inductor found SkyRL's entropy reduction (`_VocabParallelEntropy`, a `torch.compile(dynamic=True)` multiply-and-sum) in its FX graph cache, which the native run had filled, and its Triton bundler copied the bundled kernels into the Triton cache directory, the store. The bundler's `tmp.<uuid>` directory left in the store marks that path.

That cache hit hid two holes in the seal, and both are fixed (see "The train seal with an empty inductor cache" below).


**Native start-up.** On its first start the native engine autotuned FlashInfer's kernels for 30 minutes (13:14:18 to 13:44:32), part of a 38.6-minute initialization, and saved 140 configurations per rank under `$XDG_CACHE_HOME/vllm/flashinfer_autotune_cache/0.7.2.post1/100a/<config hash>`. The second start with the same configuration loaded those 140 configurations on every rank and tuned nothing ("Config cache hit ... source=config file").

**Weight-sync time.** One sync stalled. The step-3 sync of the IsoExec TP1/EP4 run took 130.2 seconds, of which the transfer took 10.2, while every other sync of both IsoExec runs took 15 to 21 seconds. During the stall the trainers' GPU memory drained slowly with their SMs idle, their resident host memory stayed flat at 539.8 GB, and nothing was written to the page cache or to `/`. Meanwhile the host's anonymous memory grew from 184 to 443 GB in two minutes and stayed there after the run's processes exited, so another process on the shared host allocated it. The native run before the fixes had one sync of the same kind (150.9 seconds at step 2, 15.5 of it transfer). The native run with the index fixes and the sealed rehearsal sampled the host every second through all seven of their syncs, which took 15 to 39 seconds. Dirty page-cache memory peaked at 71 GB in the sealed run and 128 GB in the native run, below the kernel's background writeback threshold (about 190 GB at this host's free memory) and far below its throttling threshold (about 380 GB), and less than 0.1 GB was ever under writeback. The trainers' threads blocked in the kernel only one at a time, in the NVIDIA driver's `os_acquire_rwlock`. The stall therefore did not come from dirty-page throttling or from the driver, and it did not recur.

## Fixes the rehearsal needed

### Native: three sleep-mode fixes before native SkyRL trains on the weights it serves

All three are one upstream vLLM 0.33 bug class. A device tensor is made at the load, inside the sleep-mode weights pool and outside every parameter and buffer, and a level-2 sleep discards it while nothing rebuilds it. The first two broke the weights every sync loads. The third broke only the decode CUDA graphs. All three fixes are in SkyRL's vLLM overlay (`patch_reload_index_tensors.py`) and run only on the weight-sync path.

#### The reload's index tensors

Native SkyRL served a permutation of the trained weights after every weight sync that followed a level-2 sleep. In the colocated recipe that is every sync, the first one included, so the first native rehearsal had a mean trainer-against-rollout logprob gap of 10.05, 9.96 and 10.06 nats at steps 1 to 3 (16,384 of 16,384 tokens differ).

The cause is two index tensors that vLLM 0.33's DeepSeek V4.1 path makes on the device during the load. They live in the sleep-mode weights pool, outside every parameter and buffer. A level-2 sleep discards that pool. Neither the worker's buffer save and restore (`vllm/v1/worker/gpu_worker.py:301-312`) nor the layerwise reload rebuilds them, and the reload gathers the weights it loads by them.

- FlashMLA mega attention. `permute_on_load` (`vllm/models/deepseek_v41/common/ops/fused_layout.py:65-74`) wraps the `wq_b` and `wo_a` weight and scale loaders in a gather by `perm`. `DeepseekV4MegaAttnAttention.__init__` (`vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py:189-195`) builds that perm under the model's CUDA device context.
- MXFP4 TRT-LLM preparation. `Mxfp4MoEMethod._cache_permute_indices` (`vllm/model_executor/layers/quantization/mxfp4.py:162`) keeps FlashInfer's device-resident shuffle row indices (`get_w2_permute_indices_with_cache`) from the first load. The preparation reuses them at every reload (`vllm/model_executor/layers/fused_moe/oracle/mxfp4.py:1055-1120`).

This is the same class of bug as the one SkyRL's own `patch_moe_kernel_constants` already handles, FlashInfer CUTLASS per-expert constants that a level-2 sleep zeroes. The difference is that these two tensors are read during the reload, so they have to be repaired before it rather than after it. The fix is in SkyRL's vLLM overlay (`patch_reload_index_tensors.py`, SkyRL commit b2e5cf2d). The worker makes the mega-attention loaders close over a host copy of the perm, and both receive engines empty the MXFP4 permute cache before every full weight update, so the reload's preparation rebuilds it from the weight shapes as the first load did. Neither change touches the level-1 or steady-state paths.

The diagnosis ran on one native engine (TP2/EP2, the three-layer slice). Each stage sleeps, wakes, pushes the same trainer export through SkyRL's receive lifecycle, and scores the same 4,096 rollout tokens. After a level-1 wake every index tensor equals its load-time copy. After a level-2 wake all 12 mega-attention perms (110,964 elements) and all 12 MXFP4 cache tensors (58,356 elements) differ from it.

| Stage | Repair before the push | Mean logprob gap to the load's scoring |
|---|---|---|
| L1 | none (level-1 sleep) | 0.061 |
| L2 | none | 11.28 |
| L2m | MXFP4 permute cache emptied | 11.32 |
| L2a | mega-attention perm from its host copy | 0.032 |
| L2f | both | 0.15 |
| L2f2 | both, a second level-2 cycle | 0.0 (4,096 of 4,096 bitwise equal) |

After L2f and L2f2 the watched layer's `wq_b`, `wo_a` and routed-expert `w13` and `w2` weights and scales are byte-identical to the level-1 reload's. Two candidates were ruled out on the way. Pushing the checkpoint's `ffn.gate.bias_vl` with the export (so that every layer completes its layerwise reload) left the gap at 11.78. `bias_vl` is the router's image-token bias, which text tokens never read. Refilling the TRT-LLM MXFP4 experts' `gemm1_*` constants in place also changed nothing here. That check refilled the tensors of the experts object the reload had just built, while the decode graphs read the load's (see the third fix below), and these stages compare prefill scoring only.

Native vLLM's scoring is not reproducible run to run. With byte-identical watched weights, L1, L2f and L2f2 scored 0.061, 0.15 and 0.0 against the load's scoring. That spread is the native engine's own noise floor on this slice.

#### The decode graphs read the load's MoE clamp limit

With the two index fixes, native's trainer-against-rollout gap fell from 10 nats to 1.50, 1.53 and 1.45 at steps 1 to 3. That level is not native's precision. A fresh native engine teacher-forcing a native run's step-1 rollouts scores them 0.295 from that run's trainer (TP4/EP4, the same 16,384 tokens), and the standalone native trainer reproduces the e2e trainer's log-probs exactly (gap 1.479 to the rollout either way). Only the rollout's own log-probs were off, and they were produced by decoding after a level-2 sleep and a weight sync.

The cause is a third load-time tensor in the weights pool, read only by the decode CUDA graphs. Every weight sync's reload runs `Mxfp4MoEMethod.process_weights_after_loading`, which rebuilds each MoE layer's kernel (`_build_moe_kernel`, `vllm/model_executor/layers/quantization/mxfp4.py:866-877`). The new experts object's `__init__` (`TrtLlmMxfp4ExpertsBase.__init__`, `vllm/model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py:62-88`) makes new per-expert `gemm1_alpha`, `gemm1_beta` and `gemm1_clamp_limit` tensors on the device. For V4.1 only the clamp limit is set, `swiglu_limit` 10.0 for each local expert, and the kernel passes it to `trtllm_fp4_block_scale_moe` (`trtllm_mxfp4_moe.py:253`). Steps that run without a CUDA graph read the attribute at each call, so they read the new tensor. The decode graphs captured at startup (FULL, for batches up to 128 tokens) baked in the address of the load's tensor, which stays allocated in the weights pool. After a level-1 sleep that pool comes back intact and the old tensor still holds 10.0. A level-2 sleep discards it, the worker's buffer save and restore (`vllm/v1/worker/gpu_worker.py:306-312, 352-357`) does not cover it, and no reload writes it, so after the wake only the graphs read garbage as the clamp limit. Prefill batches here exceed the 128-token capture size and run without a graph, which is why the engine's prefill matched the trainer while its decode did not.

This is the same class of bug as the index tensors and SkyRL's `patch_moe_kernel_constants`, and it is an upstream vLLM bug (vLLM 0.33 rebuilds an object whose device tensors a CUDA graph captured). It has not been reported upstream. The fix is in the same SkyRL overlay (`patch_reload_index_tensors.py`, SkyRL commit 5b52cc05). Both receive engines record each quant method's experts constants once, before the first reload, which are the tensors the startup graphs captured. After every reload they copy the rebuilt object's values into those tensors and point the object at them, so the graphs and the eager path read one tensor that each reload refills. A rebuilt object whose constants differ from the recorded ones in presence, shape, dtype or device raises. Nothing changes on the level-1 or steady-state paths.

The localization ran on one native engine at TP1 (the three-layer slice, FULL_AND_PIECEWISE graphs up to 128 tokens). Each stage pushes the same trainer export through SkyRL's receive lifecycle, then generates 4 samples of 256 tokens for each of the 16 prompts (temperature 1, seed 42) and teacher-forces the generated sequences. The table gives the mean absolute gap between the engine's decode log-probs and its own prefill log-probs over the 16,384 generated tokens.

| Stage | Decode against own prefill |
|---|---|
| fresh after the load | 0.246 |
| level-1 sleep, push | 0.248 |
| level-2 sleep, index fixes, push | 1.548 |
| the same with cudagraph mode `NONE` | 0.255 |
| level-2, index fixes, all 42 non-parameter weights-pool blocks restored from a pre-sleep copy | 0.254 |
| level-2, index fixes, only the three `trtllm_mxfp4_moe.py:82` blocks restored | 0.2539 |
| level-2, index fixes, other owners' blocks restored (model state; the model's own non-parameter tensors and mHC; sampler, structured outputs and Engram) | 1.512, 1.459, 1.556 |
| fresh after the load, a second engine with the SkyRL fix | 0.2473 |
| level-2, index fixes and the SkyRL fix, first cycle | 0.2469 |
| the same, a second level-2 cycle | 0.2480 |

Restoring only the three clamp blocks (one per layer, 384 FP32 values of 10.0 each) gives the same gap as restoring all 42 blocks. The last three rows push through SkyRL's own receive lifecycle (`SkyrlReceiveLifecycleMixin`'s start and finish). In both level-2 cycles the reload rebuilt all three layers' experts objects, and each object's clamp limit was the load's tensor, at the load's address, holding 10.0.

The census needed the allocator, not the garbage collector. vLLM freezes the collector's heap after the load (`gc.freeze`), so `gc.get_objects` returns none of the model's tensors and finds no load-time tensor outside the parameters and buffers. The harness instead started the CUDA caching allocator's history (`torch.cuda.memory._record_memory_history(enabled="state", stacks="python")`) in the worker before the load and took `torch.cuda.memory._snapshot()` after it. Every allocated block in the sleep-mode weights segments that does not start at a parameter or buffer storage, with the Python stack that allocated it, gave 42 blocks (168 MB). The restore stages bisect those owners. An earlier check that refilled the experts' constants in place from their quant config changed nothing, because it refilled the new object's tensors, which the graphs never read.

### IsoExec: SkyRL's frozen-parameter offload restored stale low-bit operands

The IsoExec arm refused at step 2 after a bitwise step 1. The engine held exactly the trainer's stream (`[ISOEXEC-WEIGHT-SYNC] PASS` on every rank after the step-1 sync), and the refusal came from the trainer's forward. SkyRL's `offload_megatron_model_to_cpu` treats every `requires_grad=False` parameter outside the DDP buffers as frozen. It keeps the first host copy of each one and restores that copy at every backload. The V4.1 trainer's FP8 and FP4 codes and scales are such parameters, re-encoded in place from the trained masters after each step. After the colocated engine generated, the step-2 forward therefore ran on the load's codes while the engine ran the step's. IsoExec commit 5424ce84 makes the trainer's step hook drop SkyRL's host copy of every operand the step re-encodes, so the next offload copies the new bytes.

### The train seal with an empty inductor cache

The sealed rehearsal passed because the native run had already filled the inductor cache. With an empty one, two things would have gone wrong.

First, SkyRL's entropy compiles at the first training forward, after the `train` seal. Its `torch.compile(dynamic=True)` region does not compile once for every call. Dynamo specializes on whether the operand is a view, and on any equality between sizes, strides and offsets that happens to hold at the compile (duck sizing), and a later call without that equality compiles again. SkyRL passes the whole packed logits, their sequence chunks and the padded path's action slice. The trainer now compiles the entropy at the model build, before the seal point (`warm_entropy` in `isoexec/integrations/skyrl/megatron.py`). It calls the entropy on whole training logits and on views at offset zero and past it, all of whose sizes, strides and offsets differ. The warm runs on every IsoExec trainer, sealed or not. It takes about 4 seconds.

Second, the seal did not refuse an inductor compile at all once inductor's compile workers were running. Inductor compiles a region's Triton kernels in a pool of worker processes, and the workers keep the environment they started with. Any `torch.compile` before the seal starts the pool, so its workers never saw the seal and compiled past it. The seal now makes inductor compile in the sealing process from that point on (`compile_threads = 1` in `prebuilt_env.seal`), where the Triton cache manager refuses the kernel.

The fixes are IsoExec commits ea24fa24 (the seal) and 7863a192 (the warm). The tests ran on one card with a TP1 group, an empty store and an empty inductor cache, and with the worker pool started before the seal, as in a trainer. Without the warm, the first entropy call after the seal is refused (`JitSealed ... triton kernel triton_red_fused_mul_sum_0`). With it, nothing compiles after the seal in SkyRL's own entropy calls at other sizes, on the padded path's action slice, on the packed path's sequence chunks and on whole packed logits. Before the seal fix, the same post-seal compile went through without a refusal. The warm's kernels include both entropy kernels that every earlier IsoExec run of the rehearsal put in the store.

## Facts for the four-node recipe

The four-node launcher and runbook live with the recipe (branch `v41-multinode-recipe`). These are the facts from this rehearsal that the recipe needs.

- Code. IsoExec branch `v4.1_lowbit_e2e` at 8a24050e or later, the recipe head (`v4.1_lowbit_e2e` fast-forwarded to the integration branch `v4.1_lowbit_e2e_int` after the rehearsal's runs). It has the stale-operand offload fix (5424ce84), the BF16 byte table for the routed-expert backward (4720d839), `GPU_MEMORY_UTILIZATION` as the engines' startup budget (b0c6f4ec), the seal fix and entropy warm (ea24fa24, 7863a192), and the CUDA 13.0 builds of the DSA leaf and indexer that the four-node cluster's toolkit needs (b4a4dc60, 23a0b205). The rehearsal's IsoExec runs ran at 4720d839 and b0c6f4ec, before the DSA kernel changes. Native SkyRL needs branch `v41-lowbit-e2e-skyrl` at 5b52cc05 or later (worktree `/tmp/akj2-v41-lowbit-e2e-skyrl`; b2e5cf2d has only the first two fixes). Its `patch_reload_index_tensors.py` keeps the V4.1 reload's index tensors and the MoE experts' clamp limit valid across a level-2 sleep. Without b2e5cf2d every native weight sync after a level-2 sleep serves permuted weights, and without 5b52cc05 the native decode after a level-2 sleep reads a garbage SwiGLU clamp limit (trainer-against-rollout gap 1.5 nats instead of 0.31).
- Trainer memory. The low-bit trainer keeps no derived copy of its codes on the GPU (cb77edcf, f54dc3b6, 1499f2c9). The BF16 decode of each FP8 projection that the straight-through backward multiplies with, the MegaMoE operands of the rank's routed experts and shared expert, and wo_a's FP8 operand permuted for `fp8_einsum` are each derived by the call that uses them and kept by none. Under the IsoExec arm's layer recompute (`trainer.gradient_checkpointing`) one layer's decodes, about 0.25 GiB, live from that layer's recompute through its backward, and one MoE call's operands, about 0.26 GiB at 12 experts, live for that call. At 4x8 this takes the recipe's static estimate from 175.65 to 155.91 GiB per GPU, which leaves 23.15 GiB against native's 37.85, and it also removes wo_a's operand, 1.29 GiB per GPU that the estimate did not count. The time it costs a rank per step at 4x8 (6 training microbatches, 40 layers, 12 experts) is about 720 packs, 240 layer decodes and 720 wo_a operands. Timed one by one at the full model's sizes they take 0.37, 0.8 to 1.0 and 0.08 ms of device time and 0.49, 0.4 and 0.05 ms of host time, so about 0.55 s per step when the host runs ahead of the device and at most about 1.0 s when it does not. 1499f2c9 hands the routed codes to DeepGEMM's gate/up interleave as int64 instead of int8, which takes a 12-expert pack from 0.97 to 0.37 ms of device time with the same bytes. On the six-layer slice the same model predicts the measured cost. With the recompute at TP1/EP1, where a rank packs all 256 experts, the forward and backward took 3.86 s against fcd7f97b's 3.46 s, with 82 ms more kernel time and 405 thousand more host ops, almost all of them the pack's per-expert views. Logprobs, gradients, post-step parameters and the weight stream are bitwise fcd7f97b's at TP1/EP2, and the logprobs and gradients are at TP1/EP1 with and without the recompute.
- `GPU_MEMORY_UTILIZATION`. Use 0.65 on hosts that other users share. vLLM refuses to start an engine on a GPU whose free memory is below that fraction of its capacity, and a co-tenant here swung to 48 GB on one card. The KV cache is set by `KV_BYTES` (8 GiB here), so the fraction changes only the start-up check.
- Contamination retries. Two of vLLM's checks read the device's free memory, so a co-tenant's allocation can fail them without anything being wrong with the run. One is the start-up check above ("on startup is less than desired GPU memory utilization"). The other is the level-2 sleep's assert ("Memory usage increased after sleeping", `vllm/v1/worker/gpu_worker.py:334`). A run that failed either was moved aside with its optimizer and frozen-offload directories removed, and retried after 90 seconds, up to four tries (`/raid/user_data/akj2/v41-lowbit-bench/e2e/scripts/chain3.sh` and `chain4.sh`). Any other failure was not retried.
- FlashInfer autotune cache (native arm). The first start of a native engine autotuned FlashInfer's kernels for 30 minutes and saved 140 configurations per rank under `$XDG_CACHE_HOME/vllm/flashinfer_autotune_cache/0.7.2.post1/100a/<config hash>`. A later start with the same engine configuration loaded them and tuned nothing (initialization 5.8 minutes against 38.6). The hash depends on the engine configuration, so the four-node engines tune once on their first start unless the cache from a start with the same configuration is in place. Keep `XDG_CACHE_HOME` on persistent storage.
- The train seal and the entropy warm. A sealed IsoExec run (`ISOEXEC_DG_JIT_SEAL=serve,train`) no longer depends on a warm inductor cache. The trainer compiles SkyRL's entropy before its seal point on every start, and the seal forces inductor's compiles into the sealed process. A shared `TORCHINDUCTOR_CACHE_DIR` is not needed for the seal to hold. The prebuilt store still comes from the sweep in `docs/v41-lowbit-prebuilt-kernels.md`, run at the recipe head with the cluster's toolkit. The rehearsal's store was swept before the DSA kernel changes, so it has to be swept again.
- Padded encoder rows and their weight gradients. The encoder layers attend on a microbatch's sequences right-padded to the longest, in runs of whole sequences whose padded rows stay within `trainer_max_tokens` (`training.SequenceRows.runs`), so the weight gradients of their attention projections reduce over those padded rows and their bits depend on which sequences share a microbatch, through its longest sequence and its run split. This falls under the backward ruling of November 19, 2026, which asks the backward for run-to-run determinism and not for batch-composition invariance. At a fixed microbatch composition TP and EP change neither the padding nor the run split, so TP and EP invariance is unaffected, and `test_padded_view_runs_have_the_bits_of_the_whole_view` covers the forward and the activation gradients across run splits.
- Ray on these hosts. Ray counted `/dev/vfio/<N>` as a TPU and sometimes registered no GPU. The driver exports `TPU_VISIBLE_CHIPS=` (set and empty) before Ray starts.
- Between phases on one card, wait for the previous trainer process to exit. It can stay in the kernel for minutes while DeepGEMM's MLOPart MPS daemon shuts down.

## Host notes

- Ray counts every `/dev/vfio/<N>` group as a TPU chip, and about one start in three registered `TPU: 1` and no GPU here. The driver exports `TPU_VISIBLE_CHIPS=` (set and empty).
- After its last output a trainer process can stay in the kernel for minutes while DeepGEMM's MLOPart MPS daemon shuts down, holding its card. Wait for it to exit between phases.
- Other users' jobs shared the cards throughout the runs, so the rollout and step times above are not a performance comparison of the arms. An RL job on card 3 held up to 47 GB and kept the card at up to 100% SM in every phase. Benchmark generations on card 5 held up to 10.4 GB at up to 100% SM. Kernel benchmarks on card 4 (during the native run with the index fixes) ran at up to 100% SM, and small test processes ran on card 0. During the native run with all three fixes, the RL job held 47.6 GB on card 0 (a vLLM worker) and 27.4 GB on card 4 (its engine, at up to 100% SM), another user's generation job held up to 10.6 GB on cards 4 and 5, and small test processes ran on cards 0 and 3.
- Two of vLLM's own checks read the device's free memory, so another process on the same GPU can fail them. The engine refuses to start when the GPU has less free memory than `GPU_MEMORY_UTILIZATION` of its capacity, and the level-2 sleep asserts that the device's free memory grew (`vllm/v1/worker/gpu_worker.py:334`). The RL job on card 3 failed each of them once here, the second when it allocated 30 GB during the native engine's first sleep.
