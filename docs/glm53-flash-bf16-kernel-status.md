# GLM-5.3-Flash BF16 kernel validation on B200

The serving measurements use weights from the official 45-layer BF16 release. Tests that load layers 0–3 exercise the distinct tensor geometries with their released parameters. The model contains 34 KDA and 11 sparse attention blocks. Three feed-forward blocks are dense and 42 route to experts. The four-GPU throughput benchmark loads every layer.

[Operator-by-operator coverage, performance exceptions and unmeasured scopes](glm53-flash-bf16-operator-coverage.md)

## Current serving and training evidence

The B200 serving-mode comparisons below ran the released layer 3 weights in `torch.inference_mode()`, using two sets of actual GSM8K prompt activations and a 4,096-token engine budget. The single-GPU rows include routing, shared and routed experts, and the policy combine. Both inputs matched the independent schedule output byte for byte. Times are CUDA graph medians over nine clean paired rounds.

| Input rows | Previous router and MegaMoE µs | Integrated shared router and MegaMoE µs | Stock TRT-LLM µs |
| ---: | ---: | ---: | ---: |
| 1 | 116.24 | 111.31 | 83.01 |
| 8 | 397.00 | 395.29 | 357.86 |
| 128 | 1,757.73 | 1,756.56 | 1,670.70 |

[Small-token MoE candidates and same-run persistent controls](glm53-flash-bf16-direct-slots.md)

The independent measurement of the previous router path at 128 rows was 1,758.61 versus 1,671.22 µs, a ratio of 1.0523. In a separate three-replay Nsight Systems trace at one row, the shared router took 11.46 µs, packing took 1.60 µs and the persistent MoE kernel took 93.89 µs. The original router took 15.17 µs. Kernel-node measurements use the captured graph and the profiler's own run. [Per-round timings, provider identities, numerical checks and graph-node events](glm53-flash-bf16-persistent-moe.jsonl)

The shared router also ran through the normal scheduler with the large-row KDA and persistent experts. The four-layer GSM8K qualification reached 128 simultaneous requests, generated 4,096 tokens with the reference token digest, and observed three piecewise graph replays. The cold, warm and reset cases matched the trainer's sampled token and FP32 logprob bits. For the previous router at M1024 and M4096 prefill, the whole MoE in inference mode measured 1.080× and 1.062× the stock latency with CUDA graphs, or 1.048× and 1.036× eager. [Scheduler and graph records](glm53-flash-bf16-persistent-moe.jsonl) · [Paired prefill timings by round](glm53-flash-bf16-kernel-cost.md)

At 128 decode requests, the official TP4-shaped KDA layer took 117.42 versus 84.93 µs on one B200. The two IsoExec kernels for the recurrent row and state update took 41.25 and 33.44 µs in a separate profiler run. The stock fused recurrence took 46.69 µs. The 45-layer model uses KDA 34 times. Physical full-model throughput requires a separate measurement. [KDA layer and production serving observations](glm53-flash-bf16-attention.md)

The TP4-shaped sparse-attention trainer backward now keeps each key's ordered FP32 gradient in registers. The causal selector also supplies a host-known bound on unused trailing slots for each query chunk. At 512 tokens the operator measured 1,156.61 versus 1,460.54 µs stock. At the recipe's 1,536-token limit it measured 3,728.03 versus 3,596.93 µs. Both are nine-round isolated B200 medians. The previous implementation took 8,446.82 µs at 1,536 tokens on the same card. The forward output, input gradients, latent gradient and named projection-weight gradient matched the previous scheduled implementation word for word across all four supported head counts, padding and FP8 cache conversion. The model contains 11 sparse blocks. [Timings, launch counts and policy checks](glm53-flash-bf16-kernel-cost.md) · [Four-node launch and qualification](glm53-flash-bf16-four-node.md)

## Independent row counts and policy declarations

One B200 ran the complete BF16 layer 3 MoE on the released weights, with reproducible normal activations and a fixed engine capacity of 4,096 tokens. The runtime row count and the deployment's declared target batch varied independently. The gate/up and down leaf counts came from each declaration. Two replacement inputs per case matched the policy reference exactly. Each native graph matched its own eager forward, and its profiled TRT-LLM tactic was observed before capture.

| Runtime rows | Declared batch | Gate/down leaves | Mode | IsoExec µs | Native µs | Ratio of medians | Paired range |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 23 | 271 | 1/1 | decode graph | 909.67 | 855.10 | 1.064× | 1.062–1.066× |
| 95 | 37 | 2/1 | decode graph | 1,656.58 | 1,576.57 | 1.051× | 1.049–1.052× |
| 353 | 271 | 1/1 | prefill eager | 2,032.32 | 1,917.70 | 1.060× | 1.057–1.063× |
| 353 | 271 | 1/1 | prefill graph | 2,013.97 | 1,841.56 | 1.094× | 1.092–1.096× |
| 1,193 | 37 | 2/1 | prefill eager | 2,146.85 | 2,037.96 | 1.053× | 1.047–1.061× |
| 1,193 | 37 | 2/1 | prefill graph | 2,123.78 | 1,957.11 | 1.085× | 1.082–1.090× |
| 2,467 | 271 | 1/1 | prefill eager | 2,358.68 | 2,213.71 | 1.065× | 1.056–1.078× |
| 2,467 | 271 | 1/1 | prefill graph | 2,355.12 | 2,154.63 | 1.093× | 1.078–1.110× |

Each row contains nine interleaved single-tenant rounds, with five calls per arm per round. The five graph medians lie between 1.051× and 1.094× native. At 2,467 rows the slowest paired round reached 1.110×. The one-row measurement above remains at 1.341×. These layer timings exclude other layers, distributed transfers and the serving frontend. [Native tactics, independent activation seeds, program digests and all paired rounds](glm53-flash-bf16-persistent-moe.jsonl)

The trainer selector uses actual per-expert row counts and device occupancy. In ten held-out local-owner cases, nine medians met 1.10× native and the 18-expert, 4,097-row uniform case took 1.177×. [Training forward and backward measurements, including gradients and route counts](glm53-flash-bf16-actor-owner-layout.md)

## Earlier isolated serving comparisons

| Operator and shape | IsoExec | Stock native | Time ratio | Scope |
| --- | ---: | ---: | ---: | --- |
| Layer 3 MoE, M128 decode, single B200 | 1,840.16 µs | 1,639.40 µs | 1.1225× | Same-process ablation on GPU 5, 12 paired graph rounds (1.1156–1.1263×). GPU 1 measured 1.0854× with the same protocol, following an earlier five-round result of 1.0843×. |
| Layer 3 MoE, M256 prefill, single B200 | 1,929.23 µs | 1,775.76 µs | 1.0864× | Same-process ablation on GPU 4, 12 paired graph rounds (1.0835–1.0889×). An earlier five-round run gave 1.0846×. |
| KDA prefill, 16 local heads, eight 128-token chunks | 158.14 µs | 81.76 µs | 1.934× | Local recurrence including gates and state write versus stock FlashKDA, nine clean rounds. Output-relative L2 of 0.00623, IsoExec repeatable. |
| KDA ordinary decode, 16 local heads, 64 requests | 70.72 µs | 67.36 µs | 1.050× | Local recurrence versus stock vLLM recurrent KDA, nine clean rounds. Output-relative L2 of 0.00429. Closing a 64-token chunk needs separate timing. |

The MoE measurements include routing and the shared expert. Both providers use released layer 3 weights, 288 routed experts, eight selections per token and seeded BF16 hidden rows. The same-process ablation rotates all five versions and the stock native implementation on the same physical card. Each graph round averages five replays. The native arm uses the same FlashInfer tactic and native ATen settings across all stages of each shape.

| Layer 3, CUDA graph, µs | M128 decode | M256 prefill |
| --- | ---: | ---: |
| Stock vLLM TRT-LLM BF16 | 1,639.40 | 1,775.76 |
| Original grouped projection with host dispatch | 2,431.15 | 2,771.03 |
| Same projection captured in one graph | 2,368.24 | 2,712.38 |
| Fused activation and ordered combine, separate from the generic projections | 2,252.49 | 2,526.08 |
| Sparse 32-row tile, activation still separate | 1,860.38 | 1,953.27 |
| Sparse 32-row tile, activation in FC1 epilogue | 1,840.16 | 1,929.23 |

Changing the sparse projection layout saved 392.11 µs at M128 and 572.81 µs at M256. This comparison changes the tile orientation and pipeline geometry together. Fusing FC1 with the clamped activation then saved 20.22 and 24.04 µs. The final eager medians were 1.0784× and 1.0464× native respectively. M128 exceeded the 10% graph overhead target on GPU 5. The earlier cross-process series on GPU 1 measured 2,367.84 µs against 1,635.18 µs stock for the original path and 1,773.83 µs against 1,635.97 µs for the final path. A repeat of the full ablation on GPU 1 gave 1,637.12 µs for native and 2,390.90, 2,317.55, 2,206.73, 1,790.74 and 1,776.98 µs for the five IsoExec versions. The 12-round final ratio was 1.0854×. The ablation explicitly selects each projection layout. For direct BF16 inference the SM100 provider selects its sparse tile from the weight geometry, scheduled K leaves and routed rows per expert. On B200, graph replays at M128, M256 and M1024 retained the current weights after replacing their storage across both descriptor layouts. The measurements exclude inter-rank returns and the rest of the model. [Same-process rounds, numerical checks and binary hashes](glm53-flash-bf16-moe-ablation.jsonl) · [Earlier controls and cross-provider differences](glm53-flash-bf16-moe-layer.jsonl)

Both M128 inputs and both M256 inputs match the independent IsoExec schedule word for word. At M128 the two providers selected the same expert sets for all 256 token rows across both inputs. Their output relative L2 was 0.00493. At M256 they differed on one of 512 token rows. That row accounted for 96.1% of the squared error in its input, yielding relative L2 of 0.02503 for that input and 0.00494 for the other. [Router and output comparisons](glm53-flash-bf16-moe-layer.jsonl)

The same released layer also has a persistent two-CTA candidate derived from the V4.1 BF16 MegaMoE kernel. The GLM projection evaluates the two independent FP32 gate/up roots, rounds at the declared activation and down-projection boundaries and accumulates the weighted experts in global-ID order. At M256 prefill it took 1,889.88 µs versus 1,772.71 µs (1.0661×). At M1024 it took 2,067.39 µs versus 1,917.23 µs (1.0783×). Both comparisons used nine clean interleaved graph rounds on GPU 3, five replays per round and a serial policy oracle on two changing inputs. At M128 the observed 1,728.56 µs versus 1,639.22 µs (1.0545×) came from a process whose working checkout advanced after launch. That row is exploratory. On GPU 0, M4096 prefill measured 2,878.21 µs versus 2,779.79 µs, a median ratio of 1.0354× over nine clean paired rounds. Individual ratios ranged from 0.9696× to 1.0999×. These rows cover a single expert rank of layer 3. The multi-rank wire checks, engine weight-update tests and complete rollout have separate acceptance criteria. [Individual rounds and oracle checks](glm53-flash-bf16-persistent-moe.jsonl)

The preceding final four-stream mean at M128 improved from 18.66 to 5.86 µs after the archived ordered CUDA implementation was shared with the inference path. The corresponding stock mean measured 5.20 µs. All five input sizes (1, 8, 32, 128 and 256) matched the declared arithmetic and reversed-batch test byte for byte. The isolated first-call checks and both GPU gradient tests passed. The CSV retains the original serving sweep so readers can identify the change.

The KDA head count is the rank-local shape used at TP4. The MoE rows use a whole MoE layer on one card, excluding EP communication. The complete TP4 engine exercises its rank-local expert count, dispatch, returns and collectives. Cross-provider numerical differences are recorded separately from comparisons to IsoExec's declared order.

The serving-operator CSV includes five token counts per operator, five individual CUDA-event rounds per arm when available, physical card IDs, relative errors and byte comparisons. The first sweep captured each isolated operator graph in a fresh process for each provider, and scheduled the two processes successively. The M128 TP4 vocabulary projection covers a rank's 38,720 columns of the 154,880-token vocabulary. Fresh single-GPU checks of both TP4 and TP8 local vocabulary shards reproduced the independently published FP32 root rounded once to BF16 at 1, 8, 32, 128 and 256 rows, with zero different bytes in all ten cases. Vocabulary exchange is a separate operation. [Local vocabulary schedule checks](glm53-flash-bf16-lm-head-policy.jsonl) The embedding row covers local table lookup and expansion to four residual streams. The norm controls use vLLM's `vllm_c` implementation observed in its production dispatch. The seeded sampling path scores the sampled token and top-1 token and returns rank. The time per individual graph replay can differ from time spent in a fused model graph. [Individual serving results](glm53-flash-bf16-serving-ops.csv) · [Serving benchmark](../scripts/bench_glm_flash_bf16_common.py)

## Correctness and policy coverage

- RMSNorm for widths 512, 1,536 and 4,096 uses a separately evaluated reduction DAG and both BF16 rounding boundaries. The residual merge checks the prescribed source-stream order and casts. The final four-stream mean and the full-row logprob scorer also have exact output comparisons. The CSV records a count only when that comparison ran.
- The first serving CSV measured a fixed 32-slice mHC projection. The official BF16 integration now uses the generated projection schedule and independent RMS reduction. At target batch 128 the projection executes four contiguous 4,096-wide subtrees and merges the roots in the declared adjacent-pair order. The independent root, norm, Sinkhorn and collapse checks passed on B200. At M128 the independent norm now overlaps the projection. Pre+norm took 20.21 µs versus 10.55 µs stock, and post+pre+norm took 21.28 µs versus 14.49 µs stock. The initial corrected implementation took 25.63 and 31.78 µs. The trainer stores the checkpoint mapping in BF16 and the native trainer registers it in FP32, which produces a measurable difference after a controlled update. [mHC evidence and one-step precision comparison](glm53-flash-bf16-mhc-policy.md)
- The BF16 expert implementation checks against individual experts using the official router and the global ordering of selected experts, followed by the shared expert. The grouped GEMMs preserve FP32 intermediate reductions. The isolated whole-layer comparison checks both native replay consistency and the IsoExec scheduled reference before timing. [Grouped BF16 MoE implementation](../isoexec/models/glm5_3_flash/grouped_bf16.py)
- KDA, the sparse indexer, sparse MLA and cache write/read have distinct call boundaries, operands and state. Absolute error and repeatability establish different properties from matching a declared reduction schedule. The attention ledger identifies the coverage for each path. [Attention evidence](glm53-flash-bf16-attention.md)
- Expert dispatch, TP row reductions, gradients, scored tokens, optimizer state and weight synchronization have additional distributed requirements. A CPU Gloo 32-rank run exercises protocol and arithmetic, while CUDA transport across four hosts needs physical measurement. The full training comparison remains pending. [Communication evidence](glm53-flash-bf16-communications.md) · [Training operators](glm53-flash-bf16-trainer-kernels.md) · [Four-GPU inference and four-node training commands](glm53-flash-bf16-four-node.md)

The current final four-stream mean measured 6.01/5.73 µs at M128 and passed the 1.10× target at all eight measured row counts. The retained sparse backward at H16 took 0.802× native at T512 and 0.899× at T1536. [Same-device four-stream timings](glm53-flash-bf16-kernel-cost.md) · [Sparse trainer rounds](glm53-flash-bf16-attention-native.jsonl)


### Full MoE layer on two physical B200s

These runs place the official layer-3 BF16 router and experts on two physical B200s and use captured prompt activations. Each median includes the same complete layer and nine uncontended paired rounds. The native control selects the vLLM TRT-LLM monolithic expert backend. Native and IsoExec issue their actual device communication. [UUIDs, selected tactics, transport, input checks and all rounds](glm53-flash-bf16-persistent-moe.jsonl)

| Phase | Rows | IsoExec graph (µs) | Native graph (µs) | Time ratio |
| --- | ---: | ---: | ---: | ---: |
| decode | 8 | 257.01 | 223.87 | 1.148× |
| decode | 32 | 553.48 | 514.02 | 1.077× |
| decode | 128 | 915.53 | 872.83 | 1.049× |
| prefill | 256 | 1038.74 | 970.11 | 1.071× |
| prefill | 1024 | 1210.81 | 1144.11 | 1.058× |
| prefill | 4096 | 1712.14 | 1668.85 | 1.026× |

### Full MoE layer at TP4/EP4 on four physical B200s

Revision `9e0041fc` runs the replicated-input persistent MegaMoE for colocated TP = EP. Every rank routes all rows of the step with the MegaGate, its experts read their rows from local memory, and each expert output (routed rows and the shared expert's column slice) is written in BF16 to the ranks that fold it. Calls of at most 128 rows broadcast the outputs so every rank folds every row; larger calls fold on the row's home rank and push the result. The fold is the declared one: FP32 route weight after the down projection, ascending global expert id from +0, the shared expert last, one BF16 rounding. Every cross-rank wait is bounded and the protocol uses no atomics on values. The router runs as a programmatic dependent of the previous kernel and the MegaMoE as a programmatic dependent of the router, so the MegaMoE prologue, the shared expert and the address warm-up overlap the router.

The table uses the official layer-3 BF16 weights on cards 0–3 under a quiet-card gate, with rows taken from captured GSM8K activations (`released-layer3-gsm8k-inputs.safetensors`) and a 4,096-token engine capacity. Each median covers nine paired interleaved rounds of five calls per arm in `torch.inference_mode()`. Decode uses CUDA graphs for both arms and prefill runs eager for both. The native arm is vLLM's TRT-LLM BF16 monolithic expert backend with routing, finalize, the shared expert and the MoE output all-reduce. Its tactics come from the persistent FlashInfer cache `trtllm-bf16-sm100-tp4-M128.json`, and shapes the cache lacks are autotuned before capture. The tactic of every rank is recorded per shape. For every shape, round and both inputs, the IsoExec output matched the declared schedule reference with zero differing words.

| Phase | Rows | IsoExec µs | Native µs | Ratio of medians | Paired range |
| --- | ---: | ---: | ---: | ---: | ---: |
| decode graph | 1 | 73.1 | 60.0 | 1.218× | 1.038–1.242× |
| decode graph | 4 | 121.0 | 113.0 | 1.071× | 1.003–1.079× |
| decode graph | 16 | 204.7 | 200.0 | 1.023× | 1.017–1.036× |
| decode graph | 32 | 307.3 | 302.8 | 1.015× | 0.998–1.681× |
| decode graph | 64 | 399.3 | 397.9 | 1.003× | 0.994–1.009× |
| decode graph | 128 | 491.9 | 483.0 | 1.018× | 1.010–1.023× |
| prefill eager | 512 | 631.2 | 656.0 | 0.962× | 0.929–1.108× |
| prefill eager | 2,048 | 752.3 | 800.4 | 0.940× | 0.920–1.011× |
| prefill eager | 4,096 | 962.4 | 1,034.7 | 0.930× | 0.896–0.942× |

The single round of 1.681× at 32 rows is an outlier of the IsoExec arm. Native graph prefill measured 576.6, 724.0 and 952.8 µs at 512, 2,048 and 4,096 rows. Before timing, the same revision passed the bitwise gates against an independent per-expert oracle and the dispatch protocol at EP4 for 1 to 4,096 rows, with and without broadcast (its parent `ba9b436a` also passed them at EP2 for 1 to 3,840 rows). It also ran 12,000 back-to-back graph replays of mixed row counts (1 to 384, both fold protocols) with an independent kernel on a side stream, and passed the serving tests with an engine weight refresh. The router GPU suite, run on the same MegaGate code at `ba9b436a`, compared it with the two-launch tree program at every tested row count.

Most of the remaining gap at one to four rows is in the router and in expert placement. The declared logits program is one ascending chain of 256 dependent 16-wide tensor-core steps over the 4,096 hidden features, about 5 µs on its own, and the whole MegaGate takes about 12 µs against about 7.4 µs for native logits plus routing. At one row the eight selected experts are also unevenly spread over the four ranks (up to five on one rank in the captured inputs), and that rank's weight stream bounds the layer for both implementations. [Per-shape records with native tactics, checks and all rounds](glm53-flash-bf16-replicated-moe-ep4.jsonl)

## Combined serving runtime

On one B200, revision `b31a8207` ran the four released BF16 layers with the merged DeepGEMM, mHC, KDA, sparse-cache and MoE code. Three scheduler waves each offered 128 requests and generated 4,096 tokens. The token and FP32 logprob hash matched the recorded reference at `530ec8b3`. The independent cold, warm and reset prefix checks matched the training forward. The worker observed 128 direct and 384 staged KDA records across four prefill calls, captured the persistent MoE path eight times, and bound all four sparse cache planes to vLLM’s physical pages. With the crossed-slot KDA state correction at `83b516cf`, a second physical B200 completed the same three 4,096-token waves and reproduced the same token and FP32 score digest. Cold, warm and reset prefixes again matched the independent training forward. The full-model timing uses all 45 layers on four B200s. [Integration receipt](glm53-flash-bf16-combined-four-layer-qualification.json) · [Full-model wave timings](glm53-flash-bf16-skyrl-serving.md#full-45-layer-model-on-four-physical-b200s)
