# GLM-5.3-Flash numerical regions and B200 kernel times

Full text model, 45 layers, 34 KDA layers, 11 sparse layers, 42 routed MoE layers, hidden width 4096, vocabulary 154880. The four-node deployment declares policy 7.4, target batch 128 and maximum TP degree 8. Its IsoExec engine uses eight local heads in a TP8 engine and schedules at most 16 sequences and 256 batched tokens. Historical benchmarks include the full 64-head tensor and larger batches. A hardware shape, numerical program and call boundary must all match to transfer a timing. Five GRPO steps give an end-to-end mismatch result but cannot establish each kernel's latency.

[Raw per-shape timings in microseconds](glm53-flash-b200-kernel-times.csv) · [Four-node runbook](glm53-flash-four-node-gsm8k.md) · [Model program identity](../isoexec/models/glm5_3_flash/config.py) · [Policy implementation](../isoexec/ops/schedule_policy.py)

## Checks on the release and branch

The checkpoint header audit checked every one of the 37,338 E4M3 matrices against its local 128×128 scale-grid dimensions. Among the 45 executed text layers, 36,467 matrices fall into 13 named FP8 projection families. Each family was checked against the policy at the trainer and engine degrees; this verifies the shape lowering, not a GPU call per weight. The full-model program digest is `25def2ebe5a383c3`; the collective preflight's layer-subset digest over all 45 layers is `82baad9f7188a3b1`. They hash different structures. The host run passed 261 tests for the relevant reduction schedules, manifests, kernel constants, reference arithmetic and TP invariance. Existing subset GPU checks have the narrower scopes stated below.

[Concrete shapes, K segment counts and generated sparse/KDA manifests](glm53-flash-schedule-audit.json)

## Which reductions the implementation runs

The historical routed-MoE ledger below used the standalone TRT-LLM kernel's default weight layout. The newer FP8 benchmark uses vLLM's shuffled BlockMajorK layout and warmup autotuning, and has a separate shared-inclusive TP2/EP2 whole-layer measurement. [Matched MoE results and scope](glm53-flash-kernel-replay.md#two-b200s-tp2ep2)

| Model operation or fused stage | Numerical region and execution evidence | Direct native kernel timing available here |
|---|---|---|
| Token embedding, four-stream expansion | Embedding lookup and replication. No floating-point reduction on forward. Embedding weight gradients accumulate repeated IDs in packed order. | No separate matched vLLM 0.33 time. |
| mHC attention/FFN split, projection, sum of squares, Sinkhorn gates and collapse | Shared four-stream mHC implementation with a fixed 32-slice adjacent tree. Its constants and kernels have contract tests. No GLM-specific generated region for the entire split. | No separate matched vLLM 0.33 time. |
| mHC residual merge, final four-stream mean | Fixed mHC merge. Final mean adds streams left to right in FP32, divides by four and rounds. | No separate matched vLLM 0.33 time. |
| Attention-input, FFN-input and final RMSNorm; sparse low-rank Q/KV RMSNorm | SM100 norm forward schedule uses rule 3 within the declared width, with per-reducer lanes. Check the runtime's norm binding and cast placement for the chosen site. | H=4096 norm variants have timings against other IsoExec variants. A stock vLLM timing at the same cast boundary is missing. |
| Dense FFN gate/up/down, sparse Q-A/Q-B/KV-A/O projections, routed and shared expert gate/up/down | Block-FP8 UE8M0, rule 3 over K with 128-element scale blocks. Divisible dense down and sparse O have one segment per maximal shard at TP8, two per TP4 rank merged in an FP32 tree. Other unsharded K reductions get one segment. The compiled kernel receives the generated segment count. Dense/expert up share a shape with gate; the ledger labels the weight actually measured. | Eight projection sites at five M values vs vLLM DeepGEMM. Four further series measure local shards of two sites at TP4/TP8. Shared-expert and duplicate-shape sites lack independent timings. |
| Input activation FP8 quantization, block exponents, clamped SwiGLU, output casts | Declared block grouping, saturation and rounding. SwiGLU is pointwise. FP8 dense/expert forwards compose these around the projection. | Included where specified in the MoE row. GEMM-only projection rows exclude quantization. |
| MoE router projection, grouped scores, top-8 and rescaling | Router implementation and grouped routing declaration. Tie-breaking and selected expert IDs are discrete decisions. The router dot and score normalization additionally perform FP reductions. | Included in EP1 routed-MoE forward. No isolated vLLM per-stage clock. |
| Expert grouped gate/up, activation, grouped down, routed and shared combine | Expert K-segment counts (1,1). Combine implements rule 2's selected-coordinate chain in ascending global expert ID; shared root last; round once. EP transport changes owners, not the forward sum order. | Routed EP1 combined timing vs FlashInfer FP8. Shared expert omitted on both sides; full EP8 exchange and shared-inclusive time absent. |
| KDA Q/K/V, F-A/F-B, G-A/G-B, beta projection, causal convolution+SiLU, decay/gates and gated RMS | BF16 KDA engine package. Head-local projections and convolution histories; fixed gate/cast recipes. No standalone generated recurrence schedule for each auxiliary stage. | No separately matched stock-vLLM time for these operations. |
| KDA recurrence and output projection | Default chunk reducer `chunk_recurrence.kda`, rule 1, 64-token segments anchored at absolute position 0. Engine resumes the same chain across chunks/tokens. O projection returns the TP subtree of eight fixed leaves. | Current default chunk implementation has FLA reference times. vLLM B200 uses FlashKDA prefill when eligible and fused recurrent decode. Direct native times published for the *alternative per-token* IsoExec reducer cannot score this deployment. |
| Sparse index projections Wq-B, Wk, gate, weights projection, indexer LayerNorm | Per-token projections, with the dispatch determined by the released tensor dtype; indexer LayerNorm calls PyTorch. These precede the generated selector. | No separately matched timings for these sites. |
| Sparse index pool normalization and pooled key | Selector region `attention.dsa.glm_kpool_nope.select`. Rule 3: pz/pk lengths 4, one segment each. | Selector has solo IsoExec timings. Native's pooled-key representation is rotated FP8; no paired timing. |
| Index dot, sum of head scores, pool selection, member-list materialization | Same selector region. Rule 3: idot length 128, iscore length 32 with 8 lanes. Total-order top-k and integer list indices are exact. GPU score compared with generated-schedule interpreter. | Same selector-only scope. |
| Sparse absorbed Q, QK score, softmax/value reduction, output expansion | Region `attention.dsa.glm_kpool_nope.attn_abs`. Rule 3 lengths 256, 512 and 512 for qa/sc/O. Rule 1 folds ol in 64-key tiles over capacity 2112. CPU schedule interpreter matched GPU q_abs/o_lat/out; tests exercise chunks, decode, padding and head shards. | Eight matched-rank-size FP8-latent benchmark shapes vs vLLM's sparse FlashInfer path. Native query cast is separately timed. IsoExec BF16-latent deployment needs its own native BF16-latent measurements. |
| KV/page writes, prefix lookup/restore, KDA state and chunk boundaries | State management. Contract is resuming identical operands at the boundary. Chunked scheduling or a graph replay does not create an additional arithmetic reduction. | Runtime event evidence on the slice. No paired production per-page or replay-overhead timing. |
| BF16 LM head, vocab TP, sampled-token logprob and vocabulary log-sum-exp | Head GEMM uses the shared LM-head path. Logprobs have a rule-3 vocabulary schedule with eight maximal shards. Forward norm/logprob CPU tests compare kernel/recipe constants with the stated schedule. Sampling uses randomness and a separate sampler contract. | No directly matched stock-vLLM head, sampler or logprob timing at this GLM deployment. |
| Backward, gradient collectives, requantization, optimizer and sync | Trainer-only. FP8 projection backward has its own BF16 straight-through program. Head input gradient uses cuBLAS. Small-row expert input gradients and some KDA/mHC gradients can change with placement. Claims of forward equality do not give a global gradient-equality guarantee. | vLLM is an inference runtime. Compare backward and optimizer to Megatron; use the actual cluster for transport and synchronization. |

[Bound model operations](../isoexec/models/glm5_3_flash/layers.py) · [FP8 routing and known limits](../isoexec/models/glm5_3_flash/seams.py) · [Sparse reductions and interpreter tests](../isoexec/ops/attention/glm_kpool_sm100/README.md) · [KDA reducer selection](../isoexec/ops/kda/schedule.py) · [mHC constants](../isoexec/ops/residual/mhc_sm100/spec.py) · [Norm](../isoexec/ops/norms/norms_sm100/schedule.py) · [Logprob](../isoexec/ops/logprobs/logprobs_sm100/schedule.py)

## Measured speed ratios

All ratios below are baseline time divided by IsoExec time. Values above one favor IsoExec. Projection and MoE times use 3 interleaved rounds of 20 CUDA-event samples per provider, one B200. The FP8 MoE baseline uses original block scales while IsoExec uses power-of-two scales (relative output L2 around 8.1%). Stock vLLM on the **BF16 control** selected `TrtLlmBf16ExpertsMonolithic` in the recorded four-layer run. Its timing is a separate comparison. The FP8 native MoE benchmark uses FlashInfer block-scaled FP8; GEMM compares the native vLLM DeepGEMM invocation on the same shard. The unsharded projection benchmark predates the final d_max=8 deployment. Use the local-shard rows for the current row-parallel segment count. Those exclude cross-rank merge.

| Timed site | M=64 | 128 | 256 | 512 | 8192 |
|---|---:|---:|---:|---:|---:|
| 0.mlp.gate_proj | 1.130 | 1.112 | 1.098 | 1.079 | 1.055 |
| 0.mlp.down_proj | 1.030 | 1.026 | 1.046 | 1.097 | 0.917 |
| 3.mlp.experts.0.gate_proj | 1.121 | 1.230 | 1.184 | 1.113 | 1.047 |
| 3.mlp.experts.0.down_proj | 1.115 | 1.075 | 1.234 | 1.066 | 1.023 |
| 3.self_attn.kv_a_proj_with_mqa | 1.157 | 1.176 | 1.201 | 1.125 | 1.095 |
| 3.self_attn.q_a_proj | 1.136 | 1.177 | 1.132 | 1.142 | 1.025 |
| 3.self_attn.q_b_proj | 1.116 | 1.107 | 1.248 | 1.171 | 1.019 |
| 3.self_attn.o_proj | 0.950 | 0.974 | 0.955 | 1.029 | 0.904 |
| 0.mlp.down_proj local TP8 | 1.190 | 1.179 | 1.184 | 1.116 | 1.013 |
| 0.mlp.down_proj local TP4 | 1.080 | 1.057 | 1.036 | 1.078 | 0.916 |
| 3.self_attn.o_proj local TP8 | 1.143 | 1.140 | 1.157 | 1.107 | 1.028 |
| 3.self_attn.o_proj local TP4 | 1.051 | 1.063 | 1.056 | 1.063 | 0.957 |
| routed MoE | 1.083 | 1.051 | 1.094 | 1.383 | 1.886 |

Sparse attention block medians below include query absorption, attention and output expansion. The fixed sparse-list microbenchmark uses synthetic inputs, 64 heads, a synchronized host timer and precomputed lists. Long prefill-shaped calls use the sparse decode-backend expression in the harness. vLLM can dispatch a dedicated prefill backend in a real run. The selector is outside the block.

| Historical FP8-latent shape | Native µs | IsoExec µs | Ratio |
|---|---:|---:|---:|
| prefill_T1024_fp8 H=64 | 233.9 | 390.4 | 0.5991 |
| prefill_T2048_fp8 H=64 | 414.9 | 751.6 | 0.552 |
| prefill_T4096_fp8 H=64 | 953.4 | 1469.2 | 0.6489 |
| prefill_T8192_fp8 H=64 | 2047.5 | 2952.9 | 0.6934 |
| prefill_T16384_fp8 H=64 | 4644.5 | 5921.1 | 0.7844 |
| decode_B1_L8192_fp8 H=64 | 150.7 | 68.8 | 2.1904 |
| decode_B64_L8192_fp8 H=64 | 162.6 | 91.3 | 1.7809 |
| decode_B256_L8192_fp8 H=64 | 205.1 | 149.7 | 1.3701 |

The default KDA implementation's historical H64/B256 engine decode is 390.7 µs vs 402.8 µs in FLA 0.4.2. That comparison uses a different provider and degree from stock vLLM's four-node TP8 path. For the generated selector, 26,958,349 battery comparisons reported zero errors under the respective bitwise or tolerance checks. The four-layer end-to-end IsoExec run separately verified 0/512 sampled logprob mismatches on each of three steps. The performance and correctness denominators describe different experiments.

The raw measurement files for these tables were `glm53-kernel/run/paper_timing_bc37ceae.json`, `glm53-kernel/run/paper_timing_shard.json` and `glm53-attn/logs/bench_{ours,native}1.json` in the experiment archive. The CSV carries the originating commit or file for each number. Before reporting four-node production kernel speed, match the actual vLLM backend, precision, local head/expert counts, batch size, sequence shape, warm-up and timed work. Per-stage medians need not add to the fused time.


## Earlier whole-model vLLM decode profile

This separate B200 experiment ran GLM-5.3-Flash with vLLM **0.30.0**, TP4/EP4, 1024-token prompts and steady graph decode. It predates this branch and its policy. The corrected v2 parser measures first GPU kernel of one decode iteration to first kernel of the next, averaged over the four ranks. Category times are exclusive GPU milliseconds per entire model iteration. They identify historical costs; multiple fused sites can share a category. The individual older parsed.json summaries used GPU annotation fragments and cannot supply a reliable one-to-one kernel latency.

| Category | Native B64 ms | IsoExec B64 ms | Native B512 ms | IsoExec B512 ms |
|---|---:|---:|---:|---:|
| MoE dispatch / combine / EP comm | 0.149 | 1.823 | 0.222 | 3.192 |
| GPU idle (period - busy) | 0.127 | 1.772 | 0.201 | 2.800 |
| KDA recurrent / conv (GLM) | 0.958 | 1.474 | 7.116 | 9.029 |
| MoE routing / gate | 0.180 | 0.641 | 0.404 | 1.056 |
| MoE expert GEMM | 4.972 | 5.341 | 9.019 | 9.716 |
| other (memcpy/memset/unmapped) | 0.105 | 0.345 | 0.186 | 0.774 |
| TP reductions (AR/RS/AG, detreduce) | 1.065 | 1.281 | 2.366 | 3.596 |
| DSA indexer + top-k | 0.038 | 0.232 | 0.042 | 0.340 |
| sampling / logits | 0.037 | 0.038 | 0.154 | 0.139 |
| attention / DSA sparse attn (+KV-cache ops) | 0.683 | 0.576 | 1.529 | 2.587 |
| dense GEMM (qkv/o/shared/lm_head) | 2.326 | 1.764 | 3.719 | 2.865 |
| norms / rope / act / quant / elementwise | 2.840 | 1.441 | 5.554 | 3.579 |
| **Profiled decode period** | **13.510** | **16.715** | **30.471** | **39.644** |

Unprofiled native/IsoExec periods were 13.429/16.454 ms at B64 and 30.152/39.128 ms at B512. Source: experiment archive `isoexec-bench/PROFILE.md`, corrected GLM/vLLM rows from `run-1793121655p`.
