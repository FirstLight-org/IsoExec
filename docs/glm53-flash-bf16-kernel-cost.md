# BF16 GLM kernel costs outside MoE and KDA

The largest measured trainer backward excess is the absorbed sparse-attention adjoint at 512 packed tokens. The largest recurring serving excess with matching operator measurements is the mHC boundary. These rankings use signed microseconds and the number of mathematical sites in the released 45-layer text model. They describe one fixed-shape forward or backward on a representative rank. Buckets, sequence packing, prefill versus decode, tensor parallelism, graph dispatch and recomputation affect how often each shape occurs in an actual optimizer step. [All matched rows, source IDs, signed costs and counts](glm53-flash-bf16-kernel-cost.csv)

## Training

| Isolated boundary | Geometry | Native / IsoExec µs | Excess per call µs | Occurrences | Site count × excess µs |
| --- | --- | ---: | ---: | ---: | ---: |
| Absorbed sparse attention, backward | H16, one 512-token sequence | 1,421.22 / 3,116.48 | +1,695.26 | 11 | +18,647.91 |
| Final four-stream mean, backward | M128, TP1 | 140.08 / 316.18 | +176.10 | 1 | +176.10 |
| Final four-stream mean, backward | M512, TP1 | 136.82 / 290.93 | +154.12 | 1 | +154.12 |
| Final RMSNorm, backward | M512, TP1 | 294.53 / 413.31 | +118.78 | 1 | +118.78 |
| LM head, backward | M1536, TP1 | 2,923.77 / 2,973.61 | +49.84 | 1 | +49.84 |
| LM head, backward | M512, TP1 | 1,302.43 / 1,323.73 | +21.30 | 1 | +21.30 |

The sparse forward at the same H16/B1/T512 shape took 1,679.62 µs native and 212.61 µs IsoExec. Adding the two separately measured forward/backward medians gives approximately **+2.51 ms across 11 blocks**. The backward measurement retained the graph and covered query absorption, absorbed attention and value-up, with fixed selected members. The stock reference was the pinned Megatron absorbed path. The selector's forward is a separate measurement. [Attention measurements](glm53-flash-bf16-attention-native.jsonl)

Three subsequent same-B200 runs repeated that H16/B1/T512 backward on device 0, with nine clean rounds each. The published implementation measured 3,179.42 µs against native 1,590.02 µs (+17.48 ms across 11 sites). The bounded-member candidate `0af415ca` measured 1,856.22 µs against 1,593.15 µs (+2.89 ms across 11 sites). The packed candidate `79acb25f` measured 1,789.02 µs against 1,980.51 µs (−2.11 ms across 11 sites). The native control itself moved by 387.36 µs between the two candidate runs, while the candidates differed by 67.20 µs. Use the individual samples and both time columns when evaluating the candidates. [Fresh physical backward samples, provider identities and gradient errors](glm53-flash-bf16-kernel-cost-extra.jsonl)

The ordered key-owner reduction candidate `39c21c60` then measured 1,156.61 versus 1,460.54 µs at H16/B1/T512 on physical B200 5. At T1536 the same candidate took 4,659.74 versus 3,526.18 µs. These nine-clean-round backward measurements project to a 3.34 ms saving at 512 rows and a 12.47 ms excess at the 1,536-token microbatch limit before causal chunking for 11 identical sparse layers. The trainer builds causal member lengths 1 through T from the token count. Its generic CLI context field defaults to 512 and only controls the serving short-selector case. [Key-owner timings and gradient comparisons](glm53-flash-bf16-kernel-cost-extra.jsonl)

Bounding the same ordered adjoint by each query chunk's causal range brought T1536 to **3,728.03 versus 3,596.93 µs (1.03645× native)** on B200 5. This reduces the count-weighted excess at the microbatch limit to **+1.44 ms across 11 sites**, using the corresponding native control. The preceding key-owner version used chunks of 630, 630 and 276 queries, each with 1,536 key slots. The new version uses three 512-query chunks with 512, 1,024 and 1,536 slots, reducing the number of evaluated query–key slots from 2,359,296 to 1,572,864. Both CUPTI samples recorded 42 IsoExec calls. Across the three gathers the accumulated kernel durations fell from 1,223.10 to 820.09 µs; across nine GEMMs they fell from 1,633.95 to 1,125.66 µs. The three ordered key reductions used 915.58 and 918.17 µs, respectively. The timed backward and the separate CUPTI trace have different measurement boundaries. [All stage names, durations, counts and nine paired rounds](glm53-flash-bf16-kernel-cost-extra.jsonl)

Five B200 tests checked every output, dQ, dlatent and dW word against the fixed-width adjoint with identical inputs. The tensors contained 129,837,568 elements across BF16 H8/H16/H32/H64 and FP8 H8 cases, with one- and two-sequence batches and seven leading and three trailing padding positions per sequence. A subsequent six-case frozen suite at `30fbf5d5` added T2113/H8, crossing the 2,048-slot capacity, and compared 141,671,424 elements in total. This total includes the first five cases. The T1536 numerical comparison to the native derivative is a separate tolerance-based check. [Input grid, element counts and physical test receipts](glm53-flash-bf16-kernel-cost-extra.jsonl)

The shared trainer measurements are synchronized eager medians. The two M128/M512 mean measurements used different physical cards for the two providers. At M1536 the same mean backward was 49.57 µs faster on IsoExec. A same-card repeat is needed before optimizing this pointwise adjoint. At M512 the measured final RMS forward saved 147.01 µs, exceeding its 118.78 µs backward deficit. Its one-site result does not establish a cost for the 90 intermediate decoder norms bundled with mHC. TP1 LM forward at M1536 saved 71.88 µs. At the same size embedding backward saved 1,218.49 µs and the full-row sampled logprob backward saved 1,080.41 µs. The eight-token TP1 and TP2 smoke samples have only one round. [Shared trainer samples](glm53-flash-bf16-trainer-ops.jsonl)

The corrected Rule 3 mHC trainer boundary at M128 took 245.31 / 310.73 µs forward / backward against native 1,112.98 / 2,703.68 µs. Signed graph-replay serving cost and synchronized autograd cost can have opposite signs. This trainer comparison uses a split and merge coupled by an identity middle operation. [Same-card trainer mHC measurements](glm53-flash-bf16-mhc-trainer-current.jsonl)

## Serving

Stock vLLM runs one standalone attention pre+norm at layer 0, 45 intra-layer post-attention→pre-FFN calls, 44 inter-layer post-FFN→pre-attention calls and one final post. IsoExec runs a pre+norm and merge twice per layer. The paired post+pre benchmark executes both IsoExec calls and uses stock's fused boundary. At M128 the actual operation mix therefore gives `1 × (20.209 − 10.551) + 89 × (21.276 − 14.490) + 1 × (6.347 − 4.388) = 615.55 µs` across the 45 layers. Using the same method gives 947.21 µs at M1, 767.54 at M8, 609.98 at M32 and 660.16 at M256. At M512 the first 90 boundaries account for 622.73 µs. The isolated final-post measurement at M512 is missing. These are count-weighted extrapolations from local B200 graph measurements. [Corrected projection timings](glm53-flash-bf16-mhc-overlap.jsonl) and [stock graph and post controls](glm53-flash-bf16-serving-ops.csv)

| Isolated boundary | Geometry | Native / IsoExec µs | Excess per call µs | Occurrences | Site count × excess µs |
| --- | --- | ---: | ---: | ---: | ---: |
| mHC post+pre+norm | M512 | 21.09 / 28.00 | +6.91 | 89 | +615.36 |
| mHC post+pre+norm | M128 | 14.49 / 21.28 | +6.79 | 89 | +603.93 |
| Dense FFN down projection, archived | TP1/M1024 | 71.05 / 92.36 | +21.31 | 3 | +63.93 |
| Dense FFN clamped activation, archived | TP1/M128 | 7.53 / 26.17 | +18.65 | 3 | +55.94 |
| Sparse Q-A norm | M128 | 4.28 / 4.62 | +0.34 | 11 | +3.73 |
| Final four-stream mean | M128 | 5.20 / 5.86 | +0.66 | 1 | +0.66 |
| Initial embedding | M128 | 10.45 / 10.55 | +0.10 | 1 | +0.10 |

The dense block occurs in the first three layers. The archived M128 graph measured gate/up at 46.46 µs versus 41.35 native and down at 29.95 versus 28.91, in addition to the older activation above. A later M1024 control measured activation at 19.61 versus 20.06 and gate/up at 131.95 versus 132.54. The release BF16 engine already uses the shared clipped-SwiGLU kernel. Current TP4 dense forward/backward on the three dense layers, measured as complete blocks and components at realistic packed row counts, remains a coverage gap. [Individual dense, updated stream-mean and M512 mHC timings](glm53-flash-bf16-kernel-cost-extra.jsonl) and [official BF16 binding](../isoexec/models/glm5_3_flash/bf16.py)

The persistent live-length sparse leaf at H16/B64/C512 took 16.47 µs against 27.11 native; at C1536 it took 33.34 versus 68.26. The scored-selector eager comparison at short context measured a 47.49 µs decode excess, but the current serving program can directly produce the causal member list when all visible keys fit. Its historical cost cannot be charged to that short-context path. A current full sparse-layer native/IsoExec comparison must include Q and KV projections, all K/gate/latent/cache maintenance, selection, absorbed attention, O and TP transport. The LM-head TP4-shard graph at M128 saved 1.25 µs locally. The sampled-score and Gumbel controls exercise output primitives; row count, TP vocabulary ownership and actual B200 vLLM sampling dispatch determine their production contribution. [Current sparse leaf and selector measurements](glm53-flash-bf16-attention-native.jsonl) and [HTTP scoring evidence](glm53-flash-bf16-skyrl-four-layer.md)

## Whole-MoE serving context

The single-B200 control ran the complete released layer-3 routed FFN on genuine GSM8K prompt activations captured immediately before that FFN. It used TP1/EP1, all 288 routed experts, the shared expert, `torch.inference_mode()` and stock vLLM `TrtLlmBf16ExpertsMonolithic`. Both sets of changing inputs had zero IsoExec policy mismatches. Each mode had nine clean paired rounds and five replays per round. The result covers the routed layer operator at a prefill shape; it excludes HTTP, token scheduling, other layers and inter-rank exchange. [Individual time samples, route comparisons and activation hashes](glm53-flash-bf16-kernel-cost-extra.jsonl)

| Prefill rows | Execution | Native / IsoExec µs | Excess per layer µs | Median paired time ratio | 42 × excess ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,096 | Graph | 2,859.77 / 3,037.90 | +178.13 | 1.0623× | +7.48 |
| 1,024 | Graph | 2,126.93 / 2,296.38 | +169.45 | 1.0797× | +7.12 |
| 1,024 | Eager | 2,203.40 / 2,309.43 | +106.03 | 1.0481× | +4.45 |
| 4,096 | Eager | 2,897.42 / 3,002.89 | +105.47 | 1.0364× | +4.43 |

The last column projects the single layer's marginal median difference onto 42 routed layers at identical row counts and route distributions. Actual layers route tokens differently, and the production TP/EP layout places experts across ranks. The paired ratio is computed within each round. Cross-provider expert sets differed on one of 2,048 checked input rows at M1024 and two of 8,192 at M4096. These data belong to the whole FFN; adding its constituent expert projections, activation or combine again would double-count them.

## Candidate and remaining measurements

The first mHC candidate to qualify is `186d0bd2`, with crossover tests in `d36fb9a2`. It reuses the public BF16/G4 projection, Sinkhorn, norm arithmetic and autograd path. For at most 256 rows it schedules one complete 32-lane norm warp per block, exposing 128 independent blocks instead of 32 at M128. Above 256 rows it retains four warps per block. Each lane visits the same eight neighboring BF16 elements in the same order at every visit, accumulates in FP32 and performs the same final butterfly. Parameter registration and optimizer ownership are shared with the existing operator. Nsight Compute run `shared-bf16-mhc-release-prefill-ncu-20261201T145920456676` used the separate public baseline. The M128 sample of the public norm recorded 7.20 µs and 0.25 eligible warps per scheduler cycle. Its overlap with the projection means this time cannot be subtracted directly from the fused boundary. [mHC implementation and independent norm program](glm53-flash-bf16-mhc-policy.md)

The candidate compiled to SM100a using CUDA 13.2. Both public and candidate row-norm kernels use 30 registers, zero static shared memory and zero local memory. All seven CPU contract and compiled-SASS tests passed in this candidate. The separate 256-term double-buffered projection candidate also compiled and passed all seven tests. Hardware acceptance still requires a synchronized first launch, every-row FP32 word checks at 255/256/257, per-parameter gradient and refresh tests, and paired M128 timings. Production activation needs the result on the complete split+norm and post+pre+norm boundaries, followed by M1/8/32/256 and a large-prefill control.

For the training comparison, the four-host run must record packed token counts and actual forward, backward and recomputation counts per optimizer step. The local results omit the physical TP4/EP32 transport and its overlap, actor versus old-logprob passes, optimizer I/O, norm clipping, weight publication, refresh and the next generation wave. No measured per-step scalar can be derived by multiplying the microbatch estimates by the configured train batch size. [Communication coverage](glm53-flash-bf16-communications.md) and [optimizer byte estimates](glm53-flash-bf16-training-capacity.md)
