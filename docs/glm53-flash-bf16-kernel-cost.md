# BF16 GLM kernel costs outside MoE and KDA

At local H16 the current sparse attention backward took 3150.24 µs versus native 3502.85 µs at T1536 and 1090.91 versus 1361.06 µs at T512. Across 11 identical sites those differences correspond to savings of 3.88 and 2.97 ms, respectively. These are rank-local costs on one B200. Full distributed TP4 training remains unmeasured. For serving, the non-MoE/non-KDA operator with the largest established recurring excess is mHC at approximately +0.616 ms over 45 layers at M128. The matched TP4 dense FFN still lacks a matched production measurement. Buckets, sequence packing, graph dispatch and recomputation determine how many calls at each size occur per optimizer step. [Matched scope, signed costs and counts](glm53-flash-bf16-kernel-cost.csv)

## Training

| Isolated boundary | Geometry | Native / IsoExec µs | Excess per call µs | Occurrences | Site count × excess µs |
| --- | --- | ---: | ---: | ---: | ---: |
| Causal absorbed sparse attention, backward | H16, one 1,536-token sequence | 3,502.85 / 3,150.24 | −352.61 | 11 | −3,878.71 |
| Final four-stream mean, backward | M128, TP1 | 82.71 / 65.77 | −16.94 | 1 | −16.94 |
| Final four-stream mean, backward, historical cross-device pair | M512, TP1 | 136.82 / 290.93 | +154.12 | 1 | +154.12 |
| Final RMSNorm, backward | M512, TP1 | 294.53 / 413.31 | +118.78 | 1 | +118.78 |
| LM head, backward | M1536, TP1 | 2,923.77 / 2,973.61 | +49.84 | 1 | +49.84 |
| LM head, backward | M512, TP1 | 1,302.43 / 1,323.73 | +21.30 | 1 | +21.30 |
| Ordered absorbed sparse attention, backward | H16, one 512-token sequence | 1,361.06 / 1,090.91 | −270.15 | 11 | −2,971.65 |

**Historical baseline.** The earlier T512 sparse backward took 3,116.48 versus 1,421.22 µs (+18.65 ms for 11 sites). The sparse forward at the same H16/B1/T512 shape took 1,679.62 µs native and 212.61 µs IsoExec. Adding the two separately measured forward/backward medians gives approximately **+2.51 ms across 11 blocks**. The backward measurement retained the graph and covered query absorption, absorbed attention and value-up, with fixed selected members. The stock reference was the pinned Megatron absorbed path. The selector's forward is a separate measurement. [Attention measurements](glm53-flash-bf16-attention-native.jsonl)

Three subsequent same-B200 runs repeated that H16/B1/T512 backward on device 0, with nine clean rounds each. The published implementation measured 3,179.42 µs against native 1,590.02 µs (+17.48 ms across 11 sites). The bounded-member candidate `0af415ca` measured 1,856.22 µs against 1,593.15 µs (+2.89 ms across 11 sites). The packed candidate `79acb25f` measured 1,789.02 µs against 1,980.51 µs (−2.11 ms across 11 sites). The native control itself moved by 387.36 µs between the two candidate runs, while the candidates differed by 67.20 µs. Use the individual samples and both time columns when evaluating the candidates. [Fresh physical backward samples, provider identities and gradient errors](glm53-flash-bf16-kernel-cost-extra.jsonl)

The ordered key-owner reduction candidate `39c21c60` then measured 1,156.61 versus 1,460.54 µs at H16/B1/T512 on physical B200 5. At T1536 the same candidate took 4,659.74 versus 3,526.18 µs. These nine-clean-round backward measurements project to a 3.34 ms saving at 512 rows and a 12.47 ms excess at the 1,536-token microbatch limit before causal chunking for 11 identical sparse layers. The trainer builds causal member lengths 1 through T from the token count. Its generic CLI context field defaults to 512 and only controls the serving short-selector case. [Key-owner timings and gradient comparisons](glm53-flash-bf16-kernel-cost-extra.jsonl)

Bounding the same ordered adjoint by each query chunk's causal range brought T1536 to **3,728.03 versus 3,596.93 µs (1.03645× native)** on B200 5. This reduces the count-weighted excess at the microbatch limit to **+1.44 ms across 11 sites**, using the corresponding native control. The preceding key-owner version used chunks of 630, 630 and 276 queries, each with 1,536 key slots. The new version uses three 512-query chunks with 512, 1,024 and 1,536 slots, reducing the number of evaluated query–key slots from 2,359,296 to 1,572,864. Both CUPTI samples recorded 42 IsoExec calls. Across the three gathers the accumulated kernel durations fell from 1,223.10 to 820.09 µs; across nine GEMMs they fell from 1,633.95 to 1,125.66 µs. The three ordered key reductions used 915.58 and 918.17 µs, respectively. The timed backward and the separate CUPTI trace have different measurement boundaries. [All stage names, durations, counts and nine paired rounds](glm53-flash-bf16-kernel-cost-extra.jsonl)

Five B200 tests checked every output, dQ, dlatent and dW word against the fixed-width adjoint with identical inputs. The tensors contained 129,837,568 elements across BF16 H8/H16/H32/H64 and FP8 H8 cases, with one- and two-sequence batches and seven leading and three trailing padding positions per sequence. A subsequent six-case frozen suite at `30fbf5d5` added T2113/H8, crossing the 2,048-slot capacity, and compared 141,671,424 elements in total. This total includes the first five cases. The T1536 numerical comparison to the native derivative is a separate tolerance-based check. [Input grid, element counts and physical test receipts](glm53-flash-bf16-kernel-cost-extra.jsonl)

The shared trainer measurements are synchronized eager medians. The two M128/M512 mean measurements used different physical cards for the two providers. At M1536 the same mean backward was 49.57 µs faster on IsoExec. The same-device study below supersedes the M128 comparison and spans eight token counts. At M512 the measured final RMS forward saved 147.01 µs, exceeding its 118.78 µs backward deficit. Its one-site result does not establish a cost for the 90 intermediate decoder norms bundled with mHC. TP1 LM forward at M1536 saved 71.88 µs. At the same size embedding backward saved 1,218.49 µs and the full-row sampled logprob backward saved 1,080.41 µs. The eight-token TP1 and TP2 smoke samples have only one round. [Shared trainer samples](glm53-flash-bf16-trainer-ops.jsonl)

A released layer-0 dense training smoke at M4 on the same B200 exercised H4096, I12288 and the pre-MLP RMS. It called the pinned SkyRL 45-layer block factory's fused TE norm+column-linear and row-linear, and the hosted IsoExec BF16 `mlp` with its declared down-projection tree. The stock and IsoExec outputs and dX/dGate/dUp/dDown/dNorm passed the sampled independent FP32-compute oracle, with largest relative L2 errors 0.00716 and 0.00493, respectively. Repeated IsoExec forward and the entire adjoint were bitwise equal across 151,031,808 BF16 elements. The one-sample native forward/backward took 547.92/981.46 µs, and IsoExec took 506.08/1,187.51 µs. These TP1 qualification samples exclude gradient accumulation, clipping, optimizer and publication. [Physical dense training receipts](glm53-flash-bf16-kernel-cost-extra.jsonl)

The corrected Rule 3 mHC trainer boundary at M128 took 245.31 / 310.73 µs forward / backward against native 1,112.98 / 2,703.68 µs. Signed graph-replay serving cost and synchronized autograd cost can have opposite signs. This trainer comparison uses a split and merge coupled by an identity middle operation. [Same-card trainer mHC measurements](glm53-flash-bf16-mhc-trainer-current.jsonl)

### GLM BF16 clamped SwiGLU training contract

The prior BF16 trainer at `09d42b4f` calls `Bf16CheckpointProjections.mlp`. With gradient tracking enabled its `_swiglu` uses the `Bf16MasterProjections._swiglu` implementation. That operation promotes two rounded BF16 projection outputs to FP32, applies `clamp_max(10)` to gate and `clamp(-10,10)` to up, multiplies FP32 SiLU of the clipped gate by clipped up, then rounds the result once to BF16. Autograd differentiates precisely this sequence. Schedule policy v7.4 defines the three reduction rules and lane ownership. This activation is elementwise, and v7.4 leaves the clamp subgradient to the existing BF16 production program. [BF16 trainer dispatch](../isoexec/models/glm5_3_flash/bf16.py) · [BF16 production equation and separate FP8 backward](../isoexec/models/glm5_3_flash/seams.py) · [Reduction policy](../isoexec/ops/schedule_policy.py)

With the pinned PyTorch 2.14.0+cu130 build (`08187d9e0fba026dc8217405802ab5381dc88d90`), the existing BF16 program's clamp derivative is **zero** at gate = +10 and at up = −10 or +10. At gate = −10 the gate derivative passes. The released BF16 callable's source SHA-256 is `9024a0c47c857a40ba588a6f7f540290ff2b92cf36cc208625301431c3f17aed`. CPU differentiation and the first physical B200 comparison both exposed the endpoint difference with an inclusive-mask implementation. The FP8 checkpoint path has an explicit inclusive mask on its FP32 roots. Candidate qualification uses independent word comparisons to the frozen **BF16** callable for the output and each input VJP, including all three endpoints and signed zero. Native timing uses a separate provider. [Pinned SiLU forward and backward](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/cuda/ActivationSiluKernel.cu)


On B200, the opt-in dense trainer activation passed nine tests against the prior production BF16 program. The exhaustive sweep exercised all 65,280 finite BF16 encodings, with separate words for signed zero, exact clipping endpoints, strided cotangents and calls that require only one adjoint. Row counts included 0, 1, 37, 127, 193 and 641 at local widths 3,072 and 12,288. A full-width released layer-0 trainer at M4 then checked all 151,031,808 output and adjoint elements across output, input, gate weight, up weight, down weight and norm weight, with a maximum relative L2 error of 0.00353 against the independent FP32 oracle. This one synchronized eager smoke establishes numerical coverage. Its forward/backward occupied 451.62/1,136.85 µs in a single round. [Exact activation and full training receipts](glm53-flash-bf16-kernel-cost-extra.jsonl)

### Complete dense training block on one B200

The benchmark uses the official layer 0 BF16 gate, up, down and norm weights. The native arm instantiates the pinned SkyRL Megatron layer spec with Transformer Engine. The IsoExec arm uses the public dense trainer binding, including the clamped activation adjoint. Both measure synchronized forward and backward around the complete block, excluding the optimizer. Seven clean rounds ran on the same physical B200 for each arm. The eleven sparse attention layers and 42 expert layers have different programs. [Whole-block harness and independent reference](../scripts/bench_glm_flash_bf16_dense.py)

| Runtime rows | Native forward / backward µs | IsoExec forward / backward µs | IsoExec / native forward / backward | Words identical to preceding BF16 program |
| ---: | ---: | ---: | ---: | ---: |
| 37 | 511.90 / 1,137.77 | 413.18 / 874.15 | 0.807× / 0.768× | 151,302,144 |
| 1,536 | 597.03 / 1,250.17 | 550.23 / 1,036.52 | 0.922× / 0.829× | 163,581,952 |

Each count covers the output, input gradient and all four named weight gradients. At both sizes the largest relative L2 error over the six tensors against an independent FP32 oracle was below 0.0037 for IsoExec and 0.0061 for native. A separate no-environment run at M4, with a new seed, checked the default selection and all 151,031,808 output and gradient words. This block runs three times across the model. Its complete physical TP4 forward, backward and communication timing remains open. [Raw timing rounds, provider identities and all gradient errors](glm53-flash-bf16-kernel-cost-extra.jsonl)

### Shared rollout objective

The published recipe selects GRPO prompt-group advantages, sequence-mean scaling, no KL-loss term and no entropy-loss gradient. The pinned SkyRL algorithm default chooses DPPO with binary total-variation masking (threshold 0.2 for either advantage sign). The policy loss uses the sampled probability ratio, masks out actions beyond the signed divergence limit and sums the pre-scaled advantages over valid response tokens. Entropy can still be reported as a metric. A CPU check calls the pinned advantage and policy-loss registry, then compares every advantage, return, action-logprob VJP, valid clipping fraction and scalar loss to an independent FP64 scalar program. Across nine rows at each of three task-independent widths (37/95/271), it retained 133/387/982 active tokens and masked 48/191/407, respectively. Maximum absolute error was below 4 × 10⁻⁸, including irregular lengths, a singleton prompt group and a padding-only answer. No physical GPU wall-time ratio for objective, entropy, optimizer step or end-to-end update follows from this CPU check. [Recipe](../examples/run_glm53_flash_gsm8k.py) and [source hashes and individual cases](glm53-flash-bf16-kernel-cost-extra.jsonl)

## Serving

Stock vLLM runs one standalone attention pre+norm at layer 0, 45 intra-layer post-attention→pre-FFN calls, 44 inter-layer post-FFN→pre-attention calls and one final post. IsoExec runs a pre+norm and merge twice per layer. The paired post+pre benchmark executes both IsoExec calls and uses stock's fused boundary. At M128 the actual operation mix therefore gives `1 × (20.209 − 10.551) + 89 × (21.276 − 14.490) + 1 × (6.347 − 4.388) = 615.55 µs` across the 45 layers. Using the same method gives 947.21 µs at M1, 767.54 at M8, 609.98 at M32 and 660.16 at M256. At M512 the first 90 boundaries account for 622.73 µs. The isolated final-post measurement at M512 is missing. These are count-weighted extrapolations from local B200 graph measurements. [Corrected projection timings](glm53-flash-bf16-mhc-overlap.jsonl) and [stock graph and post controls](glm53-flash-bf16-serving-ops.csv)

| Isolated boundary | Geometry | Native / IsoExec µs | Excess per call µs | Occurrences | Site count × excess µs |
| --- | --- | ---: | ---: | ---: | ---: |
| mHC post+pre+norm | M512 | 21.09 / 28.00 | +6.91 | 89 | +615.36 |
| mHC post+pre+norm | M128 | 14.49 / 21.28 | +6.79 | 89 | +603.93 |
| Dense FFN down projection | TP1/M4096 | 262.98 / 335.63 | +72.65 | 3 | +217.94 |
| Dense FFN gate/up projection | TP1/M4096 | 490.09 / 522.18 | +32.09 | 3 | +96.27 |
| Dense FFN down projection | TP1/M1024 | 71.82 / 94.38 | +22.57 | 3 | +67.70 |
| Dense FFN clamped activation, archived | TP1/M128 | 7.53 / 26.17 | +18.65 | 3 | +55.94 |
| Sparse Q-A norm | M128 | 4.28 / 4.62 | +0.34 | 11 | +3.73 |
| Final four-stream mean | M128 | 5.20 / 5.86 | +0.66 | 1 | +0.66 |
| Initial embedding | M128 | 10.45 / 10.55 | +0.10 | 1 | +0.10 |

The dense block occurs in the first three layers. The archived M128 graph measured gate/up at 46.46 µs versus 41.35 native and down at 29.95 versus 28.91, in addition to the older activation above. A later M1024 control measured activation at 19.61 versus 20.06 and gate/up at 131.95 versus 132.54. The release BF16 engine already uses the shared clipped-SwiGLU kernel. Newer isolated dense components at commit `d29b5403` had five clean graph rounds at both M1024 and M4096. At M1024 gate/up took 135.77 versus 136.53 µs native, and clamped activation took 20.26 versus 20.47. At M4096 the down projection had the largest measured per-layer excess. The benchmark uses TP1 and task-independent synthetic activations; component-time sums omit the complete FFN launch boundary. Current TP4 dense forward/backward on the three dense layers, measured as complete blocks and components at realistic packed row counts, remains a coverage gap. [Individual dense, updated stream-mean and M512 mHC timings](glm53-flash-bf16-kernel-cost-extra.jsonl) and [official BF16 binding](../isoexec/models/glm5_3_flash/bf16.py)

The persistent live-length sparse leaf at H16/B64/C512 took 16.47 µs against 27.11 native; at C1536 it took 33.34 versus 68.26. The scored-selector eager comparison at short context measured a 47.49 µs decode excess, but the current serving program can directly produce the causal member list when all visible keys fit. Its historical cost cannot be charged to that short-context path. A current full sparse-layer native/IsoExec comparison must include Q and KV projections, all K/gate/latent/cache maintenance, selection, absorbed attention, O and TP transport. The LM-head TP4-shard graph at M128 saved 1.25 µs locally. The sampled-score and Gumbel controls exercise output primitives; row count, TP vocabulary ownership and actual B200 vLLM sampling dispatch determine their production contribution. [Current sparse leaf and selector measurements](glm53-flash-bf16-attention-native.jsonl) and [HTTP scoring evidence](glm53-flash-bf16-skyrl-four-layer.md)

### Candidate measurements

A candidate uses the existing GEMM TMA and `tcgen05` MMA warps in the same CTA as the mHC row norm. Warp 3 reads each whole residual row and runs the independent 32-lane FP32 sum of squares. The projection still produces G separately rounded FP32 partials, folded by the original adjacent tree in the tail. On the same B200 at M128, pre+norm took 17.07 µs versus 19.14 for the two-stream implementation, and post+pre+norm took 21.02 versus 21.45 µs. Archived stock native timings of 10.55 and 14.49 µs remain below both. The candidate passed 17 device tests, including G1/G2/G4, H4096/H5120 and irregular rows, before repeating three checkpoint-weight Adam steps at both real sites. This is an experimental timing, independent of the release A/B. [Per-case receipts and gradient-update counts](glm53-flash-bf16-kernel-cost-extra.jsonl)

On a released layer-0 dense down projection, the local tree implementation can keep its FP32 intermediate roots in tensor memory until the final write. For TP1 (eight 1,536-term leaves), seven uncontended paired graph rounds at M1024 gave 79.46 µs versus 92.30 for the release producer. At M4096 the corresponding medians were 301.45 and 338.20 µs. Both candidates and the control read the same updated weight storage after capture, with 12,582,912 and 50,331,648 output words checked per candidate across three inputs. These are local candidate-versus-release timings. The available TP4-shard M4096 run compared every local FP32 root successfully, but foreign compute appeared in all seven timing rounds. Physical four-rank collective and complete-FFN timing will require a separate measurement. [Timing rounds, device identities, checked word counts and occupancy masks](glm53-flash-bf16-kernel-cost-extra.jsonl)

## Whole-MoE serving context

The single-B200 control ran the complete released layer-3 routed FFN on genuine GSM8K prompt activations captured immediately before that FFN. It used TP1/EP1, all 288 routed experts, the shared expert, `torch.inference_mode()` and stock vLLM `TrtLlmBf16ExpertsMonolithic`. Both sets of changing inputs had zero IsoExec policy mismatches. Each mode had nine clean paired rounds and five replays per round. The result covers the routed layer operator at a prefill shape; it excludes HTTP, token scheduling, other layers and inter-rank exchange. [Individual time samples, route comparisons and activation hashes](glm53-flash-bf16-kernel-cost-extra.jsonl)

| Prefill rows | Execution | Native / IsoExec µs | Excess per layer µs | Median paired time ratio | 42 × excess ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,096 | Graph | 2,859.77 / 3,037.90 | +178.13 | 1.0623× | +7.48 |
| 1,024 | Graph | 2,126.93 / 2,296.38 | +169.45 | 1.0797× | +7.12 |
| 1,024 | Eager | 2,203.40 / 2,309.43 | +106.03 | 1.0481× | +4.45 |
| 4,096 | Eager | 2,897.42 / 3,002.89 | +105.47 | 1.0364× | +4.43 |

The last column projects the single layer's marginal median difference onto 42 routed layers at identical row counts and route distributions. Actual layers route tokens differently, and the production TP/EP layout places experts across ranks. The paired ratio is computed within each round. Cross-provider expert sets differed on one of 2,048 checked input rows at M1024 and two of 8,192 at M4096. These data belong to the whole FFN; adding its constituent expert projections, activation or combine again would double-count them.


### Two sparse Q/KV-A norms

Layer 3 of the released 45-layer model projects one pitched BF16 row into 1,536 Q and 512 KV latent values. Across its eleven sparse attention blocks the native serving path calls the stock fused vLLM Q/KV RMS operation once per block. The previous IsoExec version copied each pitched input to contiguous rows and launched each RMS separately. The paired version uses the same individual reduction schedules at the original pitches. The Q reduction has 64 lanes and three visits per lane. The KV reduction has 32 lanes and two visits. Both retain the BF16 rounding before and after scaling. [Independent lane policy](../isoexec/ops/norms/norms_sm100/schedule.py)

The B200 ran the three captured providers in rotating order with the same released projections and scale values, 24 replays per round and nine clean rounds at each size. After changing the sign of the shared input, all 23,244,800 captured dual-output words across both sign patterns matched the separate IsoExec program. The stock Triton implementation keeps the normalized value in FP32 through scaling, so its comparison uses relative L2. [Raw paired timings and actual output errors](glm53-flash-bf16-kernel-cost-extra.jsonl)

| Rows | Separate IsoExec µs | Stock fused vLLM µs | Dual IsoExec µs | Dual / native |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6.23 | 3.31 | 3.75 | 1.135× |
| 37 | 10.39 | 2.86 | 4.12 | 1.441× |
| 128 | 10.40 | 3.02 | 4.05 | 1.342× |
| 389 | 10.47 | 4.39 | 4.07 | 0.927× |
| 512 | 10.45 | 4.27 | 4.22 | 0.990× |
| 1,024 | 12.68 | 6.23 | 4.25 | 0.683× |
| 1,536 | 14.63 | 6.33 | 6.29 | 0.993× |
| 2,048 | 16.61 | 8.38 | 6.28 | 0.749× |

The 43 CUDA tests at `36cb6476` include comparisons of both input VJPs and both trainable scale VJPs to the existing BF16 program. Tests exercised an unused output, a zero-length batch, irregular row pitches, different lane counts, one shared projection input gradient and graph replay after changing both scales and the input. The table measures the forward normalization boundary. At M128 it reduces the measured excess across eleven identical sites from 81.17 to 11.37 µs. Physical end-to-end attention and training timing have their own boundaries. [GPU oracle receipts](glm53-flash-bf16-kernel-cost-extra.jsonl)

The follow-up comparing both dual-RMS CUDA binaries loaded them simultaneously. Each arm used the same released layer 3 inputs and the same B200. Each size had 12 clean rounds of 48 CUDA graph replays, rotating the three arms. A fourth path independently recomputed both output tensors with the original separate reductions. All 4,366,336 output words, covering two signs and five row counts, agreed across the three IsoExec paths. The occupancy-aware kernel chooses the row geometry from independent lane requirements and the device SM count. [Same-process timing harness](../scripts/bench_glm_flash_dual_rms.py)

| Rows | Stock fused vLLM µs | Dual at `36cb6476` µs | Dual at `1eb965a7` µs | Latter / native |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.484 | 4.651 | 4.710 | 1.050× |
| 37 | 4.685 | 4.672 | 4.534 | 0.968× |
| 128 | 4.699 | 4.753 | 4.642 | 0.988× |
| 259 | 4.583 | 4.678 | 4.751 | 1.037× |
| 641 | 4.596 | 4.680 | 4.835 | 1.052× |

The two IsoExec builds trade small wins at individual row counts. Their recorded graph replay latency includes launch overhead. The receipt identifies both binary hashes and provides the per-round samples. [Three-way measurements and binary identity](glm53-flash-bf16-kernel-cost-extra.jsonl)

## Candidate and remaining measurements

The public G4 baseline's independent norm had 0.25 eligible warps per scheduler cycle and took 7.20 µs at M128 (Nsight Compute run `shared-bf16-mhc-release-prefill-ncu-20261201T145920456676`). Its projection runs concurrently, so only the time of the full split+norm and post+pre+norm boundaries establishes any end-user benefit. [mHC implementation and independent norm program](glm53-flash-bf16-mhc-policy.md)

The experimental `46b96018` launcher considers one through four independent row warps per CTA. For each width it computes the SM's resident CTA capacity from the device's maximum blocks and threads per SM, maximizes useful first-wave rows, then maximizes occupied SMs. A remaining tie favors a wider CTA. No table of batch sizes, dataset identifiers or row thresholds enters the decision. Each warp retains the established eight-element lane visits, ascending FP32 accumulation and final butterfly. The published G4 projection, trainable parameter registration and backward remain shared. The earlier exploratory fixed 256-row rule was removed from qualification before any successful deployment. On the host we independently enumerated all 393,264 layouts of row counts 1…8193, four SM counts, three thread capacities and four block capacities. These checks qualify the launch geometry calculation only.

The serving and training projection schedules take each projection's logical feature width and the deployment's declared `target_batch`. The checkpoint dense gate and up projections reconstruct the full width under TP before generating the reduction schedule. The down projection derives segments for the full K axis and output width. Runtime rows determine the launch grid, tail masks and parallel occupancy. For a given weight this forward K-reduction has the same membership at every runtime row count. Weight gradients reduce over token rows, so adding tokens changes their operands. Changing `target_batch` changes the declared numerical program and must be tested against that program's own oracle. For targets None / 37 / 128 / 271 / 8192, the official K16384→N24 mHC projection has 1 / 4 / 4 / 4 / 1 groups. At all five targets the dense gate/up uses one 4,096-term group. Dense down uses eight architectural leaves with one 1,536-term group per leaf. At TP4 two adjacent leaves belong to each rank and the declared FP32 tree merges their roots. The mHC oracle covers the same input row alone and packed at target settings None, 128 and 8192.

The geometry candidate compiled for SM100a with CUDA 13.2. Its independent norm uses 30 registers and zero local or shared bytes. The synchronized B200 smoke passed and all 15 program/gradient tests passed, including H4096/H5120, seeded rows with deliberate zeros, irregular row counts and the device-derived crossover positions. The M128 split+norm and post+pre+norm took 18.97 and 20.99 µs on device 2. The same-card public M128 controls were 19.14 and 21.45 µs. Three real AdamW updates of both the attention and FFN mHC parameters passed the registered BF16 weights, FP32 optimizer state and captured-refresh comparison. Additional same-card release timing pairs are queued at M1/8/32/128/256 and holdouts 37, 119, 127, 129, 193, 257, 389, 641 and 1023. [Initial B200 qualification](glm53-flash-bf16-kernel-cost-extra.jsonl)

A separate 256-term shared-memory pipeline (`1b28bdf5`) measured 16.95 and 20.96 µs at M128 and passed its 15 GPU tests. It uses the warp `mma.sync.m16n8k16` leaf; the release declaration specifies `bf16_tcgen05_k16`. Finite comparisons on the tested inputs cannot establish those hardware instructions' equivalence for all operands. This experiment is excluded from release selection. Another candidate (`3f44e386`) stored the already-rounded BF16 collapse in register pairs while retaining FP32 sums. The SM100a compiler produced the same register allocations at H4096/H5120 (60/74 per thread), zero local bytes, and the same 1,696 instructions in the H4096/G4 tail. It did not reduce register pressure and was removed from the device queue. [Declared split program](glm53-flash-bf16-mhc-policy.md)

For the training comparison, the four-host run must record packed token counts and actual forward, backward and recomputation counts per optimizer step. The local results omit the physical TP4/EP32 transport and its overlap, actor versus old-logprob passes, optimizer I/O, norm clipping, weight publication, refresh and the next generation wave. No measured per-step scalar can be derived by multiplying the microbatch estimates by the configured train batch size. [Communication coverage](glm53-flash-bf16-communications.md) and [optimizer byte estimates](glm53-flash-bf16-training-capacity.md)

## Final four-stream mean on a single B200

The kernel tiles hidden vectors across each row. Its four inputs follow stream order 0 through 3 in FP32, then divide by four and round to BF16. The adjoint broadcasts the rounded cotangent divided by four. Every scheduled output and gradient matched the ordered reference bitwise. The same process timed graph replay against vLLM `hc_contract` and eager retained backward against Megatron `output_contract`. Each median uses nine idle-device intervals of 32 replays, alternating which provider runs first. Eager intervals include host launch gaps and show more spread than graph timings. [Per-round times and device identity](glm53-flash-bf16-kernel-cost-extra.jsonl)

| M | Serving IsoExec / stock vLLM (µs) | Ratio | Backward IsoExec / stock Megatron (µs) | Ratio |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.78 / 4.15 | 0.670× | 51.98 / 57.31 | 0.907× |
| 8 | 4.55 / 4.36 | 1.044× | 57.38 / 74.94 | 0.766× |
| 37 | 5.35 / 5.63 | 0.951× | 63.45 / 76.74 | 0.827× |
| 95 | 5.60 / 5.17 | 1.084× | 64.65 / 81.98 | 0.789× |
| 128 | 6.01 / 5.73 | 1.050× | 65.77 / 82.71 | 0.795× |
| 259 | 5.84 / 6.42 | 0.910× | 59.15 / 115.37 | 0.513× |
| 641 | 6.26 / 12.39 | 0.505× | 182.23 / 182.88 | 0.996× |
| 1536 | 10.39 / 24.71 | 0.421× | 61.39 / 69.30 | 0.886× |

### Matched dense down projection and mHC candidate

Using the same physical B200, graph, released layer-0 weight, three input patterns and in-place weight update, the stock vLLM linear control, scheduled public kernel and on-chip FP32 tree took 70.15/93.88/78.92 µs at M1024 and 263.09/340.12/301.20 µs at M4096. Each timing used seven clean rotating rounds. This TP1 candidate reduced the public kernel's excess over native to 8.76 and 38.11 µs per site, respectively. At three dense sites these correspond to 26.28 and 114.32 µs of projected excess. The two candidate/native ratios are 1.125× and 1.145×. The retained raw measurements identify the ATen CUDA registrations and local output dtype of the actual vLLM provider. [Dense-down paired timing arrays](glm53-flash-bf16-kernel-cost-extra.jsonl)

The mHC experimental multiple-atom pipeline at `3957aa2c` passed 17 B200 tests and three AdamW updates at both released attention and FFN sites, including gradients, optimizer moments, registered casts and CUDA graph refresh. Its hardware geometry uses runtime rows and physical SM capacity to distribute the same fixed projection leaves. The candidate's graph pre+norm/post+pre+norm medians were 17.38/21.56 µs at M128, 19.29/27.57 µs at M389, 18.97/29.26 µs at M512 and 37.58/69.87 µs at M1536. The preceding `09558af7` M128 implementation measured 17.07/21.02 µs on the same B200. Independent native and release controls for each larger size are required to quantify a production speedup. [mHC row, update and graph samples](glm53-flash-bf16-kernel-cost-extra.jsonl)


Packing independent FP32 output columns into the same arithmetic instruction in the dense down-projection fold preserved every checked word of the original eight-leaf program. On one B200 the original, candidate and stock vLLM graph medians were 93.62, 77.97 and 70.01 µs at M1024, and 340.13, 295.56 and 263.55 µs at M4096. Those two candidate-to-native ratios are 1.114× and 1.121×. The check covers 12,582,912 and 50,331,648 words respectively across three inputs and weight refresh. Both measurements use full TP1 weight geometry. [Dense FC2 candidate receipts](glm53-flash-bf16-kernel-cost-extra.jsonl)

At M128, packing the independent mHC merge channels into FP32 pairs gave 16.88, 19.97 and 5.24 µs for the pre+norm, post+pre+norm and post boundaries. Native took 10.73, 14.89 and 4.48 µs on the same B200. The candidate still exceeds 1.10× on each boundary. Fifty physical CUDA tests include both residual recipes and checked 262,144 merge output words against the original scalar implementation over all finite BF16 input bit patterns. [mHC timings and arithmetic checks](glm53-flash-bf16-kernel-cost-extra.jsonl)

## Sparse Q-A and KV-A projections through both output norms

The official sparse layer maps one BF16 hidden row to a 1,536-wide query latent and a 512-wide KV latent. At the declared target of 128, each projection owns the same two FP32 K segments of 2,048. Their named matrices share adjacent rows in the engine's checkpoint allocation. One physical GEMM writes both outputs. If the two logical regions select different trees they run separately. The trainer retains the independent projection adjoints. The joint norm launch evaluates the declared Q and KV row programs independently and preserves each of the two BF16 rounding points. The normal weight-update path restores replaced named parameters into the addresses held by captured graphs.

Each arm used the same checkpoint, inputs and physical B200. Native vLLM's fused linear and fused Q/KV RMS graphs were recorded before registering IsoExec's process-wide matrix operators. Each row contains nine uncontended, rotated CUDA-event intervals per arm, with 16 graph replays per interval. Five live input and weight changes and two replacement parameters per shape reproduced the separate scheduled BF16 results word for word.

| Token rows | Separate IsoExec µs | Joined IsoExec µs | Native µs | Joined / native |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 22.84 | 12.65 | 10.59 | 1.194× |
| 37 | 20.82 | 10.62 | 10.71 | 0.991× |
| 95 | 20.71 | 12.49 | 11.62 | 1.075× |
| 128 | 20.84 | 12.56 | 12.56 | 1.000× |
| 259 | 21.83 | 16.72 | 14.68 | 1.139× |
| 641 | 27.30 | 18.09 | 17.01 | 1.063× |
| 1536 | 35.18 | 25.04 | 25.77 | 0.972× |

At 259 rows the three independent runs of the joined implementation remained above 1.10×. The two small-row runs of the final tile variant also show run-to-run variation at M1. In a separate four-layer SkyRL service run, an independent teacher reproduced all 44 returned FP32 log probabilities for 13 requests. [Graph timings and live weight checks](glm53-flash-bf16-kernel-cost-extra.jsonl) · [Benchmark](../scripts/bench_sparse_input_pair.py)

## Sparse Q-B, query absorption and value-up

The three rank-local measurements use official BF16 checkpoint weights and the 16-head TP4 and eight-head TP8 shapes. Stock Q-B calls the unquantized column-parallel vLLM GEMM. Stock query absorption and value-up use the BF16 NoPE batched products with vLLM's actual `split_kv_b_proj` weight views and token-major output. One physical B200 ran each pair. The control graphs were captured before IsoExec registered its matrix providers. The scorer, selected-key attention, TP output projection and network traffic are outside these timings.

At every shape, two changed inputs reproduced the BF16 outputs word for word against an independently published FP32 root for Q-B and the separate `mma.sync` K16 chain for the two per-head projections. The table gives IsoExec / native graph latency in microseconds (ratio), using nine uncontended paired intervals of 16 replays per arm.

| TP shape | Rows | Q-B | Query absorption | Value-up |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 8.19 / 6.35 (1.289×) | 6.39 / 4.29 (1.488×) | 6.40 / 4.35 (1.470×) |
| 4 | 37 | 8.52 / 6.47 (1.317×) | 6.51 / 4.44 (1.468×) | 6.70 / 4.48 (1.498×) |
| 4 | 128 | 8.41 / 6.46 (1.301×) | 6.37 / 4.36 (1.461×) | 6.38 / 4.35 (1.466×) |
| 4 | 259 | 8.51 / 8.39 (1.014×) | 8.60 / 6.46 (1.331×) | 8.34 / 6.39 (1.305×) |
| 4 | 641 | 12.63 / 10.60 (1.192×) | 10.59 / 8.54 (1.240×) | 10.55 / 6.54 (1.614×) |
| 4 | 1536 | 18.63 / 16.63 (1.120×) | 14.55 / 10.51 (1.384×) | 12.44 / 8.42 (1.478×) |
| 8 | 1 | 6.76 / 6.40 (1.056×) | 6.40 / 4.32 (1.481×) | 6.59 / 4.51 (1.461×) |
| 8 | 37 | 6.51 / 6.43 (1.012×) | 6.36 / 4.34 (1.467×) | 6.35 / 4.26 (1.489×) |
| 8 | 128 | 8.35 / 6.34 (1.317×) | 6.35 / 4.36 (1.456×) | 6.38 / 4.42 (1.441×) |
| 8 | 259 | 9.82 / 6.69 (1.468×) | 6.45 / 4.44 (1.452×) | 6.51 / 4.43 (1.467×) |
| 8 | 641 | 9.51 / 8.60 (1.106×) | 9.34 / 6.56 (1.424×) | 9.11 / 6.56 (1.388×) |
| 8 | 1536 | 12.62 / 10.63 (1.188×) | 10.47 / 8.44 (1.241×) | 10.42 / 6.47 (1.611×) |

[Per-round intervals and error against FP32 references](glm53-flash-bf16-kernel-cost-extra.jsonl) · [Sharded projection benchmark](../scripts/bench_sparse_token_projections.py)
