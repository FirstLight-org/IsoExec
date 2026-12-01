# BF16 FFN operator evidence on B200

The dense rows use the published layer 0 checkpoint in stock vLLM Glm5NextMLP. The routed rows use layer 3 with 288 routed experts, top-8, one shared expert and 4,096 hidden features. The device has one TP rank. Each captured stage measures a CUDA graph containing only that operation after validating its output against the eager scheduled reference. The benchmark restores stock CUDA and vLLM registrations before running a native control. Source identifiers and the full CUDA kernel names are in the companion records. [Raw operator measurements](glm53-flash-bf16-ffn-operators.jsonl)

## Stock vLLM dense forward

| Operation | Tokens | IsoExec μs | vLLM μs | Iso / vLLM | Native relative L2 |
|---|---:|---:|---:|---:|---:|
| fc1_gate_up | 128 | 46.46 | 41.35 | 1.124× | 0 |
| clamped_swiglu | 128 | 26.17 | 7.53 | 3.477× | 0.002848 |
| fc2 | 128 | 29.95 | 28.91 | 1.036× | 0.0001794 |
| fc1_gate_up | 1024 | 135.77 | 136.53 | 0.994× | 0 |
| clamped_swiglu | 1024 | 20.26 | 20.47 | 0.990× | 0.002851 |
| fc2 | 1024 | 94.38 | 71.82 | 1.314× | 0.0002503 |
| fc1_gate_up | 4096 | 522.18 | 490.09 | 1.065× | 0 |
| clamped_swiglu | 4096 | 67.06 | 68.98 | 0.972× | 0.002847 |
| fc2 | 4096 | 335.63 | 262.98 | 1.276× | 0.0002521 |

The historical M128 capture used commit `dd8d53ff` on GPU 3. The M1024 and M4096 captures used `d29b5403` on GPU 5. Dense down exceeds 1.10× at both prefill sizes. The M128 activation used the earlier implementation.

## Routed operator forward

These are the grouped local expert implementation’s own paired-policy stage timings in microseconds. All expert rows, including shared rows, pass through its grouped projection. The independent per-expert implementation retains the two FC1 K leaves, one FC2 K leaf, both BF16 boundaries, and the declared post-down FP32 weighting and ordered addition with shared last. Stock TrtLlmBf16ExpertsMonolithic executes shared separately and fuses routed stages, so its individual CUDA kernel durations below have different boundaries.

| Captured IsoExec operation | M1024 μs | M4096 μs |
|---|---:|---:|
| router.logits_and_topk | 29.21 | 41.91 |
| router.topk_only_diagnostic | 9.15 | 15.63 |
| routed.append_shared_slot | 8.29 | 5.92 |
| routed.pack_plan | 17.06 | 18.51 |
| routed.gather_rows | 27.27 | 94.04 |
| routed.fc1_gate_up_and_clamped_swiglu | 1358.88 | 2022.94 |
| routed.fc2 | 673.27 | 900.04 |
| routed.restore_and_post_fc2_fp32_combine | 17.90 | 71.28 |

On the two prefill shapes, the native and IsoExec gate logits are equal. Applying the same selector to either set of logits gives identical top-8 sets for every token. The stock monolithic kernel keeps its chosen expert IDs internal. The independent policy check compares all 4,194,304 or 16,777,216 final BF16 output elements and all selected expert IDs and scores.

| Stock eager activity from one CUDA profile | M1024 μs | M4096 μs |
|---|---:|---:|
| Routed FC1 + clamped SwiGLU | 1221.28 | 1592.92 |
| Routed FC2 | 623.42 | 748.80 |
| Routing index kernels | 11.84 | 17.73 |
| Finalize kernel | 14.94 | 56.06 |

The independent native gate-logit-only graphs take 12.54 and 13.83 μs. The native FC1/FC2/finalize values describe a single warm eager profile, while the IsoExec stage table includes the shared expert in the separate graph captures. The source contains the unmatched shared expert and elementwise native activities.

## Backward and communication

At M128 the isolated backward checks used `1a8761a4`. The comparison checks fixed cotangents and the original operator’s explicit gradients. Routed gradients include input, score, shared input and named weight gradients as appropriate. For separately timed per-projection native controls and all new local owner comparisons, see the paired stock Megatron measurements. [Native training projections](glm53-flash-bf16-actor-owner.md) [Arbitrary local owner layouts](glm53-flash-bf16-actor-owner-layout.md)

| Historical isolated backward | IsoExec μs | Gradient/reference elements checked |
|---|---:|---:|
| router.logits_and_topk.backward | 57.15 | 1,705,984 |
| dense.fc1_gate_up.backward | 402.14 | 101,187,584 |
| dense.fc2.backward | 179.89 | 51,904,512 |
| dense.clamped_swiglu.backward | 181.25 | 3,145,728 |
| routed.clamped_swiglu.backward | 285.43 | 4,718,592 |
| routed.fc1_gate_up.backward | 25785.49 | 4,031,250,432 |
| routed.fc2.backward | 20444.14 | 2,015,625,216 |
| routed.post_fc2_fp32_combine.backward | 1020.79 | 4,719,616 |

Those historical M128 backward times have a numerical oracle and one timed implementation. The separate Megatron comparison times each complete FC1 or FC2 backward, including both input and named weight gradients. The measured EP32 workloads isolate one rank’s real checkpoint and routed rows on one GPU. The measured local gather and restoration do not time NCCL dispatch/return, cross-host communication, shared-expert gradients across ranks, or the full TP2/TP4 training step.

[Loaded stock shared MLP and its isolated FC1, activation and FC2](glm53-flash-bf16-shared-expert.md)
