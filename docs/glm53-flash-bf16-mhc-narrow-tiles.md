# Narrow BF16 mHC projection and packed residual merge on B200

The coefficient projection spans 24 real weight rows. A single 32-column TMA tile reads each activation segment once and stores only the live columns. Two independent hidden channels share packed FP32 instructions in the residual merge. Each channel retains the original source order and both intermediate BF16 rounding points. The projection uses the deployed G4 schedule of ascending `tcgen05` K16 operations and the original adjacent FP32 fold. The sum of squares and Sinkhorn use their own schedules. All measurements use the released H4096 four-stream weights and policy target batch 128.

## Same-input comparison

Each row compares three captures in rotated order on one card. The scalar baseline uses the original release extension. The single-tile arm changes projection ownership. The final arm also enables the packed merge. Three-column timings below are µs per replay. Two input states must produce bitwise identical outputs at each site before timing.

| Rows | Site | Release µs | Single tile µs | Single tile and packed merge µs | Checked words per arm | Retained rounds |
|---:|---|---:|---:|---:|---:|---:|
| 128 | mhc_pre_norm | 18.61 | 17.75 | 18.69 | 1,053,696 | 9/9 |
| 128 | mhc_post_pre_norm | 20.68 | 20.62 | 18.84 | 5,248,000 | 9/9 |
| 128 | mhc_post | 6.31 | 6.27 | 4.33 | 4,194,304 | 9/9 |
| 641 | mhc_pre_norm | 22.92 | 20.89 | 22.45 | 5,276,712 | 9/9 |
| 641 | mhc_post_pre_norm | 30.86 | 30.86 | 28.81 | 26,281,000 | 9/9 |
| 641 | mhc_post | 14.47 | 14.49 | 10.51 | 21,004,288 | 9/9 |
| 1536 | mhc_pre_norm | 33.43 | 27.85 | 30.43 | 12,644,352 | 9/9 |
| 1536 | mhc_post_pre_norm | 54.07 | 54.75 | 52.29 | 62,976,000 | 9/9 |
| 1536 | mhc_post | 28.95 | 28.81 | 26.90 | 50,331,648 | 9/9 |
| 4096 | mhc_pre_norm | 72.64 | 69.50 | 72.77 | 33,718,272 | 9/9 |
| 4096 | mhc_post_pre_norm | 135.78 | 135.92 | 131.21 | 167,936,000 | 9/9 |
| 4096 | mhc_post | 68.00 | 67.85 | 65.54 | 134,217,728 | 9/9 |

## Matched stock graph replay

Stock vLLM and IsoExec ran in consecutive fresh processes on the same physical B200. Original, single-tile and combined timings in the preceding table come from separately gated processes. Use the paired stock measurement for the ratio.

| Rows | Site | IsoExec µs | Native µs | IsoExec / native | Excess µs per call | Calls across 45 layers |
|---:|---|---:|---:|---:|---:|---:|
| 128 | mhc_pre_norm | 19.13 | 10.78 | 1.7749 | +8.35 | 1 |
| 128 | mhc_post_pre_norm | 19.35 | 14.83 | 1.3042 | +4.51 | 89 |
| 128 | mhc_post | 4.42 | 4.50 | 0.9829 | -0.08 | 1 |
| 1536 | mhc_pre_norm | 30.25 | 29.55 | 1.0238 | +0.70 | 1 |
| 1536 | mhc_post_pre_norm | 53.99 | 49.95 | 1.0809 | +4.04 | 89 |
| 1536 | mhc_post | 27.88 | 23.31 | 1.1961 | +4.57 | 1 |

The one pre+norm, 89 post+pre+norm and one final post imply 365.1 µs of additional component time at a uniform M1536. This count-weighted estimate covers one 45-layer forward traversal. Packed prefill and decode can have different row counts. At M128, the corresponding excess is 409.8 µs, mostly from the 89 post+pre+norm calls. Distributed model time remains a separate measurement.

The candidate passed all 50 B200 policy-split, independent adjoint and residual-merge tests. A separate initial smoke compared 262,144 output words against the frozen scalar residual merge across all 65,280 finite BF16 input patterns, including signed zero. At M37, layer-0 attention and layer-3 FFN each completed three Adam updates. Each update compared dX, dFn, dBase, dScale and dNorm against independent FP64 equations. The largest relative L2 over both sites and three steps was 0.003288. The raw records distinguish FP32 main and registered parameter changes, and include the observed bitwise replay. [Per-shape timings, gradients, updates and gate receipts](glm53-flash-bf16-mhc-narrow-tiles.json)


The production projection also protects trainable Fn when the optional early weight-prefetch mode is enabled. Each live parameter publication must complete before the next kernel reads its weight, including a publication inside the captured graph. Revision `77bd45b0` passed 51 B200 policy, adjoint and merge tests with the new graph regression. Under forced `ISOEXEC_DEEPGEMM_EARLY=3`, three distinct in-graph weight values produced bitwise agreement with the independent projection and norm for all six public and saved outputs. The default trigger-only program is identical. Both layer sites repeated three FP64-checked Adam updates on the assembled state. The M128 stock comparison uses this revision. [GPU receipts and per-round results](glm53-flash-bf16-mhc-narrow-tiles.json)


## Dense FFN between two native fused boundaries

The interior FFN experiment starts with a common incoming attention output, residual and coefficients. It ends at the next layer's attention input, returning its complete residual, post coefficients, mixing matrix and normalized activation. The inputs are seeded synthetic BF16 residuals and synthetic preceding attention results. The dense projections, layer-0 FFN mHC and layer-1 attention mHC weights are from the official BF16 model. Stock vLLM runs two `MHCFusedPostPreOp` calls around its `Glm5NextMLP`. The released IsoExec kernels compute the same layer segment according to the declared BF16 policy. Each row below gives nine clean rotated CUDA graph rounds on one B200, with all three arms resident on the same device. [Raw graph rounds, devices, operator registrations and errors](glm53-flash-bf16-mhc-narrow-tiles.json)

| Rows | Stock vLLM µs | IsoExec µs | IsoExec / stock | Experimental split-tail overlap µs |
|---:|---:|---:|---:|---:|
| 37 | 90.39 | 107.05 | 1.1843 | 109.77 |
| 128 | 100.22 | 118.51 | 1.1826 | 120.70 |
| 641 | 206.51 | 222.47 | 1.0773 | 236.35 |
| 1536 | 410.49 | 433.98 | 1.0572 | 436.50 |
| 4096 | 1174.05 | 1211.12 | 1.0316 | 1218.70 |

IsoExec's existing program takes 18.4% and 18.3% longer at M37 and M128, and stays inside 10% in the M641, M1536 and M4096 runs above. Moving Sinkhorn coefficients to a second stream slowed this interior FFN at all five sizes. The experimental and existing IsoExec outputs matched word for word under three changing input and weight states. The largest relative L2 across the four output tensors and all stock comparisons was below 0.00484. The benchmark ends before the next attention call, and contains neither expert communication nor a model rollout. [Complete output counts and comparator definitions](glm53-flash-bf16-mhc-narrow-tiles.json)
