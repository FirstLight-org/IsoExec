# Small-token BF16 MoE decoding on B200

The isolated release-layer comparison uses the normal projection binding, published layer 3 weights, 288 routed experts, top-8 grouped sigmoid scores and the shared expert. Two disjoint captured prompt inputs exercise different experts. The production router, checkpoint tensors, native tactic and GPU stay fixed within the process. Each graph runs under inference mode. Every arm is interleaved for nine clean rounds of five replays.

The direct candidate starts a projection for each token and selected expert, with the shared expert in the last slot. The two declared FC1 K roots accumulate independently in FP32, then merge and round to BF16 before clamped SwiGLU. The down projection rounds to BF16. The ordered fold applies FP32 scores and then adds the shared output. The persistent control replays the original complete layer on the same storage. The dense per-expert reference checks two different inputs word for word.

| Direct implementation | Rows | Physical GPU | Direct candidate µs | Current persistent control µs | Stock vLLM TRT-LLM µs | Candidate / stock | Paired range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired TMA, fused gate/up and activation | 1 | 5 | 98.34 | 111.46 | 82.86 | 1.187× | 1.168–1.198 |
| Paired TMA, concurrent shared expert | 1 | 3 | 92.48 | 110.40 | 82.96 | 1.115× | 1.090–1.131 |
| Persistent fallback | 8 | 3 | 390.28 | 389.62 | 355.44 | 1.098× | 1.084–1.102 |
| 128-wide, three-stage paired TMA | 1 | 2 | 93.98 | 111.84 | 82.86 | 1.134× | 1.120–1.154 |
| Persistent fallback | 8 | 2 | 389.23 | 388.64 | 354.35 | 1.098× | 1.095–1.102 |
| Weight TMA | 1 | 3 | 106.07 | 112.61 | 83.07 | 1.277× | 1.261–1.317 |
| Weight TMA | 8 | 3 | 426.68 | 390.39 | 354.77 | 1.203× | 1.203–1.208 |
| Persistent fallback | 128 | 5 | 1757.58 | 1758.46 | 1672.06 | 1.051× | 1.050–1.055 |

The first one-token candidate reduces the same-run persistent latency by 5.8%. Its ratio to stock remains above 1.10×. A separate CUPTI replay measured the IsoExec router at 12.3 µs, direct gate/up at 54.6 µs, clamped activation at 1.9 µs, down at 31.5 µs and ordered combine at 2.6 µs. The stock routed FC1 with fused activation took 45.7 µs and routed FC2 took 24.7 µs. A separate native Nsight Systems replay places shared FC1 at 11.58–20.60 µs on stream 144 and the router GEMV at 14.20–17.27 µs on stream 145. Routed FC1 runs at 18.36–65.21 µs and overlaps shared FC2 at 48.86–64.12 µs. The raw record includes start and end times for all three replays.

Separate GPU tests exercise 1, 3, 7, 8 and 15 tokens under declarations 37 and 211, selecting two and one FC1 K roots respectively. The original graph replayed with changed route IDs and updated weight values. A small identity-weight test covers signed zeros, subnormal scores and the activation clamp boundary.

These measurements cover the isolated single-device BF16 inference layer. Every accepted row includes the source revision, real router agreements, per-round times, device identity, native tactic and individual graph kernel durations. [Raw measurements](glm53-flash-bf16-direct-slots.jsonl)

## Hardware tile sweep

This diagnostic times the expert projection graph with CUDA events. It loads the union of selected experts from two real routing tables into a compact bank, keeping all selected weights and contributions. Each configuration matched the independently scheduled expert roots for both inputs. The full-layer figures above load the complete 288-expert bank and include graph dispatch and the router.

| Rows | GPU | Lowest measured tile N × K, stages | Expert graph µs | 128 × 64, 3 stages µs |
| ---: | ---: | --- | ---: | ---: |
| 1 | 3 | n128_k128_s3 | 79.64 | 83.52 |
| 3 | 2 | n64_k128_s5 | 184.55 | 190.69 |
| 8 | 2 | n128_k64_s3 | 377.97 | 377.97 |

A separate router diagnostic rotates the expert dimension to tensor-core N and compares six TMA tiles with the existing single-launch MegaGate. It checks every FP32 logit, selected expert ID and FP32 score on two replayed inputs. At one token the fastest two-kernel candidate measured 16.46 µs and the existing MegaGate measured 14.42 µs. The normal serving comparison retains MegaGate.
