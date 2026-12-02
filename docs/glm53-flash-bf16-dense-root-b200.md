# Dense BF16 local row-parallel producer on B200

These measurements isolate the layer-0 feed-forward down projection from the official GLM-5.3-Flash BF16 checkpoint. Each capture runs on one physical GPU. Logical tensor parallelism (TP) selects the weight shard and the prescribed local output precision. TP1 publishes BF16. Higher TP degrees publish FP32 partial roots for the subsequent policy reduction. Stock vLLM returns BF16 in this isolated comparison. Transport, other FFN operations, and optimizer work are outside the measured interval.

All runs use policy target batch 128. The public reference evaluates the prescribed contiguous leaves and FP32 tree. The candidate holds its subtree roots in tensor memory across the tensor-core input pipeline. Each timed sample rotates the order of separately captured stock vLLM, reference and candidate graphs, with a warm launch and five synchronized replays per arm. Three input patterns exercise zero rows, changed magnitude, and a mutation of the released weight storage. Every candidate output word is compared with the public implementation for all three patterns. The stock comparison uses relative L2 distance, since the stock GEMM executes a different reduction. The raw evidence includes each round and the stock dispatch registrations.

| Dispatch | TP | Rows | Local leaves | Checked words | Clean rounds | Stock µs | Reference µs | Candidate µs | Candidate / stock |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| explicit | 1 | 1024 | 8 | 12,582,912 | 7/7 | 70.697 | 93.116 | 76.929 | 1.0882 |
| explicit | 1 | 4096 | 8 | 50,331,648 | 7/7 | 262.800 | 338.112 | 289.954 | 1.1033 |
| explicit | 1 | 641 | 8 | 7,876,608 | 7/7 | 54.850 | 71.819 | 64.474 | 1.1755 |
| explicit | 4 | 1536 | 2 | 18,874,368 | 7/7 | 32.233 | 36.699 | 34.158 | 1.0597 |
| first selector (3072 × 8192 weight slice) | 1 | 901 | 8 | 8,303,616 | 7/7 | 33.868 | 56.386 | 42.705 | 1.2609 |
| first selector + early=3 | 1 | 641 | 8 | 7,876,608 | 7/7 | 54.753 | 71.493 | 63.630 | 1.1621 |
| first selector | 1 | 1024 | 8 | 12,582,912 | 7/7 | 70.372 | 93.283 | 75.995 | 1.0799 |
| first selector | 1 | 512 | 8 | 6,291,456 | 7/7 | 41.401 | 54.541 | 52.723 | 1.2735 |
| first selector | 1 | 513 | 8 | 6,303,744 | 7/7 | 48.248 | 67.375 | 72.770 | 1.5082 |
| first selector | 2 | 1536 | 4 | 18,874,368 | 7/7 | 56.656 | 64.178 | 59.890 | 1.0571 |
| first selector | 2 | 901 | 4 | 11,071,488 | 7/7 | 37.196 | 45.191 | 41.732 | 1.1220 |
| first selector | 4 | 1536 | 2 | 18,874,368 | 7/7 | 32.581 | 36.693 | 34.072 | 1.0458 |
| first selector | 8 | 641 | 1 | 7,876,608 | 7/7 | 11.958 | 18.126 | 17.712 | 1.4813 |
| cluster-eligible selector | 1 | 513 | 8 | 6,303,744 | 7/7 | 48.321 | 67.282 | 66.322 | 1.3725 |
| cluster-eligible selector | 1 | 640 | 8 | 7,864,320 | 7/7 | 47.474 | 72.923 | 70.429 | 1.4835 |
| cluster-eligible selector | 1 | 641 | 8 | 7,876,608 | 7/7 | 57.293 | 71.782 | 64.275 | 1.1219 |
| cluster-eligible selector | 4 | 1536 | 2 | 18,874,368 | 7/7 | 31.350 | 36.595 | 33.919 | 1.0819 |
| resident-wave selector | 1 | 384 | 8 | 4,718,592 | 7/7 | 41.229 | 52.295 | 50.352 | 1.2213 |
| resident-wave selector | 1 | 385 | 8 | 4,730,880 | 7/7 | 41.582 | 52.163 | 42.466 | 1.0212 |
| resident-wave selector | 1 | 389 | 8 | 4,780,032 | 7/7 | 40.045 | 50.627 | 41.550 | 1.0376 |
| resident-wave selector | 1 | 512 | 8 | 6,291,456 | 7/7 | 40.488 | 54.056 | 42.417 | 1.0476 |
| resident-wave selector | 2 | 512 | 4 | 6,291,456 | 7/7 | 23.679 | 27.749 | 24.413 | 1.0310 |

The first selector tested the number of compatible local leaves and the number of available SM100 cluster waves. It overestimated occupancy when the grid had an odd number of 128-row blocks. The revised selector additionally checks whether the SM count and the actual number of 128-row blocks can form physical multicast pairs. At M513 and M640 it keeps the original producer. At M641 it selects the resident tree. These boundaries follow the vendor scheduler multicast requirement. Runtime row count is used only for physical occupancy. The policy batch and full logical reduction extent determine the arithmetic. An additional graph in each selector run publishes the changed weight on the stream before invoking the public producer and checks every captured output word. The forced early-launch rows exercise this ordering under the optional early-launch configuration.

The explicit producer passes the 1.10 latency target at TP1 M1024 and at TP4 M1536 for the local rank-0 shard. The explicit TP1 M641 and M4096 results exceed the target. The second selector also exceeds the target at TP1 M513, M640 and M641, and the alternate non-power-of-two weight-slice control exceeded it with the first selector. These microbenchmarks do not establish full TP4 transport or end-to-end rollout performance.

The resident-wave selector also accounts for the competing two-way K split. On this device the resident tree becomes profitable once two independent jobs no longer fit in a single wave. The architecture-selected M385, M389, M512 and TP2 M512 measurements meet the ratio threshold. M384 retains the incumbent and exceeds it. The result depends on physical output-tiling and cluster occupancy. The logical K tree, accumulation dtype and publication order stay identical.

The exact build revisions, captured graph checks, independent stock registrations and raw round times are in [the measured runs](glm53-flash-bf16-dense-root-b200.json).

## Full dense trainer block

At TP1, the model-bound dense FFN executes input RMSNorm, the gate and up projections, clamped SwiGLU, and the row projection. The BF16 comparison uses checkpoint layer 0, M1024, target batch 128, and identical input seed 827. The native arm uses Megatron's Transformer Engine layer-normalized column and row parallel linear modules. The IsoExec arm invokes the checkpoint projection through the trainer with the policy row-parallel root. Each arm ran in its own process on the same B200 UUID ending in `11acc` using seven uncontended rounds. The table gives the median of synchronized CUDA event times per call.

| Phase | IsoExec µs | Native µs | IsoExec / native |
|---|---:|---:|---:|
| Forward | 449.104 | 537.562 | 0.8355 |
| Backward | 846.987 | 1,439.923 | 0.5882 |

The experiment checks the output, dX and all four parameter gradients against an independent reference. The maximum relative L2 across the six tensors was 0.00368 for IsoExec and 0.00595 for native. IsoExec also checks every output and gradient word on an exact replay and after changing the previous activation. Each comparison covers 4,194,304 output words, 4,194,304 dX words, 50,331,648 words each for dGate, dUp and dDown, and 4,096 dNorm words. Native backward varied from 1,023 to 1,549 µs across rounds. TP4 communication, expert work and optimizer time require their own measurements. The two [full-block runs](glm53-flash-bf16-dense-actor-b200.json) include raw per-round timings, component errors, seeds and replay counts.

## Complete dense FFN at irregular serving and packed training lengths

On the official layer 0 at TP1 and M641, captured graph replay took 168.606 µs for IsoExec and 159.918 µs for stock vLLM, a 1.0543 ratio. Eager forward took 199.791 and 164.169 µs, a 1.2170 ratio. Each arm checked all 2,625,536 output elements against a reference. Relative L2 was 0.000681 for IsoExec and 0.002493 for vLLM. Each process recorded seven uncontended rounds on B200 UUID ending in `fd67`. The down projection alone exceeded 1.10 at this size in the separate component benchmark. [Layer and projection timings](glm53-flash-bf16-dense-actor-b200.json)

At M1536, Megatron TE and IsoExec trainer processes ran in native, IsoExec, IsoExec, native order on the same GPU. Each process used five uncontended rounds per seed. The median paired ratios for seed 827 were 0.9912 forward and 0.9082 backward. For seed 11887 they were 0.8725 and 0.8705. One forward pair at seed 827 took 772.782 µs for IsoExec versus 659.393 µs for native, a 1.1720 ratio. All four processes used the same policy target batch of 128 and official weights. The IsoExec arms checked byte-exact replay of output, dX and all parameter gradients at each seed. These are complete local FFN timings at TP1. Training placement, optimizer and other layer types have separate costs. [Matched process pairs, gradient checks and all timings](glm53-flash-bf16-dense-actor-b200.json)
