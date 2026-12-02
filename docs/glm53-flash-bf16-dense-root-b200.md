# Dense BF16 local row-parallel producer on B200

These measurements isolate the layer-0 feed-forward down projection from the official GLM-5.3-Flash BF16 checkpoint. Each capture runs on one physical GPU. Logical tensor parallelism (TP) selects the weight shard and the prescribed local output precision. TP1 publishes BF16. Higher TP degrees publish FP32 partial roots for the subsequent policy reduction. Stock vLLM returns BF16 in this isolated comparison. Transport, other FFN operations, and optimizer work are outside the measured interval.

All runs use policy target batch 128. The public reference evaluates the prescribed contiguous leaves and FP32 tree. The candidate holds its subtree roots in tensor memory across the tensor-core input pipeline. Each timed sample rotates the order of separately captured stock vLLM, reference and candidate graphs, with a warm launch and five synchronized replays per arm. Three input patterns exercise zero rows, changed magnitude, and a mutation of the released weight storage. Every candidate output word is compared with the public implementation for all three patterns. The stock comparison uses relative L2 distance, since the stock GEMM executes a different reduction. The raw evidence includes each round and the stock dispatch registrations.

| Dispatch | TP | Rows | Local leaves | Checked words | Clean rounds | Stock µs | Reference µs | Candidate µs | Candidate / stock |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| explicit | 1 | 1024 | 8 | 12,582,912 | 7/7 | 70.697 | 93.116 | 76.929 | 1.0882 |
| explicit | 1 | 4096 | 8 | 50,331,648 | 7/7 | 262.800 | 338.112 | 289.954 | 1.1033 |
| explicit | 1 | 641 | 8 | 7,876,608 | 7/7 | 54.850 | 71.819 | 64.474 | 1.1755 |
| explicit | 4 | 1536 | 2 | 18,874,368 | 7/7 | 32.233 | 36.699 | 34.158 | 1.0597 |
| selected + early=3 | 1 | 641 | 8 | 7,876,608 | 7/7 | 54.753 | 71.493 | 63.630 | 1.1621 |
| selected | 1 | 1024 | 8 | 12,582,912 | 7/7 | 70.372 | 93.283 | 75.995 | 1.0799 |

The selector tests the number of compatible local leaves and available physical SM100 cluster waves. Runtime row count is used only for physical occupancy. The policy batch and full logical reduction extent determine the arithmetic. An additional graph in the selector runs publishes the changed weight on the stream before invoking the public producer and checks every captured output word. The forced early-launch rows exercise this ordering under the optional early-launch configuration.

The explicit producer passes the 1.10 latency target at TP1 M1024 and at TP4 M1536 for the local rank-0 shard. The TP1 M641 and M4096 results exceed the target. These microbenchmarks do not establish full TP4 transport or end-to-end rollout performance.

The exact build revisions, captured graph checks, independent stock registrations and raw round times are in [the measured runs](glm53-flash-bf16-dense-root-b200.json).
