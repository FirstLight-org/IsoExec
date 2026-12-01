# GLM-5.3-Flash BF16 kernel validation on B200

The serving measurements use weights from the official 45-layer BF16 release. Tests that load layers 0–3 exercise the distinct tensor geometries with their released parameters. The model contains 34 KDA and 11 sparse attention blocks. Three feed-forward blocks are dense and 42 route to experts. The four-GPU throughput benchmark loads every layer.

## Serving forward operators

| Operator and shape | IsoExec | Stock native | Time ratio | Scope |
| --- | ---: | ---: | ---: | --- |
| Layer 3 MoE, M128 decode, single B200 | 2,367.84 µs | 1,635.18 µs | 1.448× | Graph, 288 routed experts, top eight plus shared. Five interleaved uncontended measurements. Both inputs match the declared IsoExec operator word for word; stock TRT-LLM plus its stock shared-expert GEMMs. |
| Layer 3 MoE, M256 prefill, single B200 | 2,656.59 µs | 1,991.16 µs | 1.334× | Eager, shared included. With graph replay both arms measured 2,649.02 and 1,774.73 µs, respectively. |
| KDA prefill, 16 local heads, eight 128-token chunks | 158.14 µs | 81.76 µs | 1.934× | Local recurrence including gates and state write versus stock FlashKDA, nine clean rounds. Output-relative L2 of 0.00623, IsoExec repeatable. |
| KDA ordinary decode, 16 local heads, 64 requests | 70.72 µs | 67.36 µs | 1.050× | Local recurrence versus stock vLLM recurrent KDA, nine clean rounds. Output-relative L2 of 0.00429. Closing a 64-token chunk needs separate timing. |

The final four-stream mean at M128 improved from 18.66 to 5.86 µs after the archived ordered CUDA implementation was shared with the inference path. The corresponding stock mean measured 5.20 µs. All five input sizes (1, 8, 32, 128 and 256) matched the declared arithmetic and reversed-batch test byte for byte. The isolated first-call checks and both GPU gradient tests passed. The CSV retains the original serving sweep so readers can identify the change.

The KDA head count is the rank-local shape used at TP4. The MoE rows use a whole MoE layer on one card, excluding EP communication. The complete TP4 engine exercises its rank-local expert count, dispatch, returns and collectives. Cross-provider numerical differences are recorded separately from comparisons to IsoExec's declared order.

The serving-operator CSV includes five token counts per operator, five individual CUDA-event rounds per arm when available, physical card IDs, relative errors and byte comparisons. The first sweep captured each isolated operator graph in a fresh process for each provider, and scheduled the two processes successively. The M128 TP4 vocabulary projection covers a rank's 38,720 columns of the 154,880-token vocabulary. Vocabulary exchange is a separate operation. The embedding row covers local table lookup and expansion to four residual streams. The norm controls use vLLM's `vllm_c` implementation observed in its production dispatch. The seeded sampling path scores the sampled token and top-1 token and returns rank. The time per individual graph replay can differ from time spent in a fused model graph. [Individual serving results](glm53-flash-bf16-serving-ops.csv) · [Serving benchmark](../scripts/bench_glm_flash_bf16_common.py)

## Correctness and policy coverage

- RMSNorm for widths 512, 1,536 and 4,096 uses a separately evaluated reduction DAG and both BF16 rounding boundaries. The residual merge checks the prescribed source-stream order and casts. The final four-stream mean and the full-row logprob scorer also have exact output comparisons. The CSV records a count only when that comparison ran.
- The mHC pre-projection in the measured checkout still uses a fixed 32-slice implementation. Its equation, row permutation and fused post/pre outputs have independent comparisons. Mapping the split projection and its gradient reductions to the policy generator remains an open item.
- The BF16 expert implementation checks against individual experts using the official router and the global ordering of selected experts, followed by the shared expert. The grouped GEMMs preserve FP32 intermediate reductions. The isolated whole-layer comparison checks both native replay consistency and the IsoExec scheduled reference before timing. [Grouped BF16 MoE implementation](../isoexec/models/glm5_3_flash/grouped_bf16.py)
- KDA, the sparse indexer, sparse MLA and cache write/read have distinct call boundaries, operands and state. Absolute error and repeatability establish different properties from matching a declared reduction schedule. The attention ledger identifies the coverage for each path. [Attention evidence](glm53-flash-bf16-attention.md)
- Expert dispatch, TP row reductions, gradients, scored tokens, optimizer state and weight synchronization have additional distributed requirements. A CPU Gloo 32-rank run exercises protocol and arithmetic, while CUDA transport across four hosts needs physical measurement. The full training comparison remains pending. [Communication evidence](glm53-flash-bf16-communications.md) · [Training operators](glm53-flash-bf16-trainer-kernels.md) · [Four-GPU inference and four-node training commands](glm53-flash-bf16-four-node.md)
