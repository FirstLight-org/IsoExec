# GLM-5.3-Flash BF16 training collectives

The four-node recipe uses TP4/DP8/EP32/ETP1 for training and four independent TP8/EP8 rollout engines. Each trainer rank owns nine of the 288 routed experts per MoE layer. The measurements below use real Gloo process groups on one host. Four-node NCCL latency and the training elapsed-time ratio remain unmeasured.

| Operation | Wire operands and declared arithmetic | Comparator |
| --- | --- | --- |
| Expert token dispatch and return | Stable sort by owner, communicate BF16 activation rows and integer expert IDs, restore individual FP32 output rows to original top-8 slots. Multiplication by router score, ascending-slot FP32 sum, shared expert and final BF16 round occur at home. Backward sends per-slot output gradients to the owner and returns individual FP32 input-gradient rows. | Prepacked IsoExec and stock PyTorch arms call three equal-scope all-to-all-single exchanges with identical split vectors and operand widths. The complete test also times the count exchange, packing and restoration with a deterministic expert-address marker. |
| Router and shared-expert gradients | One ordered sum over the assigned EP group. Large tensors distribute contiguous element ranges with all-to-all, fold sources in ascending rank order in FP32, then all-gather the completed ranges. Routed expert gradients have already seen all sources. | Previous chunked all-gather plus the same ordered fold, and stock distributed SUM on the same input. |
| KDA O-projection TP merge | Gather one complete FP32 subtree per TP rank, join adjacent subtrees in a balanced tree and round once to BF16. The Gloo suite uses the CPU expression for that tree. The NCCL suite calls the placed CUDA combine implementation. | Native group SUM of the FP32 subtrees followed by BF16 cast. |
| Dense BF16 row-parallel projection | Physical B200 TP2 passed on both ranks for a released first-layer down projection, M=1, H=4096, K=12288. All 4,096 output words matched TP1. Each rank reported an admitted Lamport class and zero fallbacks. | This hardware receipt covers correctness; isolated B200 latency is pending. |

The trainer activation backward uses FP32 slot vectors in both directions. The per-operand census traces the corresponding Megatron dispatcher and records the ordinary optimizer reduction types. [Gradient wire widths and 32-rank traces](glm53-flash-bf16-gradient-wire.md)

## One-host transport measurements

One warm-up plus three timed rounds per arm on 2026-12-01, torch 2.14.0+cu130. Values are median milliseconds of the slowest rank per round. CPU scheduling and Gloo socket latency contribute to these measurements. The gradient vector contains 1,048,577 FP32 elements, including a partial final chunk. TP uses 128 rows by 256 columns here. EP widths are 256, top-8, with up to 128 home rows per rank. Rank zero has no home rows. The unskewed case spreads expert IDs across the 288 experts. The skewed variant sends three out of four rows to experts 0 through 7. Cases with 1 and 32 rows and individual round timings are in the data file. [Per-round measurements and checked dimensions](glm53-flash-bf16-comm-gloo.jsonl)

| Ranks | TP | Grad ordered now | Grad previous | Grad stock SUM | TP tree / stock SUM | EP three exchanges, IsoExec / stock | EP three exchanges skewed, IsoExec / stock |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 2 | 8.76 | 8.05 | 3.69 | 1.19 / 1.94 | 3.14 / 3.27 | 3.06 / 2.62 |
| 4 | 4 | 10.55 | 22.51 | 5.97 | 1.12 / 1.08 | 3.37 / 3.37 | 2.09 / 3.11 |
| 8 | 4 | 13.90 | 48.17 | 12.30 | 1.94 / 3.95 | 5.34 / 4.21 | 5.88 / 5.72 |
| 16 | 4 | 20.52 | 118.30 | 21.96 | 3.74 / 4.38 | 5.73 / 4.28 | 8.58 / 8.55 |
| 32 | 4 | 29.02 | 558.20 | 26.20 | 2.63 / 2.50 | 11.31 / 11.99 | 21.28 / 19.23 |

All ordered gradient results matched a separately computed complete ascending-rank fold bit for bit. At 32 ranks, generic SUM differed on 761,093 of 1,048,577 FP32 elements for the constructed cancellation-sensitive vector. Every received expert-address marker returned to its original token and slot, including the deliberately empty rank. The complete 32-rank plan, pack, marker and restore measured 17.58 ms unskewed and 65.40 ms skewed. The dimensions and tensors in this experiment isolate communication and omit the expert GEMMs.

## Checkpoint-width CPU transport

A separate 32-rank Gloo run on the same one host used the full hidden width of 4,096 and a shared projection gradient of 8,388,608 FP32 elements. The ordered gradient kernel took 186.93 ms, its previous chunked implementation 2,952.36 ms, and native Gloo SUM 91.74 ms. The ordered result matched complete reference accumulation bit for bit. Native SUM differed at 6,088,490 elements on the cancellation input. Each rank receives 1.9375 input tensors' worth of remote payload for the two large ordered collectives at EP32. The old all-gather receives 31. These are logical payloads per rank. Network protocol and physical links determine observed traffic.

| Maximum home rows per rank | Actual world home rows | Packing | Busiest owner's route count | Full addressed round trip, ms | Three prepared exchanges, IsoExec / stock, ms |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 31 | Spread | 10 | 8.04 | 6.02 / 5.69 |
| 1 | 31 | Skewed | 248 | 10.17 | 6.82 / 7.43 |
| 32 | 961 | Spread | 256 | 20.42 | 11.12 / 10.39 |
| 32 | 961 | Skewed | 5,932 | 195.13 | 76.90 / 67.39 |
| 128 | 3,937 | Spread | 1,006 | 94.36 | 30.83 / 29.26 |
| 128 | 3,937 | Skewed | 23,971 | 615.64 | 217.69 / 220.47 |

At 128 rows, the TP4 CPU gather/tree took 18.72 ms and native SUM followed by a BF16 cast took 6.63 ms. All owner and return-slot checks passed at each routing density. The native and IsoExec three-exchange substeps use identical Gloo primitives, so the skewed case also measures the cost of a single heavily loaded recipient. The larger gap for the complete round trip includes rank-local packing, the address-marker computation and restoration. [Per-round results](glm53-flash-bf16-comm-gloo.jsonl)

## Physical two-B200 NCCL controls

Two distinct B200s on one host ran TP2/EP2 with hidden width 4,096. Five timed rounds report synchronized wall time on the slowest rank. The 128-row KDA output tree, starting from an already computed FP32 subtree on each rank, measured 107.45 µs versus 54.21 µs for stock SUM and the BF16 cast. The exact adjacent-rank tree passed for 1, 32 and 128 rows. A 1,048,576-element replicated FP32 gradient passed its rank-order check and took 498.52 µs versus 72.16 µs for stock SUM. That build used the chunked gather at two ranks. The owner-sharded implementation starts at three ranks for sufficiently large tensors.

In the 128-row EP test the deliberately empty first home rank left 127 tokens on the second. With spread routes, the two owners received 511 and 505 rows. The three already-packed IsoExec exchanges took 131.9 µs, versus 125.2 µs using the stock primitives. Under skew the ownership was 893 and 123 rows and the corresponding times were 170.0 and 149.7 µs. Planning, packing, exchanging, labeling the received rows and restoring them to the original token slots took 511.5 and 515.5 µs for the two inputs. All owner, slot and root checks passed. These controls isolate transport and restoration from the expert GEMMs. [Two-B200 individual rounds and checks](glm53-flash-bf16-comm-nccl-tp2.jsonl)

## Measure the production topology

From the checkout and pinned environment, launch the same command on each allocated host with its own node rank. These shapes use hidden width 4096 and the 8,388,608 FP32 elements of a shared [2048,4096] projection gradient. Output includes per-rank host identities and GPU UUIDs, local home/owner token counts, parity checks, and every round on the actual NCCL groups.

```bash
"$RUNTIME/venv/bin/torchrun" --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$HEAD_IP" --master-port=29648 scripts/bench_glm_flash_bf16_comm.py \
  --backend nccl --tp 4 --tokens 1 32 128 --width 4096 --grad-elements 8388608 \
  --rounds 5 --output "$RUN_ROOT/bf16-comm-nccl32.json"
```

The four-node preflight also records one JSON rank map per actual launch. Run the engine preflight on each host and the trainer preflight on all four. At EP32 the addressed exchange checks 4 KiB per source–destination pair in both directions, including 768 cross-host pairs. The engine maps contain one host and eight devices each. Actual training supplies the runtime actor placement, weight synchronization and step timings. [Four-node BF16 launch and rank receipts](glm53-flash-bf16-four-node.md)


## Two-rank persistent BF16 expert returns

Two B200 ranks exercised the GLM post-down MegaMoE implementation over NVLink. The test read the physical FP32 return buffer at each home rank, before scoring, and compared each selected expert and the shared expert to separately evaluated dense projections. The inputs used H4096, I2048, eight routed experts and top-2 selections. For 1, 3, 8, 32 and 128 global rows, the eager call and two graph replays with new routes and scores matched all **6,340,608** returned FP32 words and **4,227,072** replicated BF16 output words. This includes a rank with no home rows when the global batch is one. The test checks data type and arithmetic on a single NVLink domain. The released 288-expert layer and multi-host NCCL require their own measurements. [Per-rank word counts and source revision](glm53-flash-bf16-persistent-moe.jsonl)


## Four physical B200s on one host

The engine MoE test completed on device indices 0, 1, 2 and 3 with TP4/EP4. All four ranks passed the 288-expert H4096 released-geometry eager smoke at engine capacity 4,096. A second 64-expert H512 fixture checked eager output, CUDA graph row counts 1/7/128 and updates of two weight storages on each rank. The fixtures use reproducible operands. A native distributed timing pair and cross-host traffic still require separate measurements. [Rank receipts, source commit and log hashes](glm53-flash-bf16-persistent-moe.jsonl)

## Adjacent FP32 subtree merge on two B200s

One FP32 node per TP rank reaches the merge. On supported peer groups the existing Lamport kernel evaluates the rank-ordered adjacent binary tree and rounds the root once to BF16. The fallback sends FP32 nodes by NCCL into one rank-major allocation and runs the same tree. Each sample synchronizes and takes the maximum wall time across ranks. The median uses nine rounds per provider.

| Rows at H4096 | IsoExec (µs) | NCCL SUM then BF16 (µs) | Ratio |
| ---: | ---: | ---: | ---: |
| 1 | 42.39 | 49.77 | 0.852× |
| 37 | 45.95 | 47.77 | 0.962× |
| 95 | 43.34 | 47.88 | 0.905× |
| 128 | 42.88 | 49.65 | 0.863× |
| 259 | 46.95 | 67.34 | 0.697× |

A separate two-rank test checked the frozen CUDA tree on six row counts, three graph replays with changed operands, the lifetime of a prior result and the FP32 adjoint. A 257-column case exercised the gather fallback. Four-process Gloo tests exercise a cancellation-sensitive four-rank tree. Physical TP4/TP8 timing remains open. [Per-rank UUIDs and rounds](glm53-flash-bf16-comm-nccl-tp2.jsonl)

## Two-rank replicated FP32 gradient on NVLink

The gradient policy folds the sources in ascending group rank. For exactly two ranks that operation is one FP32 add with rank 0 on the left. The admitted PIK peer kernel places both operands in that order. The output keeps all FP32 bits. Larger groups continue to use the ascending rank fold. The two-rank path falls back to the original collective when peer access, layout or buffer capacity precludes the fast path.

For 1,048,576 FP32 elements on two physical B200s, the median of nine synchronized slowest-rank timings was **65.00 µs against 65.73 µs for NCCL SUM (0.989×)**. The same run measured the previous chunked gather and fold at 298.29 µs. The device test checked six sizes from 8 to 1,048,579, including odd tails, cancellation, signed zero, subnormals and NaNs. Three changed-input CUDA graph replays per size reproduced the ordered oracle word for word. The four-node training recipe uses EP32 for router and shared gradients and needs its own measurement. [Nine per-round measurements and graph checks](glm53-flash-bf16-comm-nccl-tp2.jsonl)
