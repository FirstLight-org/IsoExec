# DeepSeek-V4.1-Flash low-bit training capacity on 3×8 and 4×8 B200

The multi-node GSM8K comparison ([runbook](v41-flash-lowbit-multinode.md)) colocates one TP8/EP8 rollout engine per node with a trainer whose expert-parallel group spans every GPU. The recipe's shape is three nodes at TP4/DP6/EP24/ETP1 (`deploy/node3x8_gsm8k_lowbit.json`); four nodes run TP4/DP8/EP32 (`deploy/node4x8_gsm8k_lowbit.json`). Both arms load the official FP8/FP4 release and train every text parameter, the 384 routed experts included. This page gives the static bytes each trainer GPU, each node's host memory and each node's optimizer disk must hold, from the checkpoint's header census and the IsoExec model built on meta tensors with the trainer's TP shapes. It needs no GPU.

## Verdict

| Shape, trainer | Arm | Static HBM per trainer GPU | Left of 179.06 GiB before activations | Host static per node (of 2,015.5 GiB) | Adam files per node | Fits |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 3×8, TP4/DP6/EP24 | native | 141.68 GiB | **37.38 GiB** | 756.7 GiB (1,259 GiB left) | 2,064.7 GiB | Statically yes |
| 3×8, TP4/DP6/EP24 | IsoExec | 164.60 GiB | **14.46 GiB** | 779.9 GiB (1,236 GiB left; +114 GiB page cache) | 2,199.3 GiB | Statically yes; the activation peak decides (below) |
| 4×8, TP4/DP8/EP32 | native | 110.04 GiB | 69.02 GiB | 672.3 GiB | 1,548.5 GiB | Yes |
| 4×8, TP4/DP8/EP32 | IsoExec | 130.16 GiB | 48.90 GiB | 695.5 GiB | 1,682.8 GiB | Yes |
| 3×8, TP1/DP24/EP24 | native | 172.85 GiB | 6.21 GiB | 839.8 GiB | 2,055.7 GiB | **No** |
| 3×8, TP1/DP24/EP24 | IsoExec | 190.35 GiB | −11.29 GiB | 839.8 GiB | 2,183.7 GiB | **No** |
| 4×8, TP1/DP32/EP32 | native | 141.21 GiB | 37.85 GiB | 755.4 GiB | 1,541.8 GiB | Statically yes |
| 4×8, TP1/DP32/EP32 | IsoExec | 155.91 GiB | 23.15 GiB | 755.4 GiB | 1,671.2 GiB | Statically yes |

Use 3×8 at TP4. At TP1 three nodes fit neither arm: EP24 puts 16 of each layer's 384 routed experts on every rank instead of 12, which adds 10.5 GiB of parameters and 21.1 GiB of FP32 main gradients per GPU. TP4 recovers the space because both arms shard their attention projections over the TP group. The arms shard different sets, each as its own model does:

| Sharded at TP4 | Native (megatron-core and the V4.1 TP port) | IsoExec (`holders.py` axes) |
| --- | --- | --- |
| Attention `wq_b`, `attn_sink` (heads), `wo_a` (head groups), `wo_b` (row-parallel) | yes | yes: masters, FP8 codes and scales |
| Head (vocabulary) | yes | yes |
| Embedding (vocabulary) | yes | no: whole on every rank |
| Shared expert (FC1 column-, FC2 row-parallel) | yes | no: whole on every rank, run on each TP rank's 1/TP of the rows |
| `wq_a`, `wkv`, compressor, indexer, Engram, mHC, router, norms | no | no |
| Freed per GPU against TP1 at 3×8 | 31.17 GiB | 25.75 GiB |

IsoExec at 3×8 TP4 therefore has 14.46 GiB left against native's 37.38. The 22.92 GiB between them are IsoExec's FP8/FP4 codes and scales (14.22 GiB more than native's frozen indexer) and its whole embedding and shared expert (8.71 GiB of parameters and FP32 gradients that native splits four ways). The low-bit trainer keeps no derived copy of its codes on the device (see below). Host memory is not the constraint in any shape: about 1.2 TiB per node stays free during rollout before page cache.

IsoExec keeps the shared expert whole and runs it, with the routed experts, on each TP rank's own 1/TP of the rows. Splitting the embedding by vocabulary, as the head already is, would free 2.78 GiB per GPU; the trainer does not do this today.

## Per trainer GPU

| GiB per GPU | 3×8 TP4 native | 3×8 TP4 IsoExec | 4×8 TP4 native | 4×8 TP4 IsoExec |
| --- | ---: | ---: | ---: | ---: |
| Trainable parameters (BF16, FP32 for mHC and attention sinks) | 47.25 | 50.15 | 36.70 | 39.60 |
| FP32 main gradients | 94.35 | 100.15 | 73.26 | 79.06 |
| Frozen tensors | 0.08 | 14.30 | 0.08 | 11.50 |
| Derived copies kept on the device | 0 | 0 | 0 | 0 |
| **Static total** | **141.68** | **164.60** | **110.04** | **130.16** |

| IsoExec frozen per GPU at 3×8 TP4 | GiB |
| --- | ---: |
| Routed experts' FP4 codes (this rank's 16 experts × 40 layers) and E8M0 scales | 11.21 |
| Attention FP8 codes and scales (this rank's quarter of `wq_b`, `wo_a`, `wo_b`; whole `wq_a`, `wkv`) | 1.44 |
| Shared experts' FP8 codes (whole) | 1.32 |
| Engram projection FP8 codes, indexer | 0.29 + 0.04 |

At TP1 the two arms train the same elements per rank: 8,216,163,328 dense BF16, 39,326,320 FP32 and 16,986,931,200 routed-expert elements at EP32 (22,649,241,600 at EP24). At TP4 native holds 2,638,394,368 dense BF16 elements per rank, 7,437,027,840 of its dense elements being split four ways, and IsoExec holds more, as above. Native SkyRL decodes the release's FP8 and FP4 tensors into BF16 Megatron parameters. It ships them to vLLM, which quantizes them again on reload. Its only frozen tensor is the sparse indexer (43.5M BF16 elements). IsoExec trains the same BF16 masters, but the rollout and the trainer's forward both read the native low-bit codes. The trainer therefore keeps the codes and scales beside the masters and re-encodes them after each step, which costs 14.30 GiB at 3×8 TP4 (14.78 GiB at 4×8 TP1).

The low-bit trainer keeps no derived copy of its codes on the device (IsoExec `cb77edcf`, `f54dc3b6` and `1499f2c9`). The BF16 decode of each FP8 projection that the straight-through backward multiplies with, the MegaMoE operands of the rank's routed experts and shared expert, and `wo_a`'s FP8 operand permuted for `fp8_einsum` are each derived by the call that uses them, and no module keeps them. Before these commits the trainer held them for the whole run: a BF16 decode cache of 10.02 GiB and packed MegaMoE operands of 9.73 GiB per GPU at EP32, which left 3.41 GiB at 4×8, and 1.29 GiB more for `wo_a`'s operand, which this estimate did not count. What remains is a transient per-layer set, part of the activation peak rather than the static total:

| IsoExec transient per GPU at EP32 (TP1) | GiB | Lives |
| --- | ---: | --- |
| One layer's BF16 decodes | about 0.25 | from the layer's recompute through its backward (layer recompute, `trainer.gradient_checkpointing`) |
| One MoE call's packed operands (12 routed experts and the shared expert) | about 0.26 | for that call |

Deriving them per call costs time instead. Per rank and step at 4×8 (6 training microbatches, 40 layers, 12 experts), the trainer makes about 720 packs, 240 layer decodes and 720 `wo_a` operands. Timed one by one at the full model's sizes, they take about 0.55 s of device time when the host runs ahead of the device, and at most about 1.0 s when it does not. The trainer lane puts this at about 1 to 1.5 percent of the step. Logprobs, gradients, post-step parameters and the weight stream are bitwise those of the trainer that kept the copies. The measurements are in `docs/v41-lowbit-e2e.md` ("Trainer memory") and in the trainer lane's `analysis/transient_cost_new.json`.

Activations are excluded. On the native three-layer slice (release layers 0, 1, 20 at EP4, ≤768 tokens per microbatch), the trainer's peak allocation was 84.03 GiB against 68.0 GiB of static buffers, about 16 GiB of dynamic memory. IsoExec recomputes each layer (full, uniform, one layer) and native recomputes nothing (`gradient_checkpointing=false`) until the static-memory work (lane L7) lands, so IsoExec keeps fewer activations, with 22.9 GiB less room for them at 3×8 TP4. Both arms run one MLP chunk (the declaration's `trainer.mlp_chunks_for_training`). At TP4 both arms run sequence parallelism (the declaration's `trainer.sequence_parallel`), so each rank's per-layer checkpoints hold its quarter of the microbatch's rows in either arm. The full model's peak at 1,728 rows per microbatch is the first GPU measurement to take on the cluster: the trainer reports `policy/peak_mem_allocated_gb_max` every step, and the report includes it in the paper table.

## Rollout on the same GPUs

During rollout the trainer has offloaded its parameters to pinned host memory and released its gradients, and SkyRL has written its frozen tensors to unlinked files. Each engine rank holds about 34.8 GiB of weights at TP8 (dense text 9.17 GiB and routed experts 268.95 GiB per engine, split eight ways), about 10% more for IsoExec. With 0.8 utilization (143.2 GiB per GPU), that leaves roughly 100 GiB for KV cache and CUDA graphs. A TP4 engine would hold 69.5 GiB per rank. The IsoExec trainer keeps no derived copy of its codes, so none sits beside the engine during rollout. The run's per-node GPU samples show what the asleep engine and the offloaded trainer actually leave.

## Host memory per node

| GiB per node during rollout | 3×8 TP4 native | 3×8 TP4 IsoExec | 4×8 TP4 native | 4×8 TP4 IsoExec |
| --- | ---: | ---: | ---: | ---: |
| Engram hash tables, engine and trainer copies (2 × 188.83) | 377.7 | 377.7 | 377.7 | 377.7 |
| Megatron's pinned parameter copy of 8 ranks plus the disk optimizer's pinned staging (8 × 128 MiB) | 379.0 | 402.2 | 294.6 | 317.8 |
| **Static total** | **756.7** | **779.9** | **672.3** | **695.5** |
| Free of 2,015.5 GiB | 1,258.8 | 1,235.6 | 1,343.2 | 1,320.0 |
| Frozen tensors in page cache | 0.6 | 114.4 | 0.6 | 92.0 |

The two Engram tables (layers with 384,006,168 and 384,016,682 rows, FP8 [rows, 256] plus E8M0 [rows, 8]) are 188.83 GiB per copy. IsoExec keeps the engine's and the trainer's copies in one `/dev/shm` segment each per node, so `/dev/shm` needs 378 GiB free. Native keeps vLLM's CPU-offloaded tables and SkyRL's node-sharded trainer rows (`SKYRL_DSV41_ENGRAM_TABLE_DEVICE=cpu`) in pinned memory. The table excludes the checkpoint loaders, Ray (the object store is capped at 2 GiB in the runbook) and Python processes. It also excludes the page cache of the Adam files, which can occupy all free memory during the optimizer step. The run samples MemAvailable, Shmem, Cached and Dirty on every node (`memory/<host>.jsonl`), so reclaimable cache can be told apart from pinned memory. The cluster check before each arm requires the arm's static total available on every node (3×8 TP4: 757 GiB native, 780 GiB IsoExec), and for IsoExec 378 GiB free in `/dev/shm`.

## Optimizer disk per node

SkyRL's disk optimizer keeps FP32 Adam state on node-local storage: 12 bytes per BF16 element (main, first and second moment) and 8 per FP32 element. Each rank's dense tensors (its TP shard, or the whole replicated tensor) are sharded over DP = GPUs / TP. Expert tensors are whole on each rank, because expert DP is 1. IsoExec's shared experts and routers are expert tensors, summed once per step over the EP group, whereas native shards them over TP and DP like any dense tensor. That accounts for most of IsoExec's extra 16.8 GiB per rank at 3×8 TP4.

| Adam state | 3×8 TP4 native | 3×8 TP4 IsoExec | 4×8 TP4 native | 4×8 TP4 IsoExec |
| --- | ---: | ---: | ---: | ---: |
| Per rank | 258.1 GiB | 274.9 GiB | 193.6 GiB | 210.4 GiB |
| Per node | 2,064.7 GiB | 2,199.3 GiB | 1,548.5 GiB | 1,682.8 GiB |
| Read plus write per update per node | 4,129.4 GiB | 4,398.5 GiB | 3,097.1 GiB | 3,365.7 GiB |
| At 10 GiB/s per node | 413 s | 440 s | 310 s | 337 s |

The cluster check requires 5% more than the per-node figure free under `ADAM_ROOT` on every node (3×8 TP4: 2,168 GiB native, 2,310 GiB IsoExec). Each arm deletes its files when it ends. The I/O ratio between the arms is 1.065 at 3×8 TP4. Each update streams the whole state, so the storage's sustained rate per node bounds the policy-training time of both arms. Record it beside the step times.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH="$CODE/IsoExec:$CODE/SkyRL" "$PY" \
  "$CODE/IsoExec/scripts/estimate_v41_flash_lowbit_training_capacity.py" --output capacity.json
```

It reads the release's header census (`isoexec/models/deepseek_v4_1_flash/tests/fixtures/checkpoint_index.json`) and config, declares the low-bit recipe, and runs both declarations at their trainer TP in about ten seconds. The native count is a rule, checked by `tests/scripts/test_v41_flash_lowbit_capacity_cpu.py` against Megatron's logged parameter count on the three-layer slice (12,176,311,522); under TP it splits the tensors megatron-core and the V4.1 TP port split (`NATIVE_TP_SHARDED`). The IsoExec count builds the model on meta tensors with the trainer's TP shapes (each holder's shard axes), placement and expert marking. The TP1 rows of the verdict come from TP1 declarations. `--deployment` selects other declarations and `--host-gib` sets the node's memory.

## Open GPU measurements

- The trainer's per-microbatch activation peak at 1,728 rows with each arm's recomputation on the full model, IsoExec's first (14.46 GiB of room); native's at TP4 needs the native TP port; both arms run sequence parallelism.
- What the asleep engine and the offloaded trainer leave on each GPU during rollout.
- Peak HBM and host memory of the first full step on the allocation, from `policy/peak_mem_allocated_gb_max` and `memory/<host>.jsonl`.
- The sustained read-plus-write rate of `ADAM_ROOT` on each node.
