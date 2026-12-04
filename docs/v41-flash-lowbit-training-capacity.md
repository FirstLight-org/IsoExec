# DeepSeek-V4.1-Flash low-bit training capacity on 4×8 and 3×8 B200

The multi-node GSM8K comparison ([runbook](v41-flash-lowbit-multinode.md)) colocates one TP8/EP8 rollout engine per node with a TP1 trainer whose expert-parallel group spans every GPU: EP32 = DP32 on four nodes (`deploy/node4x8_gsm8k_lowbit.json`) or EP24 = DP24 on three (`deploy/node3x8_gsm8k_lowbit.json`). Both arms load the official FP8/FP4 release and train every text parameter, the 384 routed experts included. This page gives the static bytes each trainer GPU, each node's host memory and each node's optimizer disk must hold, from the checkpoint's header census and the IsoExec model built on meta tensors. It needs no GPU.

## Verdict

| Shape | Arm | Static HBM per trainer GPU | Left of 179.06 GiB before activations | Host static per node (of 2,015.5 GiB) | Adam files per node | Fits |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 4×8 | native | 141.21 GiB | **37.85 GiB** | 755.4 GiB (1,260 GiB left) | 1,541.8 GiB | Statically yes; the activation peak at 1,536 tokens needs a GPU check |
| 4×8 | IsoExec | 155.91 GiB | **23.15 GiB** | 755.4 GiB (1,260 GiB left; +118 GiB page cache) | 1,671.2 GiB | Statically yes; the activation peak at 1,536 tokens needs a GPU check |
| 3×8 | native | 172.85 GiB | **6.21 GiB** | 839.8 GiB (1,176 GiB left) | 2,055.7 GiB | **No** |
| 3×8 | IsoExec | 190.35 GiB | **−11.29 GiB** | 839.8 GiB (1,176 GiB left; +141 GiB page cache) | 2,183.7 GiB | **No** |

Use 4×8. Three nodes do not fit either arm. At TP1 and EP24, every rank holds 16 of each layer's 384 routed experts instead of 12, which adds 10.5 GiB of parameters and 21.1 GiB of FP32 main gradients per GPU. Native SkyRL's V4.1 attention admits only trainer TP1, so a wider TP cannot recover the space. At 4×8 both arms fit statically. IsoExec has 23.15 GiB left against native's 37.85, and the 14.7 GiB between them are the low-bit codes and scales the IsoExec trainer keeps beside its masters. It keeps no derived copy of them on the device (see below). Host memory is not the constraint in any shape: about 1.2 TiB per node stays free during rollout before page cache.

## Per trainer GPU

| GiB per GPU | 4×8 native | 4×8 IsoExec | 3×8 native | 3×8 IsoExec |
| --- | ---: | ---: | ---: | ---: |
| Trainable parameters (BF16, FP32 for mHC and attention sinks) | 47.09 | 47.09 | 57.64 | 57.64 |
| FP32 main gradients | 94.04 | 94.04 | 115.13 | 115.13 |
| Frozen tensors | 0.08 | 14.78 | 0.08 | 17.58 |
| Derived copies kept on the device | 0 | 0 | 0 | 0 |
| **Static total** | **141.21** | **155.91** | **172.85** | **190.35** |

The two arms train the same elements per rank: 8,216,163,328 dense BF16, 39,326,320 FP32 and 16,986,931,200 routed-expert elements at EP32 (22,649,241,600 at EP24). Native SkyRL decodes the release's FP8 and FP4 tensors into BF16 Megatron parameters. It ships them to vLLM, which quantizes them again on reload. Its only frozen tensor is the sparse indexer (43.5M BF16 elements). IsoExec trains the same BF16 masters, but the rollout and the trainer's forward both read the native low-bit codes. The trainer therefore keeps the codes and scales beside the masters and re-encodes them after each step, which costs 14.78 GiB at EP32:

| IsoExec frozen per GPU at EP32 | GiB |
| --- | ---: |
| Routed experts' FP4 codes (this rank's 12 experts × 40 layers) and E8M0 scales | 7.91 + 0.49 |
| Attention FP8 codes and scales | 4.72 + 0.01 |
| Shared experts' FP8 codes | 1.32 |
| Engram projection FP8 codes, indexer | 0.29 + 0.04 |

The low-bit trainer keeps no derived copy of its codes on the device (IsoExec `cb77edcf`, `f54dc3b6` and `1499f2c9`). The BF16 decode of each FP8 projection that the straight-through backward multiplies with, the MegaMoE operands of the rank's routed experts and shared expert, and `wo_a`'s FP8 operand permuted for `fp8_einsum` are each derived by the call that uses them, and no module keeps them. Before these commits the trainer held them for the whole run: a BF16 decode cache of 10.02 GiB and packed MegaMoE operands of 9.73 GiB per GPU at EP32, which left 3.41 GiB at 4×8, and 1.29 GiB more for `wo_a`'s operand, which this estimate did not count. What remains is a transient per-layer set, part of the activation peak rather than the static total:

| IsoExec transient per GPU at EP32 | GiB | Lives |
| --- | ---: | --- |
| One layer's BF16 decodes | about 0.25 | from the layer's recompute through its backward (layer recompute, `trainer.gradient_checkpointing`) |
| One MoE call's packed operands (12 routed experts and the shared expert) | about 0.26 | for that call |

Deriving them per call costs time instead. Per rank and step at 4×8 (6 training microbatches, 40 layers, 12 experts), the trainer makes about 720 packs, 240 layer decodes and 720 `wo_a` operands. Timed one by one at the full model's sizes, they take about 0.55 s of device time when the host runs ahead of the device, and at most about 1.0 s when it does not. The trainer lane puts this at about 1 to 1.5 percent of the step. Logprobs, gradients, post-step parameters and the weight stream are bitwise those of the trainer that kept the copies. The measurements are in `docs/v41-lowbit-e2e.md` ("Trainer memory") and in the trainer lane's `analysis/transient_cost_new.json`.

Activations are excluded. On the native three-layer slice (release layers 0, 1, 20 at EP4, ≤768 tokens per microbatch), the trainer's peak allocation was 84.03 GiB against 68.0 GiB of static buffers, about 16 GiB of dynamic memory. IsoExec recomputes each layer (full, uniform, one layer) and native recomputes selectively (MoE, mHC, layer norm), so IsoExec keeps fewer activations, with 14.7 GiB less room for them. The full model's peak at 1,536 tokens per microbatch is the first GPU measurement to take: the trainer reports `policy/peak_mem_allocated_gb_max` every step, and the report includes it in the paper table.

## Rollout on the same GPUs

During rollout the trainer has offloaded its parameters to pinned host memory and released its gradients, and SkyRL has written its frozen tensors to unlinked files. Each engine rank holds about 34.8 GiB of weights at TP8 (dense text 9.17 GiB and routed experts 268.95 GiB per engine, split eight ways), about 10% more for IsoExec. With 0.8 utilization (143.2 GiB per GPU), that leaves roughly 100 GiB for KV cache and CUDA graphs. A TP4 engine would hold 69.5 GiB per rank. The IsoExec trainer keeps no derived copy of its codes, so none sits beside the engine during rollout. The run's per-node GPU samples show what the asleep engine and the offloaded trainer actually leave.

## Host memory per node

| GiB per node during rollout | 4×8 | 3×8 |
| --- | ---: | ---: |
| Engram hash tables, engine and trainer copies (2 × 188.83) | 377.7 | 377.7 |
| Megatron's pinned parameter copy of 8 ranks plus the disk optimizer's pinned staging (8 × 128 MiB) | 377.7 | 462.1 |
| **Static total** | **755.4** | **839.8** |
| Free of 2,015.5 GiB | 1,260.1 | 1,175.7 |
| Frozen tensors in page cache (IsoExec; native 0.65) | 118.3 | 140.7 |

The two Engram tables (layers with 384,006,168 and 384,016,682 rows, FP8 [rows, 256] plus E8M0 [rows, 8]) are 188.83 GiB per copy. IsoExec keeps the engine's and the trainer's copies in one `/dev/shm` segment each per node, so `/dev/shm` needs 378 GiB free. Native keeps vLLM's CPU-offloaded tables and SkyRL's node-sharded trainer rows (`SKYRL_DSV41_ENGRAM_TABLE_DEVICE=cpu`) in pinned memory. The table excludes the checkpoint loaders, Ray (the object store is capped at 2 GiB in the runbook) and Python processes. It also excludes the page cache of the Adam files, which can occupy all free memory during the optimizer step. The run samples MemAvailable, Shmem, Cached and Dirty on every node (`memory/<host>.jsonl`), so reclaimable cache can be told apart from pinned memory. The cluster check before each arm requires 756 GiB (4×8) or 840 GiB (3×8) available on every node, and for IsoExec 378 GiB free in `/dev/shm`.

## Optimizer disk per node

SkyRL's disk optimizer keeps FP32 Adam state on node-local storage: 12 bytes per BF16 element (main, first and second moment) and 8 per FP32 element. Dense tensors are sharded over DP. Expert tensors are whole on each rank, because expert DP is 1. IsoExec's shared experts and routers are expert tensors, summed once per step over the EP group, whereas native shards them over DP like any dense tensor. That accounts for IsoExec's extra 16.2 GiB per rank.

| Adam state | 4×8 native | 4×8 IsoExec | 3×8 native | 3×8 IsoExec |
| --- | ---: | ---: | ---: | ---: |
| Per rank | 192.7 GiB | 208.9 GiB | 257.0 GiB | 273.0 GiB |
| Per node | 1,541.8 GiB | 1,671.2 GiB | 2,055.7 GiB | 2,183.7 GiB |
| Read plus write per update per node | 3,083.6 GiB | 3,342.4 GiB | 4,111.4 GiB | 4,367.4 GiB |
| At 10 GiB/s per node | 308 s | 334 s | 411 s | 437 s |

The cluster check requires 5% more than the per-node figure free under `ADAM_ROOT` on every node. Each arm deletes its files when it ends. The I/O ratio between the arms is 1.084 at 4×8. Each update streams the whole state, so the storage's sustained rate per node bounds the policy-training time of both arms. Record it beside the step times.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH="$CODE/IsoExec:$CODE/SkyRL" "$PY" \
  "$CODE/IsoExec/scripts/estimate_v41_flash_lowbit_training_capacity.py" --output capacity.json
```

It reads the release's header census (`isoexec/models/deepseek_v4_1_flash/tests/fixtures/checkpoint_index.json`) and config, declares the low-bit recipe, and runs both declarations in about ten seconds. The native count is a rule, checked by `tests/scripts/test_v41_flash_lowbit_capacity_cpu.py` against Megatron's logged parameter count on the three-layer slice (12,176,311,522). The IsoExec count builds the model on meta tensors with the trainer's placement and expert marking. `--deployment` selects other declarations and `--host-gib` sets the node's memory.

## Open GPU measurements

- The trainer's per-microbatch activation peak at 1,536 tokens with each arm's recomputation, measured first on the release slice (layers 0, 1, 20) and scaled to the 40 layers.
- What the asleep engine and the offloaded trainer leave on each GPU during rollout.
- Peak HBM and host memory of the first full step on the allocation, from `policy/peak_mem_allocated_gb_max` and `memory/<host>.jsonl`.
- The sustained read-plus-write rate of `ADAM_ROOT` on each node.
