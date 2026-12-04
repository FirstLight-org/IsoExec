# DeepSeek-V4.1-Flash low-bit training capacity on 4×8 and 3×8 B200

The multi-node GSM8K comparison ([runbook](v41-flash-lowbit-multinode.md)) colocates one TP8/EP8 rollout engine per node with a TP1 trainer whose expert-parallel group spans every GPU: EP32 = DP32 on four nodes (`deploy/node4x8_gsm8k_lowbit.json`) or EP24 = DP24 on three (`deploy/node3x8_gsm8k_lowbit.json`). Both arms load the official FP8/FP4 release and train every text parameter, the 384 routed experts included. This page gives the static bytes each trainer GPU, each node's host memory and each node's optimizer disk must hold, from the checkpoint's header census and the IsoExec model built on meta tensors. It needs no GPU.

## Verdict

| Shape | Arm | Static HBM per trainer GPU | Left of 179.06 GiB before activations | Host static per node (of 2,015.5 GiB) | Adam files per node | Fits |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 4×8 | native | 141.21 GiB | **37.85 GiB** | 755.4 GiB (1,260 GiB left) | 1,541.8 GiB | Statically yes; the activation peak at 1,536 tokens needs a GPU check |
| 4×8 | IsoExec | 175.65 GiB | **3.41 GiB** | 755.4 GiB (1,260 GiB left; +118 GiB page cache) | 1,671.2 GiB | **No.** Fits only after the trainer drops or offloads its derived weight caches |
| 3×8 | native | 172.85 GiB | **6.21 GiB** | 839.8 GiB (1,176 GiB left) | 2,055.7 GiB | **No** |
| 3×8 | IsoExec | 212.89 GiB | **−33.83 GiB** | 839.8 GiB (1,176 GiB left; +141 GiB page cache) | 2,183.7 GiB | **No** |

Use 4×8. Three nodes do not fit either arm. At TP1 and EP24, every rank holds 16 of each layer's 384 routed experts instead of 12, which adds 10.5 GiB of parameters and 21.1 GiB of FP32 main gradients per GPU. Native SkyRL's V4.1 attention admits only trainer TP1, so a wider TP cannot recover the space. The 4×8 IsoExec arm also fails until the trainer stops keeping two derived copies of its frozen codes on the device (see below). Host memory is not the constraint in any shape: about 1.2 TiB per node stays free during rollout before page cache.

## Per trainer GPU

| GiB per GPU | 4×8 native | 4×8 IsoExec | 3×8 native | 3×8 IsoExec |
| --- | ---: | ---: | ---: | ---: |
| Trainable parameters (BF16, FP32 for mHC and attention sinks) | 47.09 | 47.09 | 57.64 | 57.64 |
| FP32 main gradients | 94.04 | 94.04 | 115.13 | 115.13 |
| Frozen tensors | 0.08 | 14.78 | 0.08 | 17.58 |
| Derived copies kept on the device | 0 | 19.74 | 0 | 22.55 |
| **Static total** | **141.21** | **175.65** | **172.85** | **212.89** |

The two arms train the same elements per rank: 8,216,163,328 dense BF16, 39,326,320 FP32 and 16,986,931,200 routed-expert elements at EP32 (22,649,241,600 at EP24). Native SkyRL decodes the release's FP8 and FP4 tensors into BF16 Megatron parameters. It ships them to vLLM, which quantizes them again on reload. Its only frozen tensor is the sparse indexer (43.5M BF16 elements). IsoExec trains the same BF16 masters, but the rollout and the trainer's forward both read the native low-bit codes. The trainer therefore keeps the codes and scales beside the masters and re-encodes them after each step, which costs 14.78 GiB at EP32:

| IsoExec frozen per GPU at EP32 | GiB |
| --- | ---: |
| Routed experts' FP4 codes (this rank's 12 experts × 40 layers) and E8M0 scales | 7.91 + 0.49 |
| Attention FP8 codes and scales | 4.72 + 0.01 |
| Shared experts' FP8 codes | 1.32 |
| Engram projection FP8 codes, indexer | 0.29 + 0.04 |

The low-bit trainer also keeps two derived copies on the device for the whole run. Neither is a parameter, and neither is freed when SkyRL offloads the model for rollout:

| IsoExec derived per GPU at EP32 | GiB | Code site |
| --- | ---: | --- |
| BF16 decode of every FP8 projection with a master (attention 9.43, Engram 0.59), cached under autograd | 10.02 | `Fp8Linear._values`, `isoexec/ops/mm/deepseek_fp8_sm100/linear.py:153` |
| MegaMoE operands packed from the local routed experts' and the shared expert's codes and scales | 9.73 | `V41Layer._lowbit_packed` / `lowbit_experts`, `isoexec/models/deepseek_v4_1_flash/block.py:575-592` |

`IsoExecPolicyWorker.offload_to_cpu` (`isoexec/integrations/skyrl/workers.py:74`) calls Megatron's offload and then only `residency.release`, and `refresh_derived_weights` re-derives both caches in place after each update. Dropping the decode cache would leave 13.4 GiB at 4×8. Dropping both would leave 23.2 GiB, still 14.8 GiB (the codes) short of native. That would match the native arm's margin in kind, but its size must be checked against the measured activation peak. The change belongs to the low-bit integration lane, not to this recipe.

Activations are excluded. On the native three-layer slice (release layers 0, 1, 20 at EP4, ≤768 tokens per microbatch), the trainer's peak allocation was 84.03 GiB against 68.0 GiB of static buffers, about 16 GiB of dynamic memory. IsoExec recomputes each layer (full, uniform, one layer) and native recomputes selectively (MoE, mHC, layer norm). The full model's peak at 1,536 tokens per microbatch is the first GPU measurement to take: the trainer reports `policy/peak_mem_allocated_gb_max` every step, and the report includes it in the paper table.

## Rollout on the same GPUs

During rollout the trainer has offloaded its parameters to pinned host memory and released its gradients, and SkyRL has written its frozen tensors to unlinked files. Each engine rank holds about 34.8 GiB of weights at TP8 (dense text 9.17 GiB and routed experts 268.95 GiB per engine, split eight ways), about 10% more for IsoExec. With 0.8 utilization (143.2 GiB per GPU), that leaves roughly 100 GiB for KV cache and CUDA graphs. A TP4 engine would hold 69.5 GiB per rank. If the IsoExec trainer's 19.74 GiB of derived caches stay resident through rollout, as the code reads, they sit beside the engine's 143.2 GiB and leave about 16 GiB. SkyRL starts the engines and puts them to sleep before it builds the trainer, so vLLM's start-up check does not see these caches. The run's per-node GPU samples show whether they persist.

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
- Whether the IsoExec trainer's decode and packed caches stay resident during rollout, and what the asleep engine and the offloaded trainer leave on each GPU.
- Peak HBM and host memory of the first full step on the allocation, from `policy/peak_mem_allocated_gb_max` and `memory/<host>.jsonl`.
- The sustained read-plus-write rate of `ADAM_ROOT` on each node.
