# DeepSeek V4.1 low-bit weight sync (lane L4)

The low-bit engine serves the release's FP8 32 x 32 and FP4 1 x 32 weights at native vLLM 0.33's precision. This
lane lets RL weight updates reach it. The trainer keeps BF16 masters and requantizes them by native SkyRL's export
rule, the wire carries codes and E8M0 scales in checkpoint layout, and the engine writes the shipped bytes and never
quantizes. Every number below was measured on B14 (the release's layers 0-13 at full width; 32,710 synced tensors,
106.5 GB) on B200s.

## Protocol

- **Trainer.** Each component (`V41Layer`, `DecoderEntry`) holds a `requant.Operands` registry of its scaled weights,
  each a BF16 master with its codes and E8M0 scale. `refresh` runs first in the component's
  `refresh_derived_weights` at the end of the optimizer step, after the distributed optimizer's parameter all-gather.
  It requantizes only the masters whose digest changed since their operand was written, by megatron-bridge's
  `quantize_fp8_e4m3fn_like_scale` (32 x 32 blocks) and `quantize_mxfp4_e2m1_like_scale` (routed experts, 1 x 32) as
  `quant/deepseek_v41_native/requant.py` restates them, so untouched weights keep the release's bytes. The masters
  are trainer-only (`trainer_only_roles = ("master",)`) and never enter the stream.
- **Stream.** `IsoExecWeightSource` sends the forward-program identity first and then every engine Parameter as a full
  tensor in checkpoint layout, with FP8 and E8M0 dtypes kept (1-byte floats cross NCCL as `uint8` views). Before it
  yields anything, `requant.check_current` makes one digest pass over masters and operands and refuses any that
  changed since their last refresh (`WEIGHT_OPERANDS_STALE`). With `verify=True` (IPC) it also requantizes every
  refreshed master again and compares (`WEIGHT_OPERANDS_MISMATCH`), and compares each rank's own slice or expert
  rows with the bytes it ships (`WEIGHT_STREAM_MISMATCH`). So the codes the trainer's forward reads, the export of
  the gathered master and the bytes on the wire are one set of bytes.
- **Engine.** After packing, the routed experts live only in the packed MegaMoE operands. Each released holder names
  its rows there (`mega_lowbit.RoutedSlot`, set as the runtime's `_isoexec_update_target`). The row tables come from
  running the vendored `transform_weights_for_mega_moe` on row indices, so the gate / up interleave and the UTCCP
  scale-row order are the kernel's own. `_copy_parameter_update` writes each slice with `index_copy_` at fixed
  addresses. `finish_weight_update` then re-derives in place the shared expert's packed operands (a `WeightCache`
  entry), the dense FP8 providers, the dispatch and replicated workspaces and every other derived weight, and
  refuses to finish if any of them is stale.

## Gates

The probes are an 8-row batch and one row alone, 32 sampled tokens each with the top-5 logprobs, compared as exact
float bits. The engine digest covers every Parameter, every packed operand, every `WeightCache` entry, every FP32
copy and every buffer: 33,207 entries per rank (32,710 Parameters, 112 packed operands, 344 cache entries, 36 FP32
copies, 5 buffers). The moved checkpoint rewrites shards 3 and 4 of B14, 2,648 tensors of layers 0-2 with every
class of weight in them: the dense FP8 projections (attention, indexer, Engram `wkv`), shared and routed experts,
router, norms, sinks and mHC. Each FP8 / FP4 tensor there is decoded, moved (2 % noise, 10 % of rows scaled by 1.5)
and requantized by `requant.py`, and each BF16 / FP32 tensor gets 2 % noise. A tensor whose weight / scale partner
sits in another shard is kept as released.

| gate | setup | result |
|---|---|---|
| (a) requant bytes == native export | `test_requant_cpu.py`, `test_requant_gpu.py`: the scale step on every BF16 block maximum, synthetic edge blocks, 12 released tensors of every class decoded and perturbed; and three whole layers (0, 2, 13; about 1,160 operands each) with every master moved | byte-equal everywhere, on CPU and GPU |
| (b) a step-0 update changes nothing | update with the release's bytes, EP 1 and EP 2 | probes bitwise equal; 33,207 of 33,207 digests equal on every rank; 0 addresses moved |
| (c) updated in place == fresh load | update to the moved bytes vs a fresh engine on the moved checkpoint; EP 1, EP 2, and EP 2 on the fixed-order NCCL exchange (`ISOEXEC_DS_EP_EXCHANGE=fixed_order`) | probes bitwise equal; 0 of 33,207 digests differ on every rank; EP 1 and EP 2 probes equal; release, then moved, then release again restores the engine byte for byte at the same addresses |
| (d) no compile, no recapture | `ISOEXEC_DG_JIT_SEAL=serve` in every run, up to three updates per engine | no `JitSealed`; 0 CUDA graph captures after init; replays keep counting (62, 124, 186, 248) |
| (e) sync time | below | IsoExec / native = 0.45 per step |

EP 4 was not run locally, since four cards were not free at once. It runs with the 4-node rehearsal.

## Sync time per step (gate e)

B14 at EP 1 on one B200, every master moved since the last sync. Both arms move the same 32,710 tensors (106.5 GB);
neither syncs the frozen Engram tables. The engine rows exclude the disk read that stands in for the wire.

| | IsoExec | native SkyRL |
|---|---|---|
| trainer requant, 14 layers | `Operands.refresh` 6.9 s + `check_current` 0.8 s = **7.7 s** | megatron-bridge export per weight, **18.9 s** |
| wire, same bytes and transport | 0.16 s | 0.16 s |
| engine | load 5.5-5.9 s + finish 0.44-0.46 s = **6.0-6.3 s** (3 updates, load average 26-40) | load 11.6-15.6 s, init and finalize 0.01-0.03 s = **11.6-15.6 s** (5 updates, load average 100-250) |
| **per step**, best engine run | **13.8 s** | **30.7 s** |

- The trainer rows time layers 0, 2 and 13 with all 384 experts on one GPU and scale to 14 layers. Under the
  trainer's EP / TP each rank requantizes only its own shard.
- The wire is an NCCL broadcast between two B200s through vLLM's 1 GiB packed buffer (684 GB/s).
- The native engine arm runs SkyRL's receive lifecycle (`weight_receivers.SkyrlReceiveLifecycleMixin`):
  `skyrl_before_weight_update` (the TRT-LLM MoE prepare cache), `initialize_layerwise_reload`, `load_weights` once
  per 1 GiB chunk (100 chunks), then `finalize_layerwise_reload`, `restore_moe_kernel_constants` and
  `skyrl_after_weight_update`, with SkyRL's `patch_deepseek_v4_reload` installed. Without that patch vLLM 0.33's
  V4.1 `load_weights` runs the model-level hook on layers still on meta and the first chunk fails ("Cannot copy out of
  meta tensor"), so a native engine must start with SkyRL's worker extension.
- Both engine arms are per-tensor loops on the CPU, so they slow down with the node's load, and the two arms could
  not be timed at the same load (the node swung between 26 and 480 during the runs). IsoExec's EP 2 update took
  6.6-7.3 s per rank on a quiet node and 13-20 s at load average about 480. If IsoExec's engine time rose to
  native's 11.6 s, the step would still take about 0.63 of native's, because the trainer requant carries most of
  the difference.

## Left for the 4-node run

- EP 4 gates (b) and (c).
- An exact level-2 sleep stashes the packed operands (about 73 GB per rank at EP 4) although every update rewrites
  them.
- vLLM's `reload_weights` after a level-2 discard fails for the released routed holders. The weight-update path
  (start, load, finish) is the supported one.
- The prebuilt kernel store must be built with `digest_sm100` (the operand digests of `check_current`; the prebuilt
  runbook lists it), or a sealed trainer refuses its first sync.
