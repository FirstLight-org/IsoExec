# Four-node GLM-5.3-Flash BF16 training capacity

The full SkyRL recipe launches one 32-rank trainer with TP4, DP8, EP32 and ETP1. Each node also hosts one TP8/EP8 rollout engine. Training and rollout alternate on the same GPUs. The estimate below uses the official 45-layer text tower, all routed experts trainable, the released BF16 model, and one optimizer step over the complete registered parameter set.

| Estimated storage | Native Megatron | IsoExec |
| --- | ---: | ---: |
| Registered parameters per trainer GPU | 22.352 GiB | 24.650 GiB |
| FP32 main-gradient buffer per trainer GPU | 44.265 GiB | 48.991 GiB |
| Parameters plus gradients per trainer GPU | 66.617 GiB | 73.641 GiB |
| Trainable parameter copy in host memory per 8-GPU node during rollout | 177.589 GiB | 195.976 GiB |
| Frozen parameters per 8-GPU node, available for file-backed offload | 1.225 GiB | 1.225 GiB |
| FP32 Adam files, average unpadded bytes per rank | 109.606 GiB | 122.215 GiB |
| FP32 Adam files per 8-GPU node | 876.851 GiB | 977.720 GiB |
| FP32 Adam files across all four nodes | 3.425 TiB | 3.819 TiB |
| Logical read plus write for one full update per node | 1,753.702 GiB | 1,955.439 GiB |

The two parameter layouts differ. Each trainer rank holds the same 9,512,681,472 routed expert elements. IsoExec also holds 1,056,964,608 shared-expert BF16 elements and 49,545,216 router elements per rank. Its MoE backward produces one EP-summed gradient for these tensors on all EP members, and Megatron updates them through expert DP degree one. Native shards the shared experts at TP4 (264,241,152 elements per rank) and shards the optimizer for both shared experts and router at ordinary DP8. The input embedding is replicated on an IsoExec trainer and vocabulary-sharded on native. Both heads are vocabulary-sharded. Native preserves FP32 mHC weights through the BF16 module conversion.

## Device and host working sets

A local B200 reported 183,359 MiB of HBM (179.06 GiB). The static trainer arithmetic leaves about 105.42 GiB on IsoExec and 112.44 GiB on native before activation graphs, GEMM/collective workspace, optimizer and sync temporaries, DDP padding, and CUDA allocations. The trainer budget is 1,536 tokens per microbatch. Peak allocation and a successful full update at this budget require a live run. Megatron's parameter offload keeps a pinned CPU copy of its trainable DDP parameter buffers. Its gradient offload releases the GPU buffer and allocates it again on wake. The host budgets above exclude pinned optimizer staging, the checkpoint loader, filesystem cache, Ray, vLLM, and temporary copies during initialization. SkyRL uses vLLM sleep level 2 on this full-parameter recipe and resends policy weights on wake.

One IsoExec TP8/EP8 rollout rank holds **76.191 GiB** of registered text weights. An 88% vLLM budget on the measured B200 leaves at most 81.383 GiB for KV, CUDA graphs, buffers and runtime. At 1.191 GiB per independent 1,536-token IsoExec context, the theoretical bound is 68 such contexts per engine before those other allocations. This uses the 34 KDA and 11 sparse-layer page sizes in the layer-compact cache layout. Shorter math responses and shared prefix blocks alter resident concurrency. The configured limit of 128 sequences is a scheduler ceiling. The comparable native KV layout and actual allocation are engine startup measurements.

## Disk program and step time

The four-node shell launcher overrides the Python defaults. It disables CPU Adam and configures SkyRL's disk-backed distributed optimizer with FP32 moments, 16,000,000-element chunks and a 64 MiB pinned staging buffer per state file. A BF16 model element takes 12 disk bytes for FP32 main, first and second moment. An FP32 model element takes 8 disk bytes for the moments. Its parameter buffer holds the main directly. Each dense parameter contributes its optimizer-DP shard and each local routed expert contributes the whole tensor. Parameter grouping and bucket/chunk alignment can increase physical reservation. Frozen parameters have no Adam state. The per-node figures apply to node-local storage at balanced placement. A shared filesystem must cover the aggregate. The native and IsoExec runs use distinct directories. SkyRL removes state files on successful trainer cleanup. Failed or overlapping runs can retain both allocations.

SkyRL reserves the state file up front and streams one chunk at a time through the regular GPU Adam implementation. A full BF16 chunk holds 183.1 MiB of FP32 state on GPU, in addition to the resident DDP buffer and Adam scratch. During an update the backend reads and writes every live chunk through the pinned staging buffer. The logical byte totals imply about **175 s native and 196 s IsoExec** at a sustained end-to-end read-plus-write rate of 10 GiB/s per node, a 1.115× byte ratio. Those are bandwidth scenarios. Filesystem cache, asynchronous writeback, GPU/host transfer, concurrent ranks and scratch-device sharing determine elapsed time. Record allocated state-file sizes plus host, filesystem and block-device counters around real updates to distinguish logical traffic from storage traffic.

The benchmark needs space at `ADAM_ROOT` on each participating node, available for the entire run. On the local shared development node during the audit, `/raid` had under 60 GiB free, the root filesystem had 219 GiB free, and the example `/local/nvme` path was absent. Those mounts cannot hold either local optimizer allocation. SkyRL rejects tmpfs for this backend. Available storage, page cache, fabric, and per-phase high-water marks on the four destination nodes still require verification.

## Reproduce the geometry without a GPU

Run in the released IsoExec and SkyRL environments. The optional native path invokes the GLM model provider on meta tensors using PyTorch's fake process-group backend for rank metadata. The provider's constructors receive a meta device at CUDA availability checks. The script enforces meta allocation for every native parameter and applies the actual mixed-precision conversion. It reads requires-grad and optimizer-group flags after placement. The IsoExec path narrows every layer's held experts, performs the shared TP sharder, applies the active placement, and marks declared expert parameters just as the Megatron binding does.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$ISOEXEC_ROOT:$SKYRL_ROOT" \
  "$RUNTIME/venv/bin/python" "$ISOEXEC_ROOT/scripts/estimate_glm_flash_bf16_training_capacity.py" \
  "$BF16_MODEL" --include-native --output capacity.json
```

Add `--trainer-rank 31 --engine-rank 7` to inspect the opposite ends of the same groups. The 288 experts divide evenly across both placements. All byte counts exclude alignment, module buffers, activations and external allocator memory. For an actual run, collect every rank's optimizer allocation log, per-phase peak HBM/RSS, engine KV blocks and concurrent sequences, and the SkyRL step and weight-sync times alongside the rank/host map.

## KDA convolution parameter precision

All 102 official KDA Q/K/V convolution tensors are BF16 on disk, for 6,684,672 original bytes. The IsoExec loader removes the singleton dimension and widens each tap to FP32 exactly. The TP4 trainer owns 835,584 of these elements per rank, while the TP8 engine owns 417,792. The native Megatron provider registers the same TP4 elements as trainable BF16 after the BF16 module conversion. Native vLLM's GLM KDA implementation allocates all three convolution tables in FP32. SkyRL sends the native trainer's BF16 values over the wire and vLLM widens them. The IsoExec trainer, registered sync parameter and engine use FP32. The two stacks therefore begin with equal convolution values and have different post-update rounding. The released checkpoint census and this choice of training precision are independent of optimizer state placement.

An isolated CPU update used all 98,304 Q/K/V taps in layer zero, seven rows of seeded BF16 input, a common FP64 causal-convolution-plus-SiLU gradient normalized to unit L2, and the same first FP32 AdamW step at learning rate 1e-6. Native's registered BF16 values changed at 8,249 positions, whereas 98,304 IsoExec FP32 values changed. The FP32 mains differed in 703 positions by at most 4.66e-10. After the registered casts, the FP32 inputs to the two engines differed at 98,304 positions by at most 1.0133e-6. Casting the candidate's values to BF16 happened to match all native wire values on this step. The common FP64 convolution had relative L2 difference 4.36e-5; casting its output to BF16 changed 7,880 of 172,032 values relative to the native-weight result. This is one controlled operand test; the full model's on-policy updates and impact on rollout require a training run. [Probe implementation](../scripts/check_glm_flash_bf16_kda_step.py)

The released model's Transformers implementation explicitly preserves `conv1d`, `dt_bias`, `A_log`, and `e_score_correction_bias` in FP32 when loaded as BF16. Its registered GLM conversion concatenates the released Q/K/V tap tables into one `self_attn.conv1d.weight`. Running the pinned `Glm5NextTextModel.from_pretrained(dtype=torch.bfloat16)` on an H4096 one-layer fixture with the original tap and mHC tensors produced the following registered trainable parameters. The fixture retained the original attention and convolution geometry and reduced unrelated vocabulary, feed-forward width and layer count.

| Layer-zero operand | On disk | Transformers BF16 | Native Megatron BF16 | IsoExec BF16 |
| --- | --- | --- | --- | --- |
| Q/K/V convolution taps | BF16 | FP32 | BF16 | FP32 |
| mHC attention Fn | BF16 | BF16 | FP32 | BF16 |
| mHC attention base and scale | FP32 | BF16 | FP32 | FP32 |

Transformers loaded all 98,304 convolution tap values exactly after widening. Its mHC base and scale casts changed 12 of 24 base values and all three scales from the FP32 release. IsoExec retains the checkpoint’s FP32 base/scale values. The BF16 model name alone therefore does not specify the trained parameter dtype at these sites. [Registered operand audit and `--hf-load` probe](../scripts/check_glm_flash_bf16_kda_step.py)

Keep the FP32 convolution parameter for the declared IsoExec model. Its `runtime.Taps` holder and `SqueezeTaps` mapping explicitly specify FP32, both IsoExec sides consume the same typed values after refresh, and the Transformers BF16 reference independently requires this operand to stay FP32. The arithmetic schedule constrains the order of convolution and reduction given those typed operands. The shared short-convolution interface accepts BF16 and FP32 weights, and the KDA schedule manifest does not independently select the optimizer parameter or wire dtype. Replacing the registered parameter with BF16 would define a different training program. An additional control that marks the native Megatron KDA tap as FP32 before mixed-precision wrapping could isolate the parameter-representation effect. Keep the stock native baseline for reported A/B measurements and identify such a control explicitly. [Registered GLM operand](../isoexec/models/glm5_3_flash/runtime.py), [checkpoint conversion](../isoexec/models/glm5_3_flash/weight.py), [convolution interface and adjoint](../isoexec/ops/gdn/conv_sm100/ops.py), and [KDA schedule manifest](../isoexec/ops/kda/schedule.py)

## Megatron buffer and SkyRL state-file layout

The pinned Megatron layout planner and SkyRL disk chunker were run on the registered 45-layer model shapes at ranks 0 and 31. All eight ordinary DP shards gave the following per-rank counts in both model placements. Merging every consecutive optimizer group across padding and assigning a distinct group to every parameter gave identical physical chunk boundaries. This makes the reservation independent of weight-decay grouping for this recipe. Native uses the pinned SkyRL GLM provider and its BF16 wrapper. IsoExec uses the declared trainable tensors with trainer TP/EP placement. The run used meta tensors and allocated zero accelerator or backing-file bytes. [Exact byte counts and revisions](glm53-flash-bf16-optimizer-buffers.json)

| Per trainer rank | Native | IsoExec |
| --- | ---: | ---: |
| Padded trainable DDP parameter buffers | 22.199 GiB | 24.497 GiB |
| Padded FP32 DDP gradients | 44.265 GiB | 48.991 GiB |
| Frozen model weights outside the buffers | 0.153 GiB | 0.153 GiB |
| Ordinary-DP disk chunks | 20 | 21 |
| Expert-optimizer disk chunks | 595 | 664 |
| Ordinary-DP optimizer file | 3.294 GiB | 3.536 GiB |
| Expert optimizer file | 106.312 GiB | 118.679 GiB |
| Total optimizer files | 109.606 GiB | 122.215 GiB |
| CPU-pinned file staging in addition to parameter offload | 128 MiB | 128 MiB |
| Largest chunk's FP32 GPU main and moments | 183.105 MiB | 183.105 MiB |
| Ordinary DP8 gradient reduce-scatter, ring bytes sent per rank | 7.724 GiB | 8.252 GiB |
| Ordinary DP8 parameter all-gather, ring bytes sent per rank | 3.920 GiB | 4.128 GiB |

The extra staging occupies 1 GiB per node across the two stores of eight ranks. SkyRL preallocates 876.851 GiB native or 977.720 GiB IsoExec per eight-rank host on node-local storage. Each update reads and writes 1,753.702 GiB or 1,955.440 GiB of logical file data per host. Buffered reads and writes may hit the host page cache. The four-node benchmark disables periodic checkpoints. Each retained resumable checkpoint adds another full optimizer-state copy to its destination in addition to model and trainer state. The ring figures describe ordinary DP8 collective payload for a full gradient reduction and the subsequent parameter publication. NCCL algorithms, topology, microbatch synchronization and other collectives determine physical link traffic and duration. [Four-node launcher](../examples/skyrl/run_glm53_flash_4x8.sh)

A complete IsoExec MoE backward also reduces 168 replicated parameter gradients across EP32, even on ranks that own no home tokens. Each of 42 layers contributes one router tensor of 1,179,648 elements and three shared projections of 8,388,608 elements each. The router and shared projections enter the rank fold in FP32. Each tensor fits one owner block of 262,144 columns per rank. The baseline exchanges its columns, folds source ranks in ascending order, and gathers the result. Over the full model that is 168 all-to-alls and 168 all-gathers, with 4.122 GiB of FP32 fold inputs per rank per backward. Accounting for each nonself destination gives 7.987 GiB sent per rank across both operations; 6.183 GiB is addressed to peers on the other three eight-rank hosts. Shared network edges and NCCL topology affect physical fabric traffic. These volumes recur per backward microbatch and exclude token exchange, ordinary DP, and optimizer norm or parameter synchronization. Native's shared expert has TP4/DP8 placement and uses its native collectives. The corresponding token-level reverse-exchange trace covers a separate part of the program. [Trainer backward](../isoexec/models/glm5_3_flash/bf16_training.py), [ordered fold](../isoexec/ops/collectives/ordered_sum.py), [trace and topology](glm53-flash-bf16-communications.md)

To reproduce a rank, run the following from IsoExec with the pinned SkyRL package on the Python path.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=".:$SKYRL" "$RUNTIME/venv/bin/python" \
  scripts/estimate_glm_flash_bf16_optimizer_buffers.py "$BF16_MODEL" isoexec \
  --param-rank 31 --output optimizer-isoexec-r31.json
```

The same command with `native` builds the pinned SkyRL model on metadata-only process groups. The layout report requires the full official BF16 model configuration and the pinned Megatron and SkyRL implementations. [Estimator](../scripts/estimate_glm_flash_bf16_optimizer_buffers.py)
