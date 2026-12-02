# GLM BF16 mHC precision, scheduling and timing

## Checkpoint, optimizer and wire

The official BF16 text release has 45 decoder layers and two learned mappings per layer. For both IsoExec roles the actual checkpoint loader copied all 270 mapping, bias and scale tensors into their registered parameters with the original dtypes and bytes. The registered `GlmLayer.body` used those same objects at every site, 70,788,600 bytes per role. Both roles produced SHA-256 `93a39160bd947c05e0ec875dfb5570039b66364d0332e596cfa26e3f77a7e4db`. Each mapping has shape [24,16384] with BF16 elements. The 24 biases and three scales are FP32. [Reproduce the 90-site loader audit](../scripts/audit_glm_flash_bf16_mhc_weights.py)

| Representation of the mapping | Stock SkyRL / Megatron / vLLM | IsoExec |
| --- | --- | --- |
| Published checkpoint | BF16 | BF16 |
| Registered trainer parameter and forward operand | FP32, initially an exact widening of the checkpoint | BF16 |
| Local mapping gradient before DDP | FP32 | BF16 |
| Adam main and moment storage | FP32 main, FP32 moments | FP32 main, FP32 moments |
| After an optimizer step | FP32 model data is the main parameter buffer | Disk-backed FP32 main is copied to BF16 model data |
| NCCL weight-update payload | FP32 mapping exported by the replicated HF mapping and kept by SkyRL's wire dtype rule | BF16 registered mapping emitted by the IsoExec weight source |
| Registered rollout operand | FP32 | BF16 |

Megatron's `HyperConnectionModule` marks the mapping as a parameter to keep in FP32. The GLM bridge uses a `ReplicatedMapping` for it, whose plain export retains the dtype. Public SkyRL uses `MegatronWeightSource.iter_full` with its FP32-preserving `wire_dtype`. The model-dtype setting controls other floating tensors. The stock vLLM GLM decoder creates an FP32 parameter for the mapping. IsoExec's equivalent weight source advertises each registered parameter's dtype. The four-node recipe uses FP32 DDP gradient reductions, which widen a BF16 IsoExec local gradient after its first rounding. [Pinned SkyRL mapping](https://github.com/zanderjiang/SkyRL/blob/2a736b05d00627d31abec33c288bd5f68bbb32f2/skyrl/backends/skyrl_train/patches/megatron/glm5_next/bridge.py#L325), [SkyRL NCCL source](https://github.com/zanderjiang/SkyRL/blob/2a736b05d00627d31abec33c288bd5f68bbb32f2/skyrl/backends/skyrl_train/weight_sync/sources.py#L64) and [IsoExec weight source](../isoexec/sync/weight_source.py)

The recipe's streamed AdamW assigns lower-precision parameter buffers a separate FP32 main on disk. An FP32 parameter's own buffer serves as its main. Both use FP32 moments with the public launcher. The exported tensors come from model parameters after the update. [Streamed optimizer](https://github.com/zanderjiang/SkyRL/blob/2a736b05d00627d31abec33c288bd5f68bbb32f2/skyrl/backends/skyrl_train/distributed/megatron/optimizer_offload_to_disk.py#L272) and [four-node launcher](../examples/skyrl/run_glm53_flash_4x8.sh)

## One-update isolation

The CPU probe loads the released layer 0 attention mapping, evaluates the mHC equations and their adjoint in FP64 on seven seeded BF16 rows, and normalizes its gradient to unit L2 norm. It supplies an FP32 local gradient to the native-style FP32 main and the same gradient rounded to BF16 to the IsoExec-style FP32 main. The first AdamW step uses learning rate 1e-6, betas (0.9,0.999), epsilon 1e-8 and weight decay 0.01. This controlled probe isolates representation effects. A policy update driven by sampled rewards can have different magnitudes. [Reproduce the probe](../scripts/check_glm_flash_bf16_mhc_step.py)

| Comparison after the step | Unequal elements | Maximum absolute difference | Relative L2 |
| --- | ---: | ---: | ---: |
| IsoExec versus native FP32 main | 30,520 / 393,216 | 1.49e-8 | 9.31e-9 |
| Actual forward and wire representations, expressed in FP32 | 393,213 / 393,216 | 1.01e-6 | 2.87e-5 |
| IsoExec BF16 wire versus native wire rounded to BF16 | 4 / 393,216 | 1.91e-6 | 1.83e-7 |
| Resulting projected logits at the seven input rows | 168 / 168 | 1.23e-2 | 1.01e-3 |

Before the step all 168 projected logits agree. Of 393,216 entries, the native mapping changes 393,213 and the IsoExec forward mapping changes 6,016. The rounding of the public model parameter accounts for most of this probe's disparity.

A common implementation can retain FP32 parameter registration and FP32 local dFn, send the full registered mapping, and explicitly derive the declared BF16 compute operand on load and after update on both roles. The BF16 operand used by the forward must also be the operand used for dX. This would align main, local-gradient storage and wire precision while preserving the BF16 forward program. Exact post-update agreement with unmodified native training would further require both systems to adopt the same forward operand precision and reduction program. Changing the common program to full FP32 would require a new manifest, exact arithmetic tests and new timings. The branch uses the existing optimizer and registered training precision.

## Rule 3 forward in the official BF16 integration

The official BF16 binding maps the [24,16384] projection to the deployment's actual 24-output region. With target batch 128 it executes four contiguous segments of 4,096 BF16 products with K16 tensor-core MMA, then folds the FP32 roots using the adjacent-pair tree. Without a target batch, or at target 8,192, it executes one contiguous 16,384-term chain. The norm follows its independent one-segment, 32-lane sum of squares with 64 visits of eight neighboring terms per lane. The inherited 32-slice projection has a different numerical schedule. The candidate forwards its actual projection roots and reciprocal norm to the public split adjoint. [Rule 3 GEMM binding](../isoexec/ops/mm/mm_sm100/segments.py), [norm schedule](../isoexec/ops/norms/norms_sm100/schedule.py) and [implementation](../isoexec/ops/residual/mhc_sm100/policy_split.py)

In the common-op benchmark, `mhc_program` records the selected projection. Earlier receipts used a fixed-32-slice description in `policy_check` for every mHC split. That label also appeared on generated-policy runs. The common benchmark checks the equation and row permutation. The separate GPU test below checks the generated roots.

One B200 completed the synchronized first-launch smoke and nine tests. The FP32 roots matched a separate `mm_sm100` publisher bitwise. An independent evaluation of the norm DAG, the pre-existing dual-row Sinkhorn kernel fed the normalized reference logits, and the standalone collapse agreed on their published output bits. The same rows run singly, in seven-row subsets and within 128 rows held the same bits. Real dStreams, dFn, dBase and dScale passed the FP64 equation-level checks. Empty backward and immediate in-place weight refresh passed. These tests establish the forward reductions and operator adjoint at one site. The parameter-gradient reduction across a training run still requires its own 32-rank evidence. [GPU and host test](../isoexec/ops/residual/mhc_sm100/tests/test_policy_split.py)

The table uses B200 CUDA graph replay medians in microseconds, one released layer's actual parameters, with chunked training and model startup outside the boundary. The native and old columns come from the earlier matched-benchmark suite. The new measurements use the same suite and seed. Two occupied rounds were discarded at eight rows for candidate split+norm. The new 128-row split+norm had five clean rounds from 24.94 to 26.93 µs, and post+pre+norm had five from 31.46 to 33.29 µs. A fresh old-only 128-row measurement gave 16.54 and 20.07 µs. The table is a kernel comparison. It does not measure end-to-end training. [Shared matched-benchmark suite](../scripts/bench_glm_flash_bf16_common.py) and [original matched receipts](glm53-flash-bf16-serving-ops.csv)

| Rows | Native split+norm | Old split+norm | Rule 3 split+norm | Native post+pre+norm | Old post+pre+norm | Rule 3 post+pre+norm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10.38 | 12.44 | 25.91 | 8.47 | 14.73 | 28.06 |
| 8 | 10.45 | 12.56 | 26.95 | 10.53 | 14.70 | 29.05 |
| 32 | 10.46 | 14.22 | 26.89 | 12.65 | 16.63 | 30.93 |
| 128 | 10.55 | 14.69 | 25.63 | 14.49 | 18.70 | 31.78 |
| 256 | 12.46 | 16.65 | 28.75 | 16.51 | 22.79 | 35.05 |

At 128 rows the generated path takes 2.43× native for split+norm and 2.19× native for post+pre+norm. Subsequent measurements below retain the same Rule 3 program.

## Bounded projection and concurrent norm

The BF16 input has shape `[M,4,4096]` and the live projection weight is `[24,16384]`. The declaration at target batch 128 selects four contiguous projection segments, each with a 4,096-term K16 tensor-core chain, and the original balanced four-root sum. The row sum of squares independently uses 32 lanes with the policy's ordered FP32 accumulation. Independent CUDA work on a side stream lets this norm overlap the projection. An event joins both inputs before the existing Sinkhorn and ordered BF16 stream collapse. The next block's norm is fused in inference, preserving the intermediate BF16 rounding. There are no packed copies of the live weight and no narrower accumulator or communication format.

| Rows | Native split+norm | IsoExec split+norm | Native post+pre+norm | IsoExec post+pre+norm |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 10.38 | 19.48 | 8.47 | 19.01 |
| 8 | 10.45 | 18.91 | 10.53 | 19.06 |
| 32 | 10.46 | 19.29 | 12.65 | 19.40 |
| 128 | 10.55 | 20.21 | 14.49 | 21.28 |
| 256 | 12.46 | 20.52 | 16.51 | 23.81 |

These B200 CUDA-graph replay medians are in microseconds. At M128 the two operations are 1.92× and 1.47× native. The bounded projection with a fused following norm previously took 21.17 and 24.58 µs at M128. The pre-release implementation that subdivided the hidden dimension into 32 pieces uses a different summation order. [IsoExec per-shape timing rounds and gate metadata](glm53-flash-bf16-mhc-overlap.jsonl) and [native serving control](glm53-flash-bf16-serving-ops.csv)

The single-card source sequence was `c9f0e06a`, `6f1c6e75`, `0e8d490b`, `becce93c`, and `685876a9`. Each new CUDA path synchronized in its first-device smoke. At the final revision 13 CUDA checks passed, including the declared K16 projection and independent sumsq, forward/autograd checks, bitwise equality to separate split and norm at hidden widths 4,096 and 5,120, and independent captures from two parent streams. Timings use released H4096 weights; H5120 is a geometry check. Only the forward serving boundary is timed in this table. [Oracle and capture tests](../isoexec/ops/residual/mhc_sm100/tests/test_policy_split.py)

## Registered tensors over optimizer updates

On one B200, the released layer-zero attention and layer-three FFN mHC blocks each passed three consecutive updates at seven rows. The forward, activation gradients, four named parameter gradients, FP32 mains and AdamW moments, registered parameter casts, and outputs replayed from a pre-update CUDA graph matched word for word. Both arms use the public adjoint. The reference substitutes the independently scheduled projection and norm statistics. An unfused FP32 PyTorch AdamW at learning rate 1e-5 exercises publication of the learned operands. The four-node recipe uses SkyRL's disk-backed Megatron optimizer.

On the first attention update 55,038 of 393,216 registered BF16 Fn values changed, as did all 24 FP32 base values and three FP32 scale values. All 4,096 norm mains changed and rounded back to their previous BF16 values. The FFN changed 97,696 registered Fn values on that step. A separate in-place change of each named parameter verified that the original capture loads the updated Fn, base, scale and norm addresses; changing only norm altered all 28,672 normalized output values in both layers. [Per-step records](glm53-flash-bf16-mhc-updates.jsonl) and [reproduction probe](../scripts/check_glm_flash_bf16_mhc_updates.py)

## Backward reductions and the forward guarantee

The paper at project-x revision `2490813442b9a450fc98df6222da2214f29927ec` assigns each backward kernel its own fixed reduction order. The policy schedules the trainer and engine forwards at the same weight version. Its formal guarantee excludes gradients and optimizer trajectories across deployments. The 512-token blocks in the published mHC adjoint therefore describe the local training computation. They do not constitute a Rule 3 output or establish layout-independent training. [Implementation, lines 85–88](https://github.com/zanderjiang/project-x/blob/2490813442b9a450fc98df6222da2214f29927ec/osdi_isoexec_new_design/sections/implementation.tex#L85-L88) · [Guarantee, lines 23–27](https://github.com/zanderjiang/project-x/blob/2490813442b9a450fc98df6222da2214f29927ec/osdi_isoexec_new_design/sections/guarantee.tex#L23-L27)

For dFn, the CUDA kernel partitions the local token axis into consecutive segments of at most 512 rows. Within each segment it visits 32-row tiles in order and accumulates the BF16 stream values and the split representation of the FP32 projection cotangent on tensor cores. It folds the FP32 segment roots in adjacent pairs, carries an unpaired root unchanged, then rounds the result to the registered mapping dtype. For dBase and dScale, one warp owns each component in a segment. Lane `l` adds its consecutive 16 rows from `segment_start + 16*l` in FP32. A five-stage XOR butterfly forms the segment root. The same adjacent-pair segment tree returns FP32 parameter gradients. Distributed gradient aggregation is a separate operation. [Adjoint CUDA](../isoexec/ops/residual/mhc_sm100/csrc/split_bwd.cu) · [Registered parameter binding](../isoexec/models/glm5_3_flash/layers.py)

The closed-form test chooses unit-magnitude residual streams and one active post coefficient with a sigmoid derivative of exactly one half. Each occupied 512-token block then has one exactly representable contribution. The input gradient and every named parameter gradient can be computed independently. For five blocks with FP32 roots `[2**25, 1, -2**25, 1, 2]`, the declared adjacent tree gives 2. An ascending FP32 sum gives 3, and the FP64 sum gives 4. The separate `--fp64-adjoint` option differentiates the sigmoid, Sinkhorn, collapse and RMSNorm equations in FP64 at each updated released weight, with the published BF16 casts. It compares the gradients entering each Adam step, records relative L2 and scaled maximum errors for dStreams, dFn, dBase, dScale and dNorm, and requires both error measures to stay at or below 0.02 for each gradient. The existing paired update check compares optimizer state bitwise using the same registered adjoint on its two sides. [Closed-form token-tree test](../isoexec/ops/residual/mhc_sm100/tests/test_adjoint_token_tree.py) · [Released-weight update check](../scripts/check_glm_flash_bf16_mhc_updates.py)

One physical B200 passed the closed-form forward and backward checks at 512, 1,328 and 2,049 tokens, including one, three and five 512-token segments. For the released attention mapping at layer 0 and FFN mapping at layer 3, the actual registered gradients from three consecutive updates at 37 and 513 tokens passed the independent mathematical check. This covers 12 site/update observations, five gradients each. Each captured model subsequently read its updated parameters, and the paired FP32 AdamW main parameters and moments agreed bitwise. This evidence covers one device and these two mapping sites. [GPU runs, per-step gradient errors and changed parameter counts](glm53-flash-bf16-mhc-adjoint-receipts.json)

## Two-launch decode split and the deferred Sinkhorn

The forward-only split (`policy_split.split_forward`, up to `FUSED_MAX_ROWS` = 1024 rows, H 4096 / 5120, G 1 / 2 / 4) now runs in two programmatically dependent launches instead of four ([implementation](../isoexec/ops/residual/mhc_sm100/csrc/policy_fused.cu)). The numerical program is unchanged: each FP32 segment root is one ascending chain of `tcgen05.mma kind::f16` K16 steps from a non-accumulating first step, the G roots fold by the balanced adjacent-pair tree, the sum of squares keeps its 32 lanes, 8-term visits and xor butterfly, and the tail, Sinkhorn, ordered collapse and block RMSNorm use the same expressions as `policy_tail_kernel`.

* The projection launch owns one (8-to-64-row block, segment, 8-output column tile) per CTA. The tile's eight weight rows are the UMMA A operand of an M64 instruction whose 8-row groups all alias one swizzle atom (stride 0), and the row block's tokens are B (N 8 to 64, rows past the call are TMA zero fill). Operand roles, tile shapes and the CTA count are ownership only; every output element is its own K16 chain. One converged warp issues the MMAs and commits only for ring slots that are reused, because a `tcgen05.commit` stalls the issuer until the queued steps drain.
* The tail launch (one CTA per row) stages the row and runs the sum of squares before its programmatic-dependency wait, while the projection runs; the projection signals its dependents only after its own wait, so every earlier kernel has completed.
* In the engine (no autograd) the Sinkhorn of comb moves to a third launch on a side stream (`DeferredComb`): only `pre` lies on the path to the attention or FFN input, and the following merge joins the side stream before it reads comb.
* The merge takes the engine's `valid` mask and reads a padding row's sublayer output as +0, the operand `torch.where(valid, out, 0)` gave; that `where` and its scalar fill (45 + 45 launches per step) disappear.

Measured floor: on B200 a dependent chain of 256 tcgen05 K16 steps costs 28 to 33 cycles per step (4.3 µs per 4,096-term segment), measured with constant and with streamed operands; a dependent `mma.sync.m16n8k16` chain costs 20.9 cycles per step. Switching the declared `bf16_tcgen05_k16` leaf would therefore shorten each split by about 1.5 µs; it is a declaration change and is not made here.
