# Trainer context parallelism

IsoExec's Megatron trainer runs `context_parallel_size` > 1 on the native model, alone or together
with tensor, pipeline and expert parallelism. The forward is bitwise invariant to the cut: every row a
CP rank computes equals the CP=1 row, so rollout and trainer logprobs agree at any CP degree the trainer
admits. Input gradients are deterministic and run-to-run bitwise at every CP degree. Against CP=1 they are
bitwise at most for a sequence that no cut crosses, and only under the two conditions below. Weight
gradients are sums over tokens, and a different token split sums them in a different order, so they are
not bitwise across layouts.

**A sequence that a cut crosses** is not bitwise against CP=1. In the contiguous layout it sends its prefix
keys/values to the next rank, and their dk/dv cotangents come back as partials that the owner adds in fp32,
in ascending contributor rank, rounding once (`ops/collectives/cp_attention.py`). CP=1 accumulates the same
key's dk/dv over all query blocks inside one attention-backward kernel. On SM90 at head dim 256 the rank
that receives a key prefix also runs another kernel: the IsoExec backward takes sequences with equal query
and key lengths, so that rank's sequence takes the flash-attn backward (an explicit fallback, counted per
reason in the trainer's attention-backward census). Every row of the sequence differs: the rows after the
cut come out of that kernel, the rows before it receive its dk/dv, and the lower layers carry both on.

**A sequence that no cut crosses** has CP=1's input gradients only if

1. its attention backward is the CP=1 kernel. On SM90 at head dim 256 that needs the kernel choice to be
   made per sequence from the boundary values (`gqa_sm90`). Before that fix the choice
   compared the two boundary tensors by identity, CP hands the kernel two equal-valued tensors, and every
   rank took the flash-attn backward for every sequence;
2. no backward writes a cotangent onto the padding rows. CP pads every sequence (to the layout's row
   multiple and, with the CPR GDN core, so that every cut lands on a 64-token chunk boundary) and hands
   every kernel the padded boundaries, so padding rows are tokens of the sequence that follow its last
   real row. CP=1 packs the same sequences unpadded. Causality keeps the padding rows out of the
   forward of every real row and makes their cotangent zero, and a real row keeps CP=1's bits as long as
   that zero stays exact: the last real rows are read by padding-row outputs (conv taps, the last GDN
   chunk, attention), so a nonzero padding cotangent is a legitimate input to their gradient. The GDN
   chunk backward keeps the zero exact only with the gate-gradient fix of #33/#35
   (`gdn_cpr_sm90/fla_backward.reverse_cumsum`). The gate gradient is a chunk-local reverse cumulative sum
   that the vendored scan evaluates as `sum - cumsum + s`; on a row with no cotangent at or after it in its
   chunk, where the exact value is zero, that left a ~1e-7-relative residue (an unpadded partial chunk has
   no such rows, so CP=1 never saw it). The residue flipped bf16 roundings in the last rows of the
   sequence, and the first attention backward below spread a surviving flip over all of its rows.
   `reverse_cumsum` now returns exactly zero on those rows and the scan's bits on every other row.

Measured on the 35B 8-layer slice, SM90, CP=2 against CP=1, two sequences with the cut on their boundary:
without 1., 88% of the input-gradient elements of both sequences differ; with 1. and without 2., the
sequence on rank 0 still differs in 83% of its elements (relative L2 1.2e-2) and the one on rank 1 in 18
of its 893 rows, all in its last chunk; with both, the input gradients of both sequences are CP=1's bit
for bit, as is every block's output cotangent on the real rows, and the padding rows' cotangents are
exactly zero. With the cut inside the second sequence instead, the first sequence stays bitwise and the
crossed one differs on all of its rows. At CP=4 with one sequence cut three times, all of its rows differ
(largest relative difference 1.6e-2): rank 0 runs IsoExec's attention backward, and ranks 1-3, whose keys
include a prefix from the ranks before them, log the FA2 deterministic backward.

Tensor parallelism differs on input gradients too. The forward is TP-invariant (row-parallel reductions run
the fixed pik leaf tree), but a column-parallel projection's input gradient (attention QKV, the GDN in_proj,
the MLP and shared-expert gate/up, MLA's up-projections) is computed per rank over that rank's output slice
(`mm_trainer`'s backward, one bf16 rounding) and the bf16 partials are then summed over TP by `tp_copy`'s
fixed tree. TP=1 computes the same contraction in one fp32-accumulated GEMM, so at TP>1 input gradients
are deterministic and run-to-run bitwise, but not bitwise against TP=1. The routed experts are an
exception only where the expert provider exposes FC1's input-gradient leaf tree (`fc1_dgrad_leaves`, SM90)
and the binding finishes that tree over the expert-tensor group in fp32 before its one rounding
(`dgrad_group`, `ops/moe/autograd.py`): at EP>1 with ETP>1, and at EP=1 where ETP is the TP group. There
the routed FC1 input gradient is bitwise at every ETP degree. A provider without the leaf tree (the plain
grouped GEMM, SM100) rounds each rank's partial to bf16 and `tp_copy` sums those partials, so it follows the
column-parallel rule above. The binding records which path it took (`dgrad` in the expert binding's inputs).
So the per-row input gradient is bitwise across PP, EP, ETP and DP at TP=1, and across CP only for a
sequence that no cut crosses, under the two conditions above.

The rollout engine does not run context parallelism for IsoExec models: vLLM PCP/DCP is refused before
any worker starts (`runtimes/vllm/validation.py`, `register_native`, verl's rollout validator). Trainer
CP=k against an engine without CP gives the same bits as CP=1.

## Two row layouts, one per model

A model binds exactly one CP row layout (`runtimes/context_parallel.select_cp_layout`), and the host
must shard its packed batches the same way:

| Layout | Degrees | Rank `r` holds | Where |
| --- | --- | --- | --- |
| `contiguous` | any | rows `[r*T/cp, (r+1)*T/cp)` of the packed stream; sequence boundaries fall anywhere (CPR GDN: shard cuts on 64-token chunk boundaries, see below) | every attention core has a varlen query/key form (`trainer_core_qk`) and every GDN core a state hand-off (`gdn_core_stateful`: the recurrent core, or the CPR core): sm90 today, at CP=2, 4 and 8 in the batteries below |
| `zigzag` | 2 and 4 (`ZIGZAG_CP_DEGREES`) | Megatron's load-balanced cut: each sequence padded to a multiple of `2 * cp`, split into `2 * cp` chunks, rank `r` holds chunks `r` and `2 * cp - 1 - r` | sm100's only layout (the gqa_sm100 owner-tile core); on sm90 only for a host that requires it (the generic gathered core) |

On sm100, CP=4 is for evaluation only. Its forward rows are verified there; its backward has run at CP=2 only, so
`select_cp_layout` refuses a model built with `training=True` at CP=4 (`ZIGZAG_TRAINING_CP_DEGREES`). sm90 trains
at every degree its layouts admit.

Both layouts hold the same number of rows per rank, so a host that cuts one way while the model binds
the other would run on the wrong tokens without a shape error. The layout is therefore declared, never
inferred:

- **verl** follows the model: `model.cp_layout` is `contiguous` on sm90 (`integrations/verl/thd.py` packs
  the rows with verl's own contiguous semantics) and `zigzag` otherwise.
- **SkyRL** packs and scores Megatron's zigzag rows itself, so it builds the model with
  `cp_layout="zigzag"` on any arch. SkyRL itself admits CP=2 only (`integrations/skyrl/megatron.py`).
  `select_cp_layout(required=...)` refuses a required layout the arch cannot bind.

## What each component does under CP

Each component kind states its context-parallel form (`Component.CONTEXT_PARALLEL`); placement refuses
CP>1 for a kind that states none (MLA's absorbed latent core today).

| Component | `contiguous` | `zigzag` |
| --- | --- | --- |
| Embedding, RMSNorm, dense MLP, LM head | per token, no movement | per token, no movement |
| Softmax attention | each rank receives the KV prefix of the sequences it continues (p2p, `ops/collectives/cp_attention.py`) and runs the varlen core on its own query rows | K/V gathered into the global packed order, each local chunk is one request of the CP=1 forward; the generic core's backward sums the CP ranks' contributions in ascending rank order, the sm100 core sums nothing (`collectives.cp_gather`; on sm100 see the [gqa_sm100 README](../isoexec/ops/attention/gqa_sm100/README.md#3a-context-parallelism-trainer-head-dim-256)) |
| Gated DeltaNet | rank `r` starts from the fp32 recurrent state and conv tail rank `r-1` ended with (`ops/gdn/cp.py`; native recurrent core, or the CPR core at chunk-aligned cuts) | re-cut by heads: every rank runs the whole sequence for `1/cp` of this TP rank's heads (`collectives.cp_heads`, one all-to-all per operand group each way) |
| MoE (routing, experts, shared expert, combine) | per token | per token |

## The CPR GDN core under contiguous CP

The sm90 CPR core (`ISOEXEC_GDN_KERNEL=cpr`, `ops/gdn/gdn_cpr_sm90`) folds a sequence in chunks of 64 tokens
anchored at its first token, so a rank continues the CP=1 computation exactly only if its cut is a chunk
boundary. The model reports this as `MegatronModel.cp_cut_align` (`runtimes/context_parallel.cp_cut_alignment`:
64 with CPR, 1 with the recurrent core), and verl's packer pads with it
(`integrations/verl/thd.padded_lengths`): every sequence to a multiple of `lcm(tp*cp, 64)` and the last one
further, so `T` is a multiple of `cp*64`. Padding rows trail their sequence, so no real row changes: forward by causality, and backward because a row
with no cotangent at or after it in its sequence gets exactly zero GDN input gradients, the gate's included
(FLA's reverse scan leaves a rounding residue there; `gdn_cpr_sm90/fla_backward.reverse_cumsum` zeroes it in the CPR
cores' backward and `shared/gdn_fla_backward.exact_zero_reverse_scan` in the recurrent core's), so the
padding hands the layer below no cotangent that its convolution taps or last chunk could carry into real rows. The
same holds without CP for the rows that pad a sequence to a multiple of `tp`. A plan with
an unaligned cut is refused before any kernel runs (`ops/gdn/cp.require_aligned_cuts`), and the CPR kernel traps
on a mid-chunk record in trainer mode. The check reads the global boundaries, so every rank of the CP group
refuses the same microbatch at the same point (`MegatronModel.forward`, before any message), including ranks
whose own two cuts are aligned.

The hand-off (`gdn_cpr_sm90/integration.gdn_core_stateful`) carries two fp32 `[HV, V, K]` states over each link,
in rank order:

- the CPR boundary state S. Rank `r` loads it as its first sequence's input record (position 0, which is the cut
  mod 64), and the trainer forward runs the same chunks with the same state the CP=1 call has at that chunk
  (the engine's chunked-prefill identity);
- FLA's chunk state, computed by the forward over the rank's last sequence from FLA's own w/u recompute. The
  lean backward (FLA's chunk VJP) recomputes its chunk states from it, so its chain matches the CP=1 backward's.

In the backward, the FLA state's cotangent (`dh0`, FLA's `chunk_gated_delta_rule_bwd_dhu`) travels the reverse
way and is the next-lower rank's `dht`. Rows and input gradients (dq, dk, dv, da, db) are CP=1's bit for bit.
dA_log and ddt_bias are weight gradients and follow the rule above. With CPR, CP=k is admitted at any degree
(the battery covers 2, 4 and 8).

A link carries a cotangent back exactly when any input of the core requires grad (activations or `A_log` /
`dt_bias`): the sender waits for one when its output requires grad, and the receiver registers its send under the
same condition, so partial freezes (activations frozen, `A_log` trainable) and a full freeze pair every message.
Both ends decide locally, with no message: this relies on `requires_grad` of the core's inputs being the same on
every CP rank, which holds for one replicated module whose inputs the host creates the same way on each rank.

## The conv tail's input gradient

The short convolution before the GDN core reads `w - 1` earlier rows of its sequence, so the last
`h = min(w - 1, rows before the cut)` rows on rank `r - 1` are read by outputs on both sides of a cut. At CP=1 their
input gradient is one pass of the conv VJP over every output that reads them. Two per-rank partials, each already
rounded to bf16 and then added, would not give those bits. Instead rank `r` sends back the output cotangents and the
input rows of its first `min(w - 1, rows of the sequence it holds)` outputs, and rank `r - 1` recomputes the input
gradient of its `h` tail rows with the same conv VJP over a window that spans the cut (`ops/gdn/cp._CpConvExact`).
Every other row is read only by local outputs, so the rank's own VJP already gives it CP=1's bits. The window's
weight gradient is dropped, so every output counts once.

This needs each cut's tail rows on the rank below and their readers on the rank above (`ops/gdn/cp.exact_links`,
the same answer on every rank). The CPR alignment always gives that. A pack with a piece shorter than `w - 1` rows,
where a tail passes through a rank, keeps the cotangent hand-off, which is correct to rounding.

## Context and expert parallelism together

A mixture needs no CP movement of its own. Routing scores one row, the expert kernels compute each row
independently of the batch around it, and the combine folds one token's `k` terms over ascending global
expert ids in fp32. Expert-parallel dispatch (`ops/moe/expert_parallel.py`) sends a rank's own routes to
the owners of their experts and folds the returned terms over that rank's own tokens; it never reads a
token's sequence position. So the ranks of a CP group are expert peers exactly like DP replicas, in
either layout.

Megatron carves the expert mesh `EP x expert-DP` (ETP=1) from the same ranks as the dense
`TP x CP x DP` mesh, and IsoExec admits exactly Megatron's constraint: **EP divides TP x CP x DP**
(`runtimes/parallel.expert_data_parallel_degree`), plus a check that the live expert-DP group has the
implied size. EP need not be a multiple of TP: the dispatch cuts token slices over the TP group inside
each EP group and restores the TP replication afterwards, so TP4/EP2 or TP2/EP3 run with the EP=1 bits.
At CP2 EP2 on two GPUs each rank owns half of the experts and serves the tokens of both CP ranks; at
TP2 CP2 EP2 the two CP peers of a TP rank replicate each expert shard (expert DP 2), and Megatron's DDP
reduces those gradients over the expert-DP group.

Megatron's load-balancing loss (`moe_router_load_balancing_type=aux_loss`, SkyRL) follows the cut: the
mask selects the rank's zigzag rows, the expert counts and the token denominator are reduced over the CP
group (and the TP group under SP), the probabilities stay local, and each rank's objective is its share
of the global one. Every row's router gradient is CP=1's.

## Evidence

- `ops/gdn/gdn_cpr_sm90/tests/test_cp_handoff_gpu.py` (CP=2/4/8 simulated on one GPU) and
  `runtimes/tests/cp_cpr_nccl_gpu.py` (torchrun, real NCCL, 2/4/8 GPUs): the CPR core under contiguous CP, rows and
  input gradients bitwise vs CP=1 at the Qwen3.5-35B-A3B and Qwen3.8-27B per-rank GDN head shapes.
- `ops/collectives/tests/test_cp_conv_exact_dx_gpu.py`: the conv tail on the trainer's sm90 conv at CP=2/4/8, every
  row's input gradient bitwise vs CP=1 (CPR-aligned packs and cuts 1-2 rows into a sequence; both models' conv
  widths). `test_cp_simulated_cpu.py` checks the same claim on the reference conv in fp32 and bf16, plus the
  short-piece fallback.
- `ops/collectives/tests/test_cp_contiguous_battery_gpu.py`, `cp_contiguous_nccl_gpu.py`: contiguous CP
  at CP=2/4/8 on the sm90 kernels (simulated and real NCCL p2p), forward bitwise vs CP=1.
- `ops/collectives/tests/context_parallel_seams_gpu.py`: the zigzag attention and GDN seams at CP=2 equal
  CP=1 bitwise, rows and gradients (sm100).
- `examples/parallelism_matrix` (B200, forward only): Qwen3.5-35B-A3B logprob rows at zigzag CP=2 and CP=4, alone
  and with EP, bitwise vs the 1-GPU vLLM rows.
- `ops/moe/tests/moe_context_parallel_gpu.py`: the released MoE layer at CP2 EP1 and CP2 EP2 equals CP=1
  bitwise, rows and input gradients (two Gloo ranks on one sm90 or sm100 GPU).
- `ops/moe/tests/ep_matrix_gpu.py`: the EP mesh matrix, including CP x EP layouts.
- CPU: `test_cp_contiguous_cpu.py`, `test_cp_simulated_cpu.py`, `test_cp_dist_transport_cpu.py`,
  `runtimes/megatron/tests/test_native_cp_cpu.py` (layout selection and the host-declared layout),
  `integrations/verl/tests/test_contiguous_thd_cpu.py`, `nn/tests/test_context_parallel_refusal_cpu.py`
  (MoE binds the CP=1 record at CP=2, EP 1 and 2; GDN's head-wise region cuts the TP rank's heads),
  `integrations/skyrl/tests/test_aux_loss_context_parallel_cpu.py`,
  `runtimes/tests/test_expert_data_parallel_cpu.py`, `integrations/skyrl/tests/test_megatron_mesh_cpu.py`,
  `ops/moe/tests/test_ep_mesh_dispatch_cpu.py`, and the engine-CP refusal tests.
