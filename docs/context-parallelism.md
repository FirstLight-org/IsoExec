# Trainer context parallelism

IsoExec's Megatron trainer runs `context_parallel_size` > 1 on the native model, alone or together
with tensor, pipeline and expert parallelism. The forward is bitwise invariant to the cut: every row a
CP rank computes equals the CP=1 row, so rollout and trainer logprobs agree at any CP degree the trainer
admits. Input gradients of every row are CP=1's as well. Weight gradients are sums over tokens, and a
different token split sums them in a different order, so they are not bitwise across layouts.

The rollout engine does not run context parallelism for IsoExec models: vLLM PCP/DCP is refused before
any worker starts (`runtimes/vllm/validation.py`, `register_native`, verl's rollout validator). Trainer
CP=k against an engine without CP gives the same bits as CP=1.

## Two row layouts, one per model

A model binds exactly one CP row layout (`runtimes/context_parallel.select_cp_layout`), and the host
must shard its packed batches the same way:

| Layout | Degrees | Rank `r` holds | Where |
| --- | --- | --- | --- |
| `contiguous` | any | rows `[r*T/cp, (r+1)*T/cp)` of the packed stream; sequence boundaries fall anywhere (CPR GDN: shard cuts on 64-token chunk boundaries, see below) | every attention core has a varlen query/key form (`trainer_core_qk`) and every GDN core a state hand-off (`gdn_core_stateful`: the recurrent core, or the CPR core): sm90 today |
| `zigzag` | 2 | Megatron's load-balanced cut: each sequence padded to a multiple of `2 * cp`, split into `2 * cp` chunks, rank `r` holds chunks `r` and `2 * cp - 1 - r` | any arch (the gqa_sm100 owner-tile core on sm100, the generic gathered core elsewhere) |

Both layouts hold the same number of rows per rank, so a host that cuts one way while the model binds
the other would run on the wrong tokens without a shape error. The layout is therefore declared, never
inferred:

- **verl** follows the model: `model.cp_layout` is `contiguous` on sm90 (`integrations/verl/thd.py` packs
  the rows with verl's own contiguous semantics) and `zigzag` otherwise.
- **SkyRL** packs and scores Megatron's zigzag rows itself, so it builds the model with
  `cp_layout="zigzag"` (CP=2, any arch). `select_cp_layout(required=...)` refuses a required layout the
  arch cannot bind.

## What each component does under CP

Each component kind states its context-parallel form (`Component.CONTEXT_PARALLEL`); placement refuses
CP>1 for a kind that states none (MLA's absorbed latent core today).

| Component | `contiguous` | `zigzag` |
| --- | --- | --- |
| Embedding, RMSNorm, dense MLP, LM head | per token, no movement | per token, no movement |
| Softmax attention | each rank receives the KV prefix of the sequences it continues (p2p, `ops/collectives/cp_attention.py`) and runs the varlen core on its own query rows | K/V gathered into the global packed order, each local chunk is one request of the CP=1 forward (`collectives.cp_gather`; on sm100 see the [gqa_sm100 README](../isoexec/ops/attention/gqa_sm100/README.md#3a-context-parallelism-trainer-head-dim-256)) |
| Gated DeltaNet | rank `r` starts from the fp32 recurrent state and conv tail rank `r-1` ended with (`ops/gdn/cp.py`; native recurrent core, or the CPR core at chunk-aligned cuts) | re-cut by heads: every rank runs the whole sequence for `1/cp` of this TP rank's heads (`collectives.cp_heads`, one all-to-all per operand group each way) |
| MoE (routing, experts, shared expert, combine) | per token | per token |

## The CPR GDN core under contiguous CP

The sm90 CPR core (`ISOEXEC_GDN_KERNEL=cpr`, `ops/gdn/gdn_cpr_sm90`) folds a sequence in chunks of 64 tokens
anchored at its first token, so a rank continues the CP=1 computation exactly only if its cut is a chunk
boundary. The model reports this as `MegatronModel.cp_cut_align` (`runtimes/context_parallel.cp_cut_alignment`:
64 with CPR, 1 with the recurrent core), and verl's packer pads with it
(`integrations/verl/thd.padded_lengths`): every sequence to a multiple of `lcm(tp*cp, 64)` and the last one
further, so `T` is a multiple of `cp*64`. Padding rows trail their sequence, so no real row changes. A plan with
an unaligned cut is refused before any kernel runs (`ops/gdn/cp.require_aligned_cuts`), and the CPR kernel traps
on a mid-chunk record in trainer mode.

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
