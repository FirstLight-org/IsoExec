# `mlp_chunks_for_training` in the V4.1 trainer: megatron-core's semantics, IsoExec's and native's

The V4.1 comparisons run `trainer.policy.megatron_config.transformer_config_kwargs.mlp_chunks_for_training=1` in every arm, at four GPUs and at 3×8. On the six-layer slice, native's 64 chunks made its forward and backward about 19.5 times slower than one chunk, and they left the fake-quantized arm's peak unchanged at 28.1 GiB (below). Both trainers accept any chunk count, and the two arms then split a microbatch's MoE rows the same way. This page records what megatron-core 0.21 does with the setting, read from the runtime's source. It then gives what SkyRL's native V4.1 trainer and IsoExec's V4.1 trainer do, and which differences remain and why. The measurements are in [Memory and time](#memory-and-time).

## megatron-core 0.21

**Where.** `TransformerLayer._run_mlp` (`megatron/core/transformer/transformer_layer.py`) applies it to the layer's whole `self.mlp`. Two paths reach it: `_forward_mlp`, for the plain layer, and `_forward_mlp_output_with_bias`, for a HybridStack layer that holds only an MLP. V4.1's `HyperConnectionHybridLayer` takes the second. For a MoE layer, `self.mlp` is the `MoELayer`: router, token dispatcher, routed experts and shared expert. All of them therefore run once per chunk. A dense-MLP layer is chunked the same way, but V4.1 has none (all 40 layers are MoE).

**When.** Chunking runs only when `mlp_chunks_for_training > 1`, no inference context is passed, `self.training` is set and the MLP is not an `IdentityOp`.

- Eval-mode forwards run whole. These are the log-prob passes that run under `model.eval()`.
- `recompute_mlp` is checked first. It is set only under selective recompute with `"mlp"` in `recompute_modules`, and only for non-MoE layers (`transformer_layer.py`, `if not self.is_moe_layer`). It never applies to a V4.1 layer.
- Selective `"moe"` recompute checkpoints inside `MoELayer.forward`, once per chunk's call.
- Full recompute checkpoints the whole layer. `_run_mlp` then chunks both the forward and its rerun.
- Native V4.1 at SkyRL `6d23a242`/`c3d08eb6` runs no recompute in practice: mHC refuses full recompute, SkyRL drops `core_attn` for `dsv4_hybrid`, and `trainer.gradient_checkpointing=false` clears the rest.

**Split.** `num_chunks = min(n, s)`, then `pre_mlp_layernorm_output.chunk(num_chunks, dim=0)`.

- `s` is the sequence dimension of the MLP's input `[s, b, h]`. Under sequence parallelism this is the rank's own `s / TP` rows. On THD it is the rank's `[rows, 1, h]` of the packed stream, so chunks cross document boundaries; MLP and MoE are per token.
- `padding_mask` and `input_ids` are chunked along dimension 1. `packed_seq_params` goes unchanged to every chunk.
- `Tensor.chunk` makes pieces of `ceil(s / num_chunks)` rows. That is fewer than `n` pieces unless `n` divides `s`: 385 rows at `n = 64` make 55 pieces, while 384 make 64.
- Each MoE piece runs the dispatcher's expert-parallel collectives. An EP group whose ranks hold different row counts therefore makes different numbers of collective calls and hangs.

**Backward.** The chunks' outputs are joined by `torch.cat`, and each chunk keeps its own autograd graph. Autograd runs each chunk's MoE backward separately, so the dispatcher's backward all-to-alls run once per chunk too. Under SP, so do the TP-sharded shared expert's all-gather and reduce-scatter. Weight gradients accumulate into `main_grad` once per chunk.

**Memory effect.** The saved activations, summed over the chunks, equal the unchunked call's: every chunk keeps its own permuted tokens, FC1 outputs and routing probabilities until its backward. What shrinks is the transient: the dispatch, permute and combine buffers, and the backward's per-call temporaries. These scale with one chunk's rows instead of the call's.

On the six-layer slice at TP4/EP4 with SP (lane L3, three microbatches of 1,157 tokens), native's peak was:

| Arm | 1 chunk | 64 chunks | 64 chunks, time per microbatch (forward / backward) |
| --- | ---: | ---: | --- |
| BF16 | 27.5 GiB | 23.9 GiB | 1.9–4.8 s / 1.7–1.9 s, against 0.16 / 0.12 s at 1 chunk |
| fake quant | 28.1 GiB | 28.1 GiB | not recorded |

**SkyRL's alignment.** `MegatronModelWrapper._seq_align` and `remove_left_padding(seq_align=...)` (`megatron_utils.py`) pad the unpacked length to a multiple of `n × SP`, combined by lcm with the TP alignment and, for `dsv4_hybrid`, the compression ratios. `Tensor.chunk` then makes exactly `n` pieces on every rank.

- The packed path is not covered; the wrapper's comment says so. On THD every DP replica packs a stream of its own length, and at 3×8 the EP24 group spans all six replicas.
- The four-card runs never exercised this, because their EP group was one DP replica sharing one stream.
- SkyRL's own `mcore_ext.chunked_mlp`, used by the GLM mHC layer and by Qwen4, splits with `Tensor.tensor_split` into exactly `n` pieces and pads a sequence shorter than `n` with masked dummy rows.
- The microbatch count is aligned separately: `TokenBasedBatchIterator` takes the maximum over the world and appends one-token padding microbatches.

## Native V4.1 at SkyRL `v41-3x8-chunks-skyrl` (`550809c9`)

V4.1's `TransformerLayer._run_mlp` runs the training split through `mcore_ext.chunked_mlp`. It makes exactly `n` pieces with `tensor_split`, and each MoE piece gets the stream's `packed_seq_params` and its slice of the input ids. Every rank of the EP group therefore makes `n` MoE calls, whatever its rows.

- Where `n` divides the rows, the pieces are megatron-core's.
- No stream is padded further, so every real token keeps its position.
- SkyRL's one-token padding microbatches hold 128 rows per rank, mHC's minimum (`7c44bd4f`), and so make 64 pieces of 2.
- Eval forwards, `n = 1`, dense-MLP recompute and other models keep megatron-core's path.
- Tests: `tests/backends/skyrl_train/patches/megatron/deepseek_v41/test_dsv41_mlp_chunks.py`.

An alternative was considered: padding each packed stream to a multiple of `n × SP × CP`. It was rejected because it adds up to `n × SP − 1` rows (255 at 3×8) to every layer's work in the native arm only, and it would still give the two arms different pieces.

## IsoExec

**Where.** `MegatronModel` hands the setting to every component (`Component.set_mlp_chunks`, `runtimes/megatron/_binding.set_mlp_chunks`). The low-bit V4.1 layer takes it. The BF16 recipe's layer refuses it by name, and so does any stage whose MLP or MoE does not chunk. The setting covers the whole MoE call: the routed experts and the shared expert, which IsoExec runs in the same MegaMoE call as slot `k`.

**When.** In training mode only, as megatron-core does. Under full recompute the forward and its rerun are both chunked. Under SP the MoE call's rows are the rank's own SP rows (`ep.partitioned`), as in megatron-core.

**Split.** The rank's rows go into exactly `n` consecutive pieces with `Tensor.tensor_split` (`lowbit_training.pieces`): the first `rows mod n` pieces are one row longer, and pieces are empty when `rows < n`. This is the same split as native's at `550809c9`. For `rows < n`, native pads with masked dummy rows and IsoExec makes empty pieces; real rows land in the same pieces either way. Every EP rank makes `n` piece calls whatever its rows, and an empty piece still enters the exchange.

| Transport | Per piece |
| --- | --- |
| MegaMoE workspace (one host, the four-card runs) | One MegaMoE call at `ceil(width / n)` rows. `width` is the call's row count, agreed once over the EP group. |
| Fixed-order NCCL exchange (several hosts: 3×8) | The route plan's count all-to-all and its host read, the rows' all-to-all, the owner-local ids' all-to-all, the owners' MegaMoE at EP 1, the rows' return, then the shared expert and the canonical combine at home. |

The replicated-input transport runs a call whole, so it is not taken when `n > 1`.

**What runs once per call.** The router is row-local, so it gives the same bits per row on the whole call. The straight-through backward also runs once:

- the routed rows are exchanged again in the fixed-order case;
- the output gradients go out and the dX rows come back;
- the local experts are decoded once, and their FP32 weight gradients are formed once.

**Bits.** Each row's forward bits are those of one call: the MegaMoE value of a row does not depend on `block_m`, the piece or the row's position. The backward runs on the same rows, so the log-probs and every gradient are bitwise those of `n = 1`.

**EP sum.** The per-step EP sum is unchanged. Each call contributes one partial of the router and the shared expert to their FP32 `main_grad`, and the finalizer sums them once per step in rank order. Every rank writes a `per_step` receipt.

## Remaining differences and why

1. **Backward granularity: per chunk in megatron-core, once per call in IsoExec.**
   - Both compute the same function. IsoExec's gradients at any `n` are bitwise those of `n = 1`.
   - What differs is the number of backward exchanges and kernel launches: native makes `n` of each; IsoExec makes one set per call.
   - The IsoExec backward's transient is dominated by fixed per-call buffers that do not shrink with rows. These are the local experts' BF16 decodes, their FP32 weight gradients and the BF16 copies: about 3.7 GiB at 3×8 (16 routed experts and the shared expert at I = 2,304). A per-piece backward would rebuild them `n` times, without lowering the peak.
   - The row-dependent temporaries of a call at 432 rows per rank (3×8, SP4) total about 0.1 GiB.
   - Measured on the slice at TP2/EP2 with SP: a per-piece backward took 58.7 s of forward and backward, against 7.2 s with the forward in pieces and 3.6 s at one chunk, all at the same peak.
2. **Eval-mode forwards.** Neither arm chunks them: megatron-core gates on `self.training`, and so does IsoExec.
3. **Rows fewer than `n`.** Native pads the piece with masked dummy rows; IsoExec makes empty pieces that still exchange. Real rows go to the same pieces.
4. **Collectives per piece.** Each arm's MoE uses its own collectives.
   - IsoExec's fixed-order exchange makes 4 all-to-alls and one host read per piece.
   - Megatron's all-to-all dispatcher makes its own set per chunk, forward and backward, plus the TP collectives of its TP-sharded shared expert under SP.
   - The cost is in [Memory and time](#memory-and-time).

## Prebuilt kernels

Chunking forms no DeepGEMM signature that one chunk does not:

- The router, the projections and the backward see the call's rows. The trainer list derives them at every row count up to `trainer_max_tokens` (`prebuilt_sweep.signatures`); the router is derived at every count from 1 to M.
- Per piece, only the low-bit MegaMoE runs, plus the exchange (NCCL) and the combine (an AOT extension). Its JIT kernel is keyed by `block_m`, a function of the call's per-rank rows. Every call runs at most the workspace's capacity (`chunks(rows, cap)`).
- The trainer's preparation compiles every `block_m` of 1 … capacity before the train seal, on both transports: `mega_lowbit.warm` for the dispatch workspace and `FixedOrder.warm` for the fixed-order pair.

At 3×8 (EP24, 16 local experts, SP4, at most 432 rows per rank, 64 pieces), a piece holds 0 to 7 rows. An owner receives at most 24 × 7 × 6 = 1,008 routed rows per piece, and the shared expert gets at most 7. All of these are within the warmed range.

## Memory and time

### Measured on the six-layer slice

The runs use `slice6e256`: the release's attention, mHC, Engram and head, with 256 experts at I = 256 over six layers. They run at TP4/EP4 with SP on cards 1, 2, 4 and 5, sealed (`ISOEXEC_DG_JIT_SEAL=train`), on eight rollout sequences of about 1,250 tokens, one per microbatch (1,252 rows, 313 per rank).

J1 used the MegaMoE workspace transport and ran chunk counts 1, 2, 7, 8, 64 and 1,031, each twice. At every count:

- the no-grad and grad log-probs were bitwise the rollout's (8,192 of 8,192 tokens);
- every main_grad, before and after the step's finalizer with its per-step EP sum, was bitwise 1 chunk's on every rank, and so were the repeats;
- the peak allocation was 32.70 GiB over a 28.63 GiB base, so 4.07 GiB dynamic, of which 1.88 GiB was saved activations;
- nothing compiled after the seal;
- every rank wrote a `per_step` EP-sum receipt (24 parameters, 31,457,280 elements, one ordered sum per step);
- after the optimizer step the replicas were equal (0 mismatches over 192 replicated keys).

Chunking does not move the peak because the peak is not in the MoE. Rank 0's allocation trace of the largest microbatch at 1 chunk puts it in an Engram layer's sparse-attention backward (`dsa_sm100/bwd.py`). That backward runs in row chunks of `min(T, 1024)`, and at the peak it holds 1.25 GiB of FP32 key-side rows and 0.63 GiB of gathered keys. Beside them sit that layer's BF16 decodes of its FP8 projections, 0.90 GiB, and the 0.31 GiB persistent wgrad dummy. Saved activations of the earlier layers make up the rest.

J2 ran the fixed-order exchange that 3×8 takes (`ISOEXEC_DS_EP_EXCHANGE=fixed_order`) at 1 and 64 chunks. It gave the same log-probs and the same main_grad digests as J1, before and after the EP sum, rank by rank. The seal held, the receipts were `per_step` and the replicas were equal. At 1 chunk the forward keeps each owner's received rows, so saved activations rose to 2.04 GiB. That is 0.11 GiB over six layers, which matches 6 × 313 rows × 10,244 bytes per layer, and the peak rose to 33.61 GiB (4.16 GiB dynamic). At 64 chunks nothing is kept: saved activations were 1.94 GiB and the peak 33.52 GiB. The transport's single-rank workspaces add 0.82 GiB to the base on the slice (29.45 against 28.63 GiB).

J4 ran the same build without SP at 1 and 64 chunks. These are the TP4 SP-versus-no-SP checks:

- The log-probs were bitwise SP's.
- After the finalizer, 1,219 of the 1,286 main_grads on each rank were bitwise SP's.
- The other 67 differ between the two modes. They are the parameters that run on a rank's own rows and are summed over the TP group: the norms, the mHC parameters, Engram's q, k and wkv, the router, and the shared expert. Under SP, and again without it, each of these is equal on all four TP ranks, and J1's repeats reproduce it.
- After the optimizer step the replicas were equal in both modes.

Without SP the peak was 33.68 GiB and saved activations 3.00 GiB, against SP's 32.70 and 1.88. Attention, mHC and the norms then run on the TP group's replicated rows.

J3 ran SP with full recompute (`--recompute 1`: uniform, span 1) at 1 and 64 chunks. The log-probs were again bitwise the rollout's, and every main_grad on every rank was bitwise J1's, before and after the finalizer, so recompute changes no bit. The seal held, the receipts were `per_step` and the replicas were equal. The peak fell to 31.61 GiB (2.98 GiB dynamic, against J1's 4.07), and saved activations to 0.25 GiB, the regions' inputs and the embedding and head.


### Projected to the 3×8 trainer at 1 chunk, SP4, no recompute

The projection uses these per-GPU terms:

- **Saved activations.** The slice's per-component saved bytes at 1,252 rows (lane L1's census, which J1 reproduces) are mapped onto the release's 40 layers by kind and taken as linear in rows:
  - 0.159 GiB for a ratio-0 layer, 0.181 for ratio 2 and 0.174 for ratio 1;
  - +0.337 GiB for each of the two Engram layers;
  - 0.26 GiB for the embedding, decoder entry, norm and head.
  - The total is 8.00 GiB at 1,252 rows, 6.39 MiB per row. Attention, mHC, Engram and the head have the release's shapes on the slice. The IsoExec MoE saves its rows, codes, ids, weights, FP32 logits [T/4, E] and BF16 expert outputs [k + 1, T/4, H], which do not depend on the expert count or I (E = 384 adds 0.2 MB per layer).
- **Kept rows, fixed-order transport.** 3×8 runs this transport, and at 1 chunk the forward keeps each owner's received rows for the backward. That is 6 × T/4 rows × (10,240 + 4) bytes per layer: 0.60 GiB at 1,040 rows over 40 layers, or 0.89 GiB if one rank receives 1.5 times the mean.
- **MoE backward transient at the release's experts.** EP24 gives 16 routed experts plus the shared one at I = 2,304. The terms are 17 BF16 decodes (1.12 GiB), d_down in BF16 (0.37 GiB) and d_gate_up in FP32 with its BF16 copy (1.49 + 0.75 GiB), which comes to 3.74 GiB. The row buffers add about 0.1 GiB. This is larger than the slice's attention peak at full size, so at 3×8 the peak moves to the last layer's MoE backward, where nearly every layer's saved activations are still live.
- **Other.** The persistent wgrad dummy (0.31 GiB) and the stream gradients in flight (about 0.15 GiB).

| Rows per microbatch | Saved | Kept rows | MoE backward | Other | Dynamic peak | With 1.5× routing imbalance |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 784 (768 + TP padding) | 5.01 | 0.45 | 3.82 | 0.43 | 9.7 GiB | 9.9 GiB |
| 1,040 (1,024 + TP padding) | 6.64 | 0.60 | 3.84 | 0.47 | 11.6 GiB | 11.9 GiB |
| 1,552 (1,536 + TP padding) | 9.92 | 0.89 | 3.89 | 0.55 | 15.3 GiB | 15.7 GiB |
| 1,728 (capture bound) | 11.04 | 0.99 | 3.91 | 0.57 | 16.5 GiB | 17.0 GiB |

With full recompute (`trainer.gradient_checkpointing`, uniform, span 1) the checkpoint regions over the SP graph are each encoder block alone and the decoder as one region: its entry and its 20 blocks, which share the decoder's cross-row state. Each region keeps its inputs, 51,296 bytes per local row: the stream x [4, H] and the output in BF16, plus pre, post and comb in FP32. The peak then sits in the decoder region's backward. At that point the region's 20 layers have been recomputed and saved, the encoder's checkpoints are live, and the MoE backward transient comes on top.

| Rows per microbatch | Checkpoints | Embedding, norm, head | Decoder region recomputed (with kept rows) | MoE backward | Other | Dynamic peak |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 784 | 0.20 | 0.14 | 2.43 | 3.82 | 0.43 | 7.0 GiB |
| 1,040 | 0.26 | 0.19 | 3.22 | 3.84 | 0.47 | 8.0 GiB |
| 1,552 | 0.39 | 0.28 | 4.81 | 3.89 | 0.55 | 9.9 GiB |
| 1,728 | 0.43 | 0.32 | 5.35 | 3.91 | 0.57 | 10.6 GiB |

Full recompute therefore saves about 3.6 GiB at 1,040 rows. If each decoder block were its own region, it would save about 6.2 GiB (a peak of about 5.4 GiB), but the decoder is one region. Until the SP pass gave the strides it derives for a layer's chunked outputs that layer, the trainer refused full recompute under SP at build ("Native full recompute requires layer inputs before their region"). J3 checks it on the slice.

### Native BF16 at 3×8, from its source

This is an inventory of the tensors native SkyRL's V4.1 trainer (c3d08eb6, megatron-core 0.21) saves for the backward, counted per rank at TP4/EP24 with SP. T is the gathered rows of the microbatch and r = T/4.

- **Per layer.**
  - mHC: 51,508·r bytes per sublayer, two sublayers.
  - Norms: 2 × 10,244·r.
  - Attention: about 104 to 108 KB·T.
    - FlashMLA's sparse forward pads the rank's 16 query heads to 64, and the padded BF16 output, 65,536 bytes per row, is what it saves.
    - The ratio layers add their compressed KV, and the source layers add their compressor.
  - Routed experts: 42,500 bytes per received row, about 6r rows. These are the grouped GEMM's FC1 input and output, the unfused clamped SwiGLU's four tensors, and the FC2 input.
  - Shared expert: 17,152·T, on its gathered input.
  - Router and dispatcher: about 18 KB·r.
  - Engram, on its two layers: 278,628·r.
- **Per microbatch.** The FP32 stream contraction, the head, BF16 logits and the entropy's BF16 softmax. At T ≤ 1,024 the log-prob is unchunked and saves an FP32 softmax of 129,280·T.

| Rows per microbatch (native) | Saved, uniform routing | 1.5× imbalance | Peak (saved + transients) |
| --- | ---: | ---: | ---: |
| 1,024 real, packed (T = 1,036) | 9.14 GiB | 10.37 GiB | about 10.2 GiB (11.5) |
| 768 real, packed (T = 780) | 6.97 GiB | 7.90 GiB | about 8.0 GiB |
| 384 real, packed (T raised to mHC's 512-row floor) | 4.58 GiB | 5.19 GiB | about 5.6 GiB |
| 1,536 real, padded at 64 chunks (one 1,100-token sequence and three short ones → 4 × 1,280 = 5,120 rows) | 45.2 GiB | 51.2 GiB | does not fit |

Native's largest transient is a routed MoE layer's BF16 weight gradients: 720 MiB for FC1 and 360 MiB for FC2, for all 16 experts at once. They exist because `gradient_accumulation_fusion=False`. Native has about 30 GiB for activations (179.06 − 141.68 static − about 7 for the sleeping engine).

The padded layout is what failed at 3×8. A padded microbatch is the bin's sequence count times its longest real length, rounded up to 256 at 64 chunks, and the 1,536-token budget counts real tokens. Native therefore crosses 30 GiB at about 3,400 padded rows, for example four sequences whose longest has about 850 tokens. A bin of one 1,100-token sequence and three short ones pads to 5,120 rows and needs 45 GiB. The operator's padded run reached 172 to 178 GiB per GPU and failed in step 1's training pass.

Packed at 1,024 real tokens, native uses about a third of its room, and IsoExec about 60 percent of its 19.9 GiB.

### The exchange cost of more chunks

`scripts/bench_v41_ep_chunk_exchange.py` times what one MoE call moves over the fixed-order exchange, without expert compute. The setup is 432 rows per rank, top-6, H 5,120, BF16 and uniform routing. The forward is one route plan with a host read, plus the rows', ids' and return all-to-alls, per piece. The IsoExec backward exchanges once per call. The per-piece backward is megatron-core's shape. The figures below are from EP4 on one host (cards 1, 2, 4 and 5, 256 experts), as the slowest rank's median per call, in milliseconds.

| Chunks | IsoExec forward | IsoExec backward (once) | IsoExec call | Per-piece backward | Call with a per-piece backward |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.49 | 0.54 | 1.03 | 0.52 | 1.02 |
| 8 | 2.59 | 0.49 | 3.08 | 2.96 | 5.55 |
| 64 | 19.84 | 0.49 | 20.33 | 23.43 | 43.27 |

Each extra piece costs about 0.3 ms per call, which is the latency of four collectives and a host read. Per microbatch at 64 chunks that is 40 layers × 19.3 ms, or 0.77 s of extra exchange in IsoExec, and twice that for a per-piece backward. Across hosts the latency per collective is higher. To measure EP24 on the allocation:

```bash
torchrun --nnodes 3 --nproc-per-node 8 --rdzv-backend c10d --rdzv-endpoint $HEAD:29500 \
  scripts/bench_v41_ep_chunk_exchange.py --rows 432 --experts 384 --chunks 1,8,64 --out ep24_chunks.json
```

`--rows 256` gives the 1,024-token budget (1,024 / SP4), and `--rows 192` gives 768.

### Checking the projection on the allocation

The rehearsal (`run_v41_flash.sh isoexec --rehearsal`) runs two updates with the declaration's trainer and the engine asleep beside it, which is enough to check the peak. Then read these:

- `steps.jsonl`, `policy/peak_mem_allocated_gb_max`: the trainer's peak allocation, which includes the static state. Subtract the trainer's allocation after its model and optimizer setup (`after_ddp` in the trainer log, or L7's static figure for the build) to get the dynamic peak.
- `memory/<host>.jsonl`: each GPU's peak in the policy-training phase. It includes the asleep engine and the allocator's reserve.
- The rows of the largest microbatch on each rank. The projection is linear in them: 6.39 MiB per row of saved activations, plus 0.58 MiB per row of kept rows (fixed order, 1 chunk), plus 3.74 GiB fixed for the MoE backward and about 0.45 GiB for the rest.

Against the projection, the measured dynamic peak should be within about 1 GiB at the realized rows. The rehearsal's microbatches hold one or two sequences, so its rows can fall short of the 1,024-token budget. Scale by rows to reach the budget.
