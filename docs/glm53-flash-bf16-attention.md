# GLM-5.3-Flash BF16 attention on B200

The official release has 34 KDA and 11 pooled sparse NoPE MLA layers. The four-node GSM8K recipe uses TP8 for each rollout engine (8 local heads) and TP4 for each trainer (16 local heads). A four-card TP4 engine also owns 16 local heads. The selector always has 32 index heads of width 128. One attention rank owns the complete indexer. The canonical limit of 512 prompt tokens plus 1024 generated tokens stays below the 2048-token selection budget. The runtime allocation ceiling is 2048. Long sparse-selection cases are separate diagnostic workloads. [Official release runbook](glm53-flash-bf16-four-node.md)

## Current BF16 operator coverage

The full checkpoint has 34 KDA layers and 11 sparse NoPE MLA layers. Dense in the first three transformer blocks describes their FFN. The measured ratios below are IsoExec time divided by its paired native time. Serving stages use stock vLLM 0.33.0, sparse leaves use FlashInfer and trainer controls use FLA-core 0.6.0 or Megatron-core 0.21.0. A graph time includes all launches in that captured region. An eager grouped time includes dispatch gaps. [Commands, provider versions, tensor errors and all intervals](glm53-flash-bf16-attention-native.jsonl)

| Operator and boundary | Correctness evidence | Matched timing or remaining gap |
| --- | --- | --- |
| Full KDA, local input through O | Official weights, output/state against stock and conv-cache checks. IsoExec uses the declared FP32 TP subtree locally. | Inference mode B8×512 H16/H8 1.203×/1.154× on summed device time. With convolution evaluated directly by the row CTA, rolling graph B128 H16/H8 took 98.93/84.19 µs (1.175×) and 71.48/53.36 µs (1.340×). Each arm ends at its local O projection, before TP communication. [Official layer controls](#applying-the-bf16-convolution-in-the-recurrent-row) |
| KDA Q/K/V, low-rank F/G and beta projections | Four BF16 outputs of the original explicit group matched the stock inputs to recurrence/gating. Packed-versus-explicit tests exercise slots, gradients and graph replays. | Explicit group H16 B64/8×128 eager 1.291×/1.134×. In the released H16/B79 whole-layer CUPTI control all GEMMs including O cost 27.78/28.54 µs. The individual constituent GEMMs have no complete paired breakdown. |
| KDA causal width-four Q/K/V convolution | Exact decode activations and cache, H16 prefill relative L2 6.89e−6. Trainer input and weight gradients compared. | Official FP32-tap decode graph H16/H8 at B128 took 10.93/10.82 µs (1.009×) and 8.58/8.56 µs (1.003×). H16 8×128 eager prefill was 0.357×. T512 trainer forward/backward was 0.039×/0.296× against three stock launches. |
| KDA bounded forget gate and sigmoid beta | Fused and explicit evaluations have identical policy outputs and record bytes across chunk closes, H16 and H8. | Included in matched recurrent core and full-layer results. No separately timed pair of equivalent scalar gate implementations. |
| KDA recurrent prefill, decode and FP32 state | Scheduled BF16 rows and materialized FP32 state equal whole-sequence training forward. Native output/state use relative L2. Nonzero initial state, graph replay, two null sentinels and changing membership qualified at B23, B79 and B167. | Original H16 8×128 FlashKDA eager 1.934×. Released H16/B79 row+state 52.54/30.18 µs, H8/B167 62.56/32.16 µs. The two kernels together match the fused native scope. |
| KDA immutable-prefix transition | Independent byte oracle, two-device guard, graph replay, cold/cached/reset real GSM8K and chosen-logprob hash. | H16/H8 at B128 with two actual transitions used 11.77/7.42 µs versus 69.12/66.80 µs for the old IsoExec transport. An equal-scope stock latency is open because vLLM maintains a different recurrent record. [Transition measurements](#transition-of-immutable-kda-prefix-pages-during-captured-decode) |
| KDA trainer recurrence | H16 T512 forward relative L2 0.00501. Retained backward compared all seven returned tensors, maximum relative L2 0.02015. | FLA `chunk_kda`, H16 T512 eager forward 235.07/1341.57 µs, backward 832.80/1831.58 µs. |
| KDA gated RMSNorm | Isolated output and gradients compared to the pinned gated normalization. | H16 B64/8×128 eager 0.456×/0.469×, T512 trainer forward/backward 0.259×/0.584×. |
| KDA O projection | Separate FP32 leaves and prescribed balanced tree agree bitwise, including live weight refresh. The paired native GEMM emits BF16. | Official M4096 H16/H8 graph replay 1.170×/1.151×. M64 H16/H8 1.300×/1.026×. |
| Sparse Q-A/Q-B, KV-A, RMSNorm, index Q/K/weights, K norm, pool gate and O | The complete four-layer IsoExec engine and same-policy trainer agree on token IDs and selected FP32 logprobs. This is a composed check. | Individual stock A/Bs with the released weights and complete local sparse input-to-O rollout timing are outstanding. |
| Sparse latent append, index K/gate update, raw tail and pooled cache | Raw tail K/gate agrees with stock. IsoExec stores pooled BF16, while stock uses a Hadamard transform, FP8 and FP32 scale. | Grouped index/cache update H16 B64/8×128 0.935×/0.289× by corresponding provider functionality. Paired isolated latent append and equivalent-format pooled writes are outstanding. |
| Pooled scoring, top-k and causal membership | Stock short-context membership sets agree. Physical row order, tie handling, masking and empty lists were checked against the emitted policy order. Cold/warm/reset and four-layer GSM8K checks passed. | Scored selection vs stock logical fill, H16 B64/8×128 1.236×/1.085×. H16 T512 trainer selection 151.17/1384.54 µs against `fused_qk_topk_kpool`. Independent stock timing for each index projection/score and for the direct ordered causal table is outstanding. |
| Sparse selected-key attention leaf, after query absorption and before value-up | BF16 output and FP32 LSE match fixed-width policy with changing masks. Native leaf uses its own numerics. | Live-length graphs B64 C512 H16/H8 0.608×/0.602×. At C1536 0.488×/0.505×. H16 prefill 256 queries ending at C512 0.764×. |
| Sparse query absorption, latent attention and value-up, trainer | Same selected lists and forward relative L2 0.00354. Query/latent/weight VJP relative L2 0.00430/0.00372/0.00388. | H16 T512 forward 212.61/1679.62 µs. Warp-coalesced retained backward at H16 T863/T977/T1699 now measures 0.859×/0.885×/0.741×. The final guarded build measured 0.802×/0.899× at T512/T1536. [Current three-arm measurements](glm53-flash-bf16-attention-native.jsonl). The matched Megatron control is `_unfused_absorbed_dsa_fn` with both projections. Individual stock absorption/value-up times are outstanding. |

A separate CPU check resolved the published IsoExec `d97238f2` and SkyRL `b14c403f` source trees and instantiated SkyRL’s native Megatron Bridge provider from the official BF16 configuration. It agreed with IsoExec on each of the 34 KDA indices in the full 45-layer checkpoint and on the three KDA indices in the four-layer slice. Both declared 64 heads of width 128, a four-tap convolution, hidden width 4,096 and 288 routed experts. [Source revisions, configuration hashes and provider calls](glm53-flash-bf16-attention-native.jsonl)

## Initial source audit and numerical schedule

The current official BF16 serving path packs the KDA Q/K/V, beta and low-rank input weights once, reads pitched Q/K/V directly during prefill, fuses bounded gates, and uses device-resident sparse member lengths. KDA O evaluation chooses the shared V4.1 leaf-tree GEMM at every row count for one leaf, from 32 rows for two leaves and from 256 for four or eight leaves. The sections on the official checkpoint record the execution thresholds, final weights after refresh and per-geometry stock controls. [KDA projection and full-layer receipts](#reuse-of-the-v41-output-projection-tree-in-bf16-kda) · [Sparse member lengths](#per-request-lengths-in-the-bf16-sparse-attention-kernel)

Bindings below were read from IsoExec `ef8a746f`, SkyRL `2a736b05`, vLLM 0.33.0, FLA 0.6.0 and Megatron Core 0.21.0+ed9c2c8c1. All native file paths below are relative to the installed package or SkyRL checkout.

| Region | IsoExec | Native rollout | Native trainer |
| --- | --- | --- | --- |
| KDA input and output projections | `models/glm5_3_flash/layers.py:GlmKda._build` supplies separate QKV, beta, F-A/B and G-A/B weights. `ops/kda/glm_sm100/engine.py:forward` uses BF16 tcgen05 chains. O projects eight globally aligned leaves, with FP32 adjacent-pair merges and a final BF16 rounding. Production TP transports the aligned roots. | `vllm/models/glm5next/common/kda.py:Glm5NextLinearAttention.forward` uses one merged Q/K/V/b/F-A/G-A projection, separate F-B/G-B and a row-parallel O projection. The default unquantized CUDA linear binding calls `torch.nn.functional.linear`. | SkyRL `patches/megatron/mcore_ext/kda.py:KimiDeltaAttention.forward`, separate Transformer Engine Q/K/V, F-A/B, G-A/B, beta and O. |
| KDA short convolution, gates, gated RMSNorm | One width-4 FP32-tap, oldest-to-current SiLU convolution over the concatenated BF16 Q/K/V; engine varlen or slot-indexed update; trainer uses a fixed-tree weight VJP. Gate = bounded sigmoid, beta has one BF16 boundary. | `vllm/model_executor/layers/mamba/ops/causal_conv1d.py`, one QKV `causal_conv1d_fn`/ `causal_conv1d_update`, FP32 taps, BF16 windows. Beta and gate are handled by the KDA kernel. Gated RMSNorm follows the core. | FLA `causal_conv1d` ×3, one per Q/K/V using model-dtype taps; FLA `FusedRMSNormGated`. |
| KDA core, prefill, decode and saved recurrent state | `sm100_kda_v1`: anchored chunks of 64, continued recurrence. Prefill can extend an open chunk; decode advances one row and closes the chunk on its 64th row. A per-head record holds the boundary state and open operands. The emitted engine path uses `forget_gate`, `sigmoid_beta`, `prefill` or `decode_step`. Trainer uses `integration.kda_core` and its explicit VJP. | SM100/BF16/D128/bounded gate resolves auto to `vllm._flashkda_C.fwd` for prefill; native exports reusable checkpoint state when requested. Decode calls `glm5next/nvidia/ops/third_party/kda/kernels.py:fused_recurrent_kda`. Stock recurrent state defaults to FP32, conv state BF16. | FLA `chunk_kda` with Q/K normalization and bounded gate in-kernel, FP32-sigmoided beta, packed bounds and autograd. Different rounding programs can agree numerically without matching bits. |
| MLA projections and absorptions | BF16 checkpoint projection, Q-A 4096→1536, Q-B 1536→local heads×256, KV-A 4096→512. Q absorption 256→512, value-up 512→256 per head, O row-parallel. `GlmSparseAttention.tokens` also computes index Q/K/gate/head weights. | `vllm/models/glm5next/common/attention.py`, `MultiHeadLatentAttentionWrapper`; absorbed query width 512, checkpoint NoPE head width 256 and latent rank 512. | SkyRL `glm5_next/layer_specs.py` binds `AbsorbedMLASelfAttention` with TE projection layers and `Glm5NextDSAttention`; native uses einsum to absorb Q and to lift the latent output. |
| Pooled indexer, cache append and top-k | Four-token softmax-weighted pool; BF16 index K, gate and pooled K. `pool_scores` uses the generated index dot and index-head reduction. Discrete total order, tie by lower pool ID, always include incomplete tail. Runtime returns the score-ordered logical table and a separate ABS member list ordered by logical token position, translated to physical rows. The absorbed leaf consumes only the latter. | `vllm/models/glm5next/nvidia/sparse_indexer.py` and `ops/kpool_compress.py` append FP8 Hadamard-transformed pooled K + FP32 scale, with raw BF16 K/gate in the request tail. For sequences within top-k, vLLM still maintains the cache, then directly fills all visible logical indices. Beyond top-k, prefill uses DeepGEMM MQA logits, per-row top-k and tail expansion; decode uses its paged logits and configured top-k. | Megatron `experimental_attention_variant/dsa.py:fused_qk_topk_kpool` compresses complete pools, scores blocks of queries, selects pools and expands tail. The official bridge sets indexer loss to 0; the discrete selection has no LM-loss VJP. Default trainer pooled-key quantization is false. |
| Sparse latent cache, forward leaf and VJP | BF16 latent 512×2 B per token, plus index K 256 B, gate 256 B, pooled keys 64 B amortized. `glm_kpool_sm100/engine.step` writes rows/pools and runs Q absorption → generated dual-rail attention → value-up on 64-token pages. BF16 sparse VJP computes dQ/dlatent/dW using the same membership. | The B200 control logged `FLASHINFER_MLA_SPARSE`; native `flashinfer_mla_sparse.py:_forward_mqa_kernel` passes BF16 query/KV, NoPE 256, latent 512, rope 0 and per-query lengths to FlashInfer TRT-LLM. A logged vLLM scheduler page was 128 tokens; the backend re-views native KV in `gcd(block_stride_rows, block_size, 64)`-row kernel pages. | `get_dsa_module_spec_for_backend` binds absorbed DSA. The published launcher does not override `dsa_kernel_backend`; MCore resolves the GLM DSA default to `none`. `_run_sparse_attention` calls `_unfused_absorbed_dsa_fn` and value-up. The unfused path computes masked attention in PyTorch with autograd. Confirm effective config in each job, especially when overriding the launcher. |

At the initial revision, `engine.fuse_decode_operands` existed but the model build left `KdaShard.w_in` unset, so `engine.forward` executed the separate path. Its isolated GPU tests at H64/H32/H16 covered output bits, record bytes, conv windows, null slots, chunk closes and graph replay. The subsequent packed serving path qualified the real checkpoint's weight refresh, live captured addresses and H8 geometry. The selector's score-ordered table is observable. Suppressing scoring for a consumer of that table could change its order, even if every causal token is present. [KDA schedule and checks](../isoexec/ops/kda/glm_sm100/README.md) · [Selector, attention schedule and checks](../isoexec/ops/attention/glm_kpool_sm100/README.md) · [Generated deployment manifest](glm53-flash-schedule-audit.json)

## Isolated timing evidence

The historical archive below records its original comparator and missing cells. Matched BF16 production-runtime controls appear in the tables that follow. Ratios are elapsed IsoExec / comparator. [Portable measurements, original source hashes and verified per-test logs](glm53-flash-bf16-attention-receipts.json)

| Stage and geometry | IsoExec | Native or comparison | Qualification |
| --- | ---: | ---: | --- |
| KDA core engine prefill, H64 D128, one sequence T4096 / 8192 / 16384 | 709.4 / 1397.4 / 2743.6 µs | FLA **0.4.2**, 851.6 / 1610.5 / 3163.1 µs | 0.83 / 0.87 / 0.87×. CUPTI kernel sums, excludes gate, convolution and projection; differs from current FlashKDA. |
| KDA core engine decode, H64 D128, B256 / 512 / 1024 | 390.7 / 754.5 / 1475.7 µs | FLA **0.4.2**, 402.8 / 896.3 / 1804.6 µs | 0.97 / 0.84 / 0.82×. Measured across open and closing positions 640…703. |
| KDA core trainer forward, H64 T4096 / 8192 / 16384 | 673.5 / 1321.2 / 2583.8 µs | FLA **0.4.2**, 850.9 / 1611.1 / 3161.8 µs | Historical 0.79 / 0.82 / 0.82×. |
| KDA core trainer forward+backward at same shapes | 3148.9 / 6192.1 / 12272.7 µs | FLA **0.4.2**, 3619.4 / 7077.7 / 14051.6 µs | Historical 0.87× across these shapes; includes gradients of state. |
| KDA core, project-x policy study, H64, prefill 8×128 / 64×128; saved trainer forward 1×192 | Chunk64 253.6 / 1618 / 94.0 µs | IsoExec per-token 385 / 2526 / 177.6 µs | These compare two IsoExec schedules. At B64 decode the chunk64 mean/median/max was 124.1 / 117.3 / 589.0 µs. |
| BF16 KDA projections, conv, norm, core prefill/decode H16 and H8; training VJP H16 | Pending | vLLM 0.33.0 + FLA 0.6.0 | The above H64 comparator and settings do not supply these cells. |
| Sparse BF16 H64 prefill T1024 / 2048, full 2112-slot list | Q absorption 37.5 / 56.9; leaf 291.9 / 532.5; value-up 36.7 / 52.3; block 332.2 / 611.4 µs | Pending | Synchronized wall-time median; selector excluded. Isolated stage medians and combined wall times need not add. |
| Sparse BF16 H64 prefill T256 / 1024 / 2048 | Bounded-list whole block 57.9 / 202.5 / 598.4 µs | IsoExec full list 118.1 / 332.5 / 610.7 µs | IsoExec execution variants, same recipe. |
| Sparse BF16 H64 decode L8192, B1 / 64 / 256 | Leaf 72.7 / 71.2 / 127.8; block 86.1 / 90.6 / 152.7 µs | Pending | Synthetic selected rows, old full-width harness. The old native archive used FP8 and different decode sampling. |
| Selector prefill T1024 / 2048 / 4096; decode cached pools L8192 B1 / 64 / 256 | 208.1 / 239.3 / 419.3 µs; decode 57.9 / 59.1 / 95.3 µs | Pending | Selector only. The short native workload skips scoring. |
| Sparse forward, cache appends + selection, independent decoded requests and trainer VJP at H16/H8 | Pending | vLLM 0.33 / Megatron 0.21 | Earlier H8 R256 C512 leaf result was **FP8 KV** with exactly FP8-representable operands; its launcher also supplied 512 for native's NoPE-width argument. The current harness sets 256 and uses independent BF16 random values for BF16 runs. |
| Related four-rank GLM/vLLM decode profile, B64 / 512 | KDA+conv 1.474 / 9.029 ms; selector 0.232 / 0.340 ms; sparse attention+KV 0.576 / 2.587 ms | KDA+conv 0.958 / 7.116 ms; selector 0.038 / 0.042 ms; sparse attention+KV 0.683 / 1.529 ms | Prior stack and shape, per-step mean exclusive GPU attribution across four ranks, multiple layers and kernels. See provenance in corrected profile, separate from official BF16 microbenchmark. |

The sparse selector archive compares the IsoExec program with an **emulation** of native FP8 scoring at T4096. For two checkpoint text inputs, membership differed in 1.066–1.120% of the selected pools. This concerns numerical boundaries across providers beyond the top-k limit. The internal receipts check 26,958,349 selector elements, 7,077,888 cached-prefix elements and 474,784,768 sparse backward/FP64/repeat properties with zero violations under the respective bitwise or tolerance checks. Related V4.1 FlashMLA source uses different head/rope, compressed KV and a different sparse selection program. Its speed ratios do not establish GLM performance. [Earlier step attribution](glm53-flash-regions.md) · [Full sparse tests](../isoexec/ops/attention/glm_kpool_sm100/tests)

## Direct stock comparison on December 1

These rank-local B200 medians use seeded BF16 operands. Time is in microseconds per launch or graph replay. The KDA rows include the gate computations the corresponding provider uses. A closing step has 63 prior tokens in the current chunk. Both ordinary and closing steps update their state. The native null slot is reserved. The T128 prefill starts from zero state and includes FlashKDA's final state output, with checkpoint export disabled. Receipts include each paired timing, the occupancy mask, command, source revision and log SHA-256. [Raw per-cell results](glm53-flash-bf16-attention-native.jsonl)

| Engine stage | Local shape | IsoExec µs | Stock µs | IsoExec / stock | Validation and scope |
| --- | --- | ---: | ---: | ---: | --- |
| KDA prefill | H16, 8 requests × 128 tokens | 158.14 | 81.76 | 1.934× | Compared to FlashKDA, output rel-L2 0.00623. Eager. |
| KDA ordinary decode | H16, 64 requests × 1 | 70.72 | 67.36 | 1.050× | Compared to fused recurrent, output rel-L2 0.00429. Eager. |
| KDA chunk-closing decode | H16, 64 requests × 1 | 258.08 | 89.76 | 2.875× | Compared to fused recurrent, output rel-L2 0.00497. Every request closes a chunk here. Eager. |
| Sparse MLA selected-key leaf | H16, B64, C512, table capacity 2048 | 41.62 | 27.56 | 1.510× | Deployed default vs FlashInfer, nine clean graph rounds. |
| Sparse MLA selected-key leaf | H8, B64, C512, table capacity 2048 | 41.44 | 25.28 | 1.640× | Deployed capacity, default graph plan vs FlashInfer. Repeated output and LSE checks use the provider's own schedule. |
| Sparse MLA selected-key leaf | H16, B64, C512, forced capacity 512 | 16.56 | 26.96 | 0.614× | Persistent bounded diagnostic; production table capacity 2048 is measured separately. |
| Sparse MLA selected-key leaf | H8, B64, C512, forced capacity 512 | 16.81 | 27.27 | 0.616× | Persistent bounded diagnostic. |
| Sparse MLA selected-key leaf | H16, 256 prefill rows from one request ending at C512, forced capacity 512 | 29.00 | 32.00 | 0.906× | Persistent bounded diagnostic. |

Subsequent eager medians for the three H16 KDA rows were 325.92 / 210.94, 236.86 / 226.62 and 336.90 / 167.62 µs respectively. These separate windows gave ratios of 1.545×, 1.045× and 2.010×. The host can delay an eager launch inside the CUDA event range. Both measurements remain in the raw receipts. The policy tests rerun the same packed inputs through whole-sequence chunk forward and compare both output and materialized state at the declared position. The independent FP64 check uses all 16 heads of the first request and the same emitted bounded gate and beta values. Native recurrent state is stored V,K and transposed to the IsoExec K,V layout only for the comparison.

| KDA row | Exact scheduled BF16 output elements | Exact FP32 state elements | Exact fused/explicit gate record bytes | FP64 output/state relative L2 | Stock state relative L2 |
| --- | ---: | ---: | ---: | --- | ---: |
| H16 prefill to position 128 | 2,097,152 | 2,097,152 | Prefill uses explicit gates | 0.00379 / 0.00248 | 0.00474 |
| H16 close to position 64 | 131,072 | 16,777,216 | 197,034,240 | 0.00407 / 0.00190 | 0.00372 |
| H16 ordinary step to position 1 | 131,072 | 16,777,216 | 197,034,240 | See exact raw receipt | 0.00281 |

The short-selector candidate preserves the public score-ranked table ABI and computes only the engine's consumed ABS list directly when the allocated page-table width guarantees all visible keys fit. It retains K/gate and pooled-cache updates. A separate experimental checkout has compared all 69,696 physical member indices bit for bit with the scored path, with random, tied and NaN scores, shared/reordered pages, null rows and lengths through 2048. With official BF16 layer-3 weights, H16/H8 respectively matched 327,680/163,840 output elements and 2,048,000 cache elements at each head geometry through chunked prefix creation, 64 shared prefix tokens, five changing CUDA graph replays and a larger-than-budget fallback. Rank-local H16 B2/C71 excluding O projection took 122.04→92.93 µs, H8 117.99→92.92 µs. At B64/C512 the selector alone took 18.96→4.43 µs (stock logical fill 8.89 µs), and 8×128 prefill rows ending at C512 took 90.68→10.97 µs (stock logical fill 17.12 µs). The two IsoExec paths both emit physical cache rows. Stock returns logical indices and leaves physical translation downstream.

## Reproduce the measured controls

The KDA commands below time the exact stock bindings and produce policy state comparisons. Each command also profiles one separately warmed call with CUPTI, outside the timed rounds. The three runs use the same seed and gated operands as the receipts.

```bash
A=scripts/bench_glm_flash_bf16_attention.py
"$PY" "$A" kda prefill --heads 16 --batch 8 --tokens 128 --profile
"$PY" "$A" kda decode --heads 16 --batch 64 --open-rows 0 --profile
"$PY" "$A" kda decode --heads 16 --batch 64 --open-rows 63 --profile
"$PY" scripts/bench_glm_flash_sparse.py --kv bf16 --native --decode --heads 16 --rows 64 --context 512 --table-context 2048
```

CUPTI summed 76.54 µs for H16 prefill versus 33.54 µs for FlashKDA. IsoExec spent 40.83 in intra-chunk preparation, 21.25 in the chunk state kernel, 9.63 in the gate, 1.82 in beta and 3.01 in planning. On a B64 closing step the sums were 170.14 versus 22.72 µs. The IsoExec state pass took 92.74 and its row pass 73.47 µs. On an ordinary first-position B64 step the sums were 27.55 versus 22.21 µs. These are single warm kernel profiles. [Per-kernel names and durations](glm53-flash-bf16-attention-native.jsonl)

Fetch the `glm53-bf16-short-selector-measurement` tag and create a detached worktree at `4ba67ffa` to reproduce the scored-vs-direct member experiment below. Run its CLI from that checkout; keep both arms in one invocation. The checkpoint argument must be the official BF16 release or a direct official BF16 subset containing the first sparse layer. It reads the released tensors through the safetensors index and uses seeded synthetic hidden states. Its simulated TP rank uses actual sharded weights and rank-local projections, and stops before O projection and the TP collective.

```bash
S=scripts/bench_glm_flash_bf16_attention_short.py
"$PY" "$S" --check --batch 2 --context 65 --rounds 1
for h in 16 8; do
  "$PY" "$S" --checkpoint "$MODEL" --heads "$h" --batch 64 --tokens 1 --context 512
done
"$PY" "$S" --checkpoint "$MODEL" --heads 16 --batch 8 --tokens 128 --context 512
```

Official layer-3 B64/C512 rank-local graph medians were 178.18→141.03 µs at H16 and 174.09→134.95 µs at H8. H16 8×128 prefill ending at C512 was 722.60→619.21 µs. Each row includes the model's Q/KV/index projections, all four cache updates, selector lists and absorbed attention. Native full-layer instrumentation and inter-rank O are outside this experiment. [Raw times and bit counts](glm53-flash-bf16-attention-native.jsonl)

## Measured KDA and sparse attention experiments

The H16 gated norm used 66.43 / 145.60 µs (IsoExec / native) on B64 decode and 38.78 / 82.69 on 8×128 prefill. On the trainer T512 it used 106.11 / 410.08 in forward and 358.94 / 615.46 in the retained backward. All four are eager event spans on seeded activations, nine clean rounds each. The serving control is vLLM's explicit CUDA implementation. Inductor can compile the stock decomposed implementation as part of a larger region. The training control is the FLA 0.6.0 module with BF16 weights.

| Experiment, source commit | Stage and shape | Baseline IsoExec µs | Candidate µs | Matched native µs | Scope |
| --- | --- | ---: | ---: | ---: | --- |
| KDA prefill gate/beta fusion, `28bc9689` | H16, B8×T128 | 76.54 | 66.91 | 32.58 | CUPTI totals. The bounded gate stays FP32, sigmoid beta rounds to BF16 as declared, then the original chunk reduction proceeds. |
| Same | H8, B8×T128 | Pending | 55.65 | 22.98 | CUPTI totals. Both H16 and H8 agree exactly with the original scheduled outputs and cache states at nine independently checked prefix boundaries, including 63, 64 and 65. |
| KDA closing transpose and state pass, `e48c5a1e` | H16, B64 all close | 170.14 | 122.94 | 22.59 | CUPTI totals. Aligned 16-byte XOR permutation in shared memory and inlined accumulation reduce row/state to 43.58/75.23 µs. The stored global record layout stays identical. |
| Same | H16, B64 all start | 27.55 | 28.67 | 22.30 | CUPTI totals. The all-start case shows a 4.1% regression. |
| Same | H8, B64 all close | Pending | 67.04 | 12.22 | CUPTI totals. Validate a distribution of open positions before estimating production impact. |
| Same | H16, B64, one request per chunk residue | 48.55 | 44.90 | 22.37 | CUPTI totals. Exactly one lane closes. The baseline native run took 22.66 µs. Both IsoExec variants match all 131,072 scheduled output and 16,777,216 state elements. |
| Official KDA layer 0 with fused prefill gate, `6e4331d9` | Rank 0 H16, B8×T128 | 254.53 | 245.70 | Pending | CUPTI through FP32 O-projection subtree. At each boundary 27,281,664 record bytes and 165,888 convolution slots match. |
| Same | Rank 0 H8, B8×T128 | 192.77 | 187.04 | Pending | 13,640,832 record bytes and 82,944 convolution slots per boundary. Each geometry compares 8,388,608 FP32 output elements. Inter-rank O reduction is outside this cell. |
| Live length for sparse leaf, `05f5ef63` | H16 B64 C512, table capacity 2048 | 41.58 | 19.09 | 27.39 | CUDA graph. Uses the existing one-CTA kernel's device member length. Output and LSE match the scored schedule on three successive replay input sets. |
| Same | H8 B64 C512, table capacity 2048 | 41.50 | 19.07 | 25.71 | CUDA graph. Native receives matching per-row lengths. |

H16 KDA fused prefill checked 2,097,152 scheduled BF16 output elements and 18,874,368 FP32 state elements across varying chunk boundaries. H8 checked 1,048,576 and 9,437,184 respectively. Each comparison also checks unchanged physical record bytes against the explicit-gate path. The fused-prefill branch `perf/glm53-bf16-kda-gate-prefill` exposes engine opt-in `ISOEXEC_GLM53_KDA_PREFILL_GATE=1` after `4c85957b`. The leaf's optional length wiring is in `perf/glm53-bf16-short-selector` at `9c6d1094`. The layer-0 measurements above use the official BF16 weights, the scheduled rowwise projections, convolution, KDA recurrence and FP32 O-projection subtree. The earlier bounded member program has the official H8/H16 sparse-layer receipts above.

```bash
# Run from the prefill experiment checkout.
"$PY" scripts/bench_glm_flash_bf16_attention.py kda prefill --fused-gate --batch 8 --tokens 128 --heads 16 --profile
"$PY" scripts/bench_glm_flash_bf16_attention_kda_layer.py --checkpoint "$MODEL" --batch 8 --tokens 128 --heads 16 --profile
# The baseline and closing-state checkouts (at fa543fcb and 8708c1d6) accept the same command.
"$PY" scripts/bench_glm_flash_bf16_attention.py kda decode --heads 16 --batch 64 --mixed-positions --profile
# Run from the short-selector experiment checkout.
"$PY" scripts/bench_glm_flash_bf16_attention_short.py --checkpoint "$MODEL" --heads 16 --batch 64 --context 512 --live-lengths
"$PY" scripts/bench_glm_flash_sparse.py --kv bf16 --native --compare-live --decode --heads 16 --rows 64 --context 512 --table-context 2048
```

Each KDA candidate was profiled in a separate clean run from its original baseline. Capture-level throughput, checkpoint-derived KDA state after a trainer update and the distribution of production chunk positions require engine runs. The H16 live-length C1536 attempt had zero clean rounds. Trainer KDA and absorbed MLA VJPs and the corresponding H8 serving projection and convolution remain separate measurements.

## Existing packed KDA decode operands on the official checkpoint

The BF16 model can reuse the KDA engine's existing fused decode program. Commit `e4b3d502` packs Q/K/V, both low-rank input weights and beta into one input GEMM. The second projections for F and G share a batched GEMM. The recurrent decode row kernel computes the original bounded gate and beta. The packed views keep their addresses during weight refresh. The trainer with trainable weights continues to use its differentiable projections.

| BS64 decode, official layer 0, one request at each chunk position | Explicit graph µs | Packed graph µs | Explicit / packed CUPTI µs |
| --- | ---: | ---: | ---: |
| H16 (TP4 rank shape) | 134.41 | 88.38 | 145.05 / 94.75 |
| H8 (TP8 rank shape) | 114.94 | 67.05 | 124.80 / 70.98 |

These are nine clean alternating CUDA-graph rounds, eight steps per interval. One lane reaches a 64-token chunk boundary at each step. Timing restores the official weights after testing an update and its inverse. At matched recurrent positions both programs produced exactly the same FP32 O-projection subtree, KDA record bytes and convolution windows before and after each update. H16 compared 4,194,304 output elements, 3,152,547,840 record bytes and 19,169,280 conv elements. H8 compared the same output count, 1,576,273,920 record bytes and 9,584,640 conv elements. Inter-rank transport is outside the measured region. [Per-round times, kernel attribution and raw logs](glm53-flash-bf16-attention-native.jsonl)

```bash
# Use a checkout containing the packed serving operands and the official layer benchmark.
for h in 16 8; do
  "$PY" scripts/bench_glm_flash_bf16_attention_kda_serving.py --checkpoint "$MODEL" --heads "$h" --batch 64 --rounds 9 --profile
done
```

A separate H16 BS1 measurement used 74.07 µs explicit and 38.38 µs packed on graphs. The stored packed weights add 106.25 MiB per TP4 rank or 87.125 MiB per TP8 rank across all 34 full-model KDA layers. This is a tensor-size calculation from the replicated low-rank inputs, local beta and local F/G up-projections. The fused QKV rows replace the original concatenated QKV storage.

### KDA binding through the real vLLM scheduler

One B200 ran the released first four layers and a 64-request GSM8K wave with 32 generated tokens per request, using the same prompts, cold cache, prefill chunk limit and graph buckets. The explicit control on physical GPU 0 took 3.141 s; the packed implementation on physical GPU 1 took 2.444 s. These are one wave per arm on two B200s. Use the full-checkpoint four-GPU comparison for the rollout throughput claim.

Both implementations actually scheduled 64 concurrent requests, returned all 2048 tokens and matched every chosen-token FP32 logprob bit. SHA-256 over token IDs and int32 logprob bits was `fa7d2c65094ef2d5b11f15f40495859bc1afa75c631450a99e4b846cda8a6bc1`. In each arm the expected KDA decode binding ran 42 times, including 21 captures across all 1/2/4/8/16/32/64 row buckets. The independent trainer oracle checked the two synthetic nine-token sequences through cold, warm, reset and repeated generation. The two real scheduler processes and both oracle checks completed. [Per-arm command lines, output hashes, cache receipts and captured graph kernels](glm53-flash-bf16-attention-native.jsonl)

Use the four-layer release slice and GSM8K token file prepared in the scheduler section below. Point `EXPLICIT_TREE` at the packed change's parent (`c61827fd` in the original control), and `PACKED_TREE` at the revision containing the packed implementation and the updated scheduler test. Reuse the test script from the packed tree for both arms.

```bash
for mode in explicit fused; do
  tree="$EXPLICIT_TREE"
  if [ "$mode" = fused ]; then tree="$PACKED_TREE"; fi
  (cd "$tree" && PYTHONPATH="$tree:$CODE/SkyRL" "$PY" "$PACKED_TREE/scripts/bench_glm_flash_bf16_attention_scheduler.py" --expect causal --expect-kda "$mode" --checkpoint "$slice" --requests 64 --gsm-inputs "$inputs") > "$RUN_ROOT/selector/kda-$mode.log" 2>&1 || exit 1
done
```

### Stock vLLM full rank-local KDA layer

The matched stock control runs the installed vLLM `Glm5NextLinearAttention.forward`, its `_forward` attention core, real state gather/scatter, stock `dispatch_unquantized_gemm(auto)`, width-four convolution and the CUDA implementation of its gated RMSNorm. Native uses a single BF16 local O projection. IsoExec emits the FP32 root of the configured O-projection subtree. Both stop before inter-rank transport. The synthetic prefill metadata requests no intermediate prefix checkpoint export. Native dispatch selects FlashKDA prefill and fused recurrent decode. Both arms consume the same rank-local official layer-0 weights and initial packed sequence lengths. The rank-0 B64 decode has one lane at each of the 64 chunk positions.

| Rank-local control | Eager event median IsoExec / stock µs | CUPTI sum IsoExec / stock µs | Relative L2 of O / recurrent state |
| --- | ---: | ---: | ---: |
| H16 B64 decode from mixed chunk positions | 246.43 / 387.87 | 100.00 / 58.82 | 0.00501 / 0.00445 |
| H16 B8 × 128 prefill | 425.18 / 630.08 | 252.57 / 134.24 | 0.00626 / 0.00543 |
| H8 B64 decode from mixed chunk positions | 233.66 / 384.54 | 72.64 / 42.37 | 0.00497 / 0.00438 |
| H8 B8 × 128 prefill | 410.30 / 592.32 | 194.20 / 95.33 | 0.00615 / 0.00540 |

With both decode arms captured on the same B200, nine alternating rounds of eight full-layer replays measured **86.47 / 59.68 µs at H16 (1.45×)** and **66.45 / 34.02 µs at H8 (1.95×)**. H16 CUPTI in this graph experiment attributed 27.94 µs to the scheduled row update and 21.47 µs to the state pass; the stock fused recurrent kernel took 24.58 µs. H8 used 20.58 and 15.26 µs versus 15.17 µs. Both providers prime the 64 independent state slots at every chunk residue before capture.

The graph-independent eager intervals include launch gaps; CUPTI sums durations of dispatched GPU kernels for one warmed call. The GPU work ratios were 1.70× on decode and 1.88× on prefill. The final convolution window matched exactly across providers. Inductor region fusion, transport, model-level scheduling and trainer execution are outside this isolated control. [Raw intervals, binding names, numeric comparisons and per-kernel CUPTI breakdown](glm53-flash-bf16-attention-native.jsonl)

```bash
stock=scripts/bench_glm_flash_bf16_attention_kda_stock.py
"$PY" "$stock" --checkpoint "$MODEL" --heads 16 --phase decode --batch 64 --profile
"$PY" "$stock" --checkpoint "$MODEL" --heads 16 --phase prefill --batch 8 --tokens 128 --profile
for h in 16 8; do
  "$PY" "$stock" --checkpoint "$MODEL" --heads "$h" --phase decode --batch 64 --graph --profile
done
```

### Packed BF16 KDA prefill

The BF16 serving shard now reuses the input and gate projection weights packed for graph decode during mutable prefill. The same GEMM computes each independent output in the original ascending K order with the original BF16 boundaries. The independent differentiable training path continues to compute its own projections. No cache format or TP communication changes.

| Official layer-0 rank-local prefill, B8 × 128 | Explicit / packed µs | Packed / stock vLLM µs | Packed / stock |
| --- | ---: | ---: | ---: |
| TP4 geometry, H16 | 253.08 / 229.40 | 228.77 / 135.29 | 1.69× |
| TP8 geometry, H8 | 191.59 / 164.80 | 163.93 / 94.62 | 1.73× |

These are summed active CUDA kernel times from two independently paired, warmed CUPTI calls per geometry on the same physical GPU. The region uses real released BF16 layer-0 weights, including the local O projection, conv state and recurrent record, and stops before TP communication. Stock does not export intermediate prefix checkpoints in this control. At each geometry the explicit-versus-packed comparison checked 8,388,608 FP32 subtree outputs across chunk boundaries 3, 47, 63, 64, 65 and 128, plus the full prefill. At each boundary H16 checked 27,281,664 record bytes and 165,888 conv elements; H8 checked 13,640,832 and 82,944. The stock comparisons observed output/state relative L2 below 0.0063 and zero conv error. [Raw CUPTI breakdowns and layer correctness receipts](glm53-flash-bf16-attention-native.jsonl)

The real four-layer vLLM scheduler observed 354 prefill calls per arm, up to 256 query rows, with the same packed decode binding in both arms. The 64 × 32 GSM8K wave took 2.177 s with explicit prefill and 2.219 s with packed prefill on physical GPU 4. These single-wave timings do not establish a rollout speedup. Each arm matched the 2048-token/FP32-logprob hash and the cold, warm, reset and trainer comparisons. Prefill ran eager in this trace; the scheduler independently verified piecewise graph replay for decode. [Exact commands, graph and scheduler output](glm53-flash-bf16-attention-native.jsonl)

The combined staging revision `00ff7e2f` passed the same four-layer scheduler and independent trainer check with all three bindings enabled. It recorded 354 packed KDA prefill calls, 42 fused KDA decode calls (21 captures) and 67 sparse calls with live lengths (seven captures). The attention and model CPU suite passed 162 tests with two skips. The four-node release gate uses the full checkpoint and both providers. [Combined scheduler receipt](glm53-flash-bf16-attention-native.jsonl)

```bash
for h in 16 8; do
  "$PY" scripts/bench_glm_flash_bf16_attention_kda_packed_prefill.py --checkpoint "$MODEL" --heads "$h" --batch 8 --tokens 128 --rounds 9 --profile
  "$PY" scripts/bench_glm_flash_bf16_attention_kda_stock.py --checkpoint "$MODEL" --phase prefill --heads "$h" --batch 8 --tokens 128 --rounds 9 --profile
done
"$PY" scripts/bench_glm_flash_bf16_attention_scheduler.py --expect causal --expect-length live --expect-kda fused --expect-kda-prefill packed --checkpoint "$slice" --requests 64 --gsm-inputs "$inputs"
```

### Production 4096-token prefill and 128-request decode budgets

The official B200 rollout admits up to 4096 query tokens per scheduler step and 128 concurrent requests. On the staged combined attention implementation, one rank of official KDA layer 0 used the following times through its output projection. Prefill uses all 4096 queries across eight independent 512-token prompts. Decode uses two requests at each of the 64 chunk residues. Stock and IsoExec ran on the same card for each cell. [Round values and kernel profiles](glm53-flash-bf16-attention-native.jsonl)

| Real operation | TP4 geometry H16, IsoExec / stock µs | TP8 geometry H8, IsoExec / stock µs |
| --- | ---: | ---: |
| 4096-token prefill, CUPTI sum | 706.24 / 401.82 | 416.41 / 234.62 |
| 128-request decode, CUDA graph median | 121.67 / 84.61 | 87.33 / 53.31 |

The prefill conv windows matched exactly and both output and state relative L2 stayed below 0.0064. The nine-round decode timings include all the rank-local KDA work, including updates to the intermediate record. Neither timed region includes TP transport or other model layers.

```bash
for h in 16 8; do
  "$PY" scripts/bench_glm_flash_bf16_attention_kda_stock.py --checkpoint "$MODEL" --heads "$h" --phase prefill --batch 8 --tokens 512 --rounds 9 --profile
  "$PY" scripts/bench_glm_flash_bf16_attention_kda_stock.py --checkpoint "$MODEL" --heads "$h" --phase decode --batch 128 --graph --rounds 9 --profile
done
```

### Packed KDA prefill gates and pitched Q/K/V

The first prefill kernel now computes each FP32 bounded gate and each rounded BF16 beta from the packed projection. Its three independent tensor loads use the actual token pitches when channels are contiguous and 16-byte aligned. This removes the separate gate and beta launches and three copies of Q, K and V. Misaligned or channel-strided views take the dense-copy path. The anchored 64-row chunks, reduction order and stored state layout are the same as the explicit program.

| Rank-local layer 0 | Previously packed IsoExec / stock µs | Fused gate only / stock µs | Fused gate and Q/K/V pitch / stock µs |
| --- | ---: | ---: | ---: |
| H16, 8 × 128 prefill | 228.77 / 135.29 | 222.72 / 136.29 | 203.58 / 135.71 |
| H8, 8 × 128 prefill | 163.93 / 94.62 | 160.80 / 95.10 | 149.22 / 94.98 |
| H16, 8 × 512 prefill | 706.24 / 401.82 | — | 615.07 / 398.98 |
| H8, 8 × 512 prefill | 416.41 / 234.62 | — | 370.85 / 233.85 |

Each entry is the sum of active kernels for one warmed, uncontended CUPTI call per provider. The official weights, seed, prompt lengths, cache conventions and stock FlashKDA binding match across columns. Durations cover the local layer through the output projection. At 8 × 128 the official output subtree agreed bit for bit with explicit operands across chunk boundaries at H16 and H8. At every boundary the comparison included all 27,281,664 or 13,640,832 bytes of the recurrence record respectively, plus the convolution windows. Independent CUDA tests covered misaligned and separately pitched inputs, trainable output and state, and six gradient tensors. The combined staging commit `f591d8dd` passed all 24 engine GPU tests and 36 CPU tests. [Matched stock timings, conformance and per-kernel breakdowns](glm53-flash-bf16-attention-native.jsonl)

The same immutable staging checkout produced 2048 identical token IDs and selected FP32 logprob bit patterns across 64 GSM8K requests on the four-layer slice. The vLLM trace observed 354 packed KDA prefills, 42 fused KDA decodes including 21 captures, and 67 live-length sparse calls including seven captures. Warm-cache, cold-cache, reset and independent trainer oracles passed. Use the earlier packed-prefill and scheduler commands on this checkout. A full-checkpoint rollout and four-node training step cover the remaining deployment scopes.

### In-place varlen convolution and continuation flags

The prefill convolution reads the packed projection rows with their actual token pitch. The KDA plan and state kernel read the scheduler's continuation mask directly. A fresh request ignores the old contents of its physical slot. The kernel continues an existing request from its recorded position and writes its updated state to the destination slot.

| Layer-0 rank and prefill size | Pitched convolution / stock µs | Pitched convolution plus continuation mask / stock µs |
| --- | ---: | ---: |
| TP4 H16, 8 × 128 | 191.87 / 135.55 | 188.16 / 135.33 |
| TP8 H8, 8 × 128 | 141.86 / 95.32 | 137.22 / 95.01 |
| TP4 H16, 8 × 512 | 562.20 / 402.69 | 560.90 / 401.57 |
| TP8 H8, 8 × 512 | 343.90 / 234.91 | 342.65 / 235.36 |

Times sum active CUDA kernels through the local output projection on the official BF16 weights. Each column uses its own warmed, clean stock FlashKDA control. The two experiments independently passed the 64-request four-layer GSM8K scheduler, cold/warm/reset APC and trainer oracle with the same 2048-token and chosen FP32-logprob hash. The convolution tests compare pitched and contiguous BF16/FP32 activations and carried state with FP32 weights, including empty sequences and short halos. The slot tests compare mixed fresh, live and overwritten slots against the explicit sentinel representation. Use the official layer and scheduler commands above. [Raw profiles, commands and cache checks](glm53-flash-bf16-attention-native.jsonl)

### Reuse of the V4.1 output-projection tree in BF16 KDA

The official GLM output matrix maps 8192 channels to 4096. The fixed partition corresponds to eight 1024-channel leaves. On TP4 one rank computes two FP32 leaf roots and adds them in the declared order. On TP8 one rank publishes a single FP32 root. The KDA serving path can use the same SM100 TCGEN05 GEMM and on-chip FP32 tree already implemented for the V4.1 output projection. The original evaluator materializes each FP32 leaf and folds it in a second launch. The new evaluator keeps the same leaf chains and additions in the GEMM epilogue. Both stop before transport of the local root. [Shared implementation](../isoexec/ops/mm/deepgemm_sm100/segtree.py)

| Rows in one rank-local layer-0 projection | TP4 H16, original / on-chip µs | TP8 H8, original / on-chip µs |
| ---: | ---: | ---: |
| 64 | 10.37 / 8.38 | 10.37 / 6.40 |
| 128 | 10.50 / 8.45 | 10.37 / 6.45 |
| 1024 | 35.84 / 18.94 | 27.14 / 12.81 |
| 4096 | 121.86 / 55.81 | 95.23 / 31.25 |

Each cell is the median of nine clean CUDA-graph rounds using the actual BF16 layer-0 weights and seeded activations. For each geometry two inputs changed between graph replays, including large components and signed zeros. Every component agreed against the independent leaf-then-fold control. At 4096 rows each implementation checked 33,554,432 FP32 outputs. A single-round H16 two-row smoke measured 9.03 / 10.46 µs over one round. For one or two local leaves the serving path selects the on-chip evaluator at 64 or more rows. At four or eight leaves it selects it at 256 or more rows. The measured TP2 H32 original/on-chip crossover was 12.48/14.58 µs at 128 rows and 18.68/14.59 µs at 256. With the full TP1 H64 tree those values were 18.68/20.61 and 30.85/20.74 µs. [Raw rounds and per-implementation checks](glm53-flash-bf16-attention-native.jsonl)

Run from the IsoExec checkout on one allocated B200. Use the pinned environment, official BF16 checkpoint, first-four-layer slice and prepared GSM8K inputs in the scheduler commands below. The stock arm uses the same vLLM unquantized linear binding as the official KDA layer. It returns BF16 locally, while IsoExec publishes FP32 for the inter-rank reduction at TP4 and TP8. The comparison rounds the local IsoExec result to BF16 only for the cross-provider check.

```bash
for h in 16 8; do
  for m in 64 128 1024 4096; do
    "$PY" scripts/bench_glm_flash_bf16_attention_kda_roots.py --checkpoint "$BF16_MODEL" --heads "$h" --rows "$m" --rounds 9
  done
done
```


### Direct stock O GEMM on the released TP4 and TP8 weights

Each cell below times the original and on-chip IsoExec evaluators and vLLM's native GEMM within a single process in serving inference mode. The native binding is `default_unquantized_gemm`, which calls `torch.nn.functional.linear`. Both IsoExec arms return the prescribed rank-local FP32 subtree. Native returns BF16 and applies its own reduction schedule. For each implementation the benchmark captured the official layer-0 projection, replayed two changed activation images, updated and restored the checkpoint weights behind the captured address, then measured the CUDA graphs in rotating order. The measurements give microseconds for original IsoExec / on-chip IsoExec / native. [Raw graph intervals, FP32 tree and live weight-refresh checks](glm53-flash-bf16-attention-native.jsonl)

| Projected rows | TP4 H16 | TP8 H8 |
| ---: | ---: | ---: |
| 64 | 10.37 / 8.32 / 6.40 | 10.37 / 6.40 / 6.24 |
| 4096 | 122.88 / 56.32 / 48.13 | 94.72 / 31.24 / 27.14 |

With the full official layer-0 weight at 64 rows, the independent control computed all eight FP32 leaves. It verified all 524,288 rank-local FP32 outputs at TP2, 1,048,576 at TP4 and 2,097,152 at TP8. Reassembling ranks in logical order reproduced all 262,144 BF16 full-root outputs at each degree. The test negated a 128-column slice of the loaded O weight, refreshed the shard at the held CUDA-graph address, verified the changed image, restored the weight and checked all original bits again. vLLM's locally BF16 `default_unquantized_gemm` reached relative L2 errors 0.000288 and 0.000253 against the scheduled output with two independent changed inputs. Seven CUDA regression checks cover the dispatch thresholds, tree and training backward. [Raw controls](glm53-flash-bf16-attention-native.jsonl)

Using the shipping crossover in the full rank-local KDA layer under `torch.no_grad()`, eight 512-token prefills gave the following sums of active CUDA kernel durations. This harness disabled gradients. The vendored GEMM additionally enables early weight reads under the production engine’s `torch.inference_mode()`. The baseline and candidate used identical actual layer-0 weights and seeded inputs. Each paired stock run called vLLM's real FlashKDA backend and CUDA RMSNorm. H16 ran on physical GPU 5 for both variants and H8 on GPU 3. All four CUPTI comparisons were uncontended. Each arm ends at the local O projection, with the IsoExec root in FP32 and the stock local output in BF16. [Layer profiles and checks](glm53-flash-bf16-attention-native.jsonl)

| Local rank | Original IsoExec / paired stock µs | On-chip IsoExec / paired stock µs | On-chip IsoExec / stock |
| --- | ---: | ---: | ---: |
| TP4 H16 | 558.30 / 402.75 | 484.96 / 404.26 | 1.200× |
| TP8 H8 | 342.24 / 234.78 | 269.95 / 234.50 | 1.151× |

The O change reduced whole rank-local kernel time by 13.1% at H16 and 21.1% at H8. At H16, chunk-local KDA math, the packed input projection, O projection and carry-state kernel took 151.07, 140.19, 56.54 and 53.28 µs. At H8 they took 84.13, 79.26, 29.28 and 27.07 µs. The candidate's output and carry-state relative L2 errors against native were 0.00630 and 0.00551 at H16, and 0.00613 and 0.00549 at H8. The stock convolution-state relative L2 error was zero at both geometries. Cross-rank reduction, model rollout and training-step latency are outside this measured region. [CUPTI kernel breakdown and exact commands](glm53-flash-bf16-attention-native.jsonl)

### Official KDA layer under serving inference mode

The live engine uses PyTorch inference mode, which enables early reads of stable weights in the vendored DeepGEMM PDL path. This rerun explicitly enables the same mode for both IsoExec and stock vLLM. Each arm uses the released rank-local layer-0 weights, BF16 packed inputs and the original or on-chip O evaluation. Each cell pairs stock and IsoExec on the same physical B200. A prefill measures the sum of active CUDA kernel times in one uncontended warmed CUPTI call per arm. A decode measures the median of uncontended matched CUDA Graph intervals across all 64 chunk positions, with two requests per position. The FP32 IsoExec rank-local result and BF16 stock result stop before TP transport. [Per-provider breakdowns, occupancy masks, rows and raw commands](glm53-flash-bf16-attention-native.jsonl)

| Local shape | Original IsoExec / paired stock µs | On-chip IsoExec / paired stock µs | On-chip / stock |
| --- | ---: | ---: | ---: |
| TP4 H16, B8 × 512-token prefill | 560.70 / 404.64 | 487.52 / 405.15 | 1.203× |
| TP8 H8, B8 × 512-token prefill | 343.14 / 235.33 | 271.55 / 235.23 | 1.154× |
| TP4 H16, B128 decode | 122.09 / 85.41 | 117.42 / 84.93 | 1.383× |
| TP8 H8, B128 decode | 87.63 / 53.36 | 84.57 / 53.29 | 1.587× |

In the TP4 B128 decode, all nine matched graph intervals were uncontended. The separately profiled on-chip layer spent 41.25 µs in the recurrent row, 33.44 µs in state-record update, 24.96 µs in grouped input contractions and 14.62 µs in convolution. Stock spent 46.69 µs in its fused recurrent kernel. The full summed device times were 125.82 and 83.58 µs. Relative L2 against stock was 0.00491 for decode output and 0.00440 for reconstructed state, with equal convolution values. [Inference-mode source, per-kernel timings and all nine graph intervals](glm53-flash-bf16-attention-native.jsonl)

For numerical agreement against stock vLLM in inference mode, the on-chip prefill's output/state relative L2 errors were 0.00630/0.00551 at H16 and 0.00613/0.00549 at H8. The convolution-state relative L2 error was zero in both cases. For exact policy agreement within IsoExec, the official-weight O tests compare every output bit to independently materialized ascending FP32 leaves followed by the declared adjacent-pair tree. Each 4096-row cell checked 33,554,432 FP32 outputs across two activation images. Full-weight reassembly separately validated the final BF16 outputs from all TP2/4/8 rank subtrees. [Native numerical and independent scheduled-tree receipts](glm53-flash-bf16-attention-native.jsonl)

The four-layer official BF16 scheduler test at TP1 ran 64 unique GSM8K prompts and generated 2048 tokens. The combined hash of generated IDs and FP32 chosen logprobs was `fa7d2c65094ef2d5b11f15f40495859bc1afa75c631450a99e4b846cda8a6bc1`. Of 399 KDA O projections, exactly 12 had 256 rows and used the eight-leaf on-chip path. The other 387 used the original evaluator, including all 21 captures. The trace also records 354 packed KDA prefill calls, 42 fused decode calls, real piecewise replay, cold/warm/reset prefix cache and agreement with the independent teacher-forced trainer. [Scheduler receipt](glm53-flash-bf16-attention-native.jsonl)

```bash
"$PY" scripts/bench_glm_flash_bf16_attention_kda_roots.py --checkpoint "$BF16_MODEL" --heads 64 --rows 64 --rounds 3 --verify-tp-reassembly
for h in 16 8; do
  "$PY" scripts/bench_glm_flash_bf16_attention_kda_stock.py --checkpoint "$BF16_MODEL" --heads "$h" --phase prefill --batch 8 --tokens 512 --rounds 9 --profile
  "$PY" scripts/bench_glm_flash_bf16_attention_kda_stock.py --checkpoint "$BF16_MODEL" --heads "$h" --phase decode --batch 128 --rounds 9 --profile --graph
done
"$PY" scripts/bench_glm_flash_bf16_attention_scheduler.py --checkpoint "$slice" --gsm-inputs "$inputs" --requests 64 --expect causal --expect-length live --expect-kda fused --expect-kda-prefill packed --expect-kda-roots
```

Starting from the 128 unique GSM8K prompts in the at-scale concurrency check, the original and shipping branches each generated 4096 tokens. Both reached 128 simultaneous requests. The input cache was cold and each GSM wave used a 1024-token batching budget, with separate 1091-token priming to force chunked prefill across a scheduler step. With the shipping threshold, 75 of 339 O calls selected on-chip evaluation at 256–1024 rows. All 24 captured projections were below the TP1 crossover. Cold, warmed prefix reuse, prefix reset and the trainer oracle passed in both arms. Both produced the same combined token and FP32-logprob hash `99efe8f3c26c7fbfc2349518467d231c11fb88dabdb639b9351f76a0c91b485c`. These single-wave diagnostic processes also ran different root counters; their raw elapsed times (3.103 seconds on GPU 3 and 0.595 seconds on GPU 4) should be read as functional test diagnostics. [Both scheduler receipts](glm53-flash-bf16-attention-native.jsonl)

The public SkyRL GSM8K preparation used dataset revision `740312add88f781978c0658806c59bc2815b9866`. The resulting train parquet SHA-256 was `5d9cf2a5d7af534851296c6a480fd2e2bb48c5fbe2481a147f656baf34132c80`. The frozen first 128 unique prompts spanned 51–190 tokens and had input SHA-256 `67f79d8f9ec5ceb9cb665f39d815acf278970afd55a1fb268bef5496e6d79407`. The default 100-prompt artifact retains SHA-256 `616e23ae58e65221691d648e6fc38ae6c066fb2dfd17603beb18dff87725a275`. [Dataset preparation and runtime setup](glm53-flash-bf16-four-node.md)

```bash
"$PY" examples/bench_glm53_bf16_rollout.py prepare --checkpoint "$BF16_MODEL" --parquet "$DATA_DIR/train.parquet" --output "$RUN_ROOT/gsm128.json" --count 128
"$PY" scripts/bench_glm_flash_bf16_attention_scheduler.py --checkpoint "$slice" --gsm-inputs "$RUN_ROOT/gsm128.json" --requests 128 --max-batched-tokens 1024 --expect causal --expect-length live --expect-kda fused --expect-kda-prefill packed --expect-kda-roots
```

### Equal-instrumentation GSM8K O projection comparison

The four-layer official BF16 checkpoint ran 128 unique public GSM8K prompts per wave with the prefix cache reset, 1024 query tokens per step and 32 generated tokens per request. A single warmed TP1 vLLM engine, a single physical B200 and one common dispatch hook served both evaluators. The reference was the exact preceding KDA O function loaded from its verified checkout. Timed regions cover request submission, generation and collection of the 4096 tokens and selected FP32 logprobs. Two initial waves warmed the providers. Eight measured waves followed in AB/BA order. Each wave checked the same output hash, admitted per-request token counts, qualifying O launch sizes and zero cached GSM prompt tokens. Each measured interval checked the GPU process list before and after generation. [Wave times, launch schedule, output and source hashes](glm53-flash-bf16-attention-native.jsonl)

| Source and B200 | Old / new median ms | Old / new mean ms | Median new / old | Four adjacent new / old ratios |
| --- | ---: | ---: | ---: | --- |
| O release, GPU 5 | 486.10 / 491.29 | 483.92 / 489.61 | 1.011× | 1.026×, 0.970×, 1.043×, 1.010× |
| Combined release with persistent BF16 MoE, GPU 0 | 480.72 / 483.76 | 480.78 / 484.31 | 1.006× | 1.003×, 1.004×, 0.986×, 1.036× |

The combined release `530ec8b3` ran an independent untimed B128 qualification wave before the matched comparison. Its 4,096 generated tokens and selected FP32 logprobs had SHA-256 `99efe8f3c26c7fbfc2349518467d231c11fb88dabdb639b9351f76a0c91b485c`. The wave called the on-chip O projection 60 times and the persistent BF16 MoE 12 times. Across the instrumented engine checks, the O rule selected 75 of 339 calls with 0 qualifying graph captures, and the persistent MoE ran 57 times including 8 captures, up to 1024 rows. Both timing arms then disabled those qualification hooks. Engine output also matched the independent trainer in the cold, cached and reset APC checks. [Runtime source, worker, geometry and provider call receipts](glm53-flash-bf16-attention-native.jsonl)

In the O-release test, all ten waves used 60 qualifying O projections and had scheduler/launch-shape hash `59dae8e42d1b5d79d79d1bbfef41026eae3bff24a2b80aafb5d506b7ccab171f`. The large slowdown seen in an unmatched single wave did not recur. This diagnostic measures the change of O implementation in the four-layer IsoExec engine. The full-checkpoint stock-vs-IsoExec rollout and SkyRL training steps measure their own workloads.

```bash
git worktree add --detach "$RUN_ROOT/kda-o-control" 4c60e075
"$PY" scripts/bench_glm_flash_bf16_attention_scheduler.py --checkpoint "$slice" --gsm-inputs "$RUN_ROOT/gsm128.json" --requests 128 --max-batched-tokens 1024 --expect causal --gsm-waves 10 --ablate-kda-root --o-control-tree "$RUN_ROOT/kda-o-control"
```

For the combined run, `PYTHONPATH` selected the frozen runtime and the script loaded the separate qualification harness. `gsm128.json` contains the same 128 tokenized prompts whose SHA-256 is recorded in the receipt.

```bash
git worktree add --detach "$RUN_ROOT/combined-runtime" 530ec8b3f19c64798650ea76ff7bb007150bf468
git worktree add --detach "$RUN_ROOT/combined-harness" 465278730ac2f4f9286032a252558834a1f4836e
cd "$RUN_ROOT/combined-runtime"
PYTHONPATH="$PWD:$PYTHONPATH" "$PY" "$RUN_ROOT/combined-harness/scripts/bench_glm_flash_bf16_attention_scheduler.py" --checkpoint "$slice" --gsm-inputs "$RUN_ROOT/gsm128.json" --requests 128 --max-batched-tokens 1024 --expect causal --gsm-waves 10 --ablate-kda-root --o-control-tree "$RUN_ROOT/kda-o-control" --expect-persistent-moe --expect-kda-roots --expect-length live --expect-kda fused --expect-kda-prefill packed
```

### Recurrent decode state scheduling on arbitrary batches

The reference uses the frozen CUDA sources of `530ec8b3`. It runs a per-head row kernel followed by a persistent, double-buffered state kernel with four independent 32-value slices. The CTA-local experiment `79275270` evaluates the exact same four slices in sequence on the producer CTA. Both read and publish the same cache ABI, including the BF16 high rail and the low and carry planes representing the complete FP32 state. [`decode_rec.cu`](../isoexec/ops/kda/glm_sm100/csrc/decode_rec.cu)

The KDA O dispatch checks the actual row count and the segment GEMM operands. Its crossover is 1 row for one leaf, 32 for two and 256 for four or eight (one and two leaves moved from 64 rows after the B200 measurements in the decode-row section below). Segment GEMM requires a positive multiple of 16 output columns and an integral number of 64-wide K blocks in each leaf. The other rows use the same tree over separately materialized leaves. A CPU test exercised the production branch for every M from 1 through 385, across four leaf counts and three N/K geometries (4,620 decisions). The decoder maps the actual request and head indices and reads each position and slot mask at replay time. The generic kernel accepts arbitrary batches within its documented CUDA grid limits. [Production dispatch and operand checks](../isoexec/ops/kda/glm_sm100/engine.py)

On one B200 the minimal one-head close/reopen test and the H16 and H8 cases checked each token, the whole record after every step, and the final FP32 state against whole-sequence training. Independent capacities of 23, 79 and 167 exercised randomly pausing and re-admitting requests, nonzero FP32 initial states, a nonzero sentinel for the protected null block, negative and zero padding slots, and changing cache positions within captured graphs. Each inactive slot's bytes stayed identical through its pause. [Gated commands, source hashes and results](glm53-flash-bf16-attention-native.jsonl)

Each timing uses official layer-0 weights and stops after the local output projection, before TP communication. The first three numbers are median layer graph times from nine uncontended alternating timing intervals per provider, with eight replays per interval. Each alternative matched the released IsoExec output and cache bytes. The last column reports relative L2 from the IsoExec FP32 local output and reconstructed state to stock vLLM. The separate CUPTI run reports the original row + state, candidate recurrent kernel and stock fused recurrent kernel. For either two-pass implementation the recurrent entry also gives the candidate row and state separately. [Raw timings, every context length, frozen-source hashes and CUPTI](glm53-flash-bf16-attention-native.jsonl)

| Candidate | Local geometry | Initial context lengths | Released / candidate / stock, µs | Candidate / released | Candidate / stock | Released row + state / candidate / stock recurrent, µs | Stock output / state relative L2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| CTA-local | TP4 H16, B128 | two requests per residue | 120.59 / 139.90 / 85.99 | 1.160× | 1.627× | 41.66 + 33.25 / 96.54 / 48.83 | 0.00491 / 0.00440 |
| CTA-local | TP4 H16, B79 | seed 8191, 4–191 | 90.75 / 101.58 / 70.43 | 1.119× | 1.442× | 29.92 + 21.89 / 79.97 / 30.21 | 0.00513 / 0.00481 |
| CTA-local | TP8 H8, B128 | two requests per residue | 85.79 / 103.24 / 52.95 | 1.203× | 1.950× | 27.55 + 21.70 / 72.16 / 25.22 | 0.00484 / 0.00437 |
| request-first | TP4 H16, B23 | seed 4811, 3–15 | 51.75 / 52.60 / 39.28 | 1.016× | 1.339× | 10.82 + 8.06 / 11.49 + 7.81 / 11.26 | 0.00481 / 0.00393 |
| request-first | TP4 H16, B79 | seed 8191, 4–191 | 89.67 / 93.84 / 67.97 | 1.047× | 1.381× | 23.71 + 23.52 / 29.70 + 24.32 / 29.18 | 0.00513 / 0.00481 |
| request-first | TP8 H8, B167 | seed 9301, 514–1017 | 92.92 / 97.33 / 65.32 | 1.047× | 1.490× | 25.54 + 23.78 / 30.94 + 25.47 / 32.51 | 0.00509 / 0.00513 |
| direct state | TP4 H16, B128 | two requests per residue | 119.10 / 117.66 / 84.23 | 0.988× | 1.397× | 41.57 + 32.67 / 47.17 + 36.99 / 47.10 | 0.00491 / 0.00440 |
| direct state | TP4 H16, B79 | seed 8191, 4–191 | 89.69 / 89.12 / 67.53 | 0.994× | 1.320× | 29.28 + 23.26 / 34.62 + 28.38 / 30.18 | 0.00513 / 0.00481 |
| direct state | TP8 H8, B128 | two requests per residue | 84.01 / 83.63 / 52.82 | 0.995× | 1.583× | 30.98 + 21.34 / 32.51 + 25.50 / 25.28 | 0.00484 / 0.00437 |
| direct state | TP8 H8, B167 | seed 9301, 1–191 | 90.34 / 90.82 / 64.44 | 1.005× | 1.409× | 33.70 + 28.86 / 35.55 + 30.27 / 32.16 | 0.00488 / 0.00476 |

The paired CUPTI breakdown below isolates the released recurrent and projection stages against native. Projection sums the three sets of KDA projection weights, including the output projection, across all underlying GEMM launches. The convolution and gated normalization are excluded from both columns. Units are microseconds.

| Geometry | Released row + state / stock recurrent | Released / stock projections |
| --- | ---: | ---: |
| H16, B128 | 74.24 / 47.10 | 28.70 / 27.14 |
| H16, B79 | 52.54 / 30.18 | 27.78 / 28.54 |
| H8, B128 | 52.32 / 25.28 | 24.51 / 22.59 |
| H8, B167 | 62.56 / 32.16 | 25.22 / 24.45 |

The request-first experiment keeps the released two-pass algorithm, its four value slices and its two-stage persistent pipeline. The single change is the order of independent requests and heads assigned to CUDA blocks. Each provider and round first sweeps a distinct buffer four times the reported L2 capacity using an untimed read/modify/write, then times one replay. It next times eight consecutive replays. These are hardware-cache conditions with live KDA record state. The benchmark checks cache and output bytes outside the timing interval. The table gives frozen / request-first / stock median graph times in microseconds.

| Geometry | Initial lengths | First after L2 sweep | Request-first / frozen | Eight successive replays | Request-first / frozen |
| --- | --- | ---: | ---: | ---: | ---: |
| H16, B23 | 3–15 | 63.49 / 63.49 / 49.15 | 1.000× | 51.75 / 52.60 / 39.28 | 1.016× |
| H16, B79 | 4–191 | 100.35 / 104.48 / 71.68 | 1.041× | 89.67 / 93.84 / 67.97 | 1.047× |
| H8, B167 | 514–1017 | 102.40 / 104.45 / 69.63 | 1.020× | 92.92 / 97.33 / 65.32 | 1.047× |

All three request-first runs passed their whole-layer output and cache byte comparisons and all nine intervals were uncontended. The first replay was tied at B23 and slower at B79/B167. Consecutive replays were between 1.6% and 4.7% slower than the frozen two-pass implementation. The direct-state provider changed the full-layer medians by −1.2% to +0.5% across the four cases, while its state-kernel samples were slower in every pair. The deployment keeps the original persistent scheduling.

The striped runtime and benchmark are `9094ee54`. Build one clean worktree for that candidate and pass the frozen control worktree to the script. Each provider receives the same official checkpoint weights, generated input values, context lengths and changing record positions. `$GLM_BF16` can point to official weights for the first four layers or the full released checkpoint. The timed KDA module uses layer 0.

```bash
git worktree add --detach "$RUN_ROOT/kda-reference" 530ec8b3f19c64798650ea76ff7bb007150bf468
git worktree add --detach "$RUN_ROOT/kda-request-first" 9094ee54
cd "$RUN_ROOT/kda-request-first"
while read -r heads batch seed lo hi; do
  "$PY" scripts/bench_glm_flash_bf16_attention_kda_stock.py --checkpoint "$GLM_BF16" --phase decode --heads "$heads" --batch "$batch" --graph --profile --rounds 9 --compare-decode-provider --state-provider striped_state --control-tree "$RUN_ROOT/kda-reference" --decode-history-seed "$seed" --decode-history-range "$lo" "$hi" --measure-cold-replay
done <<'SHAPES'
16 23 4811 1 15
16 79 8191 1 191
8 167 9301 512 1023
SHAPES
```

At H16/B128 the CTA-local path spends more time in its recurrent kernel than the two released kernels together. These measurements keep the two-pass implementation as the default. B79 with history seed 8191 and B167 with history seed 9301 were reserved as holdouts before timing.

### Decode row and state kernels at production batch: early loads, L2 prefetch, two-round-trip closes

At 128 requests the decode step is limited by chains of dependent global reads, not by bandwidth. A globaltimer
trace of a decode CTA at H8/B128 spent most of its time on such chains. It first waited for the position, then for
the token row and its convolution window, then for the record rows that the position selects. A per-CTA trace of
the row kernel shows the chunk-closing heads finishing last. Their CTAs took 16 to 18 µs against a median of 8 to
11 µs, because of the closing transpose and the heavier b = 3 triangular work. The changes below hide or shorten
these chains. None of them changes a value, a chain, a cast or a record byte.

* The row kernel loads everything that does not depend on the position before it waits for the position: the token
  row, the convolution window, and the gate and beta inputs. The record rows selected by the position are issued as
  soon as it arrives, and the convolution and gate arithmetic runs while they are in flight.
* Once the row's own first copies have landed, the row prefetches into L2 (no shared memory) the record rows that
  the step reads later: the state pass's d and v rows below j and the kg rows of the w chain. At a chunk close it
  also prefetches the k^ and G rows of the closing transpose and the low and carry planes of the fold. Prefetching
  the 32 KB S^ rail too cost 3.4 µs of row time at H16/B128 (2,048 heads), so S^ is not prefetched.
* In the closing transpose, each thread loads G_63's words once and keeps four rows' k^ and G loads in flight. That
  takes two dependent round trips instead of four.
* The state pass's closing fold issues the joins of one k-tile's four column tiles together instead of one tile at a
  time, so each slice needs two round trips instead of eight. The kernel stays at 80 registers with no spills.
* The one-leaf O projection (TP8) returns the FP32 leaf of the batched GEMM directly. A one-leaf tree's root is its
  leaf, so `leaf_tree` was only a copy launch.

| Rank-local KDA layer, decode, CUDA graph, 9 rounds | 68c691c1, IsoExec / stock µs | This change, IsoExec / stock µs |
| --- | ---: | ---: |
| TP8 H8, B128 | 72.9 / 53.5 (1.36×) | 68.9 / 53.0 (1.30×) |
| TP8 H8, B32 | 46.0 / 29.8 (1.55×) | 42.2 / 31.7 (1.33×) |
| TP4 H16, B128 | 98.3 / 84.5 (1.16×) | 97.0 / 84.3 (1.15×) |
| TP4 H16, B32 | 59.0 / 42.6 (1.39×) | 57.6 / 42.4 (1.36×) |

Each row was measured on one quiet B200 (card 3 for H16/B128, cards 4 and 5 otherwise) with the stock benchmark's
mixed chunk residues. At H8/B128 the row kernel fell from 25.4 to 22.7 µs and the state pass from 22.1 to 21.0 µs.
Outputs and every record and window byte match bdd0ee1f's CUDA in the source oracle (smoke, tp4, tp8, rolling79),
and the KDA GPU tests pass.

The on-chip leaf-tree O (DeepGEMM with the leaf epilogue) also serves one-leaf calls at every row count and two-leaf calls
from 32 rows. In isolated graph replays it took 4.2 to 4.7 µs against 5.2 to 5.8 µs for the batched leaf GEMM with
one leaf at 1, 8, 32 and 128 rows. With two leaves at 32 rows it took 5.8 against 7.4 µs. With two leaves it tied at
8 rows and was slower at 1 row, so the two-leaf threshold stays at 32. Both forms evaluate the same leaf chains and the
same adjacent FP32 tree, and their outputs were bitwise equal at every measured row count. Whole-layer effect, IsoExec /
stock µs: H8/B32 42.1 → 41.0, H8/B8 34.2 → 33.2, H8/B1 33.0 → 31.5, H16/B32 58.7 → 53.5. The prebuilt sweep's
seg_leaf rows follow `o_onchip_min_rows`.

Two further designs were measured and not adopted. Both were bitwise identical to this one.

* A one-launch step ran the row, the four state slices and the gated norm of a (sequence, head) in one CTA. A
  closing head's FP32 fold then made its CTA a 50 to 65 µs straggler, because the split state pass spreads that fold
  over four CTAs. Even without the fold, the longer per-CTA chain at five CTAs per SM lost to the split pass at B128
  and only tied it at B32. The CTA-local experiment above reached the same result.
* A seven-CTA row layout (28.4 KB, 72 registers) ran all 1,024 H8/B128 rows in one wave instead of two. Its row
  kernel took 24.5 µs against 26.1 µs. The closing heads still decide when the kernel ends, so the gain did not
  justify a second layout.

### Recurrent decode hardware counters

The paired CUPTI measurements above place the released row and state kernels 22.36 µs above the stock fused recurrent kernel at H16/B79 and 30.40 µs above it at H8/B167. At H16/B79 the four projections together were 0.76 µs faster than stock. A separate Nsight Compute run isolated one decode step after the same 79 initial histories (seed 8191, lengths 4–191) on the same B200. The table reports physical counters for the released two-pass recurrence and vLLM's Triton recurrence. [Metric names, units, input lengths, exact commands and report hashes](glm53-flash-bf16-attention-native.jsonl)

| Counter at H16/B79, mixed positions | IsoExec row | IsoExec state | Stock recurrence |
| --- | ---: | ---: | ---: |
| DRAM read / written, MiB | 32.45 / 18.74 | 58.04 / 32.90 | 51.24 / 44.34 |
| Warp instructions, millions | 7.70 | 10.84 | 16.00 |
| Tensor-pipe warp instructions | 112,384 | 450,048 | 0 |
| Active / eligible warps per active SMSP cycle | 3.96 / 0.49 | 4.98 / 0.84 | 4.30 / 1.08 |
| Active warps, % theoretical maximum | 24.72 | 31.07 | 26.52 |
| Barrier / fixed-latency dependency stalls per issue-active | 2.24 / 1.87 | 1.54 / 2.02 | 0.01 / 0.96 |
| Self duration under kernel replay, µs | 37.088 | 31.168 | 31.456 |

The two policy kernels read 39.26 MiB more and wrote 7.30 MiB more at DRAM than stock. Their L2 counters reported 113.73 MiB more reads and 95.57 MiB fewer writes (32 B sectors). The direction at each interface depends on cache residency and writeback. In this profile, scaling stock time by the 1.487× DRAM-byte ratio at constant effective bandwidth predicts 46.8 µs, compared with 68.26 µs measured for the two kernels. Equal effective bandwidth alone fails to explain that profile. The state kernel had higher active occupancy than stock and fewer eligible warps. The extra block barriers, dependencies and operations are measurable. These overlapping counters do not partition application time into additive penalties.

The schedules perform different computations. Stock reads FP32 state, applies the per-channel gate, updates it by a rank-one product, emits the query contraction and stores the state. The released row builds decayed keys within its 16-row block, computes KK/KQ and solves the current triangular row. Its state pass reads the boundary high rail, computes output from the open chunk and merges the FP32 state at a close. At H16/B79 the mixed histories have three closing requests. The row-to-state handoff produces 772 bytes per head, 0.93 MiB total, and four value slices can read 3.72 MiB in total. The state high rail accounts for 39.50 MiB of logical reads. The selected D/V prefix rows account for another 20.03 MiB and the low/carry planes for 1.59 MiB on those three closes. Native's FP32 state at this geometry has a 79.00 MiB logical read and write each. Source-level operand bytes and DRAM transaction bytes count different events. [Released CUDA recurrence](../isoexec/ops/kda/glm_sm100/csrc/decode_rec.cu) · [Numerical program](../isoexec/ops/kda/glm_sm100/README.md)

Two additional runs changed only the initial lengths. All 79 requests had 65 preceding tokens (open row 1 after a completed chunk), or all had 127 (row 63 closes a chunk). They used the same GPU, official weights, activation seed and counter settings. Each provider received the same tensor values within each run. The mixed set above has three closing requests. All three physical reports have separate hashes. [Counterfactual kernel counters](glm53-flash-bf16-attention-native.jsonl)

| Previous tokens | DRAM read + write, IsoExec / stock, MiB | Executed warp instructions, IsoExec / stock, millions | IsoExec row / state / stock, profiled µs |
| --- | ---: | ---: | ---: |
| All 65 | 67.56 / 94.50 | 13.054 / 15.997 | 15.264 / 18.880 / 30.816 |
| Mixed 4–191 | 142.13 / 95.57 | 18.545 / 15.997 | 37.088 / 31.168 / 31.456 |
| All 127 | 385.63 / 102.96 | 63.091 / 15.997 | 83.488 / 121.440 / 31.424 |

The closing step raised scheduled DRAM traffic 5.71× and executed warp instructions 4.83× relative to the open step. Stock executed exactly 15,997,184 warp instructions at all three geometries. The scheduled state kernel held 35.09% and 35.04% active occupancy in the open and close runs, while its eligible warps per active SMSP cycle fell from 1.20 to 0.78. Stock's duration changed by 0.61 µs between the two uniform cases. For these controls, the longer within-chunk chains and the FP32 boundary-state fold predict the increase in both instruction work and memory traffic. The paired profiles do not isolate the individual contributions of diagonal-block arithmetic and the final state fold. The mixed-length CUPTI excess remains the relevant steady-batch result.

Each NCU kernel ran through twelve metric passes with uncontrolled cache and clocks. The execution times above belong to that profiler configuration. Use the alternating CUDA-event layer controls and independent CUPTI samples above for application timing. To reproduce on a single allocated B200 with Nsight Compute permissions, use the same official first-layer weights and runtime combination as the layer control.

~~~bash
git worktree add --detach "$RUN_ROOT/kda-counter-harness" ac3255c26091f910a60f6a73a733db8ef3cc4e10
cd "$RUN_ROOT/kda-reference"
export PYTHONPATH="$PWD" PYTHON="$PY"
harness="$RUN_ROOT/kda-counter-harness/scripts/bench_glm_flash_bf16_attention_counters.sh"
bash "$harness" "$RUN_ROOT/mixed" "$GLM_BF16" 1 191
bash "$harness" "$RUN_ROOT/open" "$GLM_BF16" 65 65
bash "$harness" "$RUN_ROOT/close" "$GLM_BF16" 127 127
ncu --import "$RUN_ROOT/mixed.ncu-repz" --page raw --csv --print-units base
~~~

Use the report suffix emitted by the installed profiler (the recorded CUDA 13.2 environment produced .ncu-repz files).

### Closing-row transpose and live triangular-solve operands

For a closing chunk, the row kernel computes kd in the exact scheduled BF16 image and transposes it into the existing record before the state kernel consumes it. The original shared layout made all 32 lanes read different addresses in one bank during publication. Offsetting each pair of temporary rows by one additional 32-bit word maps those lanes to 32 distinct banks. The temporary image extends by 124 bytes into row scratch whose last reader has finished. Every arithmetic instruction using k and G, all 8192 published BF16 halves per head, and the global record layout are preserved. The host address enumeration covers 16-, 32-, 48- and 64-row chunk schedules. [Closing-row CUDA implementation](../isoexec/ops/kda/glm_sm100/csrc/decode_rec.cu) · [Frozen-source and gate results](glm53-flash-bf16-attention-native.jsonl)

A separately compiled experimental row loads only the X, P and beta words read by the current triangular solve and skips whole warps with no live diagonal row. At H16/B79 with the mixed histories, the three record sections request 3,915,520 bytes instead of 7,999,232 at source level. The required cross-block FP32 P reduction, diagonal FMA and eight-lane reduction, BF16 handoff, and every record write are shared with the frozen implementation. At the open row this reduced full-layer time by 2.04 µs. Both mixed full-layer medians were tied with the control. The code stays on an experimental branch. [Complete raw controls](glm53-flash-bf16-attention-native.jsonl)

Both candidates ran a one-head close/reopen and frozen-versus-candidate GPU tests at H16 and H8 across 66 decoded tokens. The tests also cover rolling capacities of 79 and 167. On every step they check the engine output against a single whole-sequence trainer forward, compare the full record to the independently built frozen kernel byte for byte, and verify untouched null/paused records. Final reconstructed FP32 states match the trainer. For the fixed-position measurements below, the harness restores a snapshot of every provider's post-prefill caches and sweeps four L2 capacities **before** the timing event. The measured graph replays one complete local layer, including the local O, before TP communication. Every cell has nine uncontended rounds. Each entry lists frozen / candidate / stock in microseconds.

| Local geometry and original history | Closing transpose | Live solve operands |
| --- | ---: | ---: |
| H16/B79, all 65, open row 1 | 77.86 / 77.86 / 71.68 | 77.82 / 75.78 / 71.65 |
| H16/B79, seed 8191, 4–191 | 108.54 / 102.40 / 71.65 | 108.58 / 108.58 / 71.65 |
| H16/B79, all 127, closing row 63 | 239.62 / 204.77 / 71.68 | 239.62 / 239.62 / 71.65 |
| H8/B167, seed 9301, 514–1017 | 98.30 / 94.18 / 69.60 | 98.30 / 98.30 / 69.63 |

Under Nsight Compute the row's shared-load bank-conflict counter fell from 10,464,605 to 474,578 at all-close H16/B79. Shared-store conflicts rose from 50,317 to 589,277. Same-input profiled row time fell from 82.400 to 45.216 µs. Independently, CUPTI measured row 80.99 → 44.54 µs, while the two state samples were 113.82 and 113.89 µs. The shared-bank change directly explains the measured location of the improvement. [Full NCU counters, units and binary fingerprints](glm53-flash-bf16-attention-native.jsonl)

| Continuously advancing histories, 9 intervals × 8 graph replays | Frozen, µs | Closing transpose, µs | Stock, µs | Candidate / stock |
| --- | ---: | ---: | ---: | ---: |
| H16/B128 | 115.69 | 110.24 | 83.97 | 1.313× |
| H8/B128 | 83.49 | 77.81 | 52.82 | 1.473× |
| H16/B79 | 90.88 | 86.87 | 67.62 | 1.285× |

The public source-control harness builds the frozen CUDA under a separate library name and captures both providers' actual code in their graphs. Run each command on one allocated B200, with the released layer-0 weights and pinned vLLM runtime. Removing the fixed-history option measures continuously advancing requests.

~~~bash
git worktree add --detach "$RUN_ROOT/kda-comparison" 2441244ea939603798798f8842738f20c83c929c
git worktree add --detach "$RUN_ROOT/kda-transpose" b50be861
cd "$RUN_ROOT/kda-transpose"
export PYTHONPATH="$PWD" PYTHON="$PY"
compare="$RUN_ROOT/kda-comparison/scripts"
"$PY" "$compare/bench_glm_flash_bf16_attention_kda_source_oracle.py" --control-tree "$RUN_ROOT/kda-reference" --case rolling79
"$PY" "$compare/bench_glm_flash_bf16_attention_kda_source.py" --checkpoint "$GLM_BF16" --control-tree "$RUN_ROOT/kda-reference" --heads 16 --batch 79 --rounds 9 --decode-history-range 127 127 --fixed-history --profile
bash "$compare/bench_glm_flash_bf16_attention_row_counters.sh" "$RUN_ROOT/kda-close-row" "$GLM_BF16" "$RUN_ROOT/kda-reference" 127 127
~~~

### Closing-state register lifetime and sharing the state operand

At a chunk boundary the KDA schedule reconstructs the full FP32 state, multiplies each element by its row's decay, folds four successive K16 products into that seed and publishes the resulting state. The original device code passed 32 per-thread FP32 accumulators between two out-of-line helpers. The register-slab experiment (b0d336d8) reconstructs, folds and stores an independent 16-key × 32-value slab inside one helper. Each element keeps its original high/low/carry reconstruction, multiplication, K16 order and final BF16 rounding. The warp owns the slab's shared high words, and all prior consumers finish before it overwrites them. The persistent record, including its FP32 low and carry planes, keeps its original format. [KDA schedule and record](../isoexec/ops/kda/glm_sm100/README.md) · [CUDA source and graph controls](glm53-flash-bf16-attention-native.jsonl)

A second experiment (c317ee00) places the independent w and qg operand rows in rows 0 and 8 of a single MMA. Both consume the same boundary-state tile, still execute all eight K16s and produce separate FP32 accumulators. Only the w product enters the rounded d row. The qg seed continues through its own ordered Mq × d chain. All four candidate builds below passed five GPU checks against the original CUDA source and the whole-sequence trainer, including all state-record bytes at each step, paused and null slots, FP32 initial and final states and graph replay with 79/167 slots. The separate stock comparison uses relative L2 for outputs and materialized state. [Frozen-source oracle and stock errors](glm53-flash-bf16-attention-native.jsonl)

| Fixed history, each entry frozen / candidate / stock in µs | Register slab only | Paired MMA rows only |
| --- | ---: | ---: |
| H16/B79, all open row 1 | 77.86 / 79.90 / 71.65 | 75.78 / 75.78 / 71.68 |
| H16/B79, mixed, seed 8191 | 110.62 / 110.62 / 71.68 | 112.61 / 108.58 / 71.68 |
| H16/B79, all closing row 63 | 239.58 / 223.26 / 71.55 | 239.62 / 239.62 / 71.71 |
| H8/B167, long mixed, seed 9301 | 98.30 / 100.35 / 67.58 | 98.27 / 98.27 / 69.60 |

The compiled state kernel continued to use 80 registers and its per-thread stack fell from 128 to 8 bytes. The state-only Nsight Compute counters explain the register slab's gain on H16/B79 closing rows. Local-memory requests dropped from 5,177,344 read and 5,177,344 written 32-byte sectors to 80,896 read and 28,416 written. Those are L1/TEX sectors. Measured DRAM writes fell from 94,863,104 to 80,919,040 bytes. Shared-load wavefronts increased from 3,451,281 to 4,052,303 and executed warp instructions increased from 47,677,720 to 49,927,480. The profiled state kernel fell from 121.89 to 100.61 µs. For paired MMA rows on the mixed H16/B79 inputs, shared-load wavefronts fell from 1,382,006 to 1,069,210 and warp instructions from 10,840,216 to 9,880,440. Profiled state time rose from 30.30 to 31.17 µs. [Exact base-unit counters and report fingerprints](glm53-flash-bf16-attention-native.jsonl)

Combining the register slab with the closing-row transpose (a4224285), then adding the paired MMA rows (7bf025a5), produced the following full-layer medians. Each cell lists the original frozen CUDA / the combination / stock vLLM in microseconds. Fixed cases include one cold replay. Continuous intervals advance all cache records eight times.

| Local layer and history | Transpose + register slab | Transpose + register slab + paired rows |
| --- | ---: | ---: |
| H16/B79, fixed closing row | 239.62 / 186.37 / 71.68 | 241.63 / 186.40 / 71.68 |
| H16/B79, fixed mixed rows | 110.59 / 102.40 / 71.68 | 108.70 / 100.38 / 71.65 |
| H8/B167, fixed long mixed rows | 100.35 / 96.26 / 69.63 | 98.37 / 96.26 / 69.63 |
| H16/B128, rolling | 116.10 / 112.84 / 84.39 | 116.46 / 111.09 / 84.46 |
| H8/B128, rolling | 82.81 / 79.09 / 53.41 | 83.49 / 77.92 / 53.30 |
| H16/B79, rolling | 90.88 / 88.52 / 67.80 | 90.27 / 86.89 / 68.18 |

A separate direct comparison substituted the closing transpose for the frozen CUDA control. The table gives transpose alone / the combination / stock vLLM in microseconds. All three providers use the same nine intervals on the same GPU for each entry.

| Local layer and history | Add register slab | Add register slab + paired rows |
| --- | ---: | ---: |
| H16/B128, rolling | 111.62 / 113.13 / 84.66 | 111.60 / 111.17 / 84.52 |
| H8/B128, rolling | 78.21 / 79.29 / 52.90 | 79.32 / 78.82 / 53.11 |
| H16/B79, rolling | 87.36 / 87.96 / 68.16 | 86.42 / 86.72 / 67.46 |
| H16/B79, fixed closing row | 202.75 / 188.42 / 71.52 | 204.80 / 186.37 / 69.70 |

The register slab reduces all-close latency, while its three continuously advancing medians exceed those of transpose alone. When both state changes are present, the direct rolling medians differ from transpose alone by −0.43, −0.50 and +0.30 µs. The evidence supports the register slab as a reduction in synchronized-boundary latency. The rolling controls leave its throughput effect unresolved once the paired rows are included. The measured scope covers the official layer 0 on a single B200 through its local O projection, with 16 or 8 local heads from TP4 or TP8 geometry. Multi-rank collectives and the remaining model layers are outside this scope.

To rerun the combined qualification, use the source-control harness above, create a checkout for a4224285 or 7bf025a5, and run it as the current working directory. Set the control checkout to b50be861 for the direct comparisons. All three rolling cases use history seed 8191 and inclusive range 1–191. For physical state counters, append the state argument to the counter command. [Frozen controls, exact commands, compiler resource use and per-round timings](glm53-flash-bf16-attention-native.jsonl)

Each state variant also ran the same live TP1 vLLM engine on the released four-layer checkpoint. Frozen, transpose-only and transpose plus both state changes each served three waves of 128 unique GSM8K prompts at 32 generated tokens each. Every wave reached 128 simultaneous requests and reproduced the same SHA-256 over its 4096 token IDs and selected FP32 logprobs, `99efe8f3c26c7fbfc2349518467d231c11fb88dabdb639b9351f76a0c91b485c`. All three processes also passed their cold, warm and reset APC checks against the independent trainer. Each recorded 48 fused KDA decodes including 24 graph captures, 552 packed KDA prefills and 81 persistent MoE invocations. The worker ran with chunked prefill and a 1024-token scheduler budget. The three separately started, instrumented engines provide scheduler and numerical qualification. Complete wave times, physical GPU IDs, provider call shapes and command lines are archived. [Four-layer scheduler receipts](glm53-flash-bf16-attention-native.jsonl)

### Overlap of the decay-scaled key loads

The preceding row kernel waits for packed kg to arrive after solving the triangular row. Source-level Nsight samples identified the final shared-memory barrier among the largest stall sites. Candidate 9036823c issues the first three kg blocks after the off-diagonal MMAs have finished reading their scratch. The last block uses the normalized-key scratch immediately after the diagonal's final reader. The two groups of asynchronous copies overlap the independent diagonal and triangular computations. Actual source addresses, the BF16 values and zero extension, and the per-element MMA schedule for w are shared with the reference. Static SM100 disassembly counts ten barrier instructions in the candidate row kernel and eleven in the original. Both allocate 96 registers and zero stack bytes per row thread.

| Rank-local layer 0 | Three accepted state/row changes, µs | Earlier copies, µs | Stock, µs | CUPTI row only, prior / early, µs |
| --- | ---: | ---: | ---: | ---: |
| H16/B79 fixed closing row | 186.34 | 184.38 | 71.68 | 45.06 / 43.49 |
| H16/B79 fixed mixed | 100.35 | 100.35 | 71.68 | 27.36 / 26.11 |
| H8/B167 fixed long mixed | 96.22 | 94.18 | 69.63 | 26.14 / 24.74 |
| H16/B128 rolling | 111.59 | 110.59 | 84.34 | 32.54 / 32.29 |
| H8/B128 rolling | 79.51 | 77.59 | 53.53 | 22.59 / 22.46 |
| H16/B79 rolling | 86.96 | 86.59 | 68.24 | 25.57 / 26.50 |

Each local layer median used nine uncontended intervals. Two TP-local shapes plus two off-grid batches, including changing live slots and initialized FP32 state, passed the same independent trainer and record-bit gates. The rolling H16/B128 and H8/B128 profiles only reduced their single row samples by 0.26 and 0.13 µs, while the H16/B79 row sample increased by 0.93 µs. This experiment provides a small improvement in the three rolling layer medians. Its independent row-time samples leave the exact contribution of the earlier copies unresolved. [Frozen source checks, per-round times and kernel-level profiles](glm53-flash-bf16-attention-native.jsonl)

### Transition of immutable KDA prefix pages during captured decode

Each KDA layer in a captured one-token step must resolve a physical state slot. At a 64-token boundary it inherits the preceding immutable page; a fresh request instead clears its first page. The original path constructs a pointer and byte-count entry for each 32 KiB tile in every request and calls vLLM batch_memcpy. The candidate resolves the table and valid mask inside one CUDA launch. A warp checks the next 32 positions, uses a ballot to identify live transitions and assigns stripes of those pages to the grid. Ordinary rows only publish their destination slot. Each copied byte, the convolution window and the FP32 recurrence record keep their previous meaning and storage layout. Trials exercise mutable graph inputs, shared immutable sources, invalid table columns and block IDs, null slots, a self-copy, unaligned rows, incomplete vectors and row padding. Two visible B200s also exercised an allocation on the noncurrent device and verified restoration of the caller’s current device. All three page tests passed in that process. The independent oracle derives each expected slot from the host metadata and verifies every byte after two different replays of the same graph, including untouched pages. [Byte transport implementation](../isoexec/ops/kda/slot_reset_sm100/csrc/page.cu) · [Source and complete receipts](glm53-flash-bf16-attention-native.jsonl)

| Local geometry and page condition | Bytes per page | Pages copied or cleared | Original graph, µs | Fused graph, µs | Fused / original |
| --- | ---: | ---: | ---: | ---: | ---: |
| H16/B128, open | 3,068,160 | 0 | 56.56 | 4.60 | 0.081× |
| H16/B128, mixed | 3,068,160 | 2 | 69.12 | 11.77 | 0.170× |
| H8/B128, mixed | 1,534,080 | 2 | 66.80 | 7.42 | 0.111× |
| H16/B79, mixed | 3,068,160 | 1 | 67.84 | 7.17 | 0.106× |
| H8/B167, mixed | 1,534,080 | 2 | 74.47 | 9.21 | 0.124× |
| H16/B128, all inherit | 3,068,160 | 128 | 245.76 | 211.20 | 0.859× |
| H16/B128, all fresh | 3,068,160 | 128 | 196.09 | 82.16 | 0.419× |

Each median has eleven uncontended eight-replay intervals with identical positions and cache allocation layouts across the two captured graphs. At H16/B128 mixed, one separately profiled eager transition launched 44 device kernels in the original path and one in the fused path. These measurements cover only IsoExec's prefix transfer. They exclude the attention layer and have no stock-model denominator. The real four-layer BF16 vLLM scheduler separately passed three waves of 128 GSM8K requests, 32 generated tokens per request, cold/warm/reset APC and the trainer oracle. Its token and FP32 logprob hash matched the preceding implementation. [Physical slots, wave times and independent trainer checks](glm53-flash-bf16-attention-native.jsonl)

```bash
"$PY" scripts/bench_glm_flash_bf16_attention_page_move.py --heads 16 --batch 128 --mode mixed
"$PY" scripts/bench_glm_flash_bf16_attention_page_move.py --heads 1 --batch 23 --mode edges --small
```

Within each same-card scheduler pair, separately initialized vLLM engines used the same model, production call hooks, prompts and graph settings. The first two of eight waves warmed the engine. Median times below use only subsequent uncontended intervals. The worker verified that its prefix operation reached the captured KDA path.

| Order and B200 | Reference, s | Fused, s | Fused / reference |
| --- | ---: | ---: | ---: |
| forward, GPU 3 | 0.4369 | 0.4460 | 1.021× |
| reverse, GPU 3 | 0.4553 | 0.4331 | 0.951× |

### Narrow-channel decode convolution for dim-first windows and FP32 taps

The captured convolution update formerly mapped 32 threads with eight channels each to a CTA at larger batches. An existing 128-thread plan assigns two channels to each thread, with the same 256 channels per CTA. The updated default chooses this plan for BF16 channel-major three-tap windows and FP32 weights when the caller leaves both tile parameters unspecified. It uses the original multiply/add decisions, activation and BF16 output conversion. The native vLLM GLM layer also loads its four taps in FP32. The isolated benchmark uses official layer-0 weights, the pitched projection, permutations of physical pages, the scheduled recurrence-plus-window page stride and the stock cache's own layout. It restores all three previous tap values and the input before every timed graph replay. Every IsoExec plan matched the frozen output and updated windows bit for bit. All stock runs checked the window exactly and the activation numerically. [Convolution dispatch](../isoexec/ops/gdn/conv_sm100/ops.py) · [Five-plan sweep, all samples, CUDA kernels and frozen operands](glm53-flash-bf16-attention-native.jsonl)

| Rank geometry and rows | 32 threads × 8 channels, µs | 128 × 2, µs | Stock, µs | 128 × 2 / stock |
| --- | ---: | ---: | ---: | ---: |
| H16/B128 | 18.39 | 10.93 | 10.82 | 1.009× |
| H8/B128 | 12.47 | 8.58 | 8.56 | 1.003× |
| H16/B79 | 14.34 | 10.23 | 10.44 | 0.980× |
| H8/B167 | 14.41 | 8.96 | 8.76 | 1.023× |
| H16/B23 | 10.82 | 11.32 | 10.83 | 1.045× |

Every cell has twelve uncontended intervals, each the average of eight independently timed one-call graph replays. At B23 the previous default was already 128 × 2. A second experiment loaded the frozen Python update from its exact source revision, captured it alongside the new default and stock, and timed the entire official KDA layer through the local O on each rank. The three arms used the same activations, prompt lengths and chunk positions.

| Official layer 0 | Previous, µs | Narrow-channel plan, µs | Stock, µs | New / stock |
| --- | ---: | ---: | ---: | ---: |
| H16/B128, rolling | 112.49 | 104.12 | 84.45 | 1.233× |
| H8/B128, rolling | 78.36 | 74.10 | 52.88 | 1.401× |
| H16/B79, rolling | 86.57 | 80.78 | 67.44 | 1.198× |
| H8/B167, long rolling | 88.46 | 82.54 | 64.83 | 1.273× |
| H16/B79, fixed row 1 | 77.82 | 73.73 | 71.71 | 1.028× |
| H16/B79, fixed row 63 | 184.32 | 180.19 | 71.65 | 2.515× |

CUPTI located the H16/B128 change in the actual layer convolution, which went from 14.37 to 6.94 µs against 7.14 µs for stock. H8/B128 went from 8.70 to 4.51 µs against 4.54 µs. In the full local layer's rolling controls, recurrent KDA still accounts for most of the gap. The combined four-layer checkout with fused prefix-page transitions and the convolution change passed three real 4096-token GSM8K waves with the preceding token and chosen-logprob hash and the cold, cached, reset and trainer-oracle checks. [Commands, graph errors, frozen cache checks and CUDA profiles](glm53-flash-bf16-attention-native.jsonl)

### Packed independent FP32 operations in the diagonal update

Candidate `b97564ea` uses SM100 packed RN FP32 instructions to decay two independent channels and to evaluate the two independent key/query dot-product accumulators. Each channel visits its original ascending time factors, each accumulator visits the same 16 terms, and the final eight-lane reductions retain their tree. The row kernel uses 80 registers per thread versus 96 in the frozen kernel, with zero stack bytes in either binary. The static instruction count falls from 3,165 to 2,973. A same-process Nsight Compute replay on the fixed heterogeneous H16/B79 input counted 7,714,960 versus 7,417,792 executed warp instructions and 36,867,072 versus 36,870,912 DRAM read bytes in the row kernel.

| Official local layer 0 | Prior, µs | Candidate, µs | Stock, µs | Candidate / stock | CUPTI row only, prior / candidate, µs | Clean rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H16/B79 fixed, closing | 182.24 | 182.24 | 71.68 | 2.542 | 45.44 / 44.10 | 9/9 |
| H16/B79 fixed, mixed | 96.29 | 96.26 | 71.68 | 1.343 | 27.10 / 26.50 | 9/9 |
| H8/B167 fixed, histories 512–1023 | 90.11 | 90.11 | 67.65 | 1.332 | 25.63 / 27.04 | 9/9 |
| H16/B128 rolling | 105.33 | 103.82 | 86.80 | 1.196 | 32.38 / 32.38 | 9/9 |
| H8/B128 rolling | 74.73 | 75.12 | 54.05 | 1.390 | 22.59 / 23.74 | 9/9 |
| H16/B79 rolling | 84.38 | 82.58 | 67.94 | 1.215 | 25.38 / 26.40 | 9/9 |

Times cover each rank-local KDA layer from the hidden input through its local O projection. The paired source control is `971b8af7` with the three state/row improvements, BF16 convolution plan and bytewise prefix transport. The stock column uses the pinned vLLM engine operators, without TP transport in this scope. Five independent checks compare the source arm to frozen outputs and state/cache bytes, including masked, closing and reopened rows. Live outputs and the materialized FP32 final state must also equal the independent whole-sequence trainer forward. The stock comparison reports numerical tolerance separately. The raw entries contain the exact commands, interval medians, clean mask, source digest and kernel traces. [Raw measurements and oracle receipts](glm53-flash-bf16-attention-native.jsonl)

The H16 rolling medians improved by 1.51 and 1.80 µs, while H8/B128 increased by 0.39 µs and all three fixed medians differed by at most 0.032 µs. The independent row samples span both directions. The qualified production checkout retains the scalar implementation.

### Independent off-diagonal products sharing one matrix operand

Candidate `1811d1a0` moves the independent key and query into rows 0 and 8 of one m16n8k16 operand. Each resulting output still accumulates the original eight ordered K16 matrix products against the same sealed key block. The record writes use the original logical row. The row binary contains 32 static HMMA instructions versus 48 in the frozen row binary, with 96 registers per thread and zero stack bytes in each. Both arms use the same online diagonal update, closing state, projections and graph launches.

| Official local layer 0 | Prior, µs | Candidate, µs | Stock, µs | Candidate / stock | CUPTI row only, prior / candidate, µs | Clean rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H16/B79 fixed, closing | 180.29 | 180.22 | 71.68 | 2.514 | 44.10 / 44.41 | 9/9 |
| H16/B79 fixed, mixed | 96.26 | 96.26 | 71.68 | 1.343 | 27.07 / 26.34 | 9/9 |
| H8/B167 fixed, histories 512–1023 | 90.11 | 90.11 | 69.63 | 1.294 | 25.86 / 25.95 | 9/9 |
| H16/B128 rolling | 105.21 | 104.26 | 84.78 | 1.230 | 32.19 / 33.06 | 9/9 |
| H8/B128 rolling | 75.14 | 74.25 | 53.23 | 1.395 | 22.97 / 24.10 | 9/9 |
| H16/B79 rolling | 81.38 | 81.39 | 67.50 | 1.206 | 25.06 / 26.34 | 9/9 |

Times cover each rank-local KDA layer from the hidden input through its local O projection. The paired source control is `971b8af7` with the three state/row improvements, BF16 convolution plan and bytewise prefix transport. The stock column uses the pinned vLLM engine operators, without TP transport in this scope. Five independent checks compare the source arm to frozen outputs and state/cache bytes, including masked, closing and reopened rows. Live outputs and the materialized FP32 final state must also equal the independent whole-sequence trainer forward. The stock comparison reports numerical tolerance separately. The raw entries contain the exact commands, interval medians, clean mask, source digest and kernel traces. [Raw measurements and oracle receipts](glm53-flash-bf16-attention-native.jsonl)

Two rolling B128 layer medians improved by 0.95 and 0.89 µs. The rolling H16/B79 median and three fixed medians differed by at most 0.07 µs, and the separate CUPTI row samples increased on five of six inputs. This candidate remains experimental.

### Publishing one rounded coefficient per triangular row entry

Candidate `3569880d` computes the FP32 product KK(j,i) times beta(j) as each independent diagonal/off-diagonal output becomes available. Its consumers use this rounded FP32 coefficient in their original four-term FMA chains and prescribed adjacent-sum trees. All inactive terms retain the original zero handling. At fixed H16/B79 with seed 8191, the original source contains 1,245,728 evaluations on live inputs across the triangular solves, while the candidate evaluates 40,384. These scalar source counts measure live evaluations. Predication, instruction selection and SIMT packing determine hardware work. Static disassembly counts 346 versus 288 FMUL instructions in the row kernel, with the same 155 FFMA instructions, 96 registers and zero stack bytes. A same-process Nsight Compute replay on the fixed heterogeneous H16/B79 input counted 7,714,960 versus 7,606,000 executed warp instructions and 36,888,832 versus 36,869,376 DRAM read bytes in the row kernel.

| Official local layer 0 | Prior, µs | Candidate, µs | Stock, µs | Candidate / stock | CUPTI row only, prior / candidate, µs | Clean rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H16/B79 fixed, closing | 180.22 | 180.22 | 71.68 | 2.514 | 44.32 / 44.35 | 9/9 |
| H16/B79 fixed, mixed | 96.26 | 96.26 | 71.68 | 1.343 | 27.58 / 26.78 | 9/9 |
| H8/B167 fixed, histories 512–1023 | 90.14 | 90.11 | 69.57 | 1.295 | 25.82 / 25.95 | 9/9 |
| H16/B128 rolling | 105.06 | 104.54 | 84.62 | 1.235 | 32.22 / 32.90 | 9/9 |
| H8/B128 rolling | 75.40 | 74.78 | 53.46 | 1.399 | 22.59 / 24.00 | 9/9 |
| H16/B79 rolling | 83.88 | 82.89 | 68.23 | 1.215 | 25.82 / 26.27 | 9/9 |

Times cover each rank-local KDA layer from the hidden input through its local O projection. The paired source control is `971b8af7` with the three state/row improvements, BF16 convolution plan and bytewise prefix transport. The stock column uses the pinned vLLM engine operators, without TP transport in this scope. Five independent checks compare the source arm to frozen outputs and state/cache bytes, including masked, closing and reopened rows. Live outputs and the materialized FP32 final state must also equal the independent whole-sequence trainer forward. The stock comparison reports numerical tolerance separately. The raw entries contain the exact commands, interval medians, clean mask, source digest and kernel traces. [Raw measurements and oracle receipts](glm53-flash-bf16-attention-native.jsonl)

The three rolling full-layer medians improved by 0.52, 0.62 and 0.99 µs, and the fixed medians moved by at most 0.03 µs. Nsight Compute measured 31.232 versus 29.152 µs for the row kernel in its separate replay. The actual four-layer vLLM scheduler ran three cold GSM8K waves at 128 active requests and 32 generated tokens each. Its token and chosen-FP32-logprob hash matched the frozen production source across all 4,096 generated tokens per wave. The cold, cached, reset and whole-sequence trainer-forward oracle also passed. This scheduler run qualifies the four-layer arithmetic and generated outputs. It supplies no paired stock throughput.

### Applying the BF16 convolution in the recurrent row

The SM100 row CTA reads three BF16 history entries per Q, K and V channel directly from each physical page, shifts that window and evaluates the original four FP32 multiplies and three FP32 additions in temporal order. It executes the same SiLU and BF16 rounding before the KDA query/key normalization or value read. The standalone convolution and the subsequent reread of its BF16 output disappear from the decode graph. At H16/B128 that intermediate copy accounts for 3 MiB of logical writes and reads per layer. The path admits aligned channel-major BF16 windows and contiguous FP32 taps. The other supported window layouts and tap formats use the original convolution.

| Released layer 0 (rank-local) | Frozen, µs | Candidate, µs | Stock, µs | Candidate / stock | Convolution + row CUPTI, frozen / candidate, µs | Clean rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H16/B128 rolling | 103.20 | 98.93 | 84.19 | 1.175× | 39.52 / 34.14 | 9/9 |
| H8/B128 rolling | 74.74 | 71.48 | 53.36 | 1.340× | 26.34 / 24.58 | 9/9 |
| H16/B79 rolling | 80.92 | 78.32 | 67.75 | 1.156× | 29.95 / 27.01 | 9/9 |
| H8/B167, fixed long histories | 88.06 | 86.02 | 69.63 | 1.235× | 30.66 / 26.94 | 9/9 |
| H16/B79, fixed close | 178.21 | 176.16 | 71.68 | 2.458× | 48.45 / 45.18 | 9/9 |

Each paired timing starts at the hidden input and ends at the local O projection of the official layer. Stock uses vLLM 0.33.0 with its ordinary numerical program. Rolling intervals advance caches over eight graph replays. Fixed-position intervals restore all caches and sweep L2 before each measurement. The five independent correctness runs compare graph outputs and complete records across masks, closes and reopenings to frozen CUDA. They also compare every live output and materialized final FP32 state to whole-sequence training forward. The convolution tests additionally compare the external window and page canaries byte for byte. Three real four-layer GSM8K waves used 128 live requests with 32 generated tokens each. The output token and selected-FP32-logprob hash matched the previous production implementation, and the cold/cached/reset scheduler checks matched the trainer. A separate run required the new convolution path at every eager or captured decode call, and observed 48 calls including 24 captures, graph row counts [1, 2, 4, 8, 16, 32, 64, 128] and physical convolution page strides of [6136320] BF16 elements. [Frozen source and graph hashes, native errors, per-round and CUPTI measurements](glm53-flash-bf16-attention-native.jsonl)

Use the following one-B200 controls with the pinned vLLM runtime and released checkpoint. The `--convolution` oracle separately checks arbitrary masked lanes, nonzero continuing state, wraparound and all physical convolution bytes.

~~~bash
git worktree add --detach "$RUN_ROOT/kda-conv-reference" b96c82865b1cd6a24fc9457cceac02ea91acbae2
git worktree add --detach "$RUN_ROOT/kda-conv-row" HEAD
cd "$RUN_ROOT/kda-conv-row"
export PYTHONPATH="$PWD:${SKYRL_REPO}"
"$PY" scripts/bench_glm_flash_bf16_attention_kda_source_oracle.py --control-tree "$RUN_ROOT/kda-conv-reference" --case rolling79 --convolution
"$PY" scripts/bench_glm_flash_bf16_attention_kda_source.py --control-tree "$RUN_ROOT/kda-conv-reference" --checkpoint "$GLM_BF16" --heads 16 --batch 128 --rounds 9 --profile --frozen-decode-dispatch
"$PY" -m pytest -q isoexec/ops/kda/glm_sm100/tests/test_fused_decode_gpu.py::test_convolution_row_dispatch_preserves_both_cache_buffers
~~~

### Policy-matched input projection on real layer-0 activations

The isolated projection consumes the output of the official BF16 embedding, four-stream mHC split and input normalization with deployment target batch 128. The decode cases use generated tokens at positions one and ten from two native four-layer SkyRL GSM8K B128 waves. Each wave held 32 unique prompts and four sampled responses per prompt. The prefill cases use two disjoint token windows from the ordered 128-prompt GSM8K manifest. These measurements use the same checkpoint-derived activations for all providers. Stock uses vLLM 0.33's unquantized GEMM and actual Q/K/V/beta/F-A/G-A weight order. The timed graph leaves both providers in their native physical output layout. The accuracy comparison reorders the stock columns afterward.

| Individual packed input GEMM | Incumbent, µs | V4.1 DeepGEMM, µs | Stock, µs | Clean rounds |
| --- | ---: | ---: | ---: | ---: |
| H16, 128 decode rows | 12.54 | 14.34 | 10.37 | 9/9 |
| H8, 128 decode rows | 12.42 | 12.42 | 10.37 | 9/9 |
| H16, 79 decode rows | 12.53 | 12.42 | 12.42 | 9/9 |
| H8, 167 decode rows | 12.55 | 12.42 | 14.46 | 9/9 |
| H16, 256 prefill rows | 16.51 | 14.47 | 14.46 | 9/9 |
| H8, 256 prefill rows | 14.40 | 12.41 | 10.37 | 9/9 |
| H16, 512 prefill rows | 27.64 | 23.04 | 21.49 | 9/9 |
| H8, 1024 prefill rows | 29.18 | 23.04 | 25.09 | 9/9 |
| H32, 512 prefill rows | 44.58 | 40.96 | 41.44 | 9/9 |
| H64, 512 prefill rows | 86.52 | 74.24 | 74.74 | 9/9 |
| H16, 4096 prefill rows | 137.23 | 136.19 | 133.66 | 9/9 |
| H8, 4096 prefill rows | 74.23 | 72.18 | 77.31 | 9/9 |
| H16, 512 prefill rows, L2 sweep | 32.77 | 30.69 | 26.59 | 9/9 |
| H8, 1024 prefill rows, L2 sweep | 32.77 | 26.59 | 28.64 | 9/9 |
| H16, 4096 prefill rows, L2 sweep | 141.25 | 137.25 | 137.22 | 9/9 |
| H8, 4096 prefill rows, L2 sweep | 81.89 | 77.79 | 83.94 | 9/9 |

The large packed GEMM executes the same ascending 16-term tensor-core chain with FP32 accumulation and BF16 rounding. The threshold was 512 rows and is now `IN_ONCHIP_MIN_ROWS` = 32. On B200, in isolated graph replays with bitwise-equal outputs, DeepGEMM's one-segment chain took 8.9/8.9/9.5/10.0/12.4/11.9 µs at 32/64/128/256/384/511 rows for the TP8 local width, against 10.4/10.5/11.0/11.4/14.2/14.4 µs for mm_sm100's general GEMM. For the TP4 width it took 8.6/9.4/11.5/11.7/16.5/19.4 µs against 10.7/10.8/11.4/14.2/23.6/24.1 µs. It was slower at 8 rows and below. `prebuilt_sweep` derives the engine signature and its row classes from the threshold. Both weight views refer to one allocation, including eight extra zero rows at H8. The weights retain their addresses across live actor refreshes. The independent contraction and local FP32 O subtree both matched the frozen provider after changing and restoring Q weights.

The complete layer comparison uses two windows of actual public prompts with their original sequence boundaries, truncating only the final prompt to meet the token budget. Every candidate output bit, convolution window and full KDA record matched the independently loaded frozen Python provider at both windows. The stock source executes its FlashKDA prefill with explicit CUDA RMSNorm. The result is the local BF16 O for stock and the policy FP32 subtree for TP4/8. The recorded relative L2 errors separately cover the output, post-prefill FP32 state and convolution. The table gives the median sum of CUDA activities in five rotating CUPTI rounds. The ledger also includes nine warmed eager CUDA-event intervals, which include host dispatch gaps.

| Whole rank-local KDA prefill | Frozen, µs | Candidate, µs | Stock, µs | Candidate / stock | Clean CUPTI rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| H16, 512 tokens | 134.59 | 132.74 | 106.53 | 1.246× | 5/5 |
| H8, 1024 tokens | 142.01 | 137.25 | 112.51 | 1.220× | 5/5 |
| H16, 863 tokens | 205.44 | 201.44 | 141.89 | 1.420× | 5/5 |
| H16, 4096 tokens | 657.82 | 655.80 | 490.37 | 1.337× | 5/5 |
| H8, 4096 tokens | 358.42 | 354.24 | 285.89 | 1.239× | 5/5 |

The independent real four-layer vLLM scheduler observed this provider on 102 eager packed calls with row counts [652, 659, 666, 667, 701, 704, 725, 730, 746, 773, 885, 1024]. The scheduler captured 24 smaller decode calls on the existing convolution/row path. The isolated input-GEMM tests separately exercised captured large-GEMM replays. It produced the existing token and chosen-FP32-logprob hash over 4096 outputs at B128, `99efe8f3c26c7fbfc2349518467d231c11fb88dabdb639b9351f76a0c91b485c`. Cold, hot-prefix and cache-reset checks matched the whole-sequence trainer oracle. The rank-local timings exclude cross-rank transport. [Inputs, source IDs, measured samples and stock checks](glm53-flash-bf16-attention-native.jsonl)

Use the official four-layer slice, public GSM8K input manifest and pinned environment from the runbook. For the isolated decode comparison, save the two generated trajectory files from a stock four-layer B128 run. Use a checkout at the preceding convolution/row release for the full-layer control.

```bash
"$PY" scripts/bench_glm_flash_bf16_attention_kda_real_input.py --checkpoint "$slice" --heads 16 --rows 128 --phase decode --prompts "$gsm128" --trajectories "$stock/bs128-r0-trajectories.jsonl" "$stock/bs128-r1-trajectories.jsonl"
"$PY" scripts/bench_glm_flash_bf16_attention_kda_real_prefill.py --checkpoint "$slice" --control-tree "$frozen" --prompts "$gsm128" --heads 16 --rows 4096 --profile
"$PY" scripts/bench_glm_flash_bf16_attention_scheduler.py --checkpoint "$slice" --gsm-inputs "$gsm128" --requests 128 --max-batched-tokens 1024 --gsm-waves 3 --expect causal --expect-kda fused --expect-kda-prefill packed --expect-kda-roots --expect-persistent-moe --expect-kda-convolution --expect-kda-input-gemm
```

### Skipping whole causal tiles after the last valid KDA prefill row

The engine split already divides each 64-row chunk into four lower-triangular 16-row blocks. The prior kernel evaluated all four blocks even if a prompt ended in the first one. The candidate limits the off-diagonal products, diagonal products, P/X solve and U/W outputs to blocks containing at least one real row. The last such block still computes all 16 rows including the padded P rows exported in the physical record. Every live multiplication, reduction, cast and cache field keeps its original numerical program. The functional training evaluator retains the 64-row loop bound.

In the measured 4096-token GSM8K window, 50 prompts produced 95 chunks. The live projection uses 53 four-block chunks, seven three-block chunks, 12 two-block chunks and 23 one-block chunks. A total of 219 of the original 570 off-diagonal block pairs and 100 of 380 16-row output tiles lie wholly after the last row. The table measures the full official rank-local prefill through local O. Both IsoExec arms use the already qualified large packed input projection. Stock uses the same hidden input and vLLM FlashKDA. Each value is the median total CUDA kernel time of five interleaved CUPTI rounds in microseconds.

| Rank-local layer 0 | Frozen | Candidate | Stock | Candidate / stock | Clean rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| H16, 512 tokens | 132.83 | 132.35 | 106.95 | 1.238× | 5/5 |
| H8, 1024 tokens | 136.54 | 137.15 | 112.80 | 1.216× | 5/5 |
| H16, 863 tokens | 200.77 | 196.83 | 142.18 | 1.384× | 5/5 |
| H16, 4096 tokens | 660.51 | 635.04 | 491.07 | 1.293× | 5/5 |
| H8, 4096 tokens | 357.50 | 347.64 | 286.14 | 1.215× | 5/5 |
| H16, 2048 tokens; whole 64-row chunks | 303.26 | 305.92 | 257.12 | 1.190× | 5/5 |
| H8, 2048 tokens; whole 64-row chunks | 170.94 | 171.39 | 152.03 | 1.127× | 5/5 |

The H8 and H16 independent CUDA tests seeded all 64 prefix residues with known nonzero FP32 state. They compared every BF16 row with one whole-sequence trainer execution and every physical record byte with a separately built frozen kernel after the first and the continuing calls. Both raw gate and explicit gate passed. The FP32 state checks covered 8,388,608 elements at H8 and 16,777,216 at H16 for each gate form. Three real four-layer, B128×32 vLLM GSM8K waves reproduced the existing output-token and FP32-logprob hash. At 4096 ragged tokens on TP4 the candidate saved 25.47 µs. In the two complete-block controls it added 2.66 µs at H16 and 0.45 µs at H8. [Exact gate invocations, every timing round, complete metadata and source hashes](glm53-flash-bf16-attention-native.jsonl)

Use the preceding large-GEMM release as the frozen checkout. The direct rank-local comparison loads both CUDA libraries, compares two independent real prompt windows, and refreshes and restores the official Q weight in place.

```bash
"$PY" scripts/bench_glm_flash_bf16_attention_kda_prefill_residues.py --control-tree "$frozen" --heads 16
"$PY" scripts/bench_glm_flash_bf16_attention_kda_real_prefill.py --checkpoint "$slice" --prompts "$gsm128" --control-tree "$frozen" --control-cuda --heads 16 --rows 4096 --profile
"$PY" scripts/bench_glm_flash_bf16_attention_kda_real_prefill.py --checkpoint "$slice" --prompts "$gsm128" --control-tree "$frozen" --control-cuda --heads 16 --rows 2048 --whole-chunks --profile
```

### Limiting state-kernel load and output tiles in partial prefills

This follow-on additionally prunes whole 16-row tiles in the second KDA kernel. The live final tile still fills its padded rows with zeros, stores its scheduled output, and takes the same number of tensor-core reduction steps. The candidate and control both use the qualified intra-kernel tile pruning. The table gives five paired CUPTI samples per arm in microseconds for the complete rank-local official prefill.

| Rank-local layer 0 | Frozen | Candidate | Stock | Candidate / stock | Clean rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| H16, 863 tokens | 195.97 | 196.70 | 142.50 | 1.380× | 5/5 |
| H16, 4096 tokens | 632.58 | 633.60 | 484.96 | 1.307× | 5/5 |
| H8, 4096 tokens | 346.05 | 346.14 | 286.34 | 1.209× | 5/5 |
| H16, 2048 tokens; whole 64-row chunks | 305.92 | 308.92 | 256.45 | 1.205× | 5/5 |
| H8, 2048 tokens; whole 64-row chunks | 171.20 | 173.82 | 151.65 | 1.146× | 5/5 |

The H8 and H16 independent CUDA tests seeded all 64 prefix residues with known nonzero FP32 state. They compared every BF16 row with one whole-sequence trainer execution and every physical record byte with a separately built frozen kernel after the first and the continuing calls. Both raw gate and explicit gate passed. The FP32 state checks covered 8,388,608 elements at H8 and 16,777,216 at H16 for each gate form. [Exact gate invocations, every timing round, complete metadata and source hashes](glm53-flash-bf16-attention-native.jsonl)

The incremental state change increased the measured whole-layer median on each of the five controls. The released implementation retains the original state-stage loads and output schedule.

### Publishing an open KDA record with a disjoint destination

The candidate checks the GPU slot table before writing the open-chunk state. It can publish the outgoing K/G/V, coefficients and gate rows in the physical record when no sequence reads that slot and the caller has one writer for it. Reads from in-place or shared prefixes use the release's temporary carry. A private scratch word carries that choice across the two kernels. The public record format and the arithmetic of the state remain unchanged. The control uses the previous intra-kernel pruning. The table gives the median total CUDA kernel time from five paired CUPTI rounds in microseconds.

| Rank-local layer 0 | Frozen | Candidate | Stock | Candidate / stock | Clean rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| H16, 512 tokens | 132.70 | 130.68 | 106.21 | 1.230× | 5/5 |
| H8, 1024 tokens | 137.28 | 132.83 | 112.61 | 1.180× | 5/5 |
| H16, 863 tokens | 198.18 | 195.81 | 141.79 | 1.381× | 5/5 |
| H16, 4096 tokens | 630.49 | 590.75 | 485.66 | 1.216× | 5/5 |
| H8, 4096 tokens | 344.80 | 329.02 | 284.77 | 1.155× | 5/5 |
| H16, 2048 tokens; whole 64-row chunks | 304.48 | 306.14 | 256.42 | 1.194× | 5/5 |
| H8, 2048 tokens; whole 64-row chunks | 170.82 | 170.88 | 151.65 | 1.127× | 5/5 |

The independent graph replay changed initial-state masks and output destinations between calls. Both staged and direct physical publication were observed, including the shared source, the in-place destination and the previous stale destinations of fresh requests. Frozen bytes, trainer outputs and the final FP32 states matched at H1/H8/H16. The crossed-slot fixture seeds all source slots with the same nonzero FP32 boundary state, so its scope is the phase-one publication of distinct open rows. In production the GLM adapter passes one sequence-slot array for both input and output. Three four-layer vLLM waves with 128 public GSM8K requests and 32 generated tokens per request reproduced the existing output and FP32 logprob hash. Four instrumented eager prefills published 128 direct and 384 staged records. The kernel determines the source and destination hazards with warp ballots and one shared word per warp. All 98 CPU tests passed, including disassembly checks for the final release binary that prohibit ATOM and RED instructions. [Exact gate invocations, every timing round, complete metadata and source hashes](glm53-flash-bf16-attention-native.jsonl)

Use frozen checkout `703a7e092ebe89e7a572f182555c0d30b9bbfa60` for the earlier provider. Compare the release binary against that checkout on the same B200 and the stock vLLM layer using the identical BF16 weights, prompt windows and per-rank head count. Times sum CUPTI activities through the local O projection and exclude tensor-parallel communication. The direct path also has a dedicated graph-replay test and an observation point in the four-layer scheduler.

```bash
"$PY" scripts/bench_glm_flash_bf16_attention_kda_record_publish.py --control-tree "$frozen" --heads 16
"$PY" scripts/bench_glm_flash_bf16_attention_kda_real_prefill.py --checkpoint "$slice" --prompts "$gsm128" --control-tree "$frozen" --control-cuda --heads 16 --rows 4096 --profile
"$PY" scripts/bench_glm_flash_bf16_attention_scheduler.py --checkpoint "$slice" --expect causal --gsm-inputs "$gsm128" --requests 128 --max-batched-tokens 1024 --gsm-waves 3 --expect-kda fused --expect-kda-prefill packed --expect-kda-roots --expect-persistent-moe --expect-kda-convolution --expect-kda-input-gemm --expect-kda-record-publication
```

### Preserving independent FP32 states across an explicit swap or fork

The lower-level prefill API accepts different source and destination slot arrays. With distinct FP32 initial states, simultaneous moves into other requests' active slots exposed a race in the prior state kernel. A B33/H8 zero-token rotation changed 8,054,328 FP32 state bytes compared with the same requests writing disjoint destinations. Both the frozen intra-tile provider and the direct-publication provider reproduced it. Positive-token and mixed close/move inputs also failed the isolated comparison. The production GLM adapter passes one slot array in place.

For a multi-sequence explicit remap, the fixed provider finds each live input whose record another sequence will overwrite. Before the state kernel starts, it copies the 67,584 bytes of boundary-state planes needed by a nonempty request, or all 189,456 record bytes for a zero-token relocation. The GPU evaluates the slot indices and initial-state mask on each graph replay. The optional workspace reserves 189,472 bytes per request and head. A shared prefix may have multiple readers and each live destination has one writer. The ordinary single-array serving path incurs no extra allocation or launch.

A synchronized B2/H1 smoke ran first on the final binary and matched the zero-token move, explicit gate and fused raw gate against a disjoint reference. At B33/H8 and B67/H16 each graph replay compared all live BF16 outputs, restored FP32 states, guard slots and complete destination records. Metadata changed between replays to cover permutations, a shared source, fresh masked lanes and negative source indices. Every check matched, including 50,016,384 and 203,096,832 complete record bytes per input case respectively. Each of the original binary's 26 executable SM100 sections, covering 782,720 bytes, matches byte for byte. Two new device functions handle the explicit remap. All 98 host tests passed.

The table uses two windows of public GSM8K prompts with official BF16 layer-0 weights, five interleaved same-card CUPTI rounds and the same non-remapping per-rank execution through the local O projection. Times are in microseconds. Three four-layer B128×32 scheduler waves also matched the previous token and FP32 logprob digest. The production instrumentation observed 128 direct and 384 staged records.

| Per-rank heads and tokens | Prior serving | Fixed serving | Stock | Fixed / stock | Clean rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| H16, 4096 tokens | 592.07 | 593.02 | 492.12 | 1.205× | 5/5 |
| H8, 4096 tokens | 329.15 | 328.35 | 286.62 | 1.146× | 5/5 |
| H16, 863 tokens | 197.21 | 196.77 | 143.14 | 1.375× | 5/5 |

Check the earlier direct-publication provider at `50579d26d7829b57adcf24b9f6d0eb557ea58f67`. The first command verifies the smoke before the changing-metadata replay. [Raw gate commands, time samples, cache and binary hashes](glm53-flash-bf16-attention-native.jsonl)

```bash
"$PY" scripts/bench_glm_flash_bf16_attention_kda_crossed_state.py --control-tree "$frozen" --smoke
"$PY" scripts/bench_glm_flash_bf16_attention_kda_crossed_state.py --control-tree "$frozen" --batch 67 --heads 16 --mutate-metadata
```

### Reusing a rounded triangular coefficient in prefill

For an engine prefill, `ca7d74c5` stores each rounded FP32 lower coefficient `KK[j,i] * beta[j]` when its product becomes available. The triangular solves use that value at each original position in the FMA chains and trees. The unchanged recomputation path supplies raw KK to backward. A whole 64-row chunk has 2,016 strict lower entries. The old scalar program can evaluate up to 65,024 coefficient products across its four diagonal and three earlier-block solves, before compiler and warp-level reuse. The candidate passed synchronized smoke, graph and trainer checks over all 64 residues at H8 and H16, and an H8 explicit gate test with signed beta, positive zero and negative zero.

The five-round paired CUPTI medians below are in microseconds. The complete rank-local measurement includes official BF16 layer-0 weights and both real GSM8K prompt windows through local O. The intra column isolates the row-preparation kernel. On both 4096-token ragged workloads and the held-out 863-token case, the candidate increased complete layer latency. The ordinary provider keeps evaluating the rounded coefficient in its consumers. [Commands, raw timings, bitwise comparisons and input provenance](glm53-flash-bf16-attention-native.jsonl)

| Rank-local prefill | Frozen layer | Candidate layer | Stock layer | Frozen intra | Candidate intra |
| --- | ---: | ---: | ---: | ---: | ---: |
| H16, 863 tokens | 195.52 | 196.51 | 141.79 | 67.01 | 67.58 |
| H16, 4096 tokens | 591.36 | 592.22 | 489.60 | 198.27 | 199.26 |
| H8, 4096 tokens | 328.03 | 330.14 | 285.34 | 112.32 | 112.73 |
| H16, 2048 tokens whole chunks | 306.27 | 305.50 | 256.83 | 86.91 | 86.02 |
| H8, 2048 tokens whole chunks | 171.81 | 171.14 | 151.78 | 44.10 | 43.33 |

### Layer-0 KDA decode on two saved GSM8K rollout waves

The source run used one B200 and a four-layer slice of the official BF16 checkpoint at `f9fed3bbc82291073373d67452e9f25317ef7577`. Each B128 wave sampled four 32-token responses for each of 32 distinct GSM8K prompts. The waves have disjoint prompt rows. For each wave the benchmark reconstructs the layer-0 input from the saved IDs with the official embedding, four-stream mHC and RMS normalization, prefills each provider's recurrent state, then replays all 32 successive decode inputs. The times cover a single rank from the precomputed hidden input through local O. The two geometries use 16 heads for TP4 and eight for TP8. Layer execution elsewhere in the model, rank communication, sampling, and scheduler time have separate measurement scopes.

On one B200, each of nine rounds restored the same prompt-cache snapshot and rotated the order of three complete 32-step CUDA graphs. Each entry is the median device event duration divided by 32 in microseconds. All nine rounds in all four comparisons were uncontended. The scheduled arm in benchmark checkout `4134a1b5` loaded serving library `ff91f1add20e25ba9cf21e60`; the frozen arm independently compiled the same numerical source and loaded its Python decode dispatcher at `8b38defe586330e7def91d66abb79937b88ea1c3`. Stock vLLM 0.33.0 executed `Glm5NextLinearAttention._forward` with `default_unquantized_gemm`, FlashKDA prefill and `fused_recurrent_kda` decode. The raw receipts pin the actual libraries, Python sources, checkpoint and all 33 feature hashes.

| Per-rank heads | Wave | Prompt token range | Frozen µs | Scheduled µs | Stock µs | Scheduled / stock |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| H16 | r0 | 57–190 | 86.66 | 86.75 | 81.63 | 1.063× |
| H16 | r1 | 52–128 | 90.02 | 90.08 | 81.09 | 1.111× |
| H8 | r0 | 57–190 | 60.73 | 60.48 | 49.66 | 1.218× |
| H8 | r1 | 52–128 | 62.72 | 62.97 | 49.47 | 1.273× |


At both head counts, each of the 32 local FP32 subtree outputs matched frozen bitwise across 16,777,216 elements per wave. The prompt output, prefilled cache and final complete KDA record and convolution window also matched. The final physical comparison covered 391,037,184 record bytes and 2,377,728 BF16 convolution elements at H16, half as many at H8. Against stock, individual decode outputs had relative L2 errors of 0.00450–0.00508 and final FP32 state errors of 0.00376–0.00395. The convolution values matched exactly. Independent whole-sequence trainer comparisons for the numerical policy and its chunk closures appear above.

Separate CUPTI measurements expose time overlap in the captured graph. Divide the union of all device-activity intervals by 32 to obtain covered time and subtract this union from the sum of all activities to obtain overlap. Stock projection kernels including cuBLASLt NVJIT GEMMs make up the largest overlapping pairs. The 32 hidden inputs in this isolated replay are already available at capture time. Device intervals establish overlap inside this particular graph; a serving loop which samples each next token needs its own timing.

| Geometry and wave | Scheduled conv+row / state, µs | Stock conv / recurrence, µs | Scheduled / stock overlap, µs | Scheduled / stock span, µs |
| --- | ---: | ---: | ---: | ---: |
| H8, r0 | 19.03 / 16.20 | 5.27 / 24.36 | 0.34 / 7.16 | 61.97 / 50.50 |
| H8, r1 | 19.94 / 17.58 | 5.25 / 24.37 | 0.34 / 7.20 | 64.62 / 50.44 |
| H16, r0 | 29.34 / 28.11 | 7.92 / 47.63 | 0.53 / 7.10 | 88.40 / 82.88 |


The fixture contains the 64 consumed prompt rows (`row`, `ids`) and two ordered request lists (`row`, `repeat`, `ids`) with 32 generated token IDs per request. Its `source.json` records the original token manifest, both unmodified stock rollout log hashes, the input parquet hash, hashes of the extracted files and the source checkpoint shards. The extracted fixture reproduced every original ordered ID and prompt length on both waves. A B200 rerun of H8/r0 reproduced all 33 input tensor hashes, every stock output/state error, all physical comparison sizes and all chunk-close counts. [Fixture and provenance](fixtures/glm53-kda-gsm8k-two-waves.zip) · [Nine-round raw event samples, device intervals and commands](glm53-flash-bf16-attention-native.jsonl)

With the pinned runtime and official slice from the four-node runbook, set `slice` to the local checkpoint directory and `PY` to the runtime's Python. From the IsoExec checkout, run the following on a free B200. Omit `--profile` for the timing and correctness graphs alone.

```bash
temp=$(mktemp -d)
artifact=docs/fixtures/glm53-kda-gsm8k-two-waves.zip
echo "1089a735fb810efa4ac14b407b46b21a874f72cfdc022a3ef6ee78e335cfcc6b  $artifact" | sha256sum -c -
"$PY" -m zipfile -e "$artifact" "$temp"
git worktree add --detach "$temp/frozen" 8b38defe586330e7def91d66abb79937b88ea1c3
for heads in 16 8; do
    for wave in r0 r1; do
        "$PY" scripts/bench_glm_flash_bf16_attention_kda_trajectory.py \
            --checkpoint "$slice" --control-tree "$temp/frozen" --heads "$heads" \
            --prompts "$temp/prompts.json" --trajectory "$temp/bs128-$wave-trajectories.jsonl" \
            --batch 128 --steps 32 --rounds 9 --profile
    done
done
```

### Warp-owned value tiles in the BF16 KDA decode state kernel

Each warp now owns eight fixed value columns through the complete U, W/Q boundary products, BF16 D publication and output contraction. Its two-register B fragment replaces a four-register fragment that spanned two output tiles. The warp reads its own D columns after a warp barrier. At a 64-token close, the CTA synchronizes before folding the new D row into the boundary state. Every tensor-core K16 chain, BF16 rounding point, FP32 boundary value and stored record field retains its policy order. The released state function has 48 static HMMA instructions and three CTA barriers versus 64 and four in the preceding function. Threads still read the same physical open record and write the same closing state.

The first five independent comparison runs cover a synchronously checked one-head smoke, all 64 prefix residues at H8 and H16 over 66 more steps, and rolling B79/H16 and B167/H8 batches including masked and reactivated slots. The tests compare all BF16 outputs, every field of the physical FP32/BF16 state record and convolution window against the independently built 8b38defe CUDA. A separate whole-sequence trainer program checks live outputs and recovered FP32 states. The final checkout also passed 100 host tests.

The real-input rows below use the two preceding four-layer GSM8K waves, official layer-0 BF16 inputs, and a rotating order across nine clean complete graph replays. Every local FP32 output and full final cache matched frozen. The two synthetic rolling batches and two cold-cache controls below them use independently seeded activations. All times are median microseconds per complete local KDA decode step through O. The final column is relative to stock vLLM at the same geometry and inputs.

| Input, geometry | Frozen µs | Warp-owned µs | Stock µs | Warp-owned / stock |
| --- | ---: | ---: | ---: | ---: |
| GSM8K r0, B128/H16 | 86.66 | 85.73 | 81.67 | 1.050× |
| GSM8K r1, B128/H16 | 90.08 | 88.99 | 81.09 | 1.098× |
| GSM8K r0, B128/H8 | 60.74 | 59.97 | 49.54 | 1.211× |
| GSM8K r1, B128/H8 | 62.78 | 62.66 | 49.54 | 1.265× |
| Rolling, B128/H16 | 98.48 | 97.85 | 84.47 | 1.158× |
| Rolling, B128/H8 | 70.42 | 70.83 | 53.41 | 1.326× |
| Rolling, B79/H16 | 77.83 | 77.12 | 67.52 | 1.142× |
| Cold cache, all close, B79/H16 | 176.10 | 176.10 | 71.68 | 2.457× |
| Cold cache, mixed, B79/H16 | 86.02 | 83.94 | 69.60 | 1.206× |

The actual four-layer single-B200 vLLM scheduler ran three B128×32 waves per implementation with the same required kernel hooks, chunked prefill, piecewise graphs and prefix caching. Each wave produced the registered 4,096-token and selected-FP32-logprob hash. The cold, hot-prefix and reset checks also matched a full trainer oracle. The three observed wall intervals in seconds were 0.450, 0.388, 0.396 with warp ownership and 0.442, 0.408, 0.438 with the prior state kernel. These are single-card, four-layer qualification waves.

The source was built with the pinned PyTorch 2.14/cu130 runtime, CUDA 13.2, sm_100a, CL64, FTZ off and FMA contraction disabled. The production KDA content key is `586280f7338bcaa58b77032f`; the measured shared library SHA-256 is `ae42a582d01b36e68fa798b79b5d017324efd3ddfa783a6ecd16aa526be6a8e8`. The CUDA source digest including the shared convolution header is `8188b90154ce0b7e679f4ea183ec704e347e3f84a4edf57c487cf80bbecf8400`. The ABI retains the 189,456-byte per-head record and 106,256-byte private carry. Use the fixture command above for whole-layer replay and the following additional independent oracles. [Raw timings, exact commands and machine code counts](glm53-flash-bf16-attention-native.jsonl)

```bash
for case in smoke tp8 tp4 rolling79 rolling167; do
    "$PY" scripts/bench_glm_flash_bf16_attention_kda_source_oracle.py \
        --control-tree "$temp/frozen" --case "$case" --convolution
done
```

A separate experiment used CUDA programmatic dependent launch between the row and state kernels to start reading the independent boundary plane early. The state consumer waited for the row producer before reading its output. All five independent oracle cases passed. The two activities overlapped, but end-to-end layer time increased. On the same real trajectories at H16 r0, H16 r1 and H8 r0, the control / early-launch / stock times were 86.65/98.34/81.67, 90.08/102.15/81.09, 60.74/64.06/49.66 µs. The default retains an ordinary row-to-state dependency.

### Sparse BF16 trainer backward with coalesced key gathering

The retained trainer VJP at H16/T863 initially took 1898.14 µs against 1624.80 µs for Megatron (1.168×). Trimming the leading causal rectangle at a 64-slot boundary reduced that paired ratio to 1.047× (1862.62 / 1778.53 µs). Profiling the latter still attributed 300.38 µs to two ATen gathers. The next change uses a warp to read a selected BF16 key as aligned 128-bit words and stream the same words into the packed GEMM operand. It accepts arbitrary indices and row strides with a contiguous slot axis, including repeated keys and negative pads. The gather keeps the prior clamp-to-key-zero behavior. The following score, dQ, dK/dV GEMMs and the ordered FP32 key reduction keep their original inputs and execution order. The dispatch depends on operand dtype, geometry, alignment and stride. [Gather implementation](../isoexec/ops/attention/sparse_sm100/csrc/bwd/bwd.cu) · [Original three-provider receipts, every interval and CUPTI launch](glm53-flash-bf16-attention-native.jsonl)

A single B200 alternated three implementations using the same inputs, saved forward tensors and output cotangent. Control uses the half-band execution with ATen's gather. The stock scope is Megatron's unfused absorbed DSA, including its query absorption and value-up. Each median below uses nine uncontended intervals of a retained backward. The separate CUPTI sample sums the time of all gathers in that backward. Timings are microseconds.

| Local heads / tokens | Half-band control | Coalesced gather | Stock | Coalesced / control | Coalesced / stock | Gather kernels, control / coalesced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H8 / 383 | 1134.50 | 1125.28 | 1546.21 | 0.992× | 0.728× | 60.35 / 23.97 |
| H16 / 863 | 1973.60 | 1816.03 | 2113.57 | 0.920× | 0.859× | 299.39 / 100.03 |
| H16 / 977 | 2171.04 | 1874.56 | 2117.66 | 0.863× | 0.885× | 383.71 / 123.71 |
| H32 / 1181 | 2882.18 | 2537.86 | 4838.66 | 0.881× | 0.525× | 508.83 / 166.21 |
| H16 / 1699 | 4344.51 | 3617.66 | 4883.39 | 0.833× | 0.741× | 962.20 / 311.33 |

Two additional H16 runs used the final guarded build. Both lengths ran back to back on physical B200 0. Each had nine uncontended rounds for every provider and an independent CUPTI sample. The two benchmark records identify the same loaded shared-library SHA-256.

| Local heads / tokens | Half-band control | Coalesced gather | Stock | Coalesced / control | Coalesced / stock | Gather kernels, control / coalesced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H16 / 512 | 1190.72 | 1090.91 | 1361.06 | 0.916× | 0.802× | 104.99 / 37.86 |
| H16 / 1536 | 3695.97 | 3150.24 | 3502.85 | 0.852× | 0.899× | 818.27 / 261.63 |

Every row matched the control's output, dQ, dlatent and dweights byte for byte. Additional independent-process runs with two distinct CUDA binaries matched SHA-256 for all 35,056,128 output/gradient elements at H8/H16/H64 with BF16 and FP8 caches. The standalone gather test covers pitched indices, offset key storage, partial warps, both zeros, infinities and NaN payloads. The emitted gather SASS has 128-bit loads and stores with no atomics. Measurements cover seeded BF16 trainer inputs and a single rank. The smallest full backward changed by 0.8%; the four larger ones sped up by 8.0–16.7% against the common half-band control. [Three-way comparison and independent checks](glm53-flash-bf16-attention-native.jsonl)

The public gather binding scopes allocations and launches to the CUDA device of the input keys and restores the caller's device. Its vector kernel requires int32 indices, contiguous BF16 keys aligned to 16 bytes, a contiguous index slot axis, an eight-element feature multiple and a representable CUDA grid. Other supported strided inputs and int64 indices use ATen. Key dimensions above signed int32 promote indices to int64 in the fallback. The batched sparse backward already requires its canonical member lists to be int32. Five single-GPU guard and word tests passed, including an actual shape with more than 2^31 key rows and zero feature storage. Compile-time tests cover both sides of the grid and int32 limits. A separate two-B200 test passed on physical devices 3 and 5. It set the caller’s current device to one GPU, submitted both operands on the other, then verified the result and the restored caller device.

The final shared library is identified by SHA-256 beginning with 5be45d3c, and the original measured build by ee130299. A disassembly comparison covered all 512 gather-kernel instructions. Four immediates changed from 41 to 43, the source line carried into the invalid-index assertion. All other gather instructions matched exactly. The original private candidate's data movement, the final production-length checks and the host guard use distinct source and binary IDs in the ledger. [Guard cases and disassembly differences](glm53-flash-bf16-attention-native.jsonl)

Reproduce on one allocated B200 with the pinned trainer runtime. The benchmark loads the control Python function from the specified worktree. It uses identical contraction kernels for both timed IsoExec arms and checks all three gradients and the forward output before timing.

~~~bash
git worktree add --detach "$RUN_ROOT/sparse-half" eb38ced3f84dd17c1e24b5ba82fd4bf9e5ef7c72
git worktree add --detach "$RUN_ROOT/sparse-gather" 16db0ce79b0f80b0543d4d66f7d8c6464db93d39
cd "$RUN_ROOT/sparse-gather"
export PYTHONPATH="$PWD"
"$PY" -m pytest -q isoexec/ops/attention/sparse_sm100/tests/test_bwd_gpu.py::test_gather_keys_matches_every_bf16_bit
while read -r heads tokens; do
  "$PY" scripts/bench_glm_flash_bf16_attention_sparse_gather.py --control-tree "$RUN_ROOT/sparse-half" --heads "$heads" --tokens "$tokens" --rounds 9
done <<'SHAPES'
8 383
16 512
16 863
16 977
32 1181
16 1536
16 1699
SHAPES
~~~

## Matched B200 serving stages and trainer selection

Each entry is the median of nine uncontended, alternating eager CUDA-event intervals, in microseconds. Decode uses 64 independent requests and one query each. Prefill uses eight requests of 128 query tokens. Both share H16 and D128 for KDA and 32 index heads for selection. Eager intervals include any device idle time between Python-dispatched kernels. For captured sparse selection use the graph timings above. [Native bindings, clean masks, error and per-round values](glm53-flash-bf16-attention-native.jsonl)

| Region | Decode IsoExec / stock | Prefill IsoExec / stock | Values checked |
| --- | ---: | ---: | --- |
| Width-4 Q/K/V convolution | 103.65 / 200.93 | 83.04 / 232.38 | Decode activations matched exactly. Prefill relative L2 was 6.89e-6, max abs 0.015625. |
| KDA group of input projections through F-B/G-B | 251.81 / 195.07 | 259.07 / 228.54 | All four BF16 results matched the stock merged-input and two up-projections on these operands. IsoExec used the explicit projections in this control. |
| Full scored selector vs stock logical fill at C512 | 248.61 / 201.12 | 180.67 / 166.53 | All 64 or 1024 membership sets matched; the separate IsoExec check verified emitted physical order, ties and empty rows. |
| Index K/gate write, pooled write and raw tail maintenance | 183.97 / 196.80 | 111.97 / 388.16 | Raw tail K/gate matched stock. The IsoExec pooled keys are BF16 and stock uses Hadamard transform, FP8 and FP32 scale. The latent append is a separate operation. |

At B1×T512, H16, the trainer width-four convolution used 57.25 / 1479.39 µs in forward and 471.30 / 1590.78 µs in retained backward (IsoExec / FLA). These eager intervals include the three separately invoked stock Q/K/V convolutions. Forward relative L2 was 9.60e-6 and the input and weight gradient relative L2 values were 0.00123 and 0.00170.

The H16 trainer KDA core at B1×T512 took 235.07 / 1341.57 µs (IsoExec / FLA) in forward and 832.80 / 1831.58 µs in retained backward. These are eager event intervals with the FLA `chunk_kda` binding, seeded BF16 activations and no projections, optimizer or collective. Forward output relative L2 was 0.00501. All repeated IsoExec output and gradient tensors passed the byte comparison. [Raw gradient errors by operand](glm53-flash-bf16-attention-native.jsonl)

At B1×T512 and H16, the trainer's absorbed sparse attention took 212.61 / 1679.62 µs in forward and 3116.48 / 1421.22 µs in retained backward. The control uses Megatron's `_unfused_absorbed_dsa_fn` with its query absorption and value-up projections. Forward relative L2 was 0.00354, and the query, latent and weight gradient relative L2 values were 0.00430, 0.00372 and 0.00388. Each number uses nine clean eager intervals with identical selected lists. The retained backward remains 2.19× stock for this shape. [Gradient tensors, repeats and native binding](glm53-flash-bf16-attention-native.jsonl)

At B1×T512 the trainer selector took 151.17 µs versus 1384.54 µs for Megatron's `fused_qk_topk_kpool`. All 512 selected membership sets matched. The discrete selector has no LM-loss VJP. Each row in this table also checked repeated IsoExec bits. In the separate live-length experiment for official sparse layer 3 at H16, B64/C512, scored selection took 180.04 µs and direct selection plus live leaf lengths took 127.18 µs on graphs. The tested local layer ends before the O projection. That earlier accepted selector used the fixed table width. The qualified variable-length implementation below retains its member order. [Full checkpoint-layer comparison](glm53-flash-bf16-attention-native.jsonl)

## Per-request lengths in the BF16 sparse attention kernel

For direct causal membership at table capacity ≤2048, each query already has its visible token count on device. The sparse kernel now uses this count to bound the scheduled 64-slot blocks. Its persistent plan accepts varying query lengths. A row with fewer than 65 visible slots runs two physical blocks to preserve the existing Q/O pipeline. Invalid lanes contribute the same masked values as the fixed-width computation. The FP8 and two-cache routes retain their existing plan selection.

| Rank-local sparse core | Fixed 2048-slot capacity µs | Persistent with live lengths µs | Stock FlashInfer µs |
| --- | ---: | ---: | ---: |
| H16, 64 decode queries, C512 | 41.23 | 16.47 | 27.11 |
| H8, 64 decode queries, C512 | 41.17 | 16.22 | 26.93 |
| H16, 64 decode queries, C1536 | 41.64 | 33.34 | 68.26 |
| H8, 64 decode queries, C1536 | 41.64 | 33.26 | 65.87 |
| H16, 64 decode queries, C2048 | 43.37 | 43.32 | 82.93 |
| H16, 256 prefill queries ending at C512 | 112.54 | 24.88 | 32.58 |

Each row is the clean median of nine alternating CUDA-graph intervals on one B200 with BF16 queries and KV. Decode uses disjoint pages for each request. Prefill queries have different causal lengths in one sequence. The comparison covers the sparse attention leaf after Q absorption and before the V/O projections. The graph also ran with a shorter context and checked every output and LSE bit against the fixed-width policy. The earlier live-length one-CTA plan took 53.58 µs at H16 C2048; the persistent plan addresses that full-context regression. [Measured round samples, native errors and raw-log SHA-256 values](glm53-flash-bf16-attention-native.jsonl)

The captured 161-row H8/H16 test varied live lengths from zero to 2048 across replays and filled the unused index slots with valid addresses. It compared the persistent result and FP32 LSE against the one-CTA fixed-width result with explicit masks. The full absorbed path separately checked its four returned tensors on shared permuted pages. The released four-layer GSM8K scheduler test matched the original SHA-256 over all 2048 output-token IDs and FP32 logprob bits, `fa7d2c65094ef2d5b11f15f40495859bc1afa75c631450a99e4b846cda8a6bc1`. It observed live lengths on 67 calls, including seven captures and query counts up to 256. The cold, warm and cache-reset outputs also matched the independent trainer oracle. [Scheduler and test receipts](glm53-flash-bf16-attention-native.jsonl)

Use the runtime's Python and the prepared slice and prompts from the scheduler section below.

```bash
for h in 16 8; do
  for c in 512 1536; do
    "$PY" scripts/bench_glm_flash_sparse.py --kv bf16 --native --compare-live --decode --heads "$h" --rows 64 --context "$c" --table-context 2048
  done
done
"$PY" scripts/bench_glm_flash_sparse.py --kv bf16 --native --compare-live --decode --heads 16 --rows 64 --context 2048 --table-context 2048
"$PY" scripts/bench_glm_flash_sparse.py --kv bf16 --native --compare-live --heads 16 --rows 256 --context 512 --table-context 2048
"$PY" -m pytest -q isoexec/ops/attention/sparse_sm100/tests/test_dualrail_persist_gpu.py::test_bf16_persistent_variable_lengths_graph isoexec/ops/attention/glm_kpool_sm100/tests/test_absorbed_gpu.py::test_live_causal_length_replays_match_all_fixed_width_outputs
"$PY" scripts/bench_glm_flash_bf16_attention_scheduler.py --expect causal --expect-length live --checkpoint "$slice" --requests 64 --gsm-inputs "$inputs"
```

## BF16 short-context selection in the scheduler

The production change at `d9434e41` uses direct physical member generation when the release weights and sparse cache are BF16 and the request page table covers at most 2048 tokens. Wider tables use the scored selection during both capture and replay. The source control is `1ad3b92e`. The qualification uses actual vLLM V2 scheduling on one B200 with the byte-preserving official first four layers. Those layers include one sparse layer, three KDA layers, three dense FFNs and one routed FFN. Training updates, TP communication and the other 41 layers require the full-model benchmark.

| Matched scheduler condition | Scored members | Direct causal members |
| --- | ---: | ---: |
| GSM8K prompts × generated tokens | 64 × 32 | 64 × 32 |
| Maximum simultaneous scheduled requests | 64 | 64 |
| Observed selector calls / during capture | 67 / 7 | 67 / 7 |
| Maximum rows / observed page table width | 256 / 32 pages | 256 / 32 pages |
| Cold / warm shared-prefix matches | 0 / 192 tokens per request | 0 / 192 tokens per request |
| Real piecewise replays in the synthetic cold/warm checks | 6 | 6 |

Both arms returned the same SHA-256 over all 2048 GSM8K token IDs and corresponding FP32 logprob bits, `fa7d2c65094ef2d5b11f15f40495859bc1afa75c631450a99e4b846cda8a6bc1`. SHA-256 over the complete prepared input file was `616e23ae58e65221691d648e6fc38ae6c066fb2dfd17603beb18dff87725a275`. The cold/warm/reset/repeat test also checked two independent nine-token sequences against the trainer oracle through every token and logprob bit. Real replayed graphs contained GPU kernel nodes. These are scheduler-correctness receipts. Full-model timing uses the separate four-GPU rollout benchmark. [Source revisions, per-arm commands, values and raw-log hashes](glm53-flash-bf16-attention-native.jsonl)

Use the four-node runbook's official model, pinned environment, and generated GSM8K train parquet. Create `SCORED_TREE` at the control and point `CAUSAL_TREE` at a checkout containing the production patch and test harness (`70551367` or a descendant). Run the exact same test script against each imported implementation.

```bash
export CUDA_VISIBLE_DEVICES="${ALLOCATED_GPU:?}" HF_HUB_OFFLINE=1 FLA_TILELANG=0
export CUDA_DEVICE_MAX_CONNECTIONS=1 VLLM_PLUGINS=
mkdir -p "$RUN_ROOT/selector"
slice="$RUN_ROOT/selector/official-l4"
inputs="$RUN_ROOT/selector/gsm8k.json"
"$PY" "$CAUSAL_TREE/examples/prepare_glm53_slice.py" --source "$BF16_MODEL" --layers 0,1,2,3 --out "$slice"
"$PY" "$CAUSAL_TREE/examples/bench_glm53_bf16_rollout.py" prepare --checkpoint "$BF16_MODEL" --parquet "$DATA_DIR/train.parquet" --output "$inputs"
test_script="$CAUSAL_TREE/scripts/bench_glm_flash_bf16_attention_scheduler.py"
for arm in scored causal; do
  tree="$SCORED_TREE"
  if [ "$arm" = causal ]; then tree="$CAUSAL_TREE"; fi
  (cd "$tree" && PYTHONPATH="$tree:$CODE/SkyRL" "$PY" "$test_script" --expect "$arm" --checkpoint "$slice" --requests 64 --gsm-inputs "$inputs") > "$RUN_ROOT/selector/$arm.log" 2>&1 || exit 1
done
```

## Run on one allocated B200

Use the setup and pinned environment in the four-node instructions. Set `PYTHONPATH` to the audited IsoExec checkout and the public SkyRL fork. Run from the repository root with one visible GPU. Every tested head count measures a rank-local shard; TP4/8 communication and prefix-copy scheduling require running engines at those degrees. Use a separate process per cell so one unsupported native shape records a failure and leaves other cells runnable.

```bash
export PYTHONPATH="$PWD:$CODE/SkyRL${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${ALLOCATED_GPU:?}"
PY=${PY:?}
mkdir -p "$RUN_ROOT/attention"
A=scripts/bench_glm_flash_bf16_attention.py
for h in 16 8; do
  for n in 1 8 16 64 128; do
    "$PY" "$A" projection decode --heads "$h" --batch "$n"
    "$PY" "$A" conv decode --heads "$h" --batch "$n"
    for open in 0 63; do
      "$PY" "$A" kda decode --heads "$h" --batch "$n" --open-rows "$open"
    done
    "$PY" "$A" short-select decode --heads "$h" --batch "$n" --context 512
    for ctx in 511 512; do
      "$PY" "$A" index-cache decode --heads "$h" --batch "$n" --context "$ctx"
    done
    "$PY" scripts/bench_glm_flash_sparse.py --kv bf16 --native --decode --heads "$h" --rows "$n" --context 512
  done
  for op in kda conv projection index-cache short-select; do
    "$PY" "$A" "$op" prefill --heads "$h" --batch 8 --tokens 128 --context 512
  done
  "$PY" scripts/bench_glm_flash_sparse.py --kv bf16 --native --heads "$h" --rows 256 --context 512
done >"$RUN_ROOT/attention/rollout.log" 2>&1

for t in 192 512 1536; do
  for op in kda conv absorbed; do
    "$PY" "$A" "$op" train --heads 16 --tokens "$t"
    "$PY" "$A" "$op" train --heads 16 --tokens "$t" --backward
  done
  "$PY" "$A" selector train --heads 16 --tokens "$t"
done >"$RUN_ROOT/attention/train.log" 2>&1
```

Gate norm uses stock vLLM’s explicit CUDA implementation during rollout and the pinned FLA module during training. The stock CUDA engine kernels for both norm and decode convolution overwrite their inputs in place. The harness restores their operands outside the timed region. The stage runner uses paired seeded synthetic operands, alternating eager CUDA-event timings, matching initial decode states, and bitwise checks on IsoExec repeated outputs or gradients. It reports cross-provider errors separately. A backward timing uses retained forward intermediates and excludes the forward pass. Native KDA prefill excludes checkpoint export/scatter; sparse selection starts after projections and excludes page translation on native. The index-cache timing includes K/gate write, pool compression/write and raw tail maintenance; the formats differ by construction. It excludes the latent cache write. The sparse leaf runner uses CUDA graph replays, verifies plan-invariant output and LSE on two inputs and reports native output error. Exclude rounds with known co-tenants; zero clean rounds yield no speed ratio. Capture release versions, clock, effective native backend, model ID, actual engine row/context histogram and raw logs along with any acceptance number.

Pending coverage includes the graph compiler’s fused native gated-norm region, output TP reduction, trainer TE projection VJPs, full native long-context paged indexer and cache hand-off on prefix reuse, native KDA checkpoint export, and the two-provider multi-rank attention block with actual checkpoint-derived activations. Whole rollout and SkyRL training time come from the paired full-model jobs.


## BF16 projections before the sparse selector

Q-A and KV-A, the pool gate and the index projections here use identical weights on every tensor rank. Native vLLM fuses the Q/KV input projection, fuses the Q/KV norms, and computes index keys and scores through its own combined key projection and FP32 score GEMM. The pool gate is the released checkpoint’s compression gate. Q/KV norm isolation supplies each arm with pitched views of a packed projection. The existing separate IsoExec input GEMMs produce compact rows in the full layer. The Q/KV norm column on its own therefore characterizes the pitched input boundary. The scored index path is used when the selector needs ranking. Short-context rollout omits its query and score projection.

Every native graph was captured before the process-wide IsoExec ATen registration. The stock arm selected the default unquantized vLLM GEMM with batch invariance disabled, consistent with the native model. Each row below is the ratio of the medians from nine uncontended rounds. The benchmark also replays changed inputs and checks against a floating-point reference. The physical device and individual times are in the ledger. [Measurement script](../scripts/bench_sparse_token_projections.py) · [Stock and scheduled times](glm53-flash-bf16-attention-native.jsonl)

| Rows | Q-A and KV-A | Q/KV RMS, pitched | Pool gate | Index query | Key, score and key norm |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 37 | 1.981× | 1.945× | 1.181× | 1.313× | 0.989× |
| 128 | 1.977× | 2.283× | 1.004× | 1.297× | 0.939× |
| 259 | 1.529× | 2.612× | 1.005× | 1.027× | 0.772× |
| 641 | 1.572× | 2.842× | 1.016× | 1.251× | 0.618× |
| 1536 | 1.491× | 2.270× | 1.136× | 1.122× | 0.454× |
