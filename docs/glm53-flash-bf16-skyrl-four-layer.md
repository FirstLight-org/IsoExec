# GLM-5.3-Flash BF16 four-layer SkyRL serving qualification

A physical B200 served released BF16 decoder layers 0–3, the embedding and the final head through SkyRL’s production inference client, Rust consistent-hash router and vLLM server. Each arm served 13 independent GSM8K requests, returning 44 sampled tokens with finite logprobs. Both workers reported the expected model class, four layer IDs, layer 3 routed-expert provider and singleton TP/EP membership. The IsoExec worker also passed the arithmetic program check for its four declared layers. [Harness, checkpoint requirements and command](glm53-flash-bf16-skyrl-serving.md)

## Request and model evidence

The pinned SkyRL commit was `2a736b05`. The four-layer checkpoint index SHA-256 was `e4ed5b06a397c1c6d03d3663bc8ee8b5517e1d66aa6d3151dc524ae0058782c8`. Both backends used the same 2 GiB BF16 cache, 256-token prefill budget and four sequence slots. Each sent four warm-up requests capped at two generated tokens, two waves of four requests capped at four generated tokens, then a single four-token request. The three measured waves each began with a successful cache reset. Each sample used its own HTTP request, with the recipe engine seed 42 and no request-level seed.

Both engines captured FULL and PIECEWISE CUDA graphs at sizes 1, 2 and 4. The IsoExec cumulative dispatch sample at step 16 recorded eight FULL and eight eager steps. Before the last measured wave it reported 12 prefills, five prefix-cache hits and 384 cached tokens. Checking actual PIECEWISE replay at production prefill sizes requires a larger capture range and matching scheduled shapes.

## Initial timed waves on December 1, 2026

| Serving revision | Arm | B200 | Startup (s) | BS4 wave 1 (s) | BS4 wave 2 (s) | BS4 aggregate (tok/s) | BS1 (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1d0453fc` | Native | 3 | 143.73 | 0.377 | 0.137 | 62.37 | 50.90 |
| `1d0453fc` | IsoExec | 4 | 146.52 | 4.053 | 0.067 | 7.77 | 60.41 |

Both primary waves returned 16 tokens per arm. Elapsed time covers `RemoteInferenceClient.generate`, including HTTP and local detokenization. These first samples span different physical cards and show substantial cold-wave variance. The tested workload has four layers, four requests and four generated tokens per request. Full-model throughput at production lengths and four-node training each require their own measurement. These initial launchers left EngineCore workers alive after the frontend returned. The affected process groups were identified and cleaned up. Revision `bb9b7fde` introduced scoped descendant reaping in the shared launcher. [Per-request tokens, scores, times, worker identity and source hashes](glm53-flash-bf16-skyrl-four-layer-1d0453fc.jsonl)

## Serving scores versus the BF16 trainer

The direct IsoExec trainer recomputed every returned score on the exact prompt and generated prefix from the IsoExec HTTP run. All 44 sampled-token logprobs matched bitwise as FP32 across the 13 trajectories, with maximum absolute difference 0 nats. The hash of the little-endian returned FP32 scores in request order was `14b8abe0e332dda41722a371b9b5b69dcfeed6d598240abbff435a90689cc004`. This comparison covers sampled-token scoring at the initial checkpoint. Sampling uses vLLM’s B200 path, with the IsoExec row-wise logprob hook for the returned score. The recipe's unseeded request contract permits different trajectories in independent runs. [Per-trajectory receipt and trainer comparison](glm53-flash-bf16-skyrl-four-layer-1d0453fc.jsonl)

The same IsoExec trainer also scored all 44 tokens from the stock server's own independently generated trajectories. All 44 stock wire FP32 words differed, with maximum absolute difference 0.05720115 nats. The comparison crosses the stock serving and IsoExec training numerical programs. Evaluating stock serving consistency with stock training requires a stock Megatron forward. [Native trajectory replay](glm53-flash-bf16-skyrl-four-layer-1d0453fc.jsonl)

## Same-card rerun with automatic worker cleanup

Both runs at `bb9b7fde` completed on physical B200 5, UUID `GPU-087b0f09-0d22-7908-e4cb-bb49fd81a455`, with the same weights, prompts, limits, server settings and 13 successful generation responses per arm.

| Arm | Startup (s) | BS4 wave 1 (s) | BS4 wave 2 (s) | BS4 aggregate (tok/s) | BS1 (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 91.61 | 0.141 | 0.440 | 55.11 | 45.42 |
| IsoExec | 70.93 | 0.083 | 0.069 | 211.04 | 58.78 |

Each primary wave generated 16 tokens and each BS1 request generated four. The warm-ups took 2.753 s and 0.365 s for native and IsoExec respectively, outside the aggregate. Relative BS4 throughput changed direction between the two recorded pairs. These observations establish a working serving path and quantify run-to-run variation at this short length. A 45-layer production-length comparison needs its own runs. At the IsoExec worker's step-16 sample, seven dispatches used FULL graphs and nine used eager execution. There were five prefix-cache hits out of 12 prefills, totaling 384 cached tokens, at the third reset. [Same-card sampled trajectories, worker identity, times and teardown receipts](glm53-flash-bf16-skyrl-four-layer-bb9b7fde.jsonl)

On successful return the supervisor reaped six known descendants in the IsoExec run and four in the native run. It delivered TERM to the server first and used KILL to clear descendants still alive after the grace period. The supervisor had no children left, and independent process-group and NVML checks each found zero remaining owned processes for both runs. A follow-up scan covered all 14 historical attempts on devices 3, 4 and 5, including preemptions. It matched 29 known process IDs, the recorded group IDs and each attempt’s exact observer/output directory against live processes and the assigned GPUs. Zero matched. [All-attempt lifecycle audit](glm53-flash-bf16-skyrl-owned-gpu-audit.json)

The same-card IsoExec run sampled different token IDs from the initial run at 42 of 44 aligned positions. Replaying the new 13 trajectories through the four-layer IsoExec trainer independently matched all 44 returned FP32 scores, with maximum absolute difference 0 nats. In the same-card stock run the cross-program replay again differed on 44 of 44 scores, with maximum absolute difference 0.05720115 nats. Both wire hashes and exact per-trajectory IDs match the corresponding serving records. Across both IsoExec runs the trainer reproduced 88 of 88 returned scores from 26 requests. [Matching trajectory and trainer receipts](glm53-flash-bf16-skyrl-four-layer-bb9b7fde.jsonl)

The public GSM8K recipe explicitly disables MoE routing replay in both arms. Its SkyRL client sends the ordinary token generation request. The upstream eight-node DAPO full-finetuning example defaults to returning expert routes via the packed SkyRL endpoint and replaying them in Megatron. These qualification runs exercise the GSM8K configuration. [GSM8K recipe](../examples/run_glm53_flash_gsm8k.py) and [pinned DAPO recipe](https://github.com/zanderjiang/SkyRL/blob/2a736b05d00627d31abec33c288bd5f68bbb32f2/examples/train/glm5_3_flash/run_dapo_glm5p3_flash_fullft_sync_8node.sh#L49)

## Backward through the sampled-token loss

On one B200 the four-layer BF16 trainer replayed two independent requests from the routed SkyRL qualification, including their sampled tokens. The padded training batch had sequence lengths 53 and 132. The four sampled FP32 scores matched the serving receipt. Differentiating their mean negative log probability produced 118,523,904 BF16 elements across the input of the sparse attention block and its seven named trainable tensors. All eight tensors matched the previous implementation bit for bit in two independent processes loading different CUDA binaries. This check exercises the language-model loss and the sparse attention backward. It covers one rank, four layers and one loss evaluation. [Gradient hashes and native machine-code inventory](glm53-flash-bf16-sparse-training-replay.json) · [Replay script](../scripts/check_glm_flash_sparse_training_replay.py)

To compare two checkouts with an existing four-layer serving receipt, run the following command from the candidate checkout. The inputs file must be the tokenized prompts that produced the receipt.

```bash
python scripts/check_glm_flash_sparse_training_replay.py --serving "$SERVING_DIR" \
  --inputs "$PROMPT_MANIFEST" "$BASELINE_CHECKOUT" "$CANDIDATE_CHECKOUT"
```

## Directly allocated BF16 expert projections

The official four-layer serving run at `c5fe3e83` allocated the named expert gate/up and down weights as contiguous bank slices before checkpoint loading. Thirteen real SkyRL generate requests completed, including warmup, two BS4 rounds, reset and BS1. Independent four-layer teacher recomputation matched all 44 returned FP32 scores, maximum absolute error 0 nats, SHA-256 `106d22b585253b58dc269449b10b4ff8489d1abcec76bb33916525269fcc7c62`. These are composition and numerical checks. The 45-layer four-GPU throughput comparison is pending.

## Same-card check with both handoff revisions

The four-layer HTTP check used IsoExec `34b376d1` and SkyRL `b14c403f` on the same physical B200. Both arms returned 16 generated tokens in each BS4 wave and four tokens at BS1.

| Arm | BS4 first wave (s) | BS4 second wave (s) | BS4 pooled generated tok/s | BS1 generated tok/s |
| --- | ---: | ---: | ---: | ---: |
| Native | 0.142915 | 0.158804 | 106.06 | 43.87 |
| IsoExec | 0.188863 | 0.087614 | 115.74 | 57.03 |

The IsoExec trainer rescored each arm's own trajectories using its served prefix. All 44 IsoExec FP32 scores matched bitwise with maximum error zero. Its scores on the native arm's 44 tokens differed from all 44 native HTTP scores, with maximum absolute difference 0.05720115 nats. Native used processed logprobs and IsoExec used raw policy logprobs. Both arms replayed FULL graphs on real requests of sizes 1, 2 and 4. Native also replayed PIECEWISE. IsoExec captured PIECEWISE and the observed short requests replayed FULL. The two BS4 waves span 84.72–182.62 tok/s on IsoExec. The 45-layer BS128 throughput and the four-node optimizer steps require their own measurements. [Per-wave wall times, token IDs, returned scores, worker placement and graph modes](glm53-flash-bf16-skyrl-four-layer-34b376d1-b14c403f.jsonl)

## One-engine production concurrency on four released layers

The same B200 served both arms with 128 sequence slots, a 4,096-token prefill budget and 120 GiB reserved for BF16 cache. Each source prompt produced four independent SkyRL HTTP requests. The table pools all generated tokens and both wave times. Every request had a 32-token response cap. The two decode peaks show the largest count of simultaneous decode requests in each wave.

| Offered requests | Native tok/s | IsoExec tok/s | IsoExec/native seconds per token | Native decode peaks | IsoExec decode peaks | IsoExec teacher mismatches / audited tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 4,007.57 | 5,009.66 | 0.800 | 32 / 32 | 32 / 32 | 0 / 2,048 |
| 64 | 6,052.86 | 882.40 | 6.860 | 64 / 64 | 64 / 64 | 0 / 4,096 |
| 128 | 1,379.61 | 2,843.30 | 0.485 | 94 / 92 | 128 / 128 | 0 / 8,192 |

The native BS128 waves took 0.704 and 5.234 seconds. IsoExec BS64 took 0.260 and 4.382 seconds. GPU-worker and scheduler traces place multi-second gaps within execution in both arms. The independent IsoExec trainer replay matched all 14,336 sampled HTTP scores bit for bit across 448 requests. The production recipe allows natural EOS up to 1,024 generated tokens and uses four TP8 engines across four hosts. [Per-wave timing and scheduler records](glm53-flash-bf16-skyrl-four-layer-load-34b376d1-b14c403f.jsonl) · [Reproduction instructions](glm53-flash-bf16-skyrl-serving.md)

### Production response length at BS128

The same two workers each served two fresh waves of 128 requests with natural EOS and a 1,024-token response cap. Each wave used 32 distinct prompts with four independent samples per prompt. The two arms used the same prompt rows. The 512 requests of a full four-node update are distributed across four TP8 engines.

| Arm | First wave, tokens / seconds | Second wave, tokens / seconds | Pooled generated tok/s | Peak decoding per wave |
| --- | ---: | ---: | ---: | ---: |
| Native | 130,313 / 10.116 | 129,825 / 8.508 | 13,967.82 | 128 / 127 |
| IsoExec | 130,561 / 5.998 | 131,072 / 8.101 | 18,557.69 | 128 / 128 |

The pooled IsoExec/native time per generated token was 0.75267. Native scheduled at least 120 requests on 988 steps in each wave. IsoExec did so on 1,023 steps in each wave. Native had three natural stops and IsoExec had one. The teacher replayed all 256 IsoExec responses through the four-layer training forward. All 261,633 returned FP32 sampled log probabilities matched bit for bit, with a maximum absolute difference of zero. The four-layer checkpoint and local TP1 placement limit this measurement to serving on one GPU. [Production-length observations and engine identity](glm53-flash-bf16-skyrl-four-layer-load-34b376d1-b14c403f.jsonl)

The matched long-output sweeps at BS32 and BS64 reached the full offered decode width. Across BS32, BS64 and BS128, the trainer reproduced all 457,299 sampled scores for 448 IsoExec responses exactly. [Long-output throughput and replay counts by concurrency](glm53-flash-bf16-skyrl-four-layer-load.md)
