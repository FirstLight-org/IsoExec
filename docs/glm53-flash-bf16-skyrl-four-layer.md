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
