# Four-layer GLM-5.3-Flash BF16 SkyRL rollout at production concurrency

One B200 served decoder layers 0–3 of the released BF16 checkpoint, its embedding and its final head. SkyRL’s production client sent four independent samples per GSM8K prompt through its Rust router and vLLM server. The main load offered 128 requests from 32 prompts. Each paired comparison used the same physical B200 for both arms, with 120 GiB of cache, 128 sequence slots, chunked prefill, prefix caching and a 4,096-token scheduler budget. The worker captured FULL_AND_PIECEWISE graphs for sizes 1, 2, 4, 8, 16, 32, 64 and 128. The native routed layer selected `TrtLlmBf16ExpertsMonolithic`. Both services verified the loaded layers, and IsoExec verified the registered arithmetic program. [Measured waves, engine configuration and source revisions](glm53-flash-bf16-skyrl-four-layer-load-34b376d1-b14c403f.jsonl)

Both arms configured BF16 latent KV. The stock sparse selector stores its completed pooled index keys in FP8 with FP32 scales, and IsoExec keeps those pooled keys in BF16 under its declared program. With the same cache budget their workers reported capacities of 4,436,898 and 167,936 tokens respectively. Both capacities covered the measured 128 prompts and completions. [Attention and cache measurements](glm53-flash-bf16-attention.md)

The source revisions were IsoExec `34b376d1`, SkyRL `b14c403f` and the serving harness `018a099a`. Each wave began with a successful prefix-cache reset. A separate 128-request warm-up generated up to 32 tokens per response. The 32-token control ran all six waves in one service per arm. The 1,024-token profile first ran the two BS128 waves on each arm, then started fresh services with the same warm-up for BS32 and BS64. Elapsed time covers the SkyRL client generation call, including HTTP and local detokenization. Both services recorded completed graph submissions and each nonempty scheduler step during timing. Periodic external NVML and host sampling began near the end of the native long BS128 session and continued for the later sessions. The evidence records its coverage. [Launch and comparison commands](glm53-flash-bf16-skyrl-serving.md)

| Output cap | Offered requests | Native tokens/s | IsoExec tokens/s | IsoExec/native time per token | Peak scheduled, native (waves 0 / 1) | Peak scheduled, IsoExec (waves 0 / 1) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 32 | 4,007.57 | 5,009.66 | 0.800× | 32 / 32 | 32 / 32 |
| 32 | 64 | 6,052.86 | 882.40 | 6.860× | 64 / 64 | 64 / 64 |
| 32 | 128 | 1,379.61 | 2,843.30 | 0.485× | 96 / 93 | 128 / 128 |
| 1,024 | 32 | 9,155.09 | 11,002.73 | 0.832× | 32 / 32 | 32 / 32 |
| 1,024 | 64 | 12,850.99 | 15,593.27 | 0.824× | 64 / 64 | 64 / 64 |
| 1,024 | 128 | 13,967.82 | 18,557.69 | 0.753× | 128 / 127 | 128 / 128 |

Each rate divides the sum of generated tokens by the sum of the two wave durations. Both arms occasionally paused for multiple seconds between consecutive engine scheduler calls. For example, the second 32-token BS64 wave on IsoExec took 4.382 s, including a 4.139 s interval between two 64-request decode batches. Its first wave took 0.260 s. The timing and actual-width histograms retain both waves for every size. [Per-wave elapsed time, scheduled widths, GPU graph modes and longest scheduler intervals](glm53-flash-bf16-skyrl-four-layer-load-34b376d1-b14c403f.jsonl)

The two 1,024-token BS128 waves produced 260,138 tokens on native in 18.624 s and 261,633 on IsoExec in 14.098 s. In each native wave, 988 steps scheduled at least 120 requests. Each IsoExec wave scheduled at least 120 requests in 1,023 of 1,027 steps. Three native responses and one IsoExec response stopped before the cap. These measurements cover a single engine and four physical model layers. The 45-layer model and the four-node trainer have separate acceptance runs. [Full-model serving and four-node training](glm53-flash-bf16-four-node.md)

## Trainer replay of sampled log probabilities

The numerical trainer at `34b376d1` independently rescored each generated token against the input and preceding output tokens received through the SkyRL HTTP interface. At the 1,024-token cap, all 457,299 returned FP32 log probabilities across 448 IsoExec responses matched bit for bit. BS32 contributed 65,024 scores, BS64 contributed 130,642, and BS128 contributed 261,633. The short-output control matched all 14,336 scores across another 448 responses. Each replay record includes the trajectory hash, hash of the wire scores and trainer revision. The four-node optimizer run measures full training-step performance separately. [Per-wave replay receipts](glm53-flash-bf16-skyrl-four-layer-load-34b376d1-b14c403f.jsonl)

## Repeated short-output controls

On the same physical card, both arms repeated all six short-output waves with a new engine, a disjoint warm-up and the same fixed prompt manifest. The table pools all four accepted waves per arm and retains the original 4.382 s BS64 wave. Both paired sessions completed the native arm first. [Second session, original and repeated pooled results](glm53-flash-bf16-skyrl-four-layer-load-34b376d1-b14c403f-short-repeat.jsonl)

| Offered requests | Repeat native tokens/s | Repeat IsoExec tokens/s | Four-wave native tokens/s | Four-wave IsoExec tokens/s | Four-wave IsoExec/native time per token |
|---:|---:|---:|---:|---:|---:|
| 32 | 4,498.95 | 5,408.53 | 4,239.06 | 5,201.46 | 0.815× |
| 64 | 5,204.79 | 7,289.55 | 5,596.88 | 1,574.24 | 3.555× |
| 128 | 6,009.12 | 7,112.69 | 2,244.02 | 4,062.58 | 0.552× |

An additional IsoExec session finished all its HTTP waves before the second native session. Its inner GPU gate returned zero and its shutdown receipt listed zero remaining children. A four-card reservation during the final gate poll gave the outer supervisor exit code 5. That reverse-order pair separately measured 5,388.90, 8,586.29 and 7,767.00 IsoExec tokens/s at BS32, BS64 and BS128. The four-wave table uses only runs whose inner and outer gates both returned zero. [Six completed waves and their two exit statuses](glm53-flash-bf16-skyrl-four-layer-load-34b376d1-b14c403f-completed-outer-yield.jsonl)

During the successful repeat the external NVML sampler saw peak GPU usage of 144.52 GiB for native and 142.24 GiB for IsoExec at approximately 0.4 s intervals. After the final IsoExec HTTP response, Python’s multiprocessing resource tracker reported that it had restarted and encountered two unrecognized IPC names during cleanup. The shutdown receipt reported no remaining children, the two named objects were absent from host shared memory and the GPU gate returned zero. [Per-service and per-wave sampled GPU usage](glm53-flash-bf16-skyrl-four-layer-load-34b376d1-b14c403f-short-repeat.jsonl)
