# Four-B200 SkyRL serving control for GLM-5.3-Flash BF16

The timed operation is a full-model GSM8K generation wave through pinned SkyRL's `RemoteInferenceClient.generate`. It includes asynchronous HTTP requests, sampled-token logprob decoding, and SkyRL's local tokenizer detokenization. Each arm starts the same server implementation called by `VLLMServerActor._run_server`, with a multiprocess TP4/EP4 engine. The client sends each generate through SkyRL’s actual Rust vLLM router using its production consistent-hash policy. The control client resets the engine cache directly, as in SkyRL. Both endpoints listen on loopback. This single-engine control omits the Ray placement group, environment reward, trainer and weight synchronization. The four-node recipe measures those costs. [Four-node training recipe](glm53-flash-bf16-four-node.md)

Both arms use the published BF16 45-layer checkpoint, a 12 GiB cache budget per rank with BF16 latent KV, 128 sequence slots, a 4,096-token prefill budget, chunked prefill, prefix caching and FULL_AND_PIECEWISE graph sizes 1–128. SkyRL's serving frontend uses its vLLM generation config. The stock server computes processed logprobs, and IsoExec registration selects raw logprobs. Training's default temperature and top-p are both one, top-k is disabled, and the wire asks for the sampled token's logprob at every position. The sparse selector has a separate index-key cache. Stock vLLM stores completed pools in FP8 with FP32 scales and the unfinished tail in BF16. IsoExec's declared program keeps the pooled keys in BF16. Both controls preserve their production selector implementations. [Attention implementation and cache measurements](glm53-flash-bf16-attention.md)

The data path reuses SkyRL 2a736b05's train sampling conversion and `prepare_generator_input` prompt expansion. A primary wave contains 32 prompts repeated four times. The client issues 128 independent token requests to `/inference/v1/generate`. Each request uses vLLM's default `n=1`, the engine seed is 42, and the recipe sends no request seed. The local client starts at weight version zero and computes the standard model/version cache salt. Each timed wave starts after an explicit prefix-cache reset. The offered size describes requests sent by the client. Actual scheduler admission depends on the prompts and available cache.

Prepare the 100-row GSM8K token manifest using `examples/bench_glm53_bf16_rollout.py prepare`. Keep the manifest and checkpoint path identical between the two arms. Run each arm in a fresh, empty output directory using the production runtime with SkyRL and IsoExec on the Python path.

```bash
bench=examples/bench_glm53_bf16_skyrl_serving.py
"$RUNTIME/venv/bin/python" "$bench" run native --skyrl-source "$SKYRL" --checkpoint "$MODEL_PATH" \
  --inputs "$PROMPT_MANIFEST" --output "$RUN_ROOT/native-serving" --batch-sizes 4 8 16 32 64
"$RUNTIME/venv/bin/python" "$bench" run isoexec --skyrl-source "$SKYRL" --checkpoint "$MODEL_PATH" \
  --inputs "$PROMPT_MANIFEST" --output "$RUN_ROOT/isoexec-serving" --batch-sizes 4 8 16 32 64
```

The warm-up uses a disjoint set of prompts and 32 output tokens. `rounds.jsonl` records two independent BS128 waves and BS1, followed by optionally requested sizes from 2 through 127. A partial final group retains the first repetitions of that prompt in SkyRL order and records the sample count per prompt. EOS is respected up to 1,024 generated tokens. `rollout.json` reports total tokens divided by total seconds across the two primary waves. Per-trajectory files retain original row and repetition, sampled token IDs, logprobs and finish reason. JSON serialization occurs after the timed client call. Compare both elapsed time and generated tokens because completion lengths can differ. No GPU result is claimed by the host test.

After both arms finish, compare their generated tokens per second and elapsed times by offered batch size. The comparison requires the same ordered GPU UUIDs, revision, request manifest, engine settings and trajectory inputs. It reports each rank’s loaded model class, expert provider counts and IsoExec program digest. It aggregates each size by dividing all generated tokens by total timed seconds.

```bash
"$RUNTIME/venv/bin/python" examples/compare_glm53_bf16_serving.py \
  "$RUN_ROOT/native-serving" "$RUN_ROOT/isoexec-serving"
```

A CPU receipt sends the same official 32 tokenized GSM8K prompts and their four repetitions through the real SkyRL HTTP client, the Rust consistent-hash router, vLLM's FastAPI route, request/response schemas and official tokenizer. The fixture supplies one known completion at the model boundary. It verified 128 distinct generated request IDs and 128 correctly aligned sampled token logprobs. Peak in-flight requests at the backend were 104 in this CPU run. Run it again with the same pinned packages and files.

```bash
CUDA_VISIBLE_DEVICES='' ISOEXEC_GLM53_WIRE_CHECKPOINT="$MODEL_PATH" \
  ISOEXEC_GLM53_WIRE_INPUTS="$PROMPT_MANIFEST" "$RUNTIME/venv/bin/python" \
  -m pytest -q -s tests/test_glm53_bf16_skyrl_serving.py
```

## Four-layer, one-B200 qualification

The short profile uses the official BF16 weights for decoder layers 0–3, including a routed MoE layer, the release tokenizer and the same GSM8K prompt manifest. It checks the slice config, index, construction receipt, and presence of the physical shards. Both arms start the same SkyRL server, Rust router and HTTP client as the full benchmark. The normal post-warmup observer checks the model class, all four layer IDs, the routed expert provider, the assigned B200 UUID and singleton TP/EP membership. IsoExec's arithmetic program must match the four-node declaration for these layers.

The profile uses a 2 GiB BF16 cache, four active sequences, a 256-token scheduler budget, chunked prefill, prefix caching and graph sizes 1, 2 and 4. Its disjoint warm-up sends four independent requests capped at two output tokens. Two timed four-request waves and one single request use a four-token cap. The output labels this a four-layer serving qualification. Full-model performance, multi-rank communication, rewards and training require the corresponding larger run.

```bash
"$RUNTIME/venv/bin/python" examples/bench_glm53_bf16_skyrl_serving.py run native \
  --qualification-4layer-1gpu --skyrl-source "$SKYRL" --checkpoint "$FOUR_LAYER_BF16" \
  --inputs "$PROMPT_MANIFEST" --output "$RUN_ROOT/native-four-layer"
```

Repeat with `isoexec` and a new output directory. Both results include per-trajectory token and logprob receipts, resolved settings, router information and observed worker identity. The first B200 qualification compared all 44 IsoExec sampled-token scores with the BF16 trainer. [Measurements and per-request records](glm53-flash-bf16-skyrl-four-layer.md)
