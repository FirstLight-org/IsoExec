# GLM-5.3-Flash BF16 GRPO on four B200 nodes

Run native SkyRL and IsoExec consecutively on the same four dedicated hosts with eight B200 GPUs each. Both arms load the 45-layer language tower from Z.ai's official BF16 checkpoint and train the routed experts. The experiment measures five complete GSM8K GRPO updates and audits the rollout and trainer log probabilities before every update. The performance target is an IsoExec/native elapsed-time ratio of **1.10 or lower**, using the mean of steps 2–5.

| Setting | Large-batch comparison `--bf16` | Short integration check `--bf16-smoke` |
| --- | ---: | ---: |
| Prompts × samples per prompt per update | 128 × 4 | 32 × 2 |
| Maximum prompt and generated lengths | 512 and 1,024 | 512 and 64 |
| Updates per arm | 5 | 5 |
| Rollout | 4 engines, each TP8/EP8 on one host | Same |
| Trainer | TP4/DP8/EP32/ETP1, one sequence per microbatch | Same |

Both arms use seed 42, BF16 latent KV, four independent engines, a 4,096-token chunk budget, up to 128 concurrent sequences per engine, prefix caching and FULL_AND_PIECEWISE CUDA graphs. The scheduler and available KV blocks determine actual concurrency. Both use the same 88% engine memory utilization and graph buckets through 256 tokens. Native Megatron uses sequence parallelism at TP4. IsoExec uses its declared replicated token rows. Stock vLLM and IsoExec have distinct sparse-indexer implementations. Both arms use their training stack's policy log probabilities. Each samples its own responses. Per-step token counts accompany the wall times.

At TP8 the IsoExec prefix cache holds 1,534,080 bytes for one rank’s KDA state per 64-token page. All 45 layers use the larger shared page geometry. One maximum-length 2,048-token context therefore reserves 2,209,075,200 bytes (2.057 GiB) per rank before allocator overhead. A 512-token prompt and 1,024-token response reserve 1.543 GiB. Prefix reuse and variable response lengths affect the total. Use each engine’s startup KV-capacity and concurrency logs for the measured allocation.

## Validation status on December 1, 2026

[Per-operator correctness, policy and native timings](glm53-flash-bf16-kernel-status.md) cover the serving and training boundaries with their tested shapes.

The full official BF16 checkpoint passed the static four-node placement and parameter-inventory check. Both large-batch launchers passed SkyRL configuration validation. At revision `07934551`, the four-node declaration and the TP4 four-card serving control both produce full-model program digest `b7c98aebb6cadec4` and 45-layer schedule digest `dee5431c9b5e130d` for the official BF16 weights. The worker identity check compares the loaded IsoExec program with the four-node declaration before serving timed requests. On two B200 GPUs, the TP2 dense down projection matched the TP1 reference on all 4,096 output words per rank. The two-rank CPU expert-exchange tests also check input and parameter gradients, including ranks with zero home tokens. A 32-rank host test of the actual Megatron optimizer-shard filter counts the already-reduced shared and router gradients once in the clipping norm. Two Gloo ranks also reproduced the full gradient norm and every parameter gradient of a single-copy reference, including uneven token ownership. Physical EP32 clipping and update remain part of the training check. The 32-GPU training comparison and its 1.10 performance target still require a measured run on the allocation.

## Install the pinned runtime

Use the same absolute paths and runtime on all hosts. Model, data, source trees and run outputs can reside on shared storage. A node-local optimizer directory avoids sending FP32 Adam state to shared storage on every step. The full model has 34 KDA and 11 sparse-attention blocks, with three dense feed-forward blocks and 42 routed-expert blocks. The paper's first four layers exercise both attention types and one routed block. The first KDA plus routed-expert combination appears at zero-based layer 4. The official checkpoint needs about 599 GiB. Its language tower contains approximately 313.3B parameters. The trainer’s FP32 Adam files require at least 876.85 GiB per eight-GPU node on native and 977.72 GiB on IsoExec, before bucket alignment and other files. Provision storage for each arm under a distinct path. [Training capacity and optimizer I/O](glm53-flash-bf16-training-capacity.md)

Set these variables on **every** node. Substitute the allocation's paths and interconnect settings. Use a CUDA 13 toolkit compatible with the installed driver. This checkout targets SM100 and was exercised with CUDA 13.2, GCC 13 and driver 595.58.03 on B200. The host needs Git, uv, GNU Make, patch, CUDA headers and driver stubs, and libnuma.

```bash
export CODE=/shared/project/glm53-code RUNTIME=/local/glm53-runtime
export BF16_MODEL=/shared/models/GLM-5.3-Flash-BF16 DATA_DIR=/shared/data/gsm8k
export RUN_ROOT=/shared/results/glm53-bf16-production-01 ADAM_ROOT=/local/nvme/glm53-adam
export CUDA_HOME=/usr/local/cuda-13.2 CXX=g++-13 TORCH_CUDA_ARCH_LIST=10.0a
export PATH="$CUDA_HOME/bin:$PATH"
```

Fetch the sources once on a shared mount, or at the same revision on each node. Keep the exact IsoExec commit from the handoff. Clone the integration branch into the shared tree and record that commit before starting. The environment manifest pins the SkyRL commit and the SHA-256 of its dependency lock.

```bash
mkdir -p "$CODE"
cd "$CODE"
git clone --branch integration/glm53-bf16-skyrl --single-branch https://github.com/FirstLight-org/IsoExec.git
git clone --branch integration/isoexec-b200-models --single-branch https://github.com/zanderjiang/SkyRL.git
git -C SkyRL checkout --detach 2a736b05d00627d31abec33c288bd5f68bbb32f2
git -C IsoExec rev-parse HEAD
```

Install once per private runtime on every host. The wheel set is pinned to Python 3.12.13, torch 2.14.0, vLLM 0.33.0, Megatron-Core 0.21 and Megatron-Bridge 0.8. Setup downloads locked wheels and pinned sources. Build the B200 sleep/wake allocator into each runtime before starting Ray. The allocator builder verifies the upstream sources before replacing its own runtime extension.

```bash
cd "$CODE/IsoExec"
make setup-dev ISOEXEC_ROOT="$RUNTIME"
export PY="$RUNTIME/venv/bin/python"
uv pip install --python "$PY" --no-deps -e "$CODE/SkyRL" -e "$CODE/SkyRL/skyrl-gym"
make check-env ISOEXEC_ROOT="$RUNTIME"
allocator=$("$PY" -c 'import importlib.util; print(importlib.util.find_spec("vllm.cumem_allocator").origin)')
"$PY" examples/skyrl/build_vllm_allocator.py "$allocator"
sha256sum "$allocator"
export PATH="$RUNTIME/venv/bin:$PATH"
export PYTHONPATH="$CODE/IsoExec:$CODE/SkyRL:$CODE/SkyRL/skyrl-gym"
export RAY_DEDUP_LOGS=0
```

## Released MoE layer on prompt activations

Layer 3 uses the official BF16 weights, all 288 routed experts, top-8 and the shared expert. A separate causal forward captured 8,613 activation rows from 100 GSM8K prompts. The timed inputs alternate between two disjoint portions of that corpus, including at small token counts. Every shape uses a fixed 4,096-token engine budget. Both providers run under `torch.no_grad()` in the same B200 process for the single- and two-card layer tables below. The reference is stock vLLM’s FlashInfer TRT-LLM BF16 MoE. Every measured IsoExec output passed the independent schedule check bitwise on both inputs. Small shapes use prompt activations; generated decode histories can have different expert loads.

| Input rows | IsoExec graph µs | Native graph µs | Ratio of medians | Range across nine paired rounds |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 116.29 | 83.24 | 1.3969× | 1.355–1.443× |
| 8 | 390.96 | 356.20 | 1.0976× | 1.090–1.107× |
| 32 | 1,028.26 | 959.00 | 1.0722× | 1.064–1.074× |
| 128 | 1,760.83 | 1,669.17 | 1.0549× | 1.053–1.354× |
| 256 | 1,995.66 | 1,860.07 | 1.0729× | 1.071–1.080× |
| 1,024 | 2,301.39 | 2,122.73 | 1.0842× | 0.931–1.087× |
| 4,096 | 2,965.05 | 2,755.14 | 1.0762× | 1.026–1.119× |

The candidate at commit `15f6ec8c` binds the shared BF16 MegaMoE implementation in ordinary engine preparation. It keeps separate FP32 gate/up reduction roots and applies route scores after the down projection, following the GLM schedule. In a separate four-layer engine test it ran 68 times and participated in seven captures. The 64 GSM8K requests generated 2,048 tokens with the same token-and-FP32-logprob digest as the previously qualified engine. Cold and warm prefix-cache replay agreed with the trainer oracle. The single-row latency remains above the 1.10× target. [Per-round timings, expert loads and both schedule checks](glm53-flash-bf16-persistent-moe.jsonl)

Two B200s on one host processed the same released layer with 144 routed experts per rank. IsoExec returned each expert's uncompressed FP32 partial across NVLink before the final weighting and policy-ordered combine. Each row below passed nine paired rounds and both changing-input schedule checks.

| Input rows | Execution | IsoExec µs | Native µs | Ratio of medians | Paired range |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | Decode-shaped graph | 917.96 | 870.73 | 1.0542× | 1.048–1.056× |
| 1,024 | Prefill graph | 1,216.23 | 1,147.44 | 1.0600× | 1.059–1.067× |
| 1,024 | Prefill eager | 1,251.66 | 1,274.81 | 0.9818× | 0.829–1.001× |

## Four-GPU inference before training

For production SkyRL request semantics and client-side timing, use the four-card HTTP serving control with independent samples, the real SkyRL client and per-token logprob receipts. [Four-B200 SkyRL serving control](glm53-flash-bf16-skyrl-serving.md)

Use one host for the full 45-layer BF16 rollout comparison. The pure inference launcher runs one TP4/EP4 engine on four visible B200s. Each arm receives the same 12 GiB per-rank cache budget and uses BF16 latent KV, 4,096-token prefill budget, 128 sequence slots, graph buckets 1–128 and prefix-cache configuration. A separate set of prompts warms the engine. Two disjoint GSM8K waves offer 32 prompts × 4 samples, with natural EOS up to 1,024 generated tokens. A final single-request measurement uses another prompt. The scheduler may admit fewer than 128 sequences concurrently.

An earlier four-B200 offline control sent a single seeded `n=4` request per question. The stock BF16 engine generated 30,651 tokens in 17.421 seconds and 32,370 in 18.004 seconds. Aggregate throughput was **1,779.03 generated tokens/s**. Of the 256 completions, 252 ended at EOS and four reached the length cap. The subsequent BS1 request generated 164 tokens in 0.964 seconds (170.15 tokens/s). Initialization took 163.56 seconds and ended before the warmup and timed requests. The four-GPU IsoExec throughput comparison remains open. [Native four-B200 measurements](glm53-flash-bf16-rollout-native.json)

After staging the checkpoint and parquet as below, run these commands on the same four physical cards. Save all three outputs under fresh paths. The benchmark writes each completed wave immediately, then records aggregate generated tokens/s and BS1 independently. Retain stdout for vLLM cache capacity, graph capture and scheduler diagnostics.

```bash
cd "$CODE/IsoExec"
export CUDA_VISIBLE_DEVICES=0,1,2,3 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_DEVICE_MAX_CONNECTIONS=1
export HF_HUB_OFFLINE=1 FLA_TILELANG=0
mkdir -p "$RUN_ROOT/inference-tp4"
bench=examples/bench_glm53_bf16_rollout.py
out="$RUN_ROOT/inference-tp4"
"$PY" "$bench" prepare --checkpoint "$BF16_MODEL" --parquet "$DATA_DIR/train.parquet" --output "$out/prompts.json"
set -o pipefail
for arm in native isoexec; do
  "$PY" "$bench" run "$arm" --checkpoint "$BF16_MODEL" --inputs "$out/prompts.json" --output "$out/$arm" --batch-sizes 4 8 16 32 64 2>&1 | tee "$out/$arm.log" || break
done
```

The current driver follows SkyRL request expansion. It submits four independent `n=1` requests per question in prompt-major order with the engine seeded at 42 and the per-request seed unset. The numerator counts returned output tokens. The timer measures local vLLM `generate()`; the SkyRL HTTP transport and detokenization also contribute to the actual trainer’s rollout phase. Both arms require fresh measurements under this request layout.

The additional batch sizes use the same initialized engine. Each size offers four completions per question and uses the first `BS / 4` questions of each original 32-question wave. Each wave starts with a cleared prefix cache and runs to natural EOS or the 1,024-token limit. `batch-size-rounds.jsonl` records row IDs, per-completion lengths, finish reasons, generated tokens and elapsed seconds immediately after each wave. For each size use the sum of both token counts divided by their summed times. Smaller cohorts can have different completion-length distributions.

The offline driver queries the loaded model in all four workers with a named read-only vLLM RPC before timing. `worker-models.json` identifies the actual model class, registered source package, all 45 layers, 42 routed-layer bindings, TP/EP rank membership, GPU UUIDs and compute/cache dtype. Every IsoExec rank must publish the same forward program as the four-node SkyRL recipe. The SkyRL observer records the same fields in its per-worker `loaded_model` event. Both launchers bind the same model package via `register_native`. The four-node run also includes request transport, TP8/EP8, weight synchronization and training.

For the data split used on the shared host, the digest over ordered prompt rows and token IDs is `b78af930dc5066c6441c0119aae1c298726587b417fea12b4b87c963f9fdde4f`. Compare both `inputs.json` files for identical GPU UUIDs, model index and prompt digest. Compute throughput as all generated tokens divided by the sum of both wave times. Track lengths and EOS counts because each arm samples its own responses. Kernel correctness, policy evidence and four-GPU throughput are prerequisites for the planned training comparison.

## Stage inputs and check the allocation

On the shared mount, download the BF16 release directly and generate the full GSM8K train/validation parquet files. Both arms consume the same files. Give each independent pair a fresh `RUN_ROOT` basename. The per-arm `inputs.json` records both dataset hashes, the release-index hash, the deployment and the workload.

```bash
"$RUNTIME/venv/bin/hf" download zai-org/GLM-5.3-Flash-BF16 \
  --revision f9fed3bbc82291073373d67452e9f25317ef7577 --local-dir "$BF16_MODEL"
"$RUNTIME/venv/bin/hf" cache verify zai-org/GLM-5.3-Flash-BF16 \
  --revision f9fed3bbc82291073373d67452e9f25317ef7577 --local-dir "$BF16_MODEL" --fail-on-missing-files
"$PY" "$CODE/SkyRL/examples/train/gsm8k/gsm8k_dataset.py" --output_dir "$DATA_DIR"
mkdir -p "$RUN_ROOT"
git -C "$CODE/IsoExec" rev-parse HEAD > "$RUN_ROOT/isoexec.commit"
git -C "$CODE/SkyRL" rev-parse HEAD > "$RUN_ROOT/skyrl.commit"
sha256sum "$DATA_DIR"/{train,validation}.parquet > "$RUN_ROOT/dataset.sha256"
cd "$CODE/IsoExec"
bash examples/skyrl/run_glm53_flash_4x8.sh native --bf16 --validate-only
bash examples/skyrl/run_glm53_flash_4x8.sh isoexec --bf16 --validate-only
```

On the reserved hosts, enable the site's working NCCL/IB fabric and set `HEAD_IP`, per-host `NODE_IP` and `NODE_RANK` (0 through 3). Keep single-host loopback settings out of these worker environments. Trainer EP32 spans the four nodes. Real weights and full-precision reduction values are exchanged over their declared groups. SkyRL maps colocated sampler weight transfer to CUDA IPC on each engine worker, with trainer-side reshaping/communication for the new placement.

To record NCCL placement before the first run, execute the engine command separately on each node, then launch the trainer command concurrently on all four. Each launch records the global rank, hostname and boot ID, physical GPU UUID, process-visible CUDA ordinal, and observed TP and EP group membership. The trainer check requires eight distinct devices on each of four hosts. Its EP32 group verifies 4 KiB at both the receiving and returning endpoints for all 1,024 directed pairs, including 768 between hosts. Each TP8/EP8 engine should report 64 host-local pairs. A rank-zero JSON file records each launch. Full training exercises the placements chosen by Ray, MoE gradients, weight transfer, memory peaks and the next rollout.

```bash
cd "$CODE/IsoExec"
DEP="$PWD/isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k_bf16.json"
"$RUNTIME/venv/bin/torchrun" --standalone --nproc-per-node=8 -m isoexec.models.glm5_3_flash.preflight \
  --checkpoint "$BF16_MODEL" --deployment "$DEP" --ranks --side engine --skip memory,prebuilt \
  --rank-receipt "$RUN_ROOT/ranks-engine-${NODE_RANK}.json"
"$RUNTIME/venv/bin/torchrun" --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$HEAD_IP" --master-port=29642 -m isoexec.models.glm5_3_flash.preflight \
  --checkpoint "$BF16_MODEL" --deployment "$DEP" --ranks --side trainer --skip memory,prebuilt \
  --rank-receipt "$RUN_ROOT/ranks-trainer.json"
```

Use a dedicated Ray cluster with exactly four eight-GPU hosts. With a fresh allocation, start the head on node 0 and join it from nodes 1–3 using the managed runtime. Choose a free port and reachable IP addresses.

```bash
# Node 0
"$RUNTIME/venv/bin/ray" start --head --node-ip-address="$NODE_IP" --port=6379 --num-gpus=8
# Each of nodes 1–3
"$RUNTIME/venv/bin/ray" start --address="$HEAD_IP:6379" --node-ip-address="$NODE_IP" --num-gpus=8
```

## Run and interpret the comparison

On the head, run both arms sequentially. To exercise the short recipe first, use a different `RUN_ROOT` and pass `--bf16-smoke` to both arm commands. Initialization, compilation and graph capture can be long on cold caches. Every node needs writable build/JIT caches. Keep the same software and resources across arms.

```bash
set -euo pipefail
cd "$CODE/IsoExec"
export RAY_ADDRESS="$HEAD_IP:6379"
"$PY" - <<'PY'
import os, ray
ray.init(address=os.environ["RAY_ADDRESS"])
nodes = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU")]
capacity = sorted(n["Resources"]["GPU"] for n in nodes)
available = ray.available_resources().get("GPU", 0)
assert capacity == [8]*4 and available == 32, (capacity, available)
PY
bash examples/skyrl/run_glm53_flash_4x8.sh native --bf16
bash examples/skyrl/run_glm53_flash_4x8.sh isoexec --bf16
"$PY" examples/skyrl/report_glm53_flash_gsm8k.py "$RUN_ROOT" | tee "$RUN_ROOT/comparison.json"
```

A valid matched run has the release-index and data hashes in common, five optimizer updates for each arm, finite gradient norms, positive rollout, policy training and synchronization times, and real prefix hits, chunked prefills and both CUDA replay modes. Inspect the per-step numerator and denominator of bitwise differences in sampled trainable response-token log probabilities. IsoExec requires zero at every step. Native reports its observed differences. The large-batch performance gate tests the ratio of arithmetic means over steps 2–5. The report also gives the ratio of medians, individual times and component breakdowns. A ratio above 1.10 is emitted in the JSON and the report command exits nonzero. Preserve the JSON and both arms' coordinator logs, infrastructure logs and event files.

Use the previous FP8-control recipe for comparisons against released FP8 projections. Its default invocation and shorter workload are documented separately. [FP8 control and operator benchmarks](glm53-flash-four-node-gsm8k.md)

## Inspecting actual Ray worker placement

The observer attached to both arms emits one record at worker setup for each runtime process group and location. A record includes the rank, hostname, boot ID, physical GPU UUID, CUDA ordinal, rendezvous endpoint and exact TP and EP members. It includes Ray node and actor IDs when the worker has a Ray runtime context. It reads initialized groups without starting a collective. The BF16 comparison report checks the live physical map independently from the standalone preflight. A valid 4×8 run has 32 distinct devices on each side, four host-local TP8/EP8 engine groups, one 32-rank trainer EP group across four hosts, and consistent TP membership for each rank. The standalone topology preflight supplies the separate directed cross-host transfer and byte-return evidence.

```bash
for arm in native isoexec; do
  "$PY" examples/skyrl/glm53_flash_observer/check_placement.py "$RUN_ROOT/$arm/events" \
    isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k_bf16.json > "$RUN_ROOT/$arm/actual-ranks.json"
done
```
