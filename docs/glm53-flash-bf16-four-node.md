# GLM-5.3-Flash BF16 GRPO on four B200 nodes

Run native SkyRL and IsoExec consecutively on the same four hosts with eight B200 GPUs each. Both arms load the 45-layer language tower from Z.ai's official BF16 checkpoint and train the routed experts. The experiment measures five complete GSM8K GRPO updates and audits the rollout and trainer log probabilities before every update. The performance target is an IsoExec/native elapsed-time ratio **below 1.10** for the step, generation and policy training, using the means over steps 2–5.

| Setting | Large-batch comparison `--bf16` | Short integration check `--bf16-smoke` |
| --- | ---: | ---: |
| Prompts × samples per prompt per update | 128 × 4 | 32 × 2 |
| Maximum prompt and generated lengths | 512 and 1,024 | 512 and 64 |
| Updates per arm | 5 | 5 |
| Rollout | 4 engines, each TP8/EP8 on one host | Same |
| Trainer | TP4/DP8/EP32/ETP1, one sequence per microbatch | Same |

Both arms use seed 42, BF16 latent KV, four independent engines, a 4,096-token chunk budget, up to 128 concurrent sequences per engine, prefix caching and FULL_AND_PIECEWISE CUDA graphs. The scheduler and available KV blocks determine actual concurrency. Both use the same 88% engine memory utilization and graph buckets through 256 tokens. Native Megatron uses sequence parallelism at TP4. IsoExec uses its declared replicated token rows. Stock vLLM and IsoExec have distinct sparse-indexer implementations. Both arms use their training stack's policy log probabilities. Each samples its own responses. Per-step token counts accompany the wall times.

At TP8 the IsoExec prefix cache holds 1,534,080 bytes for one rank’s KDA state per 64-token page. The 34 KDA layers and 11 sparse-attention layers share a logical block table. Each sparse layer reserves 102,400 bytes per page. The scheduler accounts for 1,705,123,840 bytes (1.588 GiB) per rank for a maximum-length 2,048-token context, or 1.191 GiB for a 512-token prompt and a 1,024-token response. In the default layer-compact layout the sparse kernel reads and writes the scheduler’s backing storage. An interleaved layout needs additional private sparse buffers. Prefix reuse and variable response lengths affect the total. Use each engine’s startup KV-capacity and concurrency logs for the measured allocation. The original handoff at `34b376d1` reserves 2.057 GiB per 2,048-token context. With 2 GiB of BF16 cache on the four-layer TP1 fixture, the original engine reported 2,752 slots and the per-layer layout reported 3,712. A cold, warm and reset run verified all four sparse storage addresses and reproduced the trainer’s FP32 log probabilities.

## Validation status on December 2, 2026

The full 45-layer official BF16 model served the SkyRL GSM8K workload on four physical B200s as one TP4/EP4 engine with a 12 GiB per-rank cache, prefix caching, chunked prefill and FULL_AND_PIECEWISE graphs. At revision `6c6f15a4`, native vLLM and IsoExec ran back to back on the same four cards with the same requests (32 prompts × 4 samples per wave, two waves per batch size, up to 1,024 generated tokens); no other user's process appeared on those cards during either run. Generated tokens per second, native / IsoExec: 1,968 / 1,825 (1.08×) at 128 concurrent requests, 1,362 / 1,216 (1.12×) at 64, 854 / 727 (1.18×) at 32 and 177 / 126 at 1. Both arms reused about half of the prompt tokens from the prefix cache. The four-card TP4 engine is close to its 12 GiB cache limit at 128 requests (IsoExec cache use reaches 99%, native about 70%); the recipe's TP8 engines hold half the weights per rank and have several times the cache budget.

At revision `f96fd8a1`, which adds a faster small-batch MoE combine, a one-card serving run of the released first four layers generated 130,595 tokens at 128 concurrent requests, and an independent trainer recomputation matched every sampled token's FP32 log probability bit for bit. A cold, repeated, warm and reset prefix probe returned identical tokens and log probabilities. The four-node training comparison and its 1.10 target remain to be measured on the cluster.

### Earlier status (December 1)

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
git -C SkyRL checkout --detach b14c403fe50059670cd663e62e35ee955f432693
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

After staging the checkpoint and parquet, run both serving arms on the same four physical cards. The first command creates the token manifest. Each arm writes to a fresh directory. Run the comparison after both arms complete.

```bash
cd "$CODE/IsoExec"
export CUDA_VISIBLE_DEVICES=0,1,2,3 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_DEVICE_MAX_CONNECTIONS=1
export HF_HUB_OFFLINE=1 FLA_TILELANG=0
out="$RUN_ROOT/inference-tp4"
mkdir -p "$out"
"$PY" examples/bench_glm53_bf16_rollout.py prepare --checkpoint "$BF16_MODEL" \
  --parquet "$DATA_DIR/train.parquet" --output "$out/prompts.json"
set -eo pipefail
for arm in native isoexec; do
  "$PY" examples/bench_glm53_bf16_skyrl_serving.py run "$arm" --skyrl-source "$CODE/SkyRL" \
    --checkpoint "$BF16_MODEL" --inputs "$out/prompts.json" --output "$out/$arm" \
    --batch-sizes 4 8 16 32 64 2>&1 | tee "$out/$arm.log"
done
"$PY" examples/compare_glm53_bf16_serving.py "$out/native" "$out/isoexec" | tee "$out/comparison.json"
```

The client times SkyRL `RemoteInferenceClient.generate` through the Rust router and includes local detokenization. Each primary wave submits four independent requests per question in prompt-major order with engine seed 42 and no request seed. BS1–64 reuse the initialized engine. Each timed wave starts with a cleared prefix cache and respects natural EOS up to 1,024 output tokens. `rounds.jsonl` records actual tokens and elapsed seconds after each wave. The per-trajectory files hold sampled IDs, logprobs and finish reasons. The comparison pools tokens and elapsed time separately for each batch size.

The serving observer reads all four workers' loaded model classes, source packages, 45 layer IDs, 42 routed expert bindings, TP/EP membership, GPU UUIDs and compute/cache dtypes. Each IsoExec rank must publish the same arithmetic program as the four-node trainer. `worker-models.json` records the observations before timed requests. The four-node training run also measures TP8/EP8 serving, weight synchronization and optimizer updates.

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

Each engine runs DeepGEMM kernels that are compiled for one row class of a step, and a kernel compiled during serving stalls that step for seconds. While it prepares its loaded layers, before vLLM profiles memory and captures graphs, the engine therefore launches every row class of the kernels its own placement uses once on temporary operands (`prebuilt_sweep.warm_engine`). The list is derived from the declaration and the checkpoint the same way the layers choose their providers. It covers the dense and attention projections the shared BF16 provider runs, pik's DeepGEMM leaf tree for o_proj and the dense down projection, the mHC coefficients above the fused split's bound, the KDA O and packed input projections, the MoE router at every row count up to the engine's token budget, and the experts' MegaMoE at every tile geometry of the workspace the engine places. The MegaMoE kernels are compiled without their peers, because the EP degree is only a template constant of the kernel, so one GPU prepares the kernels of an eight-rank engine. With an empty cache this warm compiles the whole list, which took 211 s for a TP4 engine and 233 s for a TP8 engine on a B200. With the kernels present it only loads them, in under a second. Setting `ISOEXEC_DG_JIT_SEAL=load` in the engine environment checks a run, since any DeepGEMM compile after the worker loaded its model then fails with `ISOEXEC_DG_JIT_SEALED` and names the kernel.

The trainer does the same when its first GLM layer is placed, before the first training step (`prebuilt_sweep.warm_trainer`). Its list covers the no-grad logprob pass and the training pass at the trainer's own placement. That includes the router on each rank's home rows and the experts' down projection up to every EP rank's home rows on one expert. It also includes the routed owner's grouped training program and its Triton backward kernels, the k-grouped expert weight gradient at every active-expert count and bucket, the dense SwiGLU adjoint, and the batch-invariant Triton GEMM that a weight gradient uses when the token count is not a multiple of 64. `ISOEXEC_DG_JIT_SEAL=train` makes any later DeepGEMM or Triton compile in a trainer process fail with `ISOEXEC_DG_JIT_SEALED` and name the kernel. Points combine as a comma list, so `ISOEXEC_DG_JIT_SEAL=load,train` checks both sides of one run. `--side trainer` lists, sweeps or replays the trainer's part alone.

To keep that compile off the reserved hosts' start-up, choose one prebuilt store per node before starting Ray and export it in every shell that starts `ray start` or an engine. Then compile every kind of the deployment's list once on one GPU of each node, and replay it with compilation forbidden. The replay fails with `ISOEXEC_PREBUILT_MISSING`, naming the kernel, if anything is absent. The sweep alone completes the store, including the TP8/EP8 MegaMoE kernels, so no engine needs to start with compilation allowed. Run it with the engines' `ISOEXEC_GLM53_EP_OVERLAP` and `ISOEXEC_GLM53_MEGA_REPLICATED` settings, since both select kernels of the list.

```bash
export ISOEXEC_PREBUILT_DIR="$RUN_ROOT/prebuilt-$(hostname -s)"   # the same value before `ray start` on this node
DEP="$PWD/isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k_bf16.json"
CUDA_VISIBLE_DEVICES=0 "$PY" -m isoexec.models.glm5_3_flash.prebuilt_sweep --deployment "$DEP" \
  --config "$BF16_MODEL/config.json" --dir "$ISOEXEC_PREBUILT_DIR" --sweep
CUDA_VISIBLE_DEVICES=0 ISOEXEC_PREBUILT_ONLY=1 "$PY" -m isoexec.models.glm5_3_flash.prebuilt_sweep --deployment "$DEP" \
  --config "$BF16_MODEL/config.json" --dir "$ISOEXEC_PREBUILT_DIR" --replay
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
bash examples/skyrl/run_glm53_flash_4x8.sh native --bf16 --wandb
bash examples/skyrl/run_glm53_flash_4x8.sh isoexec --bf16 --wandb
"$PY" examples/skyrl/report_glm53_flash_gsm8k.py "$RUN_ROOT" --require-profile bf16 | tee "$RUN_ROOT/comparison.json"
```

### Weights & Biases logging

`--wandb` logs both arms to the W&B project `osdi-isoexec-glm53-flash-bf16-4x8` under entity `zander-jiang`. Each arm becomes one run named `<RUN_ROOT basename>-native` or `<RUN_ROOT basename>-isoexec`, and both share the run group `<RUN_ROOT basename>`, so a fresh `RUN_ROOT` gives a new comparison group. Provide the API key on the Ray head before launching, either exported directly or in a private file that the launcher sources (default `~/.config/isoexec/wandb.env`, override with `WANDB_ENV_FILE`). Never commit the key.

```bash
mkdir -p ~/.config/isoexec && install -m 600 /dev/null ~/.config/isoexec/wandb.env
echo 'WANDB_API_KEY=<key you received separately>' >> ~/.config/isoexec/wandb.env
# optional overrides: WANDB_PROJECT, WANDB_ENTITY, WANDB_RUN_GROUP
```

The W&B files of each arm are written under `$RUN_ROOT/<arm>`. The authoritative comparison is still `comparison.json` from the report script. W&B is for live monitoring.

A valid matched run has the release-index and data hashes in common, five optimizer updates for each arm, finite gradient norms, positive rollout, policy training and synchronization times, and real prefix hits, chunked prefills and both CUDA replay modes. Inspect the per-step numerator and denominator of bitwise differences in sampled trainable response-token log probabilities. IsoExec requires zero at every step. Native reports its observed differences. The large-batch performance gate tests the ratios of arithmetic means over steps 2–5 for total step time, generation and policy training. Each ratio must be strictly below 1.10. The JSON includes individual times and actual token counts. A failed comparison returns a nonzero exit code. Preserve the JSON and both arms' coordinator logs, infrastructure logs and event files.

Use the previous FP8-control recipe for comparisons against released FP8 projections. Its default invocation and shorter workload are documented separately. [FP8 control and operator benchmarks](glm53-flash-four-node-gsm8k.md)

## Inspecting actual Ray worker placement

The observer attached to both arms emits one record at worker setup for each runtime process group and location. A record includes the rank, hostname, boot ID, physical GPU UUID, CUDA ordinal, rendezvous endpoint and exact TP and EP members. It includes Ray node and actor IDs when the worker has a Ray runtime context. It reads initialized groups without starting a collective. The BF16 comparison report checks the live physical map independently from the standalone preflight. A valid 4×8 run has 32 distinct devices on each side, four host-local TP8/EP8 engine groups, one 32-rank trainer EP group across four hosts, and consistent TP membership for each rank. The standalone topology preflight supplies the separate directed cross-host transfer and byte-return evidence.

```bash
for arm in native isoexec; do
  "$PY" examples/skyrl/glm53_flash_observer/check_placement.py "$RUN_ROOT/$arm/events" \
    isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k_bf16.json > "$RUN_ROOT/$arm/actual-ranks.json"
done
```
