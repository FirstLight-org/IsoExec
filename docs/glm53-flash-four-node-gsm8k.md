# GLM-5.3-Flash on four nodes with 32 B200 GPUs

Run five GSM8K GRPO updates per arm on the full 45-layer text model from `zai-org/GLM-5.3-Flash`, release `eb9eb208eb0d988989d07a6a12d0fdeb5f52574a`. Its HF architecture is `Glm5NextForConditionalGeneration`. The ordinary GLM-5.3 checkpoint uses a different architecture. The native control runs stock SkyRL/Megatron/vLLM on the BF16 weights published by Z.ai at revision `f9fed3bbc82291073373d67452e9f25317ef7577`. IsoExec runs checkpoint FP8 projections with BF16 master weights. Both train the routed experts and use BF16 latent KV. The native indexer and IsoExec pooled-key formats differ.

For the matched official BF16 training comparison with 128 prompts, four samples per prompt and a 1.10 step-time target, use the [four-node BF16 instructions](glm53-flash-bf16-four-node.md).

## Install on the allocation

Use Linux x86-64, eight SM100 B200s per node, working IB/NCCL, libnuma, a CUDA 13 host toolkit with headers and driver stubs, an appropriate C++ compiler, uv, patch and Git. Run the following in clean directories. Select the same absolute checkout, runtime and data paths on every machine. Use private node-local runtime storage if the path is common to all nodes; perform a shared installation just once if the filesystem is shared. The example paths below are site variables. Set them to your allocation's mounts and export them on each node.

```bash
export CODE=/shared/project/glm53-flash-code RUNTIME=/local/glm53-flash-runtime
export FP8_MODEL=/shared/models/GLM-5.3-Flash BF16_MODEL=/shared/models/GLM-5.3-Flash-BF16
export DATA_DIR=/shared/data/gsm8k RUN_ROOT=/shared/results/glm53-flash-4x8-run01
export ADAM_ROOT=/local/nvme/flash-benchmark
export CUDA_HOME=/usr/local/cuda CXX=g++-13 TORCH_CUDA_ARCH_LIST=10.0a
export PATH="$CUDA_HOME/bin:$PATH"
mkdir -p "$CODE"
cd "$CODE"
git clone -b perf/glm53-flash-kernel-replay --single-branch https://github.com/FirstLight-org/IsoExec.git
git clone -b integration/isoexec-b200-models --single-branch https://github.com/zanderjiang/SkyRL.git
cd SkyRL && git checkout --detach 2a736b05d00627d31abec33c288bd5f68bbb32f2 && cd ../IsoExec
git rev-parse HEAD
make build
make check-wheel
make setup-dev ISOEXEC_ROOT="$RUNTIME"
export PY="$RUNTIME/venv/bin/python"
uv pip install --python "$PY" --no-deps -e "$CODE/SkyRL" -e "$CODE/SkyRL/skyrl-gym"
make check-env ISOEXEC_ROOT="$RUNTIME"
make check-public-api CHECK_PYTHON="$PY"
allocator=$("$PY" -c 'import importlib.util; print(importlib.util.find_spec("vllm.cumem_allocator").origin)')
"$PY" examples/skyrl/build_vllm_allocator.py "$allocator"
export PATH="$RUNTIME/venv/bin:$PATH"
export PYTHONPATH="$CODE/IsoExec:$CODE/SkyRL:$CODE/SkyRL/skyrl-gym"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
```

Run package builds once per source checkout. Fresh outputs are required by `make build`. Record both commit IDs, the allocator SHA256, GPU/driver versions and dataset hashes with the run. Keep local JIT caches writable and use this Python when starting Ray. The allocator builder verifies the two upstream files, applies the B200 sleep/wake patch, links the CUDA driver and import-checks the resulting extension. GPU kernels also compile on first use. The official FP8 and BF16 releases occupy about 306 GiB and 599 GiB respectively. Set aside NVMe for disk Adam FP32 moments and master state, approximately 3.5 TiB aggregate per arm before replication, temporary files and filesystem overhead. Allow at least 1.2 TiB per node **per retained arm** and monitor actual free capacity.

## Prepare inputs once on shared storage

```bash
cd "$CODE/IsoExec"
# Download the two published checkpoints.
"$RUNTIME/venv/bin/hf" download zai-org/GLM-5.3-Flash --revision eb9eb208eb0d988989d07a6a12d0fdeb5f52574a --local-dir "$FP8_MODEL"
"$RUNTIME/venv/bin/hf" download zai-org/GLM-5.3-Flash-BF16 --revision f9fed3bbc82291073373d67452e9f25317ef7577 --local-dir "$BF16_MODEL"
"$PY" "$CODE/SkyRL/examples/train/gsm8k/gsm8k_dataset.py" --output_dir "$DATA_DIR"
mkdir -p "$RUN_ROOT"
sha256sum "$DATA_DIR"/{train,validation}.parquet > "$RUN_ROOT/dataset.sha256"
git rev-parse HEAD > "$RUN_ROOT/isoexec.commit"
git -C "$CODE/SkyRL" rev-parse HEAD > "$RUN_ROOT/skyrl.commit"
```

Use full GSM8K. The native validator checks the official BF16 index, architecture and both parquet paths. On a real launch the wrapper checks the model depth and checkpoint shards. The shared input and output folders must be visible to Ray workers. Choose a new `RUN_ROOT` basename for each attempt so optimizer state cannot collide.

## Check and run

```bash
cd "$CODE/IsoExec"
DEP="$PWD/isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k.json"
"$PY" -m isoexec.models.glm5_3_flash.preflight --checkpoint "$FP8_MODEL" --deployment "$DEP" --skip memory,prebuilt
bash examples/skyrl/run_glm53_flash_4x8.sh native --validate-only
bash examples/skyrl/run_glm53_flash_4x8.sh isoexec --validate-only
```

On the four allocated hosts set `HEAD_IP`, `NODE_IP` and `NODE_RANK` (0 through 3) and select free rendezvous ports. Run the following engine check independently on each host, then the trainer check simultaneously on all four. Use the allocation's NCCL interface configuration.

```bash
torchrun --standalone --nproc-per-node=8 -m isoexec.models.glm5_3_flash.preflight --ranks --side engine --skip prebuilt --max-cached-tokens 8192 --checkpoint "$FP8_MODEL" --deployment "$DEP"
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" --master-addr="$HEAD_IP" --master-port=29642 -m isoexec.models.glm5_3_flash.preflight --ranks --side trainer --skip prebuilt --max-cached-tokens 8192 --checkpoint "$FP8_MODEL" --deployment "$DEP"
```

Use an existing dedicated four-node Ray cluster if it runs this runtime. Otherwise start a private one on the assigned hosts. Set `RAY_DEDUP_LOGS=0` before Ray starts. On rank 0 use `ray start --head --node-ip-address="$NODE_IP" --port=6379 --num-gpus=8`. On ranks 1–3 use `ray start --address="$HEAD_IP:6379" --node-ip-address="$NODE_IP" --num-gpus=8`. Run both arms sequentially from the head, exporting the same paths as above.

```bash
set -euo pipefail
cd "$CODE/IsoExec"
export RAY_ADDRESS="$HEAD_IP:6379"
"$PY" -c 'import os, ray; ray.init(address=os.environ["RAY_ADDRESS"]); nodes=[n["Resources"].get("GPU",0) for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU")]; assert sorted(nodes)==[8]*4 and ray.available_resources().get("GPU",0)==32, (nodes,ray.available_resources())'
bash examples/skyrl/run_glm53_flash_4x8.sh native
bash examples/skyrl/run_glm53_flash_4x8.sh isoexec
"$PY" examples/skyrl/report_glm53_flash_gsm8k.py "$RUN_ROOT" | tee "$RUN_ROOT/comparison.json"
```

Each engine uses TP8/EP8. Both trainers use TP4/DP8/EP32/ETP1, nine routed experts per rank per MoE layer. Stock Megatron requires trainer sequence parallelism at TP4 with MoE; the IsoExec layer processes replicated token rows. Both arms use seed 42, 32 prompts/update, two responses/prompt, a 512-token prompt cap, up to 64 generated tokens and one optimizer update per step. Prefix caching, chunked prefill at 256 tokens and FULL_AND_PIECEWISE graphs are enabled. IsoExec's piecewise segments cover embedding and final normalization with eager hosted blocks between them.

Report the per-step numerator and denominator of FP32-bitwise differences for sampled, trainable response-token logprobs before the optimizer update, mean and maximum absolute difference in nats, gradient norm, five wall times and the mean over steps 2–5. The two arms sample independently. The comparison is rollout vs trainer **within each arm**. The observer logs real prefix credits, split prefills and replay counts. An accepted pair requires five completed steps in each arm, nonzero token counts, zero mismatches for IsoExec and observed use of all three fast paths in each arm. Preserve both arms' logs, events and JSON, including failed attempts. Report the first error and step on OOM or a failed bitwise audit. Five steps measure correctness and timing, not GSM8K accuracy.

The full-checkpoint host inventory gives 72.2 GiB accounted per IsoExec trainer rank and 77.5 GiB of engine weights per rank, before dynamic peaks. Full four-node NCCL initialization, weight sync, peak GPU memory, actual coverage and five-step timing are acceptance measurements on the allocation. A single-node four-layer result cannot fill those cells. See the accompanying operator benchmark and schedule inventory.

[Per-operator measurements and schedule coverage](glm53-flash-regions.md)

## Operator report for the four-node owner

Run the matched FP8 MoE layer benchmark on **one** of the four nodes before allocating all nodes to GSM8K. The rollout engine uses one node per TP8/EP8 group. Both arms load the same layer of the FP8 release and include the router, top-8, routed and shared experts, and the communication each runtime needs to produce replicated BF16 output. Report the slowest rank per round. This control also works on smaller TP=EP groups. [Command and measurement boundaries](glm53-flash-kernel-replay.md#matched-fp8-moe-layer-on-one-node)

Before selecting an overlap mode, run the EP8 graph-replay audit on one B200 node. It uses identical FP8 expert weights for the serial and overlap arms. For a five-step IsoExec run with dense shared computation during dispatch, export `ISOEXEC_GLM53_EP_OVERLAP=dispatch_dense` before starting its launcher and choose a fresh `RUN_ROOT`. Record the mode in the report. Keep the native GSM8K results labeled as the official BF16 control. [EP8 commands and wire-format audit](glm53-flash-kernel-replay.md#glm-fp8-expert-parallelism)

To compare the newer route-packing kernels, set `ISOEXEC_GLM53_EP_OVERLAP=dispatch_packed` before prebuilding and pass `--control-overlap dispatch_dense` to the layer benchmark. Both arms run on the same ranks and inputs. The full-capacity option eliminated a host round-trip at EP2; the configured EP8 decode buckets already fit a single rung. [Paired timings and traces](glm53-flash-kernel-replay.md#where-tp2ep2-spends-time)

Keep kernel profiling separate from the five unprofiled update timings. Report the exact engine versions and backend lines from both arms. The archived evidence identifies the highest-priority open pairs as the default chunk KDA vs FlashKDA prefill / fused recurrent decode, BF16-latent sparse attention vs the backend actually selected, BF16 expert and shared-inclusive EP8 MoE, sparse index selection, and the mHC/norm/LM-head/logprob boundaries. The four-node engine owns eight attention heads, runs EP8, accepts at most 16 sequences and admits up to 256 tokens per scheduled batch.

1. Record a warmed prefill, a chunk crossing a prompt boundary and a steady full-decode replay in each arm. Record actual token counts, local shapes, context lengths, TP/EP rank, KV dtype, backend and checkpoint hash. Separate cache-hit and cache-miss samples. Use all eight ranks of at least one engine when reporting collective cost. Keep the unprofiled five-step log and the profiling run in different output directories.
2. In a separate kernel trace on the dedicated nodes, preserve the site profiler's native trace format, device timestamps, graph-node/kernel names and rank IDs. Compare the same fused boundary. For a router fused with expert GEMM, report the fused interval once. Where kernels overlap, report exclusive critical-path time and label any inclusive kernel sum. For microbenchmarks, use both providers on the same device with aligned inputs and cached builds, warm up, then alternate their order for at least three rounds. Save all medians and the range across rounds.
3. Return one row per measured family/shape: `model,arm,phase,logical_site,native_or_iso_kernel,provider_version,local_shape,tp,ep,kv_dtype,batch,context,cache_state,unit,median,round_medians,source_trace`. Record whether the scope is a decode iteration, fused op, single GEMM, prebuilt-list attention or collective. Include separate rows for missing or inseparable pairs. Join direct native and IsoExec times by matching these columns, then compute native time / IsoExec time. Trainer-only gradients and disk Adam use Megatron for a separate comparison.
