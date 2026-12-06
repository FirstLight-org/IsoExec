# GLM-5.3-Flash BF16 GRPO on four B200 nodes

Run native SkyRL and IsoExec consecutively on the same four hosts with eight B200 GPUs each. Both arms load the 45-layer language tower from Z.ai's official BF16 checkpoint and train the routed experts. The experiment measures five complete GSM8K GRPO updates and audits the rollout and trainer log probabilities before every update. The performance target is an IsoExec/native elapsed-time ratio **below 1.10** for the step, generation and policy training, using the means over steps 2–5.

| Setting | Large-batch comparison `--bf16` | Short integration check `--bf16-smoke` |
| --- | ---: | ---: |
| Prompts × samples per prompt per update | 128 × 4 | 32 × 2 |
| Maximum prompt and generated lengths | 512 and 1,024 | 512 and 64 |
| Updates per arm | 5 | 5 |
| Rollout | 4 engines, each TP8/EP8 on one host | Same |
| Trainer | TP4/DP8/EP32/ETP1, several sequences per microbatch up to the 1,536-token budget | Same, up to a 1,024-token budget |

Both arms use seed 42, BF16 latent KV, four independent engines, a 4,096-token chunk budget, up to 128 concurrent sequences per engine, prefix caching and FULL_AND_PIECEWISE CUDA graphs. The scheduler and available KV blocks determine actual concurrency. Both use the same 88% engine memory utilization and graph buckets through 256 tokens. Both trainers use sequence parallelism at TP4. Stock Megatron's MoE layer requires it, and IsoExec runs it when the deployment declares `trainer.sequence_parallel` (the three-node `node3x8_gsm8k_bf16_sp.json`). Each IsoExec rank then holds its chunk of the packed rows with the bits of the replicated program, so its log probabilities are unchanged; only the mHC and norm weight gradients become per-chunk partials that Megatron sums over TP. The router and the shared experts are whole on every rank of an EP group, and the IsoExec trainer sums their gradients once per optimizer step. Each rank accumulates its own FP32 partial over the step's microbatches, and after the last microbatch one ordered FP32 sum over the EP group gives every replica the same bits. This per-step sum is the trainer's only mode: it refuses to start in a configuration that cannot run it, and every trainer rank writes the mode it resolved to the arm's `receipts/`. Native Megatron reduces the same gradients with its stock data-parallel reduction. Stock vLLM and IsoExec have distinct sparse-indexer implementations. Both arms use their training stack's policy log probabilities. Each samples its own responses. Per-step token counts accompany the wall times.

At TP8 the IsoExec prefix cache holds 1,534,080 bytes for one rank’s KDA state per 64-token page. The 34 KDA layers and 11 sparse-attention layers share a logical block table. Each sparse layer reserves 102,400 bytes per page. The scheduler accounts for 1,705,123,840 bytes (1.588 GiB) per rank for a maximum-length 2,048-token context, or 1.191 GiB for a 512-token prompt and a 1,024-token response. In the default layer-compact layout the sparse kernel reads and writes the scheduler’s backing storage. An interleaved layout needs additional private sparse buffers. Prefix reuse and variable response lengths affect the total. Use each engine’s startup KV-capacity and concurrency logs for the measured allocation. The original handoff at `34b376d1` reserves 2.057 GiB per 2,048-token context. With 2 GiB of BF16 cache on the four-layer TP1 fixture, the original engine reported 2,752 slots and the per-layer layout reported 3,712. A cold, warm and reset run verified all four sparse storage addresses and reproduced the trainer’s FP32 log probabilities.

## Validation status on December 2, 2026

The full 45-layer official BF16 model served the SkyRL GSM8K workload on four physical B200s as one TP4/EP4 engine with a 12 GiB per-rank cache, prefix caching, chunked prefill and FULL_AND_PIECEWISE graphs. At revision `6c6f15a4`, native vLLM and IsoExec ran back to back on the same four cards with the same requests (32 prompts × 4 samples per wave, two waves per batch size, up to 1,024 generated tokens); no other user's process appeared on those cards during either run. Generated tokens per second, native / IsoExec: 1,968 / 1,825 (1.08×) at 128 concurrent requests, 1,362 / 1,216 (1.12×) at 64, 854 / 727 (1.18×) at 32 and 177 / 126 at 1. Both arms reused about half of the prompt tokens from the prefix cache. The four-card TP4 engine is close to its 12 GiB cache limit at 128 requests (IsoExec cache use reaches 99%, native about 70%); the recipe's TP8 engines hold half the weights per rank and have several times the cache budget.

At revision `f96fd8a1`, which adds a faster small-batch MoE combine, a one-card serving run of the released first four layers generated 130,595 tokens at 128 concurrent requests, and an independent trainer recomputation matched every sampled token's FP32 log probability bit for bit. A cold, repeated, warm and reset prefix probe returned identical tokens and log probabilities. The four-node training comparison and its 1.10 target remain to be measured on the cluster.

### Earlier status (December 1)

[Per-operator correctness, policy and native timings](glm53-flash-bf16-kernel-status.md) cover the serving and training boundaries with their tested shapes.

The full official BF16 checkpoint passed the static four-node placement and parameter-inventory check. Both large-batch launchers passed SkyRL configuration validation. At revision `07934551`, the four-node declaration and the TP4 four-card serving control both produce full-model program digest `b7c98aebb6cadec4` and 45-layer schedule digest `dee5431c9b5e130d` for the official BF16 weights. The worker identity check compares the loaded IsoExec program with the four-node declaration before serving timed requests. On two B200 GPUs, the TP2 dense down projection matched the TP1 reference on all 4,096 output words per rank. The two-rank CPU expert-exchange tests also check input and parameter gradients, including ranks with zero home tokens. A 32-rank host test of the actual Megatron optimizer-shard filter counts the already-reduced shared and router gradients once in the clipping norm. Two Gloo ranks also reproduced the full gradient norm and every parameter gradient of a single-copy reference, including uneven token ownership. Physical EP32 clipping and update remain part of the training check. The 32-GPU training comparison and its 1.10 performance target still require a measured run on the allocation.

## Four-node runbook

The comparison runs the IsoExec arm first and the native arm second, each on its own Ray cluster started from that arm's node environment. Ray workers inherit the environment of `ray start`, and a job's runtime environment can override a variable but never remove one, so a setting exported before `ray start` would reach every worker of the arm. Run the steps below in order. Once the paths, addresses and interconnect settings of step 1 match the allocation, every command can be pasted as written. Steps 1 through 5 use only CPUs; steps 6 through 10 need the four reserved hosts with idle GPUs.

### 1. Set the node environment

Write these exports into a file on the shared mount and source it in every shell on every node, including the shells that start Ray, build the prebuilt store and launch the arms. Substitute the allocation's paths, addresses and interconnect settings. The supported CUDA toolkits are 13.0 and 13.2, with a driver that supports the chosen one. This checkout targets SM100 and was exercised with CUDA 13.0.88 and 13.2.51, GCC 13 and driver 595.58.03 on B200. The two toolkits give the same engine output bits on a six-layer slice of the model, and every kernel of the deployment's forward passes compiles to the same floating-point operations under both. Only the short-convolution backward differs, because CUDA 13.0 fuses its multiply-add pairs, so trainer gradients can differ between toolkits but never between the nodes of one run. Set `CUDA_HOME` to the toolkit's root on every node and put its `bin` after the runtime's on `PATH`, as the exports below do. The torch extensions and the DeepGEMM kernels compile with `$CUDA_HOME/bin/nvcc`, Triton and CuTe DSL kernels use the compilers bundled with their wheels, and the runtime's `nvidia-cuda-nvcc` wheel is not used. The prebuilt store of step 8 is keyed by the nvcc version, so build it under the same `CUDA_HOME` as the arms; the launcher also refuses a cluster whose nodes report different nvcc versions. The hosts need Git, uv, GNU Make, patch, CUDA headers and driver stubs, and libnuma.

```bash
export CODE=/shared/project/glm53-code RUNTIME=/local/glm53-runtime
export BF16_MODEL=/shared/models/GLM-5.3-Flash-BF16 DATA_DIR=/shared/data/gsm8k
export CHECKPOINT_MANIFEST=/shared/models/GLM-5.3-Flash-BF16.manifest.json
export RUN_ROOT=/shared/results/glm53-bf16-production-01 ADAM_ROOT=/local/nvme/glm53-adam
export CUDA_HOME=/usr/local/cuda-13.2 CXX=g++-13 TORCH_CUDA_ARCH_LIST=10.0a   # or /usr/local/cuda-13.0
export PY="$RUNTIME/venv/bin/python" PATH="$RUNTIME/venv/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$CODE/IsoExec:$CODE/SkyRL:$CODE/SkyRL/skyrl-gym" RAY_DEDUP_LOGS=0
export PINNED_ISOEXEC_COMMIT=FILL_IN_FULL_SHA_OF_IsoExec_glm5.3    # placeholder: the handoff's full commit SHA
export PINNED_SKYRL_COMMIT=FILL_IN_FULL_SHA_OF_SkyRL_fl-integration # placeholder: the handoff's full commit SHA
export HEAD_IP=10.0.0.10 NODE_IP=10.0.0.10 NODE_RANK=0     # node 0's address; this node's address and rank (0-3)
# The site's NCCL and InfiniBand settings, identical on every node (for example NCCL_IB_HCA, NCCL_SOCKET_IFNAME).
```

Model, data, source trees and run outputs can reside on shared storage, and `RUN_ROOT` must be shared because every node writes into it. Give each comparison a fresh `RUN_ROOT` basename, which also names the W&B group and the optimizer subdirectory. A node-local `ADAM_ROOT` keeps the FP32 Adam state, which the trainer reads and writes in full on every step, off shared storage. The official checkpoint needs about 599 GiB, and its language tower holds about 313.3B parameters in 34 KDA and 11 sparse-attention blocks, with three dense feed-forward blocks and 42 routed-expert blocks. The Adam files need at least 876.85 GiB per eight-GPU node on native and 977.72 GiB on IsoExec before alignment and other files. The check before each arm requires 5% more than that free under `ADAM_ROOT` on every node, and each arm deletes its own files on every node when it ends, so the second arm finds the same space as the first. [Training capacity and optimizer I/O](glm53-flash-bf16-training-capacity.md)

### 2. Fetch and pin the sources

Fetch the sources once on the shared mount. IsoExec comes from the `glm5.3` branch of FirstLight-org/IsoExec and SkyRL from the `fl-integration` branch of zanderjiang/SkyRL, each checked out at the full commit SHA that the handoff names and the environment file pins.

```bash
mkdir -p "$CODE" && cd "$CODE"
git clone --branch glm5.3 https://github.com/FirstLight-org/IsoExec.git
git clone --branch fl-integration https://github.com/zanderjiang/SkyRL.git
git -C IsoExec checkout --detach "$PINNED_ISOEXEC_COMMIT"
git -C SkyRL checkout --detach "$PINNED_SKYRL_COMMIT"
```

The pins deliberately avoid the `ISOEXEC_` prefix, which the native arm's environment must not contain. Each arm's `inputs.json` records both checkouts' commits and uncommitted files, and the launcher refuses an arm whose pin is not a full 40-hex SHA, whose checkout is at another commit, or whose tree has uncommitted changes. The check before each arm also requires every node to import both packages from the same paths at the same commits. The SkyRL branch must carry the dependency lock that `environments/default.toml` pins, which the launcher checks as well. The pinned SkyRL records each audited step in `steps.jsonl`, keeps the coordinator's audit log through the trainer's logging setup, and times the old-logprob forward, the forward/backward and the optimizer step apart.

### 3. Install the pinned runtime

Install once per private runtime on every host. The wheel set is pinned to Python 3.12.13, torch 2.14.0, vLLM 0.33.0, Megatron-Core 0.21 and Megatron-Bridge 0.8. Setup downloads locked wheels and pinned sources. The B200 sleep/wake allocator is built into each runtime before Ray starts, and both arms load it. The allocator builder verifies the upstream sources before replacing its own runtime extension, and each arm's `inputs.json` records the allocator's hash.

```bash
cd "$CODE/IsoExec"
make setup-dev ISOEXEC_ROOT="$RUNTIME"
uv pip install --python "$PY" --no-deps -e "$CODE/SkyRL" -e "$CODE/SkyRL/skyrl-gym"
make check-env ISOEXEC_ROOT="$RUNTIME"
allocator=$("$PY" -c 'import importlib.util; print(importlib.util.find_spec("vllm.cumem_allocator").origin)')
"$PY" examples/skyrl/build_vllm_allocator.py "$allocator"
sha256sum "$allocator"
```

#### The runtime relative to SkyRL's own environment

The `fl-integration` branch starts from SkyRL main at `9cbb1bc0` (November 20, 2026) and leaves its `uv.lock` unchanged, so `make setup-dev` installs the wheels that `uv sync --extra megatron` installs in that SkyRL checkout. These are torch 2.14.0+cu130, vLLM 0.33.0, Megatron-Core 0.21.0+ed9c2c8c1, Megatron-Bridge 0.8.0+7171584b, TransformerEngine 2.19.0, FlashInfer 0.7.2.post1, Triton 3.8.0, NCCL 2.30.7, cuDNN 9.24.0.43 and Ray 2.57.0 on CPython 3.12.13. Setup replaces exactly one of them. It installs transformers 5.22.0 in place of the lock's 5.16.1, because IsoExec's conversion of the GLM-5.3 checkpoint needs `core_model_loading.Split`, which 5.16.1 lacks. Both arms run in this one runtime, so the native arm also runs with transformers 5.22.0. The local validation of both arms used exactly this package set.

SkyRL main has since moved to Ray 2.60.1 (#2825, November 30), which also adds `grpcio-reflection` and drops the lock's second protobuf. No other locked package differs. A cluster that already runs SkyRL main's environment, or its `anyscale/ray:2.60.1-py312-cu130` image, therefore differs from the validated runtime in Ray and in transformers. Ray schedules the processes and carries no tensor of either arm, so it does not change the arms' numerics or kernels.

Prefer the runtime above and start Ray from it, as steps 9 and 10 do through the `PATH` of step 1, which puts `$RUNTIME/venv/bin` first. Ray requires the driver, the daemons and the workers to run one Ray version on one CPython patch release, so a Ray cluster that runs SkyRL main's image cannot host drivers from this runtime. If the site must use its existing SkyRL main environment instead, install transformers 5.22.0 into it with the hash from `environments/default.toml`, keep the SkyRL checkout at the pinned `fl-integration` commit and run both arms in that same environment. The launcher checks the SkyRL checkout's `uv.lock` but not the installed versions, and each arm's `inputs.json` records the installed torch, vLLM, Megatron, TransformerEngine, FlashInfer, Triton, transformers and Ray versions. Report the Ray version with the results in that case. Fix whatever breaks under Ray 2.60.1 in SkyRL's `fl-integration` branch, or in IsoExec's `glm5.3` branch for IsoExec code, and record the fix's commit in the results.

### 4. Stage and record the inputs

On one node, download the BF16 release at its pinned revision, write the checkpoint manifest and generate the full GSM8K train and validation parquet files. Both arms consume the same files.

```bash
mkdir -p "$RUN_ROOT"
hf download zai-org/GLM-5.3-Flash-BF16 --revision f9fed3bbc82291073373d67452e9f25317ef7577 --local-dir "$BF16_MODEL"
"$PY" "$CODE/IsoExec/examples/skyrl/glm53_flash_run_record.py" checkpoint-manifest "$BF16_MODEL" \
  --output "$CHECKPOINT_MANIFEST"
"$PY" "$CODE/SkyRL/examples/train/gsm8k/gsm8k_dataset.py" --output_dir "$DATA_DIR"
sha256sum "$DATA_DIR"/{train,validation}.parquet | tee "$RUN_ROOT/dataset.sha256"
```

The manifest command reads all 599 GiB once. It compares every file's size and SHA-256 with the Hub's LFS record, or its git blob with the Hub's, at the pinned revision. It fails on any difference, missing or extra file, and otherwise writes each file's size and hash. At launch each arm checks the checkpoint's file list and sizes, `config.json` and the weight index against this manifest, and records the manifest's own hash beside the GSM8K hashes.

### 5. Validate both arms

The validation builds and checks each arm's SkyRL configuration without Ray or GPUs and writes the resolved configuration. The report then lists every key in which the two configurations differ.

```bash
cd "$CODE/IsoExec"
bash examples/skyrl/run_glm53_flash_4x8.sh isoexec --bf16 --validate-only
bash examples/skyrl/run_glm53_flash_4x8.sh native --bf16 --validate-only
"$PY" examples/skyrl/report_glm53_flash_gsm8k.py --diff-configs \
  "$RUN_ROOT"/validated-config-{native,isoexec}.json > "$RUN_ROOT/config-differences.json"
```

The last command exits with 1 if a difference has no recorded justification. The justified differences are IsoExec's own configuration block and worker environment, including `ISOEXEC_GLM53_EP_OVERLAP=replicated_direct`, the expert path of every serving measurement. Next comes `VLLM_PLUGINS`, which lists IsoExec's two plugins in its arm and every other installed vLLM plugin in the native arm. The remaining keys are stock settings that IsoExec's model replaces, namely the native engines' BF16 cache dtype and 64-token prefix unit, the language-only flags, stock Megatron's router score function, its parameter transpose cache, and three recomputation fields (neither arm recomputes). Sequence parallelism is not among them. The IsoExec arm declares it because the native arm runs it. The native configuration holds no `ISOEXEC_*` variable. The report applies the same check to the configurations the two runs actually resolved.

### 6. Check the fabric and placement before starting Ray

With the GPUs idle and Ray not yet running, record NCCL placement on the reserved hosts. Run the engine command separately on each node, then launch the trainer command concurrently on all four. Each launch records the global rank, hostname and boot ID, physical GPU UUID, process-visible CUDA ordinal, and observed TP and EP group membership. The trainer check requires eight distinct devices on each of four hosts. Its EP32 group verifies 4 KiB at both the receiving and returning endpoints for all 1,024 directed pairs, including 768 between hosts. Each TP8/EP8 engine should report 64 host-local pairs. A rank-zero JSON file records each launch.

```bash
cd "$CODE/IsoExec"
DEP="$PWD/isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k_bf16.json"
torchrun --standalone --nproc-per-node=8 -m isoexec.models.glm5_3_flash.preflight \
  --checkpoint "$BF16_MODEL" --deployment "$DEP" --ranks --side engine --skip memory,prebuilt \
  --rank-receipt "$RUN_ROOT/ranks-engine-${NODE_RANK}.json"
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$HEAD_IP" --master-port=29642 -m isoexec.models.glm5_3_flash.preflight \
  --checkpoint "$BF16_MODEL" --deployment "$DEP" --ranks --side trainer --skip memory,prebuilt \
  --rank-receipt "$RUN_ROOT/ranks-trainer.json"
```

### 7. Time the trainer's inter-node expert traffic

Local tests run inside one NVLink host and cannot show what the trainer's expert-parallel traffic costs between hosts. With the GPUs still idle and Ray not yet running, launch this check concurrently on all four nodes. It uses synthetic tensors at the TP4/DP8/EP32 trainer shapes, needs no checkpoint and finishes in about a minute. For a typical 512-token sequence and the 1,536-token maximum, it times IsoExec's EP exchange of one MoE layer beside plain NCCL all-to-alls of the same bytes. The exchange is a counts exchange and four BF16 all-to-alls, namely the forward dispatch and return and the two backward directions. It also times the per-step ordered EP sum of the router and shared-expert FP32 gradients of all 42 MoE layers, beside an NCCL all-reduce over DP8 of the native per-rank shard of the same tensors (the router whole and a quarter of the shared expert). From these it projects each arm's communication per optimizer step, with 64 one-sequence microbatches per DP rank, one old-logprob forward pass and the replicated-gradient sum.

```bash
cd "$CODE/IsoExec"
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$HEAD_IP" --master-port=29643 scripts/glm53_trainer_ep_preflight.py \
  --output "$RUN_ROOT/ep-preflight.json"
```

Node 0 prints six lines and writes `ep-preflight.json`. The byte counts follow from the shapes and vary only slightly with the synthetic routing, while the times, rates and verdict belong to the fabric.

```text
[EP-PREFLIGHT] world 32 (TP 4 / DP 8 / EP 32), 42 MoE layers, 64 microbatches per step
[EP-PREFLIGHT] exchange per MoE layer, 512 tokens/microbatch (max home rows 128, routed 1024, owner ~1100): IsoExec ~32 MiB in … ms (fwd …, bwd …) = … GB/s; native all_to_all ~34 MiB in … ms = … GB/s
[EP-PREFLIGHT] exchange per MoE layer, 1536 tokens/microbatch (max home rows 384, routed 3072, owner ~3200): IsoExec ~95 MiB in … ms (fwd …, bwd …) = … GB/s; native all_to_all ~97 MiB in … ms = … GB/s
[EP-PREFLIGHT] replicated grads per step: IsoExec ordered EP32 sum of 1106.5M FP32 (18 sums) 8.58 GB in … ms = … GB/s; native DP8 all_reduce of 313.8M FP32 2.20 GB in … ms = … GB/s
[EP-PREFLIGHT] projected per step at 512 tokens/microbatch: IsoExec … s (F+B exchange … + 1 logprob pass … + sum …), native … s (…); IsoExec/native …
[EP-PREFLIGHT] projected per step at 1536 tokens/microbatch: …
[EP-PREFLIGHT] verdict OK: native all_to_all … GB/s at 1536 tokens (floor 8), IsoExec/native per-step communication … (bound 1.1)
```

The verdict decides the next step. `OK` means continue with step 8. `REVIEW` means IsoExec's projected per-step communication exceeds native's by more than 10%. Continue in that case and keep `ep-preflight.json` with the results, because the projected difference bounds how much of a policy-training gap this fabric can explain. `FABRIC` exits with 1. The native all-to-all at 1,536 tokens then sent less than 8 GB/s per GPU, so NCCL is not using the inter-node fabric as configured. Do not start Ray. Correct the NCCL and InfiniBand settings of step 1 on every node and repeat steps 6 and 7.

### 8. Build the IsoExec prebuilt store

A kernel compiled inside a step stalls that step for seconds to minutes, so the IsoExec processes load every compiled artefact from one prebuilt store. While it prepares its loaded layers, each engine launches every row class of the DeepGEMM kernels its placement uses once on temporary operands, and loads the experts' MegaMoE kernels at every tile geometry of the workspace it places (`prebuilt_sweep.warm_engine`). The MegaMoE kernels are compiled without their peers, because the EP degree is only a template constant of the kernel, so one GPU prepares the kernels of an eight-rank engine. Likewise, the trainer warms its own list when it places its first GLM layer, before the first step (`prebuilt_sweep.warm_trainer`). The trainer's list covers the no-grad logprob pass and the training pass at its own placement, including the routed experts' grouped training program, its Triton backward kernels and the expert weight gradients. Both lists are derived from the declaration and the checkpoint the same way the layers choose their providers. With an empty store the engine warm alone compiles for about four minutes; with the kernels present it only loads them. The store is keyed by toolchain and source bytes, never by host or path, so the four nodes share `$RUN_ROOT/prebuilt`.

On node 0, build the torch extensions of the deployment's list (CPU) and compile both sides' kernel lists on one GPU. Then, on every node, verify the extensions and replay both sides' lists with compilation forbidden. The replay fails with `ISOEXEC_PREBUILT_MISSING`, naming the artefact, if anything is absent. The sweep alone completes the store, including the TP8/EP8 MegaMoE kernels, so no engine needs to start with compilation allowed. Last, the listing on node 0 exits with 1 and prints every signature the store lacks. Every command runs with the engines' expert path (`ISOEXEC_GLM53_EP_OVERLAP`, and `ISOEXEC_GLM53_MEGA_REPLICATED` left unset as in the engines), since both select kernels of the list.

```bash
cd "$CODE/IsoExec"
export ISOEXEC_PREBUILT_DIR="$RUN_ROOT/prebuilt" ISOEXEC_GLM53_EP_OVERLAP=replicated_direct
DEP="$PWD/isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k_bf16.json"
LABELS=$("$PY" -c 'from isoexec.models.glm5_3_flash.preflight import PREBUILT_LABELS; print(",".join(PREBUILT_LABELS))')
# Node 0
"$PY" -m isoexec.ops.prebuilt build --dir "$ISOEXEC_PREBUILT_DIR" --only "$LABELS"
CUDA_VISIBLE_DEVICES=0 "$PY" -m isoexec.models.glm5_3_flash.prebuilt_sweep --deployment "$DEP" \
  --config "$BF16_MODEL/config.json" --dir "$ISOEXEC_PREBUILT_DIR" --sweep
# Every node, after node 0 has finished
"$PY" -m isoexec.ops.prebuilt verify --dir "$ISOEXEC_PREBUILT_DIR" --only "$LABELS"
CUDA_VISIBLE_DEVICES=0 ISOEXEC_PREBUILT_ONLY=1 "$PY" -m isoexec.models.glm5_3_flash.prebuilt_sweep \
  --deployment "$DEP" --config "$BF16_MODEL/config.json" --dir "$ISOEXEC_PREBUILT_DIR" --replay
# Node 0, last
"$PY" -m isoexec.models.glm5_3_flash.prebuilt_sweep --deployment "$DEP" --config "$BF16_MODEL/config.json" \
  --dir "$ISOEXEC_PREBUILT_DIR"
unset ISOEXEC_GLM53_EP_OVERLAP
```

The production run does not set `ISOEXEC_DG_JIT_SEAL`. The replay has already shown that the store holds every kernel, and a seal would turn a kernel the lists missed into a failed run instead of a slower first step, which the comparison excludes. The launcher lists the store before and after the arm, and every IsoExec process writes its cold-start record, so the report shows each kernel the run compiled instead of loading. A rehearsal can export `ISOEXEC_DG_JIT_SEAL=load,train` before the IsoExec arm. A DeepGEMM compile after that point in an engine (`load`) or a trainer process (`train`) then fails, with `ISOEXEC_DG_JIT_SEALED` naming the kernel, and so does a Triton compile in a trainer. An engine refuses Triton compiles from the end of vLLM's warm-up instead, because vLLM compiles its own Triton kernels after `load`, in its memory profile, kernel warm-up and graph capture. A Triton compile in a serving step then fails the same way. The `triton.compile` count of each engine's cold-start record shows the Triton kernels it compiled. A run that stalls with an engine log that has `ISOEXEC_DG_JIT_SEALED` is a seal refusal, not a hang.

On December 3 single-card engine probes on the FP8 six-layer slice with an empty Triton cache confirmed the engine's seal points. Sealed at `load` or at `serve`, the engine built and generated. With vLLM's sampler warm-up removed, it refused `_gumbel_sample_kernel` at the first request. A sealed TP2/EP2 trainer on two cards, on the same slice with empty Triton and DeepGEMM caches, then ran steps of 447, 1 and 1,780 tokens, the last made of two sequences of 900 and 880 tokens, and compiled nothing after its `train` point. Before it passed, the probe found four paths that the trainer compiled only after that point. At TP > 1 the KDA layers' output merge admits each Lamport all-reduce mode with a bit compare against pik's P2P tree, and that compare compiled the tree's FP32 kernels, so `warm_trainer_tp` now runs the merge forward and backward on every rung of its ladder. The ordered FP32 sums of the TP and EP groups are admitted the same way, and `warm_trainer_tp` and `warm_trainer_ep` now run them too. The batch-invariant `mean` and `log_softmax` that the trainer installs compiled a Triton kernel at the first use of each specialization, from the loss and the metrics, so the install now runs them on every specialization class, empty dimensions included. The sparse layers projected the right-padded batch, 1,800 rows for the 1,780 tokens, which is more than the probe's `trainer_max_tokens` of 1,792, and so compiled a DeepGEMM layout the warm never built.

From commit 6241931c the trainer's sparse layers project the packed tokens of a microbatch and pad only the selector and the attention, so every projection runs on at most the rows that `trainer_max_tokens` bounds. Earlier runs, the three-node runs among them, projected each microbatch right-padded to its longest sequence. SkyRL packs several sequences into a microbatch up to its token budget, so those padded rows could exceed `trainer_max_tokens` and compile a DeepGEMM layout during the run. Their forward bits, and so the trainer-against-engine log probabilities, are those of the packed projection, because the projections are batch invariant and no valid query reads a padding row. Their timings include the padding rows and any such compile, which makes them, if anything, pessimistic for IsoExec. An old-against-new check on the four-layer slice, with FP8 and with BF16 projections, found no differing logit, log probability or activation gradient. The weight gradients of `q_a_proj`, `kv_a_proj_with_mqa`, `q_b_proj`, `o_proj` and `q_a_norm` reduce over the padding rows as well. The same check found them bitwise equal for sequences of equal length. For sequences of unequal length they differed in at most 3,420 of the 67 million values of an `o_proj` gradient.

### 9. Run the IsoExec arm

On every node, stop any running Ray and start it from the IsoExec node environment, which adds only the store to the common environment. Every `ray start` here and in step 10 makes no TPU chip visible, because Ray counts each `/dev/vfio` group as a TPU chip and, on a host that has one, can otherwise take the node's accelerator to be a TPU.

```bash
ray stop --force
export ISOEXEC_PREBUILT_DIR="$RUN_ROOT/prebuilt"
export TPU_VISIBLE_CHIPS=
# Node 0
ray start --head --node-ip-address="$NODE_IP" --port=6379 --num-gpus=8
# Each of nodes 1-3
ray start --address="$HEAD_IP:6379" --node-ip-address="$NODE_IP" --num-gpus=8
```

Then launch the arm on node 0, and run `ray stop --force` on every node after it returns.

```bash
cd "$CODE/IsoExec"
export RAY_ADDRESS="$HEAD_IP:6379"
bash examples/skyrl/run_glm53_flash_4x8.sh isoexec --bf16 --wandb
```

The same command runs from the SkyRL root as `bash run_gsm8k_glm53_flash_bf16_isoexec_4x8.sh`, and step 10's as `bash run_gsm8k_glm53_flash_bf16_native_4x8.sh`. Both wrappers exec this launcher from the IsoExec checkout beside SkyRL (`ISOEXEC_REPO` overrides it).

Before anything starts on a GPU, the launcher records the arm's inputs and checks the cluster with one Ray task per node. It requires the pinned commits with clean trees, the checkpoint against its manifest, four Ray nodes with eight idle B200 GPUs each, no GPU with a thermal, power-brake or hardware clock slowdown or an uncorrected ECC error, and one Python, package set, driver and nvcc on every node. It also requires enough free optimizer storage, a run directory that every node writes and node 0 reads, the same GSM8K bytes and checkpoint shards everywhere, an unlimited locked-memory limit where InfiniBand is present, and a reachable W&B. In the IsoExec arm the Ray daemons may repeat the launcher's IsoExec settings but not add or change one, and the store must pass the extension verification and the kernel listing of step 8. A failed check prints its reasons, moves `$RUN_ROOT/isoexec` aside to `isoexec.rejected-<time>` and exits with 1, so the same command runs again once the cause is fixed. The run itself takes the GPUs only after these checks, returns SkyRL's exit code and writes it to `rc.txt`.

### 10. Run the native arm

On every node, stop the IsoExec cluster and start Ray from the native node environment, which holds no IsoExec setting.

```bash
ray stop --force
unset $(compgen -e | grep '^ISOEXEC_')
export TPU_VISIBLE_CHIPS=
# Node 0
ray start --head --node-ip-address="$NODE_IP" --port=6379 --num-gpus=8
# Each of nodes 1-3
ray start --address="$HEAD_IP:6379" --node-ip-address="$NODE_IP" --num-gpus=8
```

Then launch the arm on node 0, and run `ray stop --force` on every node after it returns.

```bash
cd "$CODE/IsoExec"
export RAY_ADDRESS="$HEAD_IP:6379"
bash examples/skyrl/run_glm53_flash_4x8.sh native --bf16 --wandb
```

The native arm is stock SkyRL, vLLM and Megatron. The launcher removes every IsoExec setting from its own environment and gives the Ray workers a `VLLM_PLUGINS` that names every installed vLLM plugin except IsoExec's two, since an unset `VLLM_PLUGINS` loads all plugins and IsoExec's would import the `isoexec` package. The cluster check fails the native arm if any node's Ray daemon carries an `ISOEXEC_*` variable or if loading that plugin selection on any node imports `isoexec`. During the run the observer records how many `isoexec` modules every engine and trainer process holds after loading its model, at each engine sleep and at placement, and reads the native engines' loaded model without importing IsoExec.

### 11. Compare the arms

```bash
cd "$CODE/IsoExec"
"$PY" examples/skyrl/report_glm53_flash_gsm8k.py "$RUN_ROOT" --require-profile bf16 \
  --csv "$RUN_ROOT/paper-table.csv" --markdown "$RUN_ROOT/paper-table.md" | tee "$RUN_ROOT/comparison.json"
for arm in native isoexec; do
  "$PY" examples/skyrl/glm53_flash_observer/check_placement.py "$RUN_ROOT/$arm/events" \
    isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k_bf16.json > "$RUN_ROOT/$arm/actual-ranks.json"
done
```

The report exits with 1 unless the comparison is accepted. To exercise the short recipe first, source the environment with a different `RUN_ROOT`, pass `--bf16-smoke` instead of `--bf16` in steps 5, 9 and 10, and use `--require-profile bf16-smoke`. The smoke recipe does not require a prebuilt store, and without one its first steps include the kernel compiles.

### What each arm leaves in its directory

Each arm writes `$RUN_ROOT/<arm>`. `inputs.json` holds the commits and dirty files of both source trees, the SkyRL lock hash, the EP gradient-sum settings, the checkpoint manifest's hash and revision, the GSM8K hashes, the declaration and its hash, the workload, the runtime's package versions, NCCL, cuDNN, driver, nvcc, kernel and allocator hash, and the launcher's recorded environment without secrets. `cluster.json` holds each node's GPUs, clocks and ECC state, InfiniBand ports, limits, storage, Ray daemon environment and the problems and warnings of the check. `resolved-config.json` is the SkyRL configuration the run used. `steps.jsonl` holds one strict-JSON record per update with the full tracker payload, the same numbers W&B receives. `coordinator.log` repeats each update's audit and step-metric line, and `skyrl.log`, `logs/` and `events/` hold the console output, infrastructure logs and observer records. The IsoExec arm adds `prebuilt-verify.txt`, `prebuilt-check.txt`, the store listings `prebuilt-before.tsv` and `prebuilt-after.tsv`, `load-timers/` with each process's cold-start record, and `receipts/` with each trainer rank's resolved EP gradient-sum mode. `rc.txt` holds the exit code, `storage-released.json` the optimizer space each node released, and `wandb/` the W&B files.

### Reading the comparison

`comparison.json` is the authoritative result, and the report reads each update from `steps.jsonl`. `coordinator.log` only cross-checks the records, so any audit or step-metric line it holds must agree with its update's record. A valid measurement has five updates in each arm with finite gradient norms and positive generation, policy training and weight synchronization times, every paper metric present, real prefix hits, chunked prefills and both CUDA replay modes, one loaded-model receipt per engine worker, and the verified physical placement. Its `input_checks` show that both arms ran one entry script, declaration, checkpoint manifest, IsoExec and SkyRL commit, runtime and host set, and that every configuration difference in `config_differences` is justified. In the native arm, `native_isoexec_imports` must list no process. `ep_gradient_sum` must show the per-step EP sum in a receipt from every IsoExec trainer rank and no receipt in the native arm, whose Megatron reduces those gradients itself.

For each update, `steps` gives the count of trainable response tokens whose rollout and trainer FP32 log probabilities differ in any bit, out of all audited tokens, with the largest and mean absolute differences. IsoExec requires zero differing tokens at every step, and the native arm reports what it observed. Both arms run the old-logprob policy forward that the audit compares, which stock SkyRL skips under its default `dppo` loss, and the paper table states each step's time with and without it.

The performance gate compares the arithmetic means over steps 2 to 5 of the step, generation and policy-training wall times, and each IsoExec/native ratio must be strictly below 1.10. The two arms sample different responses, and a step's generation time follows its longest responses. The paper table therefore gives, for every step and arm, the generated tokens, the response-length maximum, median and 90th percentile, the responses that reached the 1,024-token cap, and the generation and training tokens per second. `paper_means_steps_2_to_5` reports each of these as means and as an IsoExec/native ratio, and the token rates give the length-normalized comparison beside the raw wall times. `prebuilt_compiles` lists files the IsoExec run added to the store, and `cold_start_compiles` counts the extension builds, DeepGEMM and Triton compiles of its engine and trainer processes. Both should be empty for a run whose store passed step 8. Preserve `comparison.json`, the two paper tables and both arm directories.

Use the previous FP8-control recipe for comparisons against released FP8 projections. Its default invocation and shorter workload are documented separately. [FP8 control and operator benchmarks](glm53-flash-four-node-gsm8k.md)

### Weights & Biases logging

`--wandb` logs both arms to the W&B project `osdi-isoexec-glm53-flash-bf16-4x8` under entity `zander-jiang`. Each arm becomes one run named `<RUN_ROOT basename>-native` or `<RUN_ROOT basename>-isoexec`, and both share the run group `<RUN_ROOT basename>`, so a fresh `RUN_ROOT` gives a new comparison group. Every step logs the same payload as its `steps.jsonl` record, including the timings, response lengths, token rates and log-probability audit. Provide the API key on node 0 before launching, either exported directly or in a private file that the launcher sources (default `~/.config/isoexec/wandb.env`, override with `WANDB_ENV_FILE`). Never commit the key.

```bash
mkdir -p ~/.config/isoexec && install -m 600 /dev/null ~/.config/isoexec/wandb.env
echo 'WANDB_API_KEY=<key you received separately>' >> ~/.config/isoexec/wandb.env
# optional overrides: WANDB_PROJECT, WANDB_ENTITY, WANDB_RUN_GROUP
```

### Inspecting actual Ray worker placement

The observer attached to both arms emits one record at worker setup for each runtime process group and location. A record includes the rank, hostname, boot ID, physical GPU UUID, CUDA ordinal, rendezvous endpoint and exact TP and EP members. It includes Ray node and actor IDs when the worker has a Ray runtime context. It reads initialized groups without starting a collective. The BF16 comparison report checks the live physical map independently from the standalone preflight. A valid 4×8 run has 32 distinct devices on each side, four host-local TP8/EP8 engine groups, one 32-rank trainer EP group across four hosts, and consistent TP membership for each rank. The standalone topology preflight of step 6 supplies the separate directed cross-host transfer and byte-return evidence, and step 11 writes each arm's observed map to `actual-ranks.json`.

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
