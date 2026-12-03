# GLM-5.3-Flash BF16 — native and IsoExec on four B200 nodes

Run five full-model GSM8K GRPO updates per arm on the same four hosts, eight B200s per host. Each update uses 128 prompts × 4 rollouts, a 512-token prompt limit and up to 1,024 generated tokens. The four rollout engines use TP8/EP8 with BF16 KV, chunked prefill, prefix caching and FULL_AND_PIECEWISE CUDA graphs. The trainer uses TP4/DP8/EP32. Both arms train all routed experts with the official BF16 weights.

| Source | Branch | Pinned revision |
| --- | --- | --- |
| [IsoExec](https://github.com/FirstLight-org/IsoExec/tree/glm5.3) | `glm5.3` | `$PINNED_ISOEXEC_COMMIT`, the full SHA given with this handoff |
| [SkyRL integration and both launch scripts](https://github.com/zanderjiang/SkyRL/tree/fl-integration) | `fl-integration` | `$PINNED_SKYRL_COMMIT`, the full SHA given with this handoff |

An agent operating the allocation starts with [its instructions](glm53-flash-bf16-four-node-agent.md): the pins, the acceptance criteria, what to do when a check fails and what to report.

Both launch scripts sit at the SkyRL root (`run_gsm8k_glm53_flash_bf16_native_4x8.sh`, `run_gsm8k_glm53_flash_bf16_isoexec_4x8.sh`) and run IsoExec's `examples/skyrl/run_glm53_flash_4x8.sh` from the IsoExec checkout beside SkyRL.

## Prepare the allocation

Set these example paths to your site's shared storage and local disks. Use the same absolute paths on every node. Reserve at least 599 GiB for the checkpoint. The optimizer files alone use about 877 GiB per node for native and 978 GiB per node for IsoExec. Keeping both sets on one local volume requires approximately 1.82 TiB per host plus filesystem headroom. Use each site's working NCCL fabric configuration for inter-node EP32.

```bash
export CODE=/shared/glm53/code RUNTIME=/local/glm53-runtime
export BF16_MODEL=/shared/models/GLM-5.3-Flash-BF16 DATA_DIR=/shared/data/gsm8k
export RUN_ROOT=/shared/glm53/results/pair-001 ADAM_ROOT=/local/nvme/glm53-adam
export ISOEXEC_REPO="$CODE/IsoExec" SKYRL="$CODE/SkyRL"
export PINNED_ISOEXEC_COMMIT=FILL_IN_FULL_SHA PINNED_SKYRL_COMMIT=FILL_IN_FULL_SHA   # the two SHAs given with this handoff
export CUDA_HOME=/usr/local/cuda-13.2 CXX=g++-13 TORCH_CUDA_ARCH_LIST=10.0a
export PATH="$CUDA_HOME/bin:$PATH"
```

Clone once onto shared storage. Give each new comparison a fresh `RUN_ROOT`.

```bash
set -euo pipefail
mkdir -p "$CODE" "$RUN_ROOT"
git clone --branch glm5.3 https://github.com/FirstLight-org/IsoExec.git "$ISOEXEC_REPO"
git clone --branch fl-integration https://github.com/zanderjiang/SkyRL.git "$SKYRL"
git -C "$ISOEXEC_REPO" checkout --detach "$PINNED_ISOEXEC_COMMIT"
git -C "$SKYRL" checkout --detach "$PINNED_SKYRL_COMMIT"
git -C "$ISOEXEC_REPO" rev-parse HEAD > "$RUN_ROOT/isoexec.commit"
git -C "$SKYRL" rev-parse HEAD > "$RUN_ROOT/skyrl.commit"
```

Install on each host. The lock pins Python, torch, vLLM and Megatron. Build the B200 sleep/wake allocator in each node's managed runtime.

```bash
cd "$ISOEXEC_REPO"
make setup-dev ISOEXEC_ROOT="$RUNTIME"
export PY="$RUNTIME/venv/bin/python"
uv pip install --python "$PY" --no-deps -e "$SKYRL" -e "$SKYRL/skyrl-gym"
make check-env ISOEXEC_ROOT="$RUNTIME"
allocator=$("$PY" -c 'import importlib.util; print(importlib.util.find_spec("vllm.cumem_allocator").origin)')
"$PY" examples/skyrl/build_vllm_allocator.py "$allocator"
export PATH="$RUNTIME/venv/bin:$PATH"
export PYTHONPATH="$ISOEXEC_REPO:$SKYRL:$SKYRL/skyrl-gym"
mkdir -p "$ADAM_ROOT"
df -h "$ADAM_ROOT"
```

Stage and verify the official checkpoint and GSM8K parquet files once on shared storage.

```bash
"$RUNTIME/venv/bin/hf" download zai-org/GLM-5.3-Flash-BF16 \
  --revision f9fed3bbc82291073373d67452e9f25317ef7577 --local-dir "$BF16_MODEL"
"$RUNTIME/venv/bin/hf" cache verify zai-org/GLM-5.3-Flash-BF16 \
  --revision f9fed3bbc82291073373d67452e9f25317ef7577 --local-dir "$BF16_MODEL" --fail-on-missing-files
"$PY" "$SKYRL/examples/train/gsm8k/gsm8k_dataset.py" --output_dir "$DATA_DIR"
sha256sum "$DATA_DIR"/{train,validation}.parquet > "$RUN_ROOT/dataset.sha256"
```

## Preflight the trainer's inter-node EP traffic

Before starting Ray, time the trainer's expert-parallel communication on this fabric with step 7 of the [four-node runbook](glm53-flash-bf16-four-node.md). It runs on all four hosts at once, takes about a minute, writes `$RUN_ROOT/ep-preflight.json` and exits with 1 when NCCL is not using the inter-node fabric.

## Start Ray and run each arm

Use the allocation's head IP for `HEAD_IP` and each host's own routable IP for `NODE_IP`. On a fresh allocation start the head and workers. On a managed four-node Ray cluster use its existing address.

```bash
# Head only
"$RUNTIME/venv/bin/ray" start --head --node-ip-address="$NODE_IP" --port=6379 --num-gpus=8
# Run on each of the three workers
"$RUNTIME/venv/bin/ray" start --address="$HEAD_IP:6379" --node-ip-address="$NODE_IP" --num-gpus=8
```

On the head, load the team's W&B credential from the cluster secret store or enter it at the hidden prompt below. If the launch account has `~/.config/isoexec/wandb.env`, the scripts read it automatically. A private file with `WANDB_API_KEY=…` may also be selected with `WANDB_ENV_FILE`. The project is [osdi-isoexec-glm53-flash-bf16-4x8](https://wandb.ai/zander-jiang/osdi-isoexec-glm53-flash-bf16-4x8). Both runs use the pair directory name as their W&B group.

```bash
set -euo pipefail
export RAY_ADDRESS="$HEAD_IP:6379"
export WANDB_ENTITY=zander-jiang WANDB_PROJECT=osdi-isoexec-glm53-flash-bf16-4x8
if [[ -z ${WANDB_API_KEY:-} && ! -r ${WANDB_ENV_FILE:-$HOME/.config/isoexec/wandb.env} ]]; then
  read -rsp 'W&B API key: ' WANDB_API_KEY; echo
  export WANDB_API_KEY
fi
"$PY" - <<'PY'
import os, ray
ray.init(address=os.environ["RAY_ADDRESS"])
nodes = [n["Resources"]["GPU"] for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU")]
available = ray.available_resources().get("GPU", 0)
assert sorted(nodes) == [8]*4 and available == 32, (nodes, available)
PY
launch="$SKYRL"   # the launchers sit at the SkyRL root
native="$launch/run_gsm8k_glm53_flash_bf16_native_4x8.sh"
iso="$launch/run_gsm8k_glm53_flash_bf16_isoexec_4x8.sh"
bash "$native" --validate-only
bash "$iso" --validate-only
bash "$native"
bash "$iso"
"$PY" "$ISOEXEC_REPO/examples/skyrl/report_glm53_flash_gsm8k.py" "$RUN_ROOT" \
  --require-profile bf16 | tee "$RUN_ROOT/comparison.json"
```

## Read and share the results

| Location under `RUN_ROOT` | What to inspect |
| --- | --- |
| `native/skyrl.log`, `isoexec/skyrl.log` | Driver startup, errors and W&B run URLs. W&B names end in `-native` and `-isoexec`. |
| `{native,isoexec}/coordinator.log` | Per-step mismatched and audited token counts, mean and maximum logprob difference, unrounded times and response lengths/counts. |
| `{native,isoexec}/events/`, `{native,isoexec}/logs/infra-*.log` | Observed worker placement, actual cache hits, chunked prefill, graph replay and MoE provider. |
| `ep-preflight.json` | The trainer's inter-node EP exchange and replicated-gradient sums on this fabric, both arms' projected per-step communication time. |
| `{native,isoexec}/inputs.json`, `{native,isoexec}/rc.txt`, `comparison.json` | Matched inputs, exit status, both arms' timings and acceptance result. |

For correctness, both arms must finish all five updates and the IsoExec rollout and trainer FP32 logprobs must match bit for bit on every audited response token at every step. The native run records its own observed differences. For performance, compare arithmetic mean times on steps 2–5 for total step, generation and policy training. Each IsoExec/native ratio must be **strictly below 1.10**. Natural EOS changes generated token counts across arms. Report those counts and generated tokens/s alongside elapsed time. Keep step 1 and the per-step spread in the results.

For a separate four-B200 inference-only comparison, use the same ordered devices and 45-layer checkpoint with the production SkyRL HTTP client. Its BS128 result combines generated tokens across two disjoint waves; BS1 and BS4/8/16/32/64 are reported separately. [Serving commands and comparison](glm53-flash-bf16-skyrl-serving.md)

Run the serving threshold check after those two serving commands finish, using the same output paths as the serving guide.

```bash
set -o pipefail
"$PY" "$ISOEXEC_REPO/examples/compare_glm53_bf16_serving.py" "$RUN_ROOT/native-serving" "$RUN_ROOT/isoexec-serving" \
  --require-under-10-percent | tee "$RUN_ROOT/serving-comparison.json"
```

The serving threshold uses the ratio of seconds per generated token at BS128, pooled over both waves. A ratio of exactly 1.10 fails. The release has passed both launcher configuration checks. As of the handoff, the full 32-GPU training comparison and the matched four-GPU full-model serving ratio are pending. Report measured ratios and token counts from the allocation. [Hardware, topology and optimizer details](glm53-flash-bf16-four-node.md)
