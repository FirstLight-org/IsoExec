# DeepSeek-V4.1-Flash low-bit GRPO on three B200 nodes

This comparison runs native SkyRL and SkyRL + IsoExec back to back on the same three hosts with eight B200 GPUs each. Both arms load the official DeepSeek-V4.1-Flash release in its native FP8/FP4 format and train all 40 text layers, including the 384 routed experts. Each arm makes ten GSM8K GRPO updates, and the rollout and trainer log probabilities are audited before every update. The recipe, metrics and acceptance rule are those of the GLM-5.3-Flash BF16 pair (W&B `osdi-isoexec-glm53-flash-bf16-4x8`, runs `u1zf2rqb` native and `top5mbnv` IsoExec). IsoExec must produce zero differing log-probability bits at every step. The IsoExec/native ratio of the step-2–10 means of the step, generation and policy-training wall times must each be below **1.10**.

| Setting | Timed arms | `--rehearsal` |
| --- | ---: | ---: |
| Prompts × samples per update | 96 × 4 | the fewest sequences that split over the trainer's DP ranks (3 × 4 at DP6) |
| Maximum prompt and generated lengths | 512 and 1,024 | same |
| Updates per arm | 5 | 2 |
| Rollout | one TP8/EP8 engine per node | same |
| Trainer | TP4, DP6, EP24, ETP1 in both arms; 1,536 real tokens per microbatch (SkyRL's budget); IsoExec captures up to 1,728 rows (`trainer_max_tokens`) | same |
| Trainer precision | native: fake quantization at the engine's quantization points, BF16 straight-through backward (`SKYRL_DSV41_FAKE_QUANT`); IsoExec: the release's codes through the engine's program | same |
| Seal | none | `ISOEXEC_DG_JIT_SEAL=serve,train` (IsoExec) |

Both arms use GRPO with SkyRL's `dppo` loss, seed 42, learning rate 1e-6, one mini-batch per update and temperature 1 with top-p 1. The engines run with chunked prefill, prefix caching, a 4,096-token chunk budget, 128 sequence slots, 2,048-token contexts, FULL_AND_PIECEWISE graphs up to 128 tokens and 0.8 memory utilization. Placement is `colocate_all` with level-2 sleep. The disk Adam optimizer keeps FP32 moments on node-local NVMe with 64 MiB of staging and offloads after each step, and gradients reduce in FP32. The launcher is `examples/skyrl/run_v41_flash.sh`. It reads the shape from the declaration `isoexec/models/deepseek_v4_1_flash/deploy/node3x8_gsm8k_lowbit.json` (override `V41_DEPLOYMENT`), which hashes to program digest `6e39a960…` (`python -m isoexec.models.deepseek_v4_1_flash.deployment check`). The 4×8 declaration (`node4x8_gsm8k_lowbit.json`, TP4/DP8/EP32) produces the same digest, and the same launcher runs it.

SkyRL's token budget, `trainer.max_tokens_per_microbatch`, is 1,536 real tokens in both arms, and the longest sequence (512 + 1,024) fits it. At trainer TP above 1, SkyRL pads each packed sequence to a multiple of TP (`get_packed_seq_align_size`), so a microbatch's rows exceed its real tokens by up to TP − 1 per sequence. The IsoExec trainer's rows per launch therefore have their own source, the declaration's `trainer_max_tokens`: the budget plus TP − 1 rows for each of the 64 sequences a DP6 rank can receive in one update, 1,536 + 64 × 3 = 1,728 (1,680 at 4×8, 48 sequences per DP8 rank). The launcher passes it as `isoexec.trainer_capture_max_tokens`, and `deployment sweep-args` passes it to the prebuilt sweep as `--trainer-max-tokens`. A microbatch above the capture bound would compile after the train seal, and the seal would refuse it. The input check refuses a declaration whose bound is below the budget plus that padding, and the report rejects an arm whose budget is not the recorded one or whose capture bound differs from the declaration.

The release CED prefill program is `bounded_replay`. For a turn whose prompt ends at token P, the decoder replays from s = max(0, P − 128), and the trainer scores each sequence's decoder segment from that start. GSM8K is single-turn, so every sequence has one segment: with the chat template, 863 of the 7,473 training prompts (11.5%) exceed 128 tokens and start their segment after token 0, and the longest is 258 tokens. Both cases are covered. A multi-turn workload would have to pass s for every turn to the trainer (`program.DecoderSegments.replay`); do not switch this recipe to multi-turn without it.

## Checklist and wall time

Each step below, in order. Every path is a step-1 variable (`$CODE`, `$RUNTIME`, `$SKYRL_SRC`, `$CKPT`,
`$CHECKPOINT_MANIFEST`, `$DATA_DIR`, `$RUN_ROOT`, `$ADAM_ROOT`, `$XDG_CACHE_HOME`, `$ISOEXEC_PREBUILT_DIR`). The times
are estimates for 3×8 B200; the measured ones say where they come from.

| Step | Where | Wall time |
| --- | --- | --- |
| 1. Node environment, `ray start` | every node | minutes |
| 2. Sources and runtime at the pins | every node | the install's own time |
| 3. Stage the checkpoint, `checkpoint-manifest`, GSM8K | one node | the manifest reads 476 GB once: I/O bound, about 4 min at 2 GB/s, 8 at 1 GB/s |
| 4. Validate both arms (CPU) | node 0 | 2 to 3 min per arm |
| 5. EP preflight | every node, together | minutes |
| 6. Prebuilt store: build, sweep, replay, listing | node 0, then every node | the extension build took about 4 min here (MAX_JOBS=16); the sweep of the 29 signatures (TP8 engine, TP4 trainer) is measured on the cluster |
| 7. Rehearsals (two updates each) | node 0, a Ray cluster per arm | native: 476 GB load per node plus FlashInfer's first autotune, about 30 to 40 min (the 4-card lane: 38.6 min engine start without the cache, 5.8 with it); IsoExec: the load and its trainer build |
| 8. Timed IsoExec arm | node 0 | each arm's cluster check first, per node: the venv against its RECORDs (135,228 files: 26 s cold, 4 s cached on the release runtime), the checkpoint's 476 GB against the manifest (the first check of a node reads it all again, about the manifest's time; later checks hit the cache), and the 60 s host-RAM window; then the engine start and ten updates |
| 9. Timed native arm | node 0 | the same, its engines loading the rehearsal's autotune results |
| 10. Cross-arm diff and report | node 0 | seconds |

## 0. The shape: 3×8 at trainer TP4

[Training capacity](v41-flash-lowbit-training-capacity.md) gives the static bytes per trainer GPU, per node and per node's disk. At trainer TP1 three nodes fit neither arm: EP24 puts 16 routed experts per layer on every rank, and native would have 6.2 GiB of HBM left before activations, IsoExec 11.3 GiB short. **At TP4/DP6/EP24 both arms fit statically**: native has 37.4 GiB left before activations and IsoExec 14.5 GiB. TP4 shards what each arm's model shards. Native shards `wq_b`, `attn_sink`, `wo_a`, `wo_b`, the shared expert, the embedding and the head, as megatron-core and the V4.1 TP port do. IsoExec shards the attention's `wq_b`, `attn_sink`, `wo_a` and `wo_b` (masters, codes and scales) and the head, and keeps the embedding and the shared expert whole on every TP rank, so TP4 frees 25.7 GiB per GPU for IsoExec against native's 31.2. The 22.9 GiB between the arms are IsoExec's FP8/FP4 codes and scales (14.2 GiB) and its replicated embedding and shared expert (8.7 GiB). The low-bit trainer keeps no derived copy of its codes on the device; it decodes and packs per call (about 0.5 GiB per layer, transient). The activation peak at 1,728 rows per microbatch is the first thing to measure on the GPUs, IsoExec's above all. Host memory is ample, with about 1.2 TiB free per node during rollout.

Both arms run the same layout, sequence parallelism included. Native's V4.1 attention runs at TP4 through the V4.1 TP port of native SkyRL, and megatron-core's MoE layer requires sequence parallelism at TP above 1. IsoExec's V4.1 trainer runs Megatron's sequence parallelism too (fb545c7b), with every row bitwise the TP program's without it. The declaration's `trainer.sequence_parallel` turns it on in both arms, as in GLM's `node3x8_gsm8k_bf16_sp.json`.

### Reduced workload (one switch)

If the full workload does not fit both arms without recomputation (the operator's measured trainer peaks, PR #16), run a reduced 3×8 declaration instead of the default, with `export V41_DEPLOYMENT=$CODE/IsoExec/isoexec/models/deepseek_v4_1_flash/deploy/node3x8_gsm8k_lowbit_reduced.json` in the step-1 environment, so that every step (sweep, rehearsals, timed arms) uses it:

| Declaration | Responses | Token budget | `trainer_max_tokens` |
| --- | --- | --- | --- |
| `node3x8_gsm8k_lowbit.json` (the recipe) | 1,024 | 1,536 | 1,728 |
| `node3x8_gsm8k_lowbit_reduced.json` | 512 | 1,024 | 1,216 |
| `node3x8_gsm8k_lowbit_reduced_fallback.json` | 384 | 768 | 960 |

Each reduced declaration is the 3×8 placement and program (digest `6e39a960…`) with a labelled `workload` and two trainer settings that every arm then runs: `recompute: false` (no activation recomputation, `trainer.gradient_checkpointing=false`) and `remove_microbatch_padding: true` (packed microbatches), beside SP and one MLP chunk. Its `trainer_max_tokens` is the budget plus TP − 1 rows for each of the 64 sequences a DP6 rank receives. The launcher takes the response length and token budget from the declaration, and the input check refuses settings that differ from it. The fallback's 768-token budget is below its longest sequence (512 + 384), which SkyRL's packer then trains alone in one over-budget microbatch; the bound covers it. The engines' configuration is unchanged. The sweep must cover the declaration's trainer rows (step 6, `sweep-args` derives them), and packing native's microbatches needs a SkyRL pin with `09340ef9` (native V4.1 attention on packed microbatches), which `5b52cc05` lacks: pin the aligned SkyRL branch's head, and the input check refuses a native arm without it. The report labels the comparison with the declaration's deviation from the recipe and its reason (`workload_deviation`, the Markdown's first line), and the cross-arm diff lists the deviation as class b with that reason in every arm.

## 1. Node environment

Write these exports into a file on the shared mount and source it in every shell on every node: the shells that start Ray, build the store and launch the arms. The supported CUDA toolkits are **13.0 and 13.2**, and the launcher refuses any other `CUDA_HOME`. Set `CUDA_HOME` to the toolkit's root on every node, and put its `bin` after the runtime's on `PATH`. The torch extensions and DeepGEMM kernels compile with `$CUDA_HOME/bin/nvcc`, and the prebuilt store is keyed by nvcc's version, so **build the store under the same `CUDA_HOME` as the arms**. The cluster check also refuses nodes whose nvcc versions differ.

```bash
export CODE=/shared/project/v41-code RUNTIME=/local/isoexec-runtime
export SKYRL_SRC=$CODE/SkyRL CKPT=/shared/models/DeepSeek-V4.1-Flash-isoexec DATA_DIR=/shared/data/gsm8k
export CHECKPOINT_MANIFEST=/shared/models/DeepSeek-V4.1-Flash-isoexec.manifest.json
export RUN_ROOT=/shared/results/v41-lowbit-3x8-01 ADAM_ROOT=/local/nvme/v41-adam
export CUDA_HOME=/usr/local/cuda-13.0 TORCH_CUDA_ARCH_LIST=10.0a       # or /usr/local/cuda-13.2
export PY="$RUNTIME/venv/bin/python" PATH="$RUNTIME/venv/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$CODE/IsoExec:$SKYRL_SRC:$SKYRL_SRC/skyrl-gym" RAY_DEDUP_LOGS=0
export PINNED_ISOEXEC_COMMIT=FILL_IN_FULL_SHA                       # the recipe branch's head, on 111b46fb or later
export PINNED_SKYRL_COMMIT=5b52cc0518cc2a4bfa4f991f547049fd79d20061  # v41-lowbit-e2e-skyrl (or a later head)
export HEAD_IP=10.0.0.10 NODE_IP=10.0.0.10 NODE_RANK=0          # node 0's address; this node's address and rank
# Before every `ray start`: hosts with VFIO groups otherwise register as TPU:1 with no GPU (about one start in three),
# and Ray's object store would otherwise claim 30% of RAM in /dev/shm, which IsoExec's Engram segments need.
export TPU_VISIBLE_CHIPS= RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES=2147483648
# Persistent and per node: vLLM's cache, with the native engines' FlashInfer autotune results, is $XDG_CACHE_HOME/vllm.
export XDG_CACHE_HOME=/local/nvme/v41-xdg-cache   # leave VLLM_CACHE_ROOT and VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR unset
# The site's NCCL and InfiniBand settings, identical on every node.
```

`RUN_ROOT` is on shared storage by default, because every node writes into it. A site without shared storage sets `V41_NODE_LOCAL_RUN_ROOT=1`: `RUN_ROOT` is then a node-local directory at the same path on every node, and `CODE`, `RUNTIME`, `CKPT`, `CHECKPOINT_MANIFEST`, `DATA_DIR` and the prebuilt store (step 6: sweep on node 0, copy `$RUN_ROOT/prebuilt` to every node, then verify and replay there) are copies at the same paths. The cluster check compares every node's sources, installed files and checkpoint hashes, so a stale copy is refused. The node watchers hand node 0 each node's memory samples, probe records, processes and contamination during the arm. The workers' own files (`logs/`, `receipts/`, `load-timers/`, `vllm-steps/`) stay on their nodes: after each arm, copy every other node's `$RUN_ROOT/<arm>` into node 0's without overwriting (`rsync -a --ignore-existing`) before step 10. A site whose `/dev/shm` holds less than the 378 GiB of IsoExec's two Engram copies (GKE caps it at 250 GiB) also sets `V41_HOST_BUFFERS=memfd`: the segments then live in memfds, bounded by host memory, which the cluster check counts instead. Give each comparison a fresh basename, which also names the W&B group. `ADAM_ROOT` must be node-local and hold 2,200 GiB × 1.05 free on every node (IsoExec; 2,065 GiB × 1.05 for native). The check before each arm enforces this, and each arm deletes its own files when it ends.

`XDG_CACHE_HOME` must be on persistent storage and must not change on any node between the native rehearsal and the timed native arm. The first start of a native engine autotunes FlashInfer's kernels for about 30 minutes. It saves the results per rank under `$XDG_CACHE_HOME/vllm/flashinfer_autotune_cache/0.7.2.post1/100a/<config hash>/`; the 4-card e2e lane saved 140 configurations per rank, and its engine initialization took 38.6 minutes without the cache and 5.8 with it. The timed native arm must load these files, and the report rejects a timed native arm that autotuned. The entry script forwards `XDG_CACHE_HOME` to IsoExec's workers, but the native engines inherit it only from the Ray daemon, so export it before every `ray start` (sourcing this file does). Leave `VLLM_CACHE_ROOT` and `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` unset, because either would move the autotune results away from `$XDG_CACHE_HOME/vllm`. Each node's engine writes the same eight file names, so do not point all nodes at one directory. If local disks do not survive between allocations, use a per-host directory on the shared mount.

`V41_ENGINE_UTIL` (default 0.8) is vLLM's start-up budget, and in this recipe it also sizes the KV cache, because the recipe sets no `kv_cache_memory_bytes` (as for GLM). Both arms must use the same value, and the report refuses arms whose settings differ. 0.8 suits a dedicated allocation; for shared hosts, see "Free-memory failures" in step 9.

## 2. Sources and runtime

IsoExec comes from FirstLight-org/IsoExec, at the commit that carries this recipe (branch `v41-3x8-recipe`, on `v41-multinode-recipe`, which sits on `v4.1_lowbit_e2e` at `111b46fb`). Pin it at or after `111b46fb`. Older heads lack some of the following:

- `5424ce84`, the SkyRL offload fix. Without it, SkyRL's offload restores the load-time host copy of the FP8/FP4 codes at every backload, so from step 2 on the trainer scores with codes the engine no longer holds.
- `ea24fa24` and `7863a192`, `50eab769` and `1376bdfd`: the seal fix, and the entropy and batch-invariant reduction kernels compiled before the train seal (step 7).
- `b4a4dc60` and `23a0b205`, the CUDA 13.0 builds of the DSA leaf and indexer. Without the first, the leaf does not build under 13.0 (its e4m3 → BF16 conversion used the PTX 9.2 `cvt`). Without the second, 13.0's ptxas contracts the mul-then-add pairs into one FFMA2, which rounds differently from the scalar round-to-nearest ops.
- `cb77edcf`, `f54dc3b6` and `1499f2c9`, the trainer that keeps no derived copy of its codes on the device. Without them the IsoExec trainer kept about 21 GiB more per GPU (measured at 4×8 TP1) and does not fit 3×8 ([capacity](v41-flash-lowbit-training-capacity.md)).
- The bit-neutral trainer speedups `41396452` and `4720d839`.

SkyRL comes from the V4.1 low-bit e2e lane: zanderjiang/SkyRL, branch `v41-lowbit-e2e-skyrl`, at or after `6639a4dc` (`6639a4dca4774972ec20390ea17d917993cb783d`). That head adds native trainer TP over the V4.1 attention heads (`72aa9394`, `95515adb`, `d1736a58`) and fake quantization at the engine's quantization points (`86b28c86`, `51612987`), which the launcher turns on with `SKYRL_DSV41_FAKE_QUANT=vllm_sm100`. Its `uv.lock` matches `environments/default.toml` (`lock_sha256 27f07903…`). Both arms run SkyRL's default level-2 sleep for a full-weight sync, as GLM does, and the recipe does not change it. The native engines need three level-2 sleep fixes from this branch. A level-2 sleep discards the weights pool, and these fixes keep the load-time device state that vLLM's V4.1 reload reads valid across that discard:

- `b2e5cf2d`: the MegaAttn `wq_b` / `wo_a` loaders close over a host copy of their permutation.
- `b2e5cf2d`: each receiving engine empties the MXFP4 TRT-LLM cache of device permute indices (`_cache_permute_indices`) before every full update.
- `5b52cc05`: each receiving engine records each MoE quant method's experts constants (`gemm1_alpha`, `gemm1_beta`, `gemm1_clamp_limit`) once, at the addresses the FULL decode graphs captured. After every reload it copies the rebuilt object's values into those tensors and rebinds the object to them.

In the colocated recipe every weight sync follows a level-2 sleep, the first one included. Without `b2e5cf2d`, each sync loads a permutation of the trained weights, and the 4-card e2e lane measured a mean trainer-against-rollout gap of 10 nats. Without `5b52cc05`, the decode graphs read garbage in place of the SwiGLU clamp limit (1.50, 1.53 and 1.45 nats at steps 1–3), so `b2e5cf2d` alone is not enough. With all three fixes, native at trainer TP1/EP4 measured 0.312, 0.310 and 0.305 nats, which was native's own precision gap without fake quantization: a BF16 Megatron forward against the engine's FP8/FP4 decode with its NVFP4 KV cache. IsoExec measured 0 at every step. This recipe's native arm fake-quantizes at the engine's quantization points (`SKYRL_DSV41_FAKE_QUANT`), so both arms compute on the engine's values. Expect native's gap to stay near 0.3 nats: on the 6-layer slice fake quantization did not move it (0.137 → 0.140 nats), because the engine's decode and its own prefill of the same tokens differ by as much (0.130), and on the 4-card lane native's decode-vs-prefill difference was 0.25–0.30 nats. These functions write no log line. (SkyRL's older `restore_moe_kernel_constants` logs only when it refills FlashInfer CUTLASS constants, which V4.1's TRT-LLM MXFP4 path may never do.) Check them through the pin, which each arm's `inputs.json` records, and through their CPU tests at that pin. At `5b52cc05` these tests pass 13 of 13 with no GPU:

```bash
cd "$SKYRL_SRC" && CUDA_VISIBLE_DEVICES= PYTHONPATH="$SKYRL_SRC:$SKYRL_SRC/skyrl-gym" \
  "$PY" -m pytest -q tests/backends/skyrl_train/patches/vllm/test_reload_index_tensors.py
```

Pin both repositories as full SHAs. Both arms run the same two commits, and the timed arms refuse a pin that is not a full SHA, a checkout at another commit, or uncommitted changes.

Install the runtime once per host as for GLM (`make setup-dev ISOEXEC_ROOT="$RUNTIME"`, then SkyRL and skyrl-gym editable without dependencies, then `make check-env`). It was validated with Python 3.12, torch 2.14.0+cu130, vLLM 0.33.0, FlashInfer 0.7.2.post1 and Ray 2.57.0. Start Ray from this runtime on every node.

## 3. Stage the checkpoint and data

The release's `config.json` does not declare a recipe, and without one IsoExec would run the BF16 recipe. Stage a directory that links every release file and carries a `config.json` declaring the native low-bit recipe. Both arms load this directory; stock vLLM and SkyRL ignore the extra key. Then hash it once and generate GSM8K.

```bash
mkdir -p "$CKPT" && for f in /shared/models/DeepSeek-V4.1-Flash/*; do ln -sfn "$f" "$CKPT/"; done
rm "$CKPT/config.json"
"$PY" - /shared/models/DeepSeek-V4.1-Flash/config.json "$CKPT/config.json" <<'EOF'
import json, sys
cfg = json.load(open(sys.argv[1])); cfg["isoexec_recipe"] = "sm100_lowbit_native"
json.dump(cfg, open(sys.argv[2], "w"), indent=2)
EOF
"$PY" "$CODE/IsoExec/examples/skyrl/v41_flash_run_record.py" checkpoint-manifest "$CKPT" --output "$CHECKPOINT_MANIFEST"
"$PY" "$SKYRL_SRC/examples/train/gsm8k/gsm8k_dataset.py" --output_dir "$DATA_DIR"
```

The manifest reads all 476 GB once. Each arm then checks the checkpoint's files, sizes, config and index against it, and records the manifest's hash beside the GSM8K hashes. Each arm's cluster check also hashes every node's own copy against the manifest. A node's first check reads its 476 GB; the hashes are cached in `$ADAM_ROOT/.v41-hash-cache`, keyed by inode, size, mtime and ctime, so later checks read only files that changed.

## 4. Validate both arms (CPU)

```bash
cd "$CODE/IsoExec"
for arm in isoexec native; do bash examples/skyrl/run_v41_flash.sh $arm --validate-only; done
"$PY" examples/skyrl/report_v41_flash_gsm8k.py --diff-configs \
  "$RUN_ROOT"/validated-config-{native,isoexec}.json > "$RUN_ROOT/config-differences.json"
```

The last command exits with 1 if any difference lacks a recorded justification. Every difference has one, as listed under "Forced differences" below.

**Between GPU phases** (steps 5–9: the preflight, the sweep and its replays, each rehearsal and each arm), wait for the previous phase's processes to exit before reusing their cards. Each process that ran IsoExec's trainer kernels starts a private MPS control daemon with an MLOPart server (DeepGEMM's locality-domain allocation, `isoexec/ops/_vendor/deep_gemm/utils/mlopart.py`). When the process ends, the daemon's teardown keeps it in uninterruptible sleep for about four minutes after its last output, and it holds its card the whole time. Killing it does not help, because a process in that state ignores signals until the teardown ends. Budget the four minutes, and check that `nvidia-smi --query-compute-apps=pid --format=csv,noheader` prints nothing on every node. The launcher's cluster check waits up to ten minutes for busy cards before it refuses an arm.

## 5. Fabric and EP traffic (GPUs idle, no Ray)

Run the trainer EP preflight on all nodes concurrently ([preflight page](v41-four-node-preflight.md)). It reads its layout from the declaration and projects each arm's per-step communication.

```bash
torchrun --nnodes=3 --nproc-per-node=8 --node-rank="$NODE_RANK" --master-addr="$HEAD_IP" --master-port=29643 \
  scripts/v41_trainer_ep_preflight.py --deployment isoexec/models/deepseek_v4_1_flash/deploy/node3x8_gsm8k_lowbit.json \
  --output "$RUN_ROOT/ep-preflight.json"
```

`FABRIC` (exit 1) means NCCL is not using the inter-node fabric. Fix the NCCL settings before starting Ray. `REVIEW` means continue, but keep the file with the results.

## 6. Build the IsoExec prebuilt store (cluster toolkit)

The engines (TP8, 4,096 rows) and the trainer (TP4, 1,728 rows) derive their DeepGEMM lists from the declaration. The TP8 engine adds two signature kinds over the 4-card TP4 store, `v41_fp8_codes` and `v41_woa_fp8`, and its projection shapes are new. The TP4 trainer's attention shapes differ from a TP1 trainer's (`wq_b` N = 8,192, `wo_a` two groups per rank, `wo_b` K = 2,048 in two segments), and its row bound is 1,728. A store swept for the 4-card e2e lane or for a TP1 trainer does not cover them, so sweep this declaration. The torch extensions include `digest_sm100`.

Sweep at the pinned IsoExec commit under the cluster's `CUDA_HOME`, into a new directory. The store's keys cover each kernel's sources and the toolkit, so a store from another commit or toolkit does not serve this one. The 4-card lane's store, in particular, was swept before the DSA kernel changes `b4a4dc60` and `23a0b205`. The build must cover the seven `dsa_*` extensions (`dsa_attn`, `dsa_bwd`, `dsa_dualrail`, `dsa_indexer`, `dsa_mqa`, `dsa_prims`, `dsa_topk`). `LABELS` below lists them with the other extensions (`PREBUILT_LABELS`), so build with it rather than a shorter list. A store without them is refused at the train seal, as the trainer lane's first gate launch was. The launcher's `prebuilt verify` refuses such a store before the IsoExec arm starts.

```bash
cd "$CODE/IsoExec"
export ISOEXEC_PREBUILT_DIR="$RUN_ROOT/prebuilt"
DEP=isoexec/models/deepseek_v4_1_flash/deploy/node3x8_gsm8k_lowbit.json
LABELS=$("$PY" -c 'from isoexec.models.deepseek_v4_1_flash.deployment import PREBUILT_LABELS; print(",".join(PREBUILT_LABELS))')
mapfile -t SWEEP < <("$PY" -m isoexec.models.deepseek_v4_1_flash.deployment sweep-args "$DEP")
# SWEEP = --recipe sm100_lowbit_native --engine 8:8 --max-num-batched-tokens 4096 --max-num-seqs 128
#         --trainer 4:24 --trainer-max-tokens 1728
# Node 0: extensions (CPU), then both sides' kernels on one GPU
"$PY" -m isoexec.ops.prebuilt build --dir "$ISOEXEC_PREBUILT_DIR" --only "$LABELS"
CUDA_VISIBLE_DEVICES=0 "$PY" -m isoexec.models.deepseek_v4_1_flash.prebuilt_sweep --config "$CKPT/config.json" \
  "${SWEEP[@]}" --dir "$ISOEXEC_PREBUILT_DIR" --sweep
# Every node, after node 0: verify the extensions, replay with compilation forbidden
"$PY" -m isoexec.ops.prebuilt verify --dir "$ISOEXEC_PREBUILT_DIR" --only "$LABELS"
CUDA_VISIBLE_DEVICES=0 ISOEXEC_PREBUILT_ONLY=1 "$PY" -m isoexec.models.deepseek_v4_1_flash.prebuilt_sweep \
  --config "$CKPT/config.json" "${SWEEP[@]}" --dir "$ISOEXEC_PREBUILT_DIR" --replay
# Node 0, last: lists what the store lacks (exit 1 if anything)
"$PY" -m isoexec.models.deepseek_v4_1_flash.prebuilt_sweep --config "$CKPT/config.json" "${SWEEP[@]}" \
  --dir "$ISOEXEC_PREBUILT_DIR"
```

A replay that refuses with `ISOEXEC_PREBUILT_MISSING` names the missing artefact. Every IsoExec launch repeats the extension verification and the listing, and refuses to start if either fails.

## 7. Rehearse both arms (not timed)

The rehearsals run two updates at the fewest sequences that split over the trainer's DP ranks (3 prompts × 4 samples, two sequences per DP6 rank), with the timed arms' engine configuration, into `$RUN_ROOT/rehearsal-<arm>`. Run each on its own Ray cluster, exactly as for the timed arms (steps 8 and 9).

- **IsoExec, sealed.** The launcher exports `ISOEXEC_DG_JIT_SEAL=serve,train`. An engine compile after vLLM's warm-up and capture, or a trainer compile after its preparation, then fails with `ISOEXEC_DG_JIT_SEALED` and names the kernel. A clean sealed rehearsal proves the store covers both sides at this geometry. The seal holds with an empty inductor cache, so no shared `TORCHINDUCTOR_CACHE_DIR` is needed. Every IsoExec trainer compiles SkyRL's entropy (`7863a192`) and the batch-invariant reductions' Triton kernels (`50eab769`, `1376bdfd`) before its seal point, and once sealed, inductor compiles in the sealed process, where the seal refuses the kernel (`ea24fa24`). Do not export the seal before `ray start`. The timed arm's check refuses a Ray daemon that carries an IsoExec setting the launcher does not use.
- **Native, autotune pre-warm.** The first start of a native engine autotunes FlashInfer's kernels for about 30 minutes. It writes per-rank tactics to `$XDG_CACHE_HOME/vllm/flashinfer_autotune_cache/0.7.2.post1/100a/<config hash>/autotune_configs_dp0_rank{0..7}.json` on each node (step 1). The hash covers the engine configuration but not the memory utilization or KV size, so the rehearsal's files serve the timed arm. Its engines log `Running FlashInfer autotune with …` and `[Autotuner]: Saved N configs to …`. A timed native arm that loads the cache logs only `Using FlashInfer autotune cache file: …`, and the report rejects a timed native arm that autotuned. The engine-health timeout is 7,200 s to cover this first start. IsoExec engines log the same autotune line on a cold cache, but they have no FlashInfer MoE to tune, so it takes about a second (the 4-card e2e lane: native 30 min, IsoExec 1 s).

```bash
bash examples/skyrl/run_v41_flash.sh isoexec --rehearsal     # on the IsoExec Ray cluster
bash examples/skyrl/run_v41_flash.sh native --rehearsal      # on the native Ray cluster
```

Then grep both rehearsals (and later both timed arms) with the e2e lane's sealed-rehearsal list:

```bash
v41_greps() {   # v41_greps <arm directory>
  local d=$1; logs() { grep -rahE "$@" "$d/skyrl.log" "$d/logs" 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g'; }
  echo "== refusals";            logs 'WEIGHTS_DISCARDED|ISOEXEC_DG_JIT_SEALED|JitSealed|ISOEXEC_PREBUILT_MISSING|ISOEXEC_EP_GRAD_SUM_REFUSED' | sort | uniq -c | head
  echo "== pik fallbacks";       logs '\[ISOEXEC-PIK\] WARNING|REFUSED|P2P peer probe raised|vec/fused kernel raised|narrowing-root path raised' | sort | uniq -c | head
  echo "== pik unavailable";     logs 'ISOEXEC-PIK.*(unavailable|DISABLED)' | sort | uniq -c | head
  echo "== EP forward rows";     logs 'ISOEXEC_EP_FORWARD_ROWS' | sort | uniq -c | head
  echo "== sampler refusals";    logs 'ISOEXEC_DG_JIT_SEALED|JitSealed' | grep -E '_gumbel_sample_kernel|topk_topp' | sort | uniq -c | head
  echo "== native reload patch"; logs 'Installed DeepSeek-V4/V4.1 weight-sync reload patch' | wc -l
  echo "== flashinfer autotune"; logs 'Running FlashInfer autotune with|\[Autotuner\]: Saved|Using FlashInfer autotune cache file' | sort | uniq -c | head
}
v41_greps "$RUN_ROOT/rehearsal-isoexec" | tee "$RUN_ROOT/rehearsal-isoexec/greps.txt"
v41_greps "$RUN_ROOT/rehearsal-native" | tee "$RUN_ROOT/rehearsal-native/greps.txt"
```

The IsoExec rehearsal passes when every IsoExec count is zero and `rc.txt` is 0. The native rehearsal passes when the reload patch line appears on every engine worker (8 per node) and `rc.txt` is 0. The reload patch is SkyRL's `apply_deepseek_v4_reload_patch` (vllm#64357), installed through SkyRL's worker extension. A bare vLLM engine crashes at the first weight-sync chunk. The three level-2 sleep fixes (step 2) write no log line, so for them the evidence is the SkyRL pin and their CPU tests. A native arm without them shows the symptom instead, from step 1 on: a mean trainer-against-rollout gap near 10 nats without `b2e5cf2d`, or near 1.5 without `5b52cc05`, against about 0.31 with all three and no fake quantization, and about the same with this recipe's fake quantization (`steps.jsonl`, `coordinator.log`). The native rehearsal is also the first run of native SkyRL's V4.1 attention at trainer TP4 with sequence parallelism on the full model; a native rehearsal that fails at TP4 blocks the comparison, and the fix belongs to the native TP lane. The IsoExec rehearsal is likewise the first full-model run of its trainer with sequence parallelism at TP4/EP24.

## 8. Timed IsoExec arm

On every node, stop Ray and start it from the IsoExec node environment, which adds only the store to the common environment:

```bash
ray stop --force
export TPU_VISIBLE_CHIPS= RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES=2147483648 ISOEXEC_PREBUILT_DIR="$RUN_ROOT/prebuilt"
ray start --head --node-ip-address="$NODE_IP" --port=6379 --num-gpus=8              # node 0
ray start --address="$HEAD_IP:6379" --node-ip-address="$NODE_IP" --num-gpus=8      # nodes 1-2
```

Then, on node 0:

```bash
cd "$CODE/IsoExec" && export RAY_ADDRESS="$HEAD_IP:6379"
bash examples/skyrl/run_v41_flash.sh isoexec --wandb
```

Before taking the GPUs, the launcher writes `inputs.json` and refuses a mismatched input: pins, checkpoint manifest, declaration admission against the checkpoint, trainer rows, and SkyRL lock. It then checks the store and writes `cluster.json`, refusing any problem on the three nodes. The cluster check covers 8 idle B200s per node with no clock slowdown or ECC error, one Python, package set, driver and nvcc everywhere, the same sources, data and checkpoint shards, and `ADAM_ROOT` space. It also requires host memory available per node for the arm's static total (780 GiB for IsoExec, 757 GiB for native at 3×8 TP4) and, for IsoExec, 378 GiB free in `/dev/shm`, with no `TPU` registration in place of a GPU. Per node it also checks the following. Every installed file must match its wheel's RECORD sha256 (`v41_3arm/provenance.py`), with the same totals as the head's. Every checkpoint file's sha256 must match the manifest. MemAvailable must stay above the arm's need over 60 s, and no process may hold 600 GiB or more resident. A Ray daemon on a host with `/dev/vfio` groups must have started with `TPU_VISIBLE_CHIPS` empty. No Ray daemon may set `SKYRL_DSV41_FAKE_QUANT`. A refused arm moves its directory aside to `isoexec.rejected-<time>`.

The launcher then writes `launch.json`, which records what the arm must build and its run id. Every process of the arm runs the three-arm harness's probe (`v41_3arm/probe`), which records the configuration and modules it built. A watcher actor on every node hands the head its host and GPU memory every 5 s (`memory/<host>.jsonl`), the probe records, the environment and mapped libraries of every process that carries the run id (`nodes/<host>/procs.json`), and the node's contamination: other processes' GPU and CPU use (`nodes/<host>/contamination.jsonl`). With `V41_NODE_LOCAL_RUN_ROOT=1` these reach the head without gathering. The live gate (`v41_3arm/gate.py live`, output in `gate.out`, `gate.log` and `gate.json`) checks the evidence stage by stage: the resolved configuration against the launch overrides, the engines (3 × TP8, settings, models, sleep level 2), the trainer (24 ranks, the TP4/DP6/EP24 grid, the built configuration against the arm's resolved settings, the trained set, the optimizer) and the first forward/backward. At the end it checks every node's processes. On a FAIL it ends the arm. After the run, the launcher lists the store again (`prebuilt-after.tsv`) and deletes the arm's optimizer and frozen-tensor files on every node. Run `ray stop --force` on every node when it returns.

## 9. Timed native arm, right after

```bash
ray stop --force
unset $(compgen -e | grep '^ISOEXEC_')                     # the step-1 environment stays, XDG_CACHE_HOME with it
export TPU_VISIBLE_CHIPS= RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES=2147483648
ray start --head --node-ip-address="$NODE_IP" --port=6379 --num-gpus=8              # node 0
ray start --address="$HEAD_IP:6379" --node-ip-address="$NODE_IP" --num-gpus=8      # nodes 1-2
# node 0
bash examples/skyrl/run_v41_flash.sh native --wandb
```

The native arm is stock SkyRL with megatron-bridge and vLLM's own V4.1 model on vLLM's stock runner. The launcher removes every IsoExec setting from its environment, and the cluster check refuses a Ray daemon that holds one, or a plugin selection that imports `isoexec`. Its Ray daemons must carry the native rehearsal's `XDG_CACHE_HOME` on every node (step 1), so that the engines load the rehearsal's autotune results.

**Free-memory failures.** Two of vLLM's checks read the device's free memory. One is the engine's start-up check (`… on startup is less than desired GPU memory utilization …`), and the other is the level-2 sleep's assert (`Memory usage increased after sleeping`, `vllm/v1/worker/gpu_worker.py:334`). Another process on the card can fail either one while the run itself is sound, and the 4-card e2e lane's co-tenants failed each of them once. On a dedicated allocation neither should fire. If one does, find what held the memory (`gpu_used_mib` in `memory/<host>.jsonl`, `nvidia-smi` on that node) and report it with the engine log. If the nodes may be shared, count either failure as host contamination, not a code bug, and retry the arm:

1. Move its directory aside: `mv "$RUN_ROOT/<arm>" "$RUN_ROOT/<arm>.contaminated-$(date +%Y%m%dT%H%M%S)"`.
2. Make sure the arm's optimizer and frozen-tensor directory, `$ADAM_ROOT/<RUN_ROOT basename>/<arm>`, is gone on every node. The launcher's release removes it and writes `storage-released.json`; remove it by hand where that did not happen.
3. Wait 90 seconds, restart Ray from the arm's node environment as in step 8 or 9, and run the same command again.

The e2e lane allowed up to four tries. Retry no other failure this way, and list every retry with the results. Do not lower `V41_ENGINE_UTIL` for one arm or between arms. If co-tenants are expected, lower it in the step-1 environment before the first rehearsal, so that every run of the comparison uses the same value.

## 10. Compare

```bash
"$PY" examples/skyrl/v41_3arm/config_diff.py "$RUN_ROOT" --arms native,isoexec     # config-diff.{json,md}
"$PY" examples/skyrl/report_v41_flash_gsm8k.py "$RUN_ROOT" --csv "$RUN_ROOT/paper-table.csv" \
  --markdown "$RUN_ROOT/paper-table.md" --output "$RUN_ROOT/comparison.json"
v41_greps "$RUN_ROOT/isoexec" > "$RUN_ROOT/isoexec/greps.txt"; v41_greps "$RUN_ROOT/native" > "$RUN_ROOT/native/greps.txt"
```

The cross-arm diff names each arm by its `launch.json` (`native-bf16` or `native-fq` by `V41_NATIVE_PRECISION`, and `isoexec`). It flattens what every process built and classifies every difference: volatile, a (IsoExec's own mechanism), b (a written reason: the report's `CONFIG_DIFFERENCES`, among them the recomputation until L7's static-memory work lands), fq, c (a declared or launched setting that differs, such as the MLP chunk count) and d (unexplained). It passes only with no c or d. The report exits with 1 unless the comparison is accepted. That requires both arms' live gates and the cross-arm diff to pass, both arms to have exit code 0 and ten audited updates with every paper metric present. IsoExec must show zero differing tokens at every step, no refusal or PIK fallback, and a `per_step` EP gradient-sum receipt from every trainer rank. Native must show the reload patch, no IsoExec log line or receipt, and no FlashInfer autotune. The report refuses a native arm whose workers lack `SKYRL_DSV41_FAKE_QUANT` or carry the launcher's placeholder, and an IsoExec arm whose workers carry it. It does not gate native's trainer-against-rollout gap; expect about 0.3 nats at every step, the engine's own decode-vs-prefill floor (step 2). The two arms must share the inputs (profile `lowbit`, program digest, checkpoint, commits, launcher and entry script), and every configuration difference must be justified. The ratios of the step-2–10 means of the step, generation and policy-training times must be below 1.10. The paper table also gives `trainer_peak_allocated_gb`. For each arm and node, `comparison.json` holds the peak host memory in use, the peak Shmem and page cache, and each GPU's peak memory, both over the whole arm and per phase (generation, policy training, weight sync). The Markdown ends with each node's whole-arm peaks.

## Forced differences from the GLM pair

| Setting | GLM-5.3-Flash BF16 | This recipe | Reason |
| --- | --- | --- | --- |
| Nodes, trainer layout | 4 nodes; TP4 / DP8 / EP32 | 3 nodes; TP4 / DP6 / EP24 | Three nodes are available. TP4 is what fits them: at TP1 neither arm fits ([capacity](v41-flash-lowbit-training-capacity.md)). Both arms use one layout. |
| Prompts per update | 128 | 96 (384 sequences) | 128 × 4 does not split over DP6; 96 × 4 splits over DP6 and DP8. |
| Engine memory utilization | 0.88 | 0.8 | Site setting (`V41_ENGINE_UTIL`), the same in both arms. |
| CUDA graph sizes | 1–256 | up to 128 (= sequence slots) | The V4.1 driver's capture bound. |
| Native engine runner | V2 model runner in both arms | vLLM's stock runner (IsoExec: V2) | As in the V4.1 e2e driver (`run_v41_lowbit.sh`): native V4.1 runs vLLM's default runner and compile settings. |
| Native trainer precision | BF16 in both arms | native: fake quantization at the engine's quantization points with a BF16 straight-through backward (`SKYRL_DSV41_FAKE_QUANT=vllm_sm100`); IsoExec: the release's codes through the engine's program | V4.1 is served in FP8/FP4. Without fake quantization native's BF16 forward scores the engine's low-bit samples 0.31 nats off (4-card lane, TP1/EP4); fake quantization at the same points is native SkyRL's own remedy. IsoExec's forward already reads the codes. |
| Recomputation, MLP chunks, deterministic mode | none; off | IsoExec: full, one layer at a time; native: none (`gradient_checkpointing=false` clears its recompute fields); one MLP chunk in both (the declaration's `mlp_chunks_for_training`); deterministic mode off in native | Recomputation stays as it is until the static-memory work (lane L7) lands; the target is none in both. IsoExec builds its own modules and accepts only full uniform recompute (`runtimes/megatron/model.py`), and at 3×8 TP4 it has 14.5 GiB of HBM for activations. The MLP chunk count is the user's decision (one in both arms); the cross-arm diff counts any other value as class c. |
| Microbatch layout (`remove_microbatch_padding`) | packed in both arms | IsoExec packs (THD); native pads | Still forced at TP4. Native's V4.1 attention refuses packed sequences, so native runs each microbatch as [sequences, length], padded to its longest sequence rounded up to lcm(compression ratios 4 and 128) = 128 rows (SkyRL's `_seq_align`; one MLP chunk adds no alignment). IsoExec refuses unpacked microbatches (`integrations/skyrl/scoring.py`) and pads each packed sequence to a multiple of TP4, at most 3 rows. Both arms fill their microbatches to the same 1,536 real tokens. |
| Engram hash tables | n/a | CPU (`SKYRL_DSV41_ENGRAM_TABLE_DEVICE=cpu`); IsoExec in `/dev/shm` | 189 GiB per copy does not fit HBM. |

`report_v41_flash_gsm8k.py --diff-configs` lists the remaining per-arm differences of the resolved configuration, each with its justification. They are IsoExec's configuration block and worker environment, `VLLM_PLUGINS`, the V2-runner variables, deterministic mode, the recomputation fields, `remove_microbatch_padding` and native's `SKYRL_DSV41_FAKE_QUANT`. Sequence parallelism is not among them: both arms take it from the declaration.

## What each arm leaves

`$RUN_ROOT/<arm>` (and `rehearsal-<arm>`) holds the following:

- `inputs.json`: commits, dirty files, lock, declaration, program digest, workload, runtime and environment.
- `cluster.json`: each node's GPUs, clocks, ECC, memory, `/dev/shm`, storage, Ray daemon environment, problems and warnings.
- `resolved-config.json`, `steps.jsonl` (one record per update, the W&B payload), `coordinator.log` (audit lines), `skyrl.log` and `logs/`.
- `memory/<host>.jsonl` and `memory/samplers.json`, `rc.txt`, `storage-released.json`, `wandb/`.
- `launch.json`, `probe/` (every process's records), `nodes/<host>/procs.json` and `contamination.jsonl`, `watch.log`, `gate.out`, `gate.log`, `gate.json`.

IsoExec adds `prebuilt-verify.txt`, `prebuilt-check.txt`, `prebuilt-before.tsv`, `prebuilt-after.tsv`, `load-timers/` (each process's cold-start compiles) and `receipts/` (each trainer rank's EP gradient-sum mode).

## Weights & Biases

`--wandb` logs to entity `zander-jiang`, project `osdi-isoexec-v41-flash-lowbit-3x8` (the declaration's shape names it; `WANDB_PROJECT` overrides). The runs are `<RUN_ROOT basename>-<arm>` (and `-rehearsal-<arm>`) in group `<RUN_ROOT basename>`. The launcher sources the key from `~/.config/isoexec/wandb.env` (override `WANDB_ENV_FILE`) when `WANDB_API_KEY` is unset. Never print or commit it.
