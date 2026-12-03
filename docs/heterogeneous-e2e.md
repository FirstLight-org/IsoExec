# Heterogeneous end-to-end comparison (Qwen3.8-27B, H100 `sm90_100` vs B200 `sm100_90`)

Under `ISOEXEC_OP_CLASS` an H100 engine (`sm90_100`) and a B200 engine (`sm100_90`) must produce the same
tokens and the same logprob bits for every request. No H100 and B200 share a host, so each side runs the
same driver on the same fixed requests, writes every bit it produced to a directory, and the two
directories are compared on either host. The same driver also runs stock vLLM (`--arm native`) on the
identical workload and settings, both for throughput and to measure the native engine's own mismatch rate.

The driver is `isoexec/runtimes/vllm/e2e/run.py` and the comparer is `isoexec/runtimes/vllm/e2e/compare.py`.
`isoexec/runtimes/vllm/e2e/prompts.py` holds the fixed requests.

## What one side writes

`OUT/manifest.json` records what ran:

* the checkout's commit, plus a digest of every difference from it (tracked diff and untracked files);
* from every engine worker, the op-class `record()` (twin class, each covered op's recipe id, version and
  digest, the declared `d_max`) and the side record, every determinism switch in
  `core/flags.NUMERICS_SWITCHES`, the device, the NCCL version, and digests of the IsoExec sources and
  extension binaries it loaded;
* library and toolkit versions (torch, vLLM, FlashInfer, Triton, transformers, `nvcc` under `CUDA_HOME`,
  the driver);
* the checkpoint: its config files and the SHA-256 of every safetensors shard;
* the prompt manifest's SHA-256, each check's draw and logprob mode, the engine kwargs and the engine's
  resolved config;
* the GPUs before and after the run, with every process on them (a process that is not ours is marked
  `foreign`), plus the bench results when `--bench` is given.

Each check (`--checks`, a list run in turn in one engine, default `greedy:rows`) writes `OUT/requests.jsonl`
(check 0) or `OUT/requests.r<K>.jsonl` with one line per request in manifest order. A check is a draw and a
logprob mode: `greedy` (temperature 0) or `t1` (temperature 1, request `i` seeded `SEED_BASE + i`, `i` its
manifest position), and `rows` (`logprobs=-1`) or `ids` (`logprobs=0`). Under the class a `rows` step is scored
by vLLM's gathered path through IsoExec's full-row producer, while an `ids` step is served by the vocab-parallel
head, so `rows` against `ids` checks that the two paths agree. Each line holds the prompt SHA-256, the generated token ids, the float32 bits of each chosen token's logprob, the SHA-256 of each position's full
float32 logprob row (all 248,320 entries, in token-id order) and a SHA-256 over all of those. The manifest
also carries a run SHA-256 over the requests. Rows are hashed as they arrive and are never stored. The
directory is about 5 MB.

## The comparer

`python -m isoexec.runtimes.vllm.e2e.compare A B` first checks the contract and refuses (exit 2) on any
difference in the arm, the op-class record of any worker (`require_same_record`, which covers `d_max`), the
determinism switches, the checkpoint shards, the prompt manifest or the draw (temperature, seed base,
`max_tokens`). TP, graph mode, devices,
concurrency, commit and versions are listed as differences but not refused, because the gates vary exactly
those. It then counts:

* requests whose tokens diverge, with the first divergent position;
* positions, before any divergence, whose chosen-token logprob bits differ;
* positions whose full-row hash differs (only when both sides kept rows).

It exits 0 only when every request is bit-identical. `A:K` selects check `K` of a `--checks` run. A side that checked `--requests N` is compared on the first `N`
requests.

## Pinned settings

| setting | value |
| --- | --- |
| checkpoint | Qwen3.6-27B, snapshot `8f33b98937c6031bb49e713dee3e8e185aafd26f` (BF16; the repo's Qwen3.8-27B geometry) |
| op class | `ISOEXEC_OP_CLASS=sm90_100` on H100, `sm100_90` on B200 |
| declared `d_max` | `ISOEXEC_PIK_LEAVES=4` (engine TP2, trainer TP4) |
| GDN core | `ISOEXEC_GDN_KERNEL=cpr` (set by the driver; the class refuses anything else) |
| prompts | 64 GSM8K test questions (chat template, committed token ids) + 64 random-token prompts of 16..3072 tokens; SHA-256 `b56daec0...` |
| draws | greedy (temperature 0) and seeded temperature 1 (seed `20261203 + i`); 256 tokens per request, EOS ignored, no detokenization |
| logprobs | `-1` (full rows) or `0` (the chosen token) per check; `0` for the bench (greedy) |
| engine | Model Runner V2, `max_model_len` 4096, `max_num_seqs` 128, `max_num_batched_tokens` 8192, chunked prefill off, prefix caching off, seed 0, BF16 |
| KV cache | `kv_cache_memory_bytes` = 24 GiB / TP per GPU (`--kv-gib`); `gpu_memory_utilization` 0.5 |
| graphs | IsoExec: `FULL_AND_PIECEWISE` without torch.compile (`--eager`: `NONE`); native: vLLM's default (torch.compile + `FULL_AND_PIECEWISE`; `--eager`: `enforce_eager`) |
| check concurrency | 128 in flight (`--concurrency`), closed loop: a finished request admits the next |
| toolkit | `CUDA_HOME=/usr/local/cuda-13.0` (the recipes name the toolkit; libdevice `expf`/`log1pf` are part of them) |
| versions | torch 2.14.0+cu130, vLLM 0.33.0, FlashInfer 0.7.2.post1, Python 3.12 (the B200 side; the manifest records the H100's) |

The native arm runs stock vLLM. It removes every `ISOEXEC*` variable and IsoExec's engine defaults
(`VLLM_BATCH_INVARIANT`, the cuBLAS workspace pins, ...) from its environment and sets `VLLM_PLUGINS=""`,
so no general plugin loads. Its only IsoExec code is the front end's `logprobs=-1` row container, which
keeps a row as a float32 array instead of 248k Python objects. That container only changes the output
format, and it refuses a row whose sampled entry differs from the sampled logprob.

## Commands

Both sides use the same checkout (the comparer refuses different recipe digests), the checkpoint above and
a venv with the versions above.

```bash
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$PATH HF_HUB_OFFLINE=1
export PYTHONPATH=/path/to/IsoExec CKPT=/path/to/Qwen3.6-27B/snapshot
# optional build caches: ISOEXEC_HETERO_BUILD_DIR, TORCH_EXTENSIONS_DIR, TRITON_CACHE_DIR
```

H100 (two GPUs):

```bash
ISOEXEC_OP_CLASS=sm90_100 ISOEXEC_PIK_LEAVES=4 CUDA_VISIBLE_DEVICES=0,1 \
  python -m isoexec.runtimes.vllm.e2e.run --arm isoexec --model $CKPT --tp 2 --out h100-iso-tp2 \
  --checks greedy:rows,greedy:ids,t1:rows,t1:ids
CUDA_VISIBLE_DEVICES=0,1 python -m isoexec.runtimes.vllm.e2e.run --arm native --model $CKPT --tp 2 --out h100-native-tp2 \
  --checks greedy:rows,t1:ids
```

B200 (the same, with `ISOEXEC_OP_CLASS=sm100_90`; TP1 also fits on one B200):

```bash
ISOEXEC_OP_CLASS=sm100_90 ISOEXEC_PIK_LEAVES=4 CUDA_VISIBLE_DEVICES=1,2 \
  python -m isoexec.runtimes.vllm.e2e.run --arm isoexec --model $CKPT --tp 2 --out b200-iso-tp2 \
  --checks greedy:rows,greedy:ids,t1:rows,t1:ids
CUDA_VISIBLE_DEVICES=1,2 python -m isoexec.runtimes.vllm.e2e.run --arm native --model $CKPT --tp 2 --out b200-native-tp2 \
  --checks greedy:rows,t1:ids
```

Compare on either host:

```bash
for k in 0 1 2 3; do python -m isoexec.runtimes.vllm.e2e.compare b200-iso-tp2:$k h100-iso-tp2:$k; done  # goal: IDENTICAL
for k in 0 1; do python -m isoexec.runtimes.vllm.e2e.compare b200-native-tp2:$k h100-native-tp2:$k; done  # native rate
```

Send the whole `OUT` directories (`manifest.json` + `requests.jsonl`). The first run on a host compiles the
class's kernels, which takes several minutes. The check itself transfers every full logprob row from the
workers to the front end, so it runs slower than generation alone.

## Gates on one host

Each gate compares two isoexec-arm directories and must print `IDENTICAL`:

* across a restart: the same command twice;
* within an engine: the same check twice in `--checks`, then `compare OUT:0 OUT:K`;
* the head against the gathered path: `greedy:rows` against `greedy:ids` (and `t1:rows` against `t1:ids`);
* TP: `--tp 1` against `--tp 2`;
* devices: a different GPU or GPU order (`CUDA_VISIBLE_DEVICES=2,1`);
* batch composition: `--concurrency 16` and `--concurrency 1 --requests 32` against the default 128;
* graphs: `--eager` against the default.

## Throughput

```bash
python -m isoexec.runtimes.vllm.e2e.run --arm isoexec --model $CKPT --tp 2 --out b200-iso-bench --skip-check --bench 1,16,64,128
python -m isoexec.runtimes.vllm.e2e.run --arm native  --model $CKPT --tp 2 --out b200-nat-bench --skip-check --bench 1,16,64,128
```

The IsoExec engine keeps its GDN state outside the KV budget (the CPR pool, sized by `max_num_seqs`), while
stock vLLM pages that state inside it. At 24 GiB stock vLLM therefore holds only about 117 of the 128
sequences at c=128, so the c=128 comparison also runs the native arm with `--kv-gib 40`, which holds all of
them and still uses less memory than the IsoExec engine.

Each bench point warms up once, then runs a closed loop at concurrency `c` over `BENCH_REQUESTS[c]`
requests (16, 64, 128 and 256 for c = 1, 16, 64 and 128) and records output tokens per second, GPU
utilization just before the point, and any foreign process on the GPUs. Alternate the arms across engine
restarts (A B A B A B) and report medians. `--profile-dir DIR --profile-concurrency 1,128` writes a torch
profiler trace per worker for those points.
