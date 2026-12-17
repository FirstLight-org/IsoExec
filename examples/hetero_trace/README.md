# hetero_trace: an engine trace recorded on one GPU architecture, scored on the other

A vLLM engine on a Hopper host (`ISOEXEC_OP_CLASS=sm90_100`) samples rollouts and records, per generated
token, the token id and the engine's selected-token logprob (fp32, raw bytes). The bundle is copied to a
Blackwell host, where a Megatron trainer (`ISOEXEC_OP_CLASS=sm100_90`) teacher-forces the same sequences
and compares its selected-token logprobs with the engine's bit for bit. Each side also times itself
against the stock runtime (stock vLLM, stock Megatron-Core).

| File | Role |
|---|---|
| `record.py` | engine side: batched sampled rollout through vLLM, writes the bundle and `timing.json`; `--mode native` times stock vLLM |
| `score.py` | trainer side: verifies the bundle, refuses a non-twin host, forwards, compares, writes `report.json`; `--mode native` times stock Megatron |
| `bundle.py` | the bundle format: write, read with sha256 verification, model identity |
| `compare.py` | bitwise comparison and the report's `comparison` block |
| `make_prompts.py` | prompt file (GSM8K rows as token ids) |
| `isoenv.py`, `isolation.py`, `native_block/`, `native_bridge.py` | process environment of the two modes (copied from the parallelism-matrix harness) |
| `torchrun.py` | `torch.distributed.run` that exits 2 when a rank refused (`score.py` starts its ranks with it) |
| `env.sh` | shell environment of a run |
| `tests/` | CPU tests |

Neither driver uses Ray, an RL framework or an HTTP server. Nothing here runs a backward pass.

## The bundle

One directory. `manifest.json` is written last; a directory without it is not a bundle.

| File | dtype | Content |
|---|---|---|
| `prompt_ids.npy`, `prompt_offsets.npy` | `<i4`, `<i8` | prompt token ids, flat; sequence `i` is `[offsets[i], offsets[i+1])` |
| `generated_ids.npy`, `generated_offsets.npy` | `<i4`, `<i8` | sampled token ids, flat, including a terminating EOS |
| `logprobs.npy` | `<f4` | the engine's logprob of each sampled token, aligned with `generated_ids.npy` |
| `finish_reason.npy` | `u1` | per sequence: 0 `stop`, 1 `length` |
| `prompt_index.npy` | `<i4` | per sequence: its line of the prompt file |

All arrays are little-endian `.npy` (version 1.0, no pickle). `manifest.json` holds the format version,
the sha256, dtype and shape of every file, the model identity (directory name, sha256 of `config.json`,
one digest over the per-file sha256 of every `*.safetensors`), the tokenizer identity, the engine's
`isoexec.ops._op_class.record()`, its function flags (the declared flags that select arithmetic and that
the record does not carry, e.g. `ISOEXEC_PIK_LEAVES`), the IsoExec commit and `isoexec/` git tree id, the
resolved engine parallelism, the vLLM version, the sampling parameters and the counts. No full logprob
rows are stored: 8 bytes per generated token, about 5.4 MB for 320 sequences of 2048 tokens.

The recorded logprob is the raw distribution's (`logprobs_mode=raw_logprobs`, temperature 1.0) at the
sampled token, requested with `logprobs=0`. vLLM carries it from the worker to the caller as a float32
array and widens it to a Python float without arithmetic; `record.py` narrows it back and refuses a value
that does not round-trip. `record.py` also reads the workers' logprob-path counters around the timed
generation and writes no bundle if any step was scored by vLLM's own kernel instead of IsoExec's.

## Setup (both hosts)

Both hosts need this commit of the repository, the same checkpoint files and the Python environment the
IsoExec trainers run in (vLLM is needed on the engine host only). The branch is on GitHub
(`FirstLight-org/IsoExec`, `hetero-trace-b200`); check out the same commit on both hosts. The scorer refuses
when the two trees bind different recipes, and reports `isoexec_tree_same_as_engine` (false for any difference
under `isoexec/`, tests and oracle files included; the refusal goes by the recipes alone).

```bash
# Other hosts: export HT_RUN (scratch), HT_VENV (the venv) and HT_MODEL (the checkpoint) first.
source examples/hetero_trace/env.sh
E=$HT_TREE/examples/hetero_trace
python -m pytest -q -p no:cacheprovider $E/tests          # CPU, 10 s
```

`env.sh` puts every build and JIT cache under `$HT_RUN/cache` and sets `ISOEXEC_PIK_LEAVES=4` and
`ISOEXEC_OP_CLASS_INCOMPLETE=0`. The side is set per command below. Every GPU command needs
`CUDA_VISIBLE_DEVICES` to list its GPUs; on the H100 node the lease wrapper sets it
(`GPU=/mnt/local_storage/work/gpu-lease/gpu-run`), elsewhere set it yourself.

## Hopper host (engine)

```bash
GPU=/mnt/local_storage/work/gpu-lease/gpu-run

# 0. Prompts (CPU): 40 GSM8K rows; with 8 samples each, 320 sequences.
python $E/make_prompts.py --model $HT_MODEL --count 40 --out $HT_RUN/prompts-gsm8k-40.jsonl

# 1. CPU preflight of the recorder (resolves the environment and the engine arguments, starts nothing).
CUDA_VISIBLE_DEVICES= ISOEXEC_OP_CLASS=sm90_100 python $E/record.py --mode enabled --model $HT_MODEL \
    --prompts $HT_RUN/prompts-gsm8k-40.jsonl --out $HT_RUN/x --check-only

# 2. Smoke: a small recording and its local score. The first engine start builds the class kernels.
ISOEXEC_OP_CLASS=sm90_100 $GPU -n 1 -- python $E/record.py --mode enabled --model $HT_MODEL \
    --prompts $HT_RUN/prompts-gsm8k-40.jsonl --samples-per-prompt 1 --max-tokens 64 --out $HT_RUN/smoke-bundle
ISOEXEC_OP_CLASS=sm90_100 $GPU -n 1 -- python $E/score.py --mode enabled --model $HT_MODEL \
    --bundle $HT_RUN/smoke-bundle --out $HT_RUN/smoke-score

# 3. The recording: 320 sampled sequences, temperature 1.0, up to 2048 tokens, 64 concurrent.
ISOEXEC_OP_CLASS=sm90_100 $GPU -n 1 -- python $E/record.py --mode enabled --model $HT_MODEL \
    --prompts $HT_RUN/prompts-gsm8k-40.jsonl --samples-per-prompt 8 --max-tokens 2048 --max-num-seqs 64 \
    --out $HT_RUN/bundle

# 4. Local dry run: the same bundle scored on this host under the same side. It must report 0 mismatches
#    (exit status 0, "status": "pass") before the bundle is sent anywhere.
ISOEXEC_OP_CLASS=sm90_100 $GPU -n 1 -- python $E/score.py --mode enabled --model $HT_MODEL \
    --bundle $HT_RUN/bundle --out $HT_RUN/score-sm90

# 5. Native timing, same workload: stock vLLM, then stock Megatron over the same packs.
$GPU -n 1 -- python $E/record.py --mode native --model $HT_MODEL \
    --prompts $HT_RUN/prompts-gsm8k-40.jsonl --samples-per-prompt 8 --max-tokens 2048 --max-num-seqs 64 \
    --out $HT_RUN/native-engine
$GPU -n 1 -- python $E/score.py --mode native --model $HT_MODEL \
    --bundle $HT_RUN/bundle --out $HT_RUN/native-trainer-sm90
```

Send the directory `$HT_RUN/bundle` (it also holds the engine's `timing.json`).

Native vLLM samples its own tokens, so the two engine runs generate different text and different
lengths. Compare `tokens_per_s` and `decode_step.median_s`; for a workload that is token-for-token the
same size, run both modes once more with `--ignore-eos --max-tokens 512` (every request then generates
exactly 512 tokens). The two trainer runs forward identical packs and are directly comparable.

## The recorded trace and the 4 x B200 run (2026-12-07)

`runs/h100-2026-12-07/trace` is the bundle to score: one step of the paper's 27B configuration (64 GSM8K
prompts x 5 samples, temperature 1, at most 1024 tokens), Qwen3.8-27B, recorded on H100 at this branch with
engine TP4 under `ISOEXEC_OP_CLASS=sm90_100` and `ISOEXEC_PIK_LEAVES=4`: 320 sequences, 106,008 generated
tokens, 1.1 MB. Scored on the same host at the B200's layout (`score-sm90-tp4sp`, trainer TP4 + SP):
0 mismatches of 106,008. Same workload, same host, stock runtimes (`native-engine`, `native-trainer-sm90-tp4sp`):
engine 3,557 tok/s against stock vLLM's 4,029 (decode step median 16.2 ms against 13.1 ms); trainer warm
forward 25,659 tok/s against 14,204 for stock Megatron with its defaults (1.81x; its opt-in fusions were not
timed on the H100). On the B200 host, with this branch checked out and `HT_MODEL` pointing at the same checkpoint
(the scorer checks the sha256 of `config.json` and the name, size and sha256 of every weight file; the directory
may have any name, which is only reported):

```bash
export HT_RUN=/scratch/hetero-trace-run HT_VENV=/path/to/venv HT_MODEL=/path/to/Qwen3.8-27B
export CUDA_HOME=/usr/local/cuda-13.0   # build the kernels with CUDA 13.0, as the H100 side did
source examples/hetero_trace/env.sh
E=$HT_TREE/examples/hetero_trace; T=$E/runs/h100-2026-12-07/trace

# IsoExec trainer on 4 B200s: scores the H100 rollout bit for bit, with timing (exit 0 = pass).
CUDA_VISIBLE_DEVICES=0,1,2,3 ISOEXEC_OP_CLASS=sm100_90 python $E/score.py --mode enabled --model $HT_MODEL \
    --bundle $T --tp 4 --sp --out $HT_RUN/score-sm100-tp4sp

# Stock Megatron on the same packs, with its defaults (the opt-in fusions off).
CUDA_VISIBLE_DEVICES=0,1,2,3 python $E/score.py --mode native --model $HT_MODEL \
    --bundle $T --tp 4 --sp --out $HT_RUN/native-trainer-sm100-tp4sp

# Stock Megatron with its opt-in fusions on (GDN pre-gated-delta-rule and gated output norm, SwiGLU, RoPE).
HT_NATIVE_TC_OVERRIDES='{"gdn_pre_gated_delta_rule_fusion": true, "gdn_gated_output_norm_fusion": true,
  "bias_activation_fusion": true, "apply_rope_fusion": true}' CUDA_VISIBLE_DEVICES=0,1,2,3 python $E/score.py \
    --mode native --model $HT_MODEL --bundle $T --tp 4 --sp --out $HT_RUN/native-fused-trainer-sm100-tp4sp
```

Commit `score-sm100-tp4sp/{report,timing}.json`, `native-trainer-sm100-tp4sp/timing.json` and
`native-fused-trainer-sm100-tp4sp/timing.json` under `runs/b200-<date>/`. If the first command refuses or fails, send its terminal output; then
`python -m pytest -q $(git ls-files 'isoexec/ops/*_sm100_90/tests/test_h100_twin*_gpu.py')` names the op.

Result (`runs/b200-2026-12-07`, 4 x B200, trainer TP4 + SP, three rounds by `runs/b200-2026-12-07/run.sh`): the B200
trainer reproduces the H100 rollout with 0 mismatches of 106,008 in every round, and its `trainer_logprobs.npy` is
byte-identical to the bundle's `logprobs.npy`. Warm forward on the same packs (medians of the three rounds):

| trainer, 4 x B200 | tok/s | IsoExec speedup |
|---|---|---|
| IsoExec | 47,995 | |
| stock Megatron, opt-in fusions off (its defaults) | 20,248 | 2.37x |
| stock Megatron, opt-in fusions on | 24,930 | 1.93x |

Quote both speedups: the fused trainer is the stronger baseline. Both native runs stay bound by the host
(`runs/b200-2026-12-07/NOTES.md`).

## Blackwell host (trainer)

```bash
# 1. CPU preflight: every sha256, the model identity, the function flags, the twin op-class record, and that the
#    GPU of this host is the named side's (no CUDA context is created). With CUDA_VISIBLE_DEVICES empty it still
#    runs, but cannot see the GPU and prints "device": "not checked".
ISOEXEC_OP_CLASS=sm100_90 python $E/score.py --mode enabled --model $HT_MODEL \
    --bundle bundle --out $HT_RUN/score-sm100 --check-only

# 2. Score: teacher-forced trainer forward under this host's side, compared bit for bit.
CUDA_VISIBLE_DEVICES=0 ISOEXEC_OP_CLASS=sm100_90 python $E/score.py --mode enabled --model $HT_MODEL \
    --bundle bundle --out $HT_RUN/score-sm100

# 3. Native trainer timing: stock Megatron over the same packs.
CUDA_VISIBLE_DEVICES=0 python $E/score.py --mode native --model $HT_MODEL \
    --bundle bundle --out $HT_RUN/native-trainer-sm100
```

Send back `score-sm100/` (`report.json`, `timing.json`, `trainer_logprobs.npy`) and
`native-trainer-sm100/timing.json`, and the terminal output if a command refused or failed.

`score.py` exits 0 on a pass, 1 on a mismatch and 2 when it refuses, whether the launcher refuses or a rank does
(plain torchrun would turn a rank's 2 into 1; `torchrun.py` keeps it). A crash also exits 1: it leaves a traceback
and no `report.json`, a mismatch leaves a `report.json`. It refuses (`REFUSED: ...`, nothing scored) when a bundle file fails its sha256, when the checkpoint's config or weights differ from the
engine's, when this shell sets a function flag differently from the engine, when `ISOEXEC_OP_CLASS` names the
other GPU generation's side, when `--out` already holds a result, and when this host's op-class
record is not the twin of the engine's (`isoexec.ops._op_class.require_same_record`: no class, another
recipe set, or an incomplete class). The engine's function flags are taken from the bundle; do not set
them by hand on the trainer host.

## Reading the results

`report.json`: `status` (`pass`; `partial_pass` only with `--limit`; `mismatch`; `error` when ranks or
passes disagree), `comparison` (`tokens_compared`, `mismatches`, `mismatching_sequences`,
`first_mismatches` with sequence, position, token and both bit patterns, `max_abs_diff`), `trainer`
(host, device, side, op-class record, layout, producer), `bundle` (the engine's identity), `batching`
and `timing`.

Batching: sequences are packed in bundle order into one THD stream per forward, each sequence
(`prompt + generated[:-1]`) padded with zero ids to a multiple of the alignment (TP under SP, else 1) and
all four `cu_seqlens` set to the padded boundaries, as SkyRL's `preprocess_packed_seqs` packs a
micro-batch. A pack closes when the next sequence would exceed `--pack-tokens` (default 4096 rows).
`--passes 2` (default) forwards the whole bundle twice; `timing.warm` is the second pass and both passes
must produce the same bits. A pack's time is the slowest rank's, device-synchronised on both sides.

Overheads: engine `tokens_per_s` and `decode_step.median_s` of `bundle/timing.json` against
`native-engine/timing.json`; trainer `warm.forward_tokens_per_s` of `score-*/timing.json` against
`native-trainer-*/timing.json`. `logprob_s_total` (Enabled only) is the selected-token logprob
computation and is not part of the forward time.

Layouts: `--tp N` on either driver, `--sp` on the scorer (with `--tp >= 2`). The engine and the trainer
need not use the same layout; both hosts must run with the same `ISOEXEC_PIK_LEAVES`, at least the
largest TP either side uses.

## If a run does not pass

- `record.py` wrote no bundle and names the logprob path: `timing.json` holds the per-worker counters
  (`logprob_path`). `ISOEXEC_SHARD_SAMPLER=0` in the shell turns off the vocab-parallel sampling head, so
  every step takes the gathered path (`compute_token_logprobs` over the full-row producer).
- `score.py --producer full` takes the selected column of the full-row check producer instead of the LM
  head's `log_probs`. Both are the class's log-softmax recipe; a difference between them is a finding.
- `--pack-tokens N` changes the packing (1 gives one sequence per forward); `--limit N` scores the first
  N sequences (reported as `partial_pass`, never `pass`).
- `trainer_logprobs.npy` has the layout of the bundle's `logprobs.npy`, for inspecting a mismatch offline.
