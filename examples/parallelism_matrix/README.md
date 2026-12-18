# Parallelism sweep on B200 (zero optimizer updates)

This harness checks one claim on SM100: with IsoExec enabled, every vLLM inference layout and every
Megatron trainer layout in `cases.py` produces bit-identical full logprobs for the same tokens. One
control pair measures how far stock vLLM and stock Megatron differ on one GPU with IsoExec off.

`cases.py` is the single source of truth for the layouts; `python cases.py` prints the ordered plan.
The harness was ported from zanderjiang/IsoExec#171. This repository refuses vLLM prefill/decode
context parallelism for IsoExec models and has no vLLM engine sequence parallelism, so that harness's
PCP, DCP and engine-SP rows are not declared here; attention-DP and PP layouts take their place.

## 1. Terms

- **Enabled**: every worker executes the IsoExec model and numerical operations, and each case keeps
  evidence that they ran. **Native**: stock vLLM / Megatron with IsoExec not imported.
- **Full logprobs**: FP32 log probabilities of every vocabulary entry (248,320) at every response
  position.
- **Inference phase**: vLLM generates from the fixed prompt and saves its full logprobs.
- **Scoring phase**: Megatron recomputes full logprobs for the tokens an inference case produced.
- **Bit mismatch**: two FP32 values whose raw 32-bit patterns differ.

## 2. Fixed scope

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3.5-35B-A3B` @ `59d61f3ce65a6d9863b86d2e96597125219dc754` (MoE, 256 experts, top-8, 30 GDN + 10 full-attention layers, 16 query / 2 KV heads) |
| Data | `openai/gsm8k` `main/train` row 0 @ `740312add88f781978c0658806c59bc2815b9866`, frozen once by `fixture.py` |
| Hardware | 8xB200 nodes (SM100); every case runs on one node, on 1, 2, 4 or 8 GPUs |
| Runtimes | vLLM 0.33.0 (inference, Model Runner V2) and Megatron (scoring); every receipt records the versions that ran |
| Updates | zero: no backward, no optimizer step |
| Decoding | greedy; generation stops at EOS |
| Lengths | `max_model_len = 262144`; the prompt is never truncated; `max_new_tokens = 262144 - prompt_len` |
| vLLM engine | chunked prefill, `max_num_batched_tokens = 8192`, `max_num_seqs = 1`; CUDA graphs `mode=0`, `FULL_DECODE_ONLY`, capture size 1 |
| Megatron | eager (`MegatronModel` refuses `cuda_graph_impl != "none"`), built with `training=False`, `deterministic_mode=True` |
| Trainer CP | the zigzag row layout, the one SM100 binds (`docs/context-parallelism.md`) |

## 3. Layouts

**vLLM, Enabled (27).** vLLM builds EP from the flattened `DP x TP` ranks, so a case with EP has
`EP = TP x DP`.

| Group | Shapes |
|---|---|
| base | all 1 |
| TP | TP2, TP4, TP8 |
| EP | TP2+EP2, TP4+EP4, TP8+EP8 |
| DP + EP | DP2+EP2, DP4+EP4, DP8+EP8, TP2+DP2+EP4, TP2+DP4+EP8, TP4+DP2+EP8 |
| PP | PP2, PP4, PP8, TP2+PP2, TP2+PP4, TP4+PP2 |
| PP + EP | TP2+PP2+EP2, TP4+PP2+EP4, TP2+PP4+EP2 |
| DP + PP + EP | DP2+PP2+EP2, TP2+DP2+PP2+EP4 |
| DP | DP2, DP4, DP8 (every DP rank holds all experts) |

A DP case runs one engine process per DP rank, as vLLM's offline data-parallel example does. Every
rank gets the same prompt; rank 0 publishes the case output and rank `k` writes `dp-rank-k/`, and the
attempt counts only if all ranks produced the same tokens and row hashes.

**Megatron, Enabled (16 + 3).** SP is on whenever TP>1. EP uses ETP=1, and the world grows by an
implied DP until EP divides `TP x CP x DP`.

| Group | Shapes |
|---|---|
| base | all 1 |
| TP+SP | TP2, TP4, TP8 |
| EP | EP2, EP4, EP8 |
| CP | CP2 |
| combinations | TP2+SP+CP2, TP2+SP+EP8, TP4+SP+EP8, CP2+EP4, CP2+EP2, TP2+SP+EP4, TP4+SP+CP2 |
| all on | TP2+SP+EP2+CP2 |
| CP4 evaluation | CP4, CP4+EP2, CP4+EP4 |

The three CP4 cases are reported separately. Zigzag CP=4 on SM100 is admitted for evaluation only:
these cases score with a model built with `training=False`, and a training build at CP=4 is refused
there (`isoexec/runtimes/context_parallel.py`). They say nothing about a CP=4 backward.

**Native (1 + 1).** `vllm-native-base` and `megatron-native-base`, both on one GPU. The Native
Megatron case builds and loads on the CPU with the stock `use_cpu_initialization=True` option and then
moves the model to the GPU, because the stock GPU-side build constructs the decoder twice; the receipt
records it. No bitwise equivalence to the GPU-side build is claimed.

Set `PM_MAX_GPUS=4` to restrict a run to the 1/2/4-GPU tier; `consistency`, `inputs` and `pairs` must
use the same value.

## 4. Comparisons and acceptance

- **Enabled inference.** Every vLLM case must be bit-identical to `vllm-enabled-base` in tokens, stop
  reason and full logprobs (`plan.py consistency`).
- **Enabled scoring.** Every Megatron case scores the common Enabled output and must be bit-identical
  to it (`plan.py pairs`). `PM_EARLY_SCORING=1` lets a scoring case start from `vllm-enabled-base`
  before every inference case has run; `pairs` still requires a settled, current consistency table and
  refuses a scoring whose input is not the common output.
- **Native.** `megatron-native-base` scores the output of `vllm-native-base`. The difference is
  recorded without a threshold.
- Every comparison covers every response position x all 248,320 vocabulary entries. It records the
  bit-mismatch count, the first mismatch, and the mean, max, min and standard deviation of the signed
  (B - A) and absolute difference. Zero compared rows, incomplete coverage or a nonfinite value is
  never a pass.
- Runtime error, OOM, timeout, incomplete comparison and numerical mismatch are recorded separately.
  Nothing is retried; a rerun is a new attempt id, and failed attempts stay on disk. A case's result
  is its newest attempt whose receipts and `launch.json` say `ok`.

## 5. Execution evidence

A case fails unless its own processes show the following.

| Runtime | Evidence |
|---|---|
| vLLM Enabled | `VllmModel` on every worker; Model Runner V2; decode graphs replayed on every worker; the IsoExec full-row producer served every row with no declined, incumbent or partial row; with EP, the dispatch sent routes to other EP ranks in the eager prefill and was captured into the decode graph; one distinct worker process per GPU of a DP rank |
| Megatron Enabled | `MegatronModel`; the resolved TP/PP/DP/CP/EP group sizes; with CP, the attention K/V all-gather and GDN's head-wise all-to-all both executed (and neither at CP=1); with EP, routes sent to and received from other EP ranks; every `(DP, CP, TP)` rank of the last PP stage reports the same row hash |
| Native | no `isoexec` module in any process; full rows from the stock forward |

Megatron scoring builds the full FP32 logits of the packed input before chunking rows, so an output
that reaches the length cap ends in a recorded OOM.

## 6. How to run

`b200/env.sh` holds the paths (`PM_ROOT`, default `/mnt/local_storage/psweep`) and `pm_exec`, which
runs a command with the staged sources: Enabled puts the staged IsoExec first on `PYTHONPATH`, Native
leaves it off. It expects:

- `$PM_RUNTIME`: a runtime built from this checkout with `make setup-dev ISOEXEC_ROOT=$PM_RUNTIME`;
- `$PM_MODEL`: a local snapshot of the pinned model revision;
- `$PM_FIXTURE`: the frozen prompt, written once by `fixture.py --out "$PM_FIXTURE"` (it downloads
  the dataset row, so run it outside `pm_exec`, which sets `HF_HUB_OFFLINE=1`);
- `$PM_CUDA_HOME`: a CUDA 13.0 toolkit.

```bash
source examples/parallelism_matrix/b200/env.sh
STAGE=$(examples/parallelism_matrix/b200/stage.sh)   # immutable copy of the committed HEAD
H="$STAGE/harness"
RUN="$PM_RESULTS/<run-name>"
export PM_EARLY_SCORING=1

# One case on GPUs the caller picks:
CUDA_VISIBLE_DEVICES=0 "$H/b200/run_case.sh" "$STAGE" "$RUN" vllm-enabled-base a01
# Several cases on disjoint GPUs of this node, first fit, in the given order:
"$H/b200/sweep.py" "$STAGE" "$RUN" a01 vllm-enabled-base megatron-enabled-base megatron-enabled-cp2

pm_exec "$STAGE" native "$PM_PY" "$H/plan.py" consistency "$RUN"   # RUN/compare/consistency.json
pm_exec "$STAGE" native "$PM_PY" "$H/plan.py" pairs "$RUN"         # RUN/compare/pair-*.json, matrices.json
pm_exec "$STAGE" native "$PM_PY" "$H/b200/manifest.py" "$RUN" --out "$RUN/manifest.json"
pm_exec "$STAGE" native "$PM_PY" "$H/b200/report.py" "$RUN" --manifest "$RUN/manifest.json" \
  --control "$RUN/compare/pair-vllm-native-base--megatron-native-base.json" --out-dir "$RUN/report"
```

Each attempt writes a fresh `RUN/<phase>/<case_id>.<attempt>/` and its log to `RUN/logs/`.
`sweep.py` gives every case its own `CUDA_VISIBLE_DEVICES`, holds Enabled scoring cases until this
attempt's `vllm-enabled-base` is done, and writes one line per case to `RUN/logs/sweep-<attempt>.tsv`.
Before a case starts, its GPUs must hold no compute process: the sweep stops rather than touch a
process it did not start. `manifest.py` re-hashes every row shard; `report.py` recomputes nothing and
only formats the comparison files.

## 7. The committed run

`results/b200-2026-12-06/` is the run of 2026-12-06, without the row tensors (27.4 GB of FP32 rows
stayed on the node; `manifest.json` lists every shard with its SHA256). `report/summary.md` is the
result:

| Runtime | Configs | Bitwise identical |
|---|---:|---:|
| vLLM inference | 27 | 27 |
| Megatron trainer, scoring the reference tokens | 16 | 16 |
| Megatron CP4 evaluation | 3 | 3 |

Every comparison covers 575 response positions. The control, stock vLLM against stock Megatron on one
GPU, differs at all 558 of its positions (136,657,754 of 138,562,560 values, max abs diff 11.5).

The run used three stages of this branch, and each receipt names its commit (`source.isoexec_sha`):

- `7c01ff5c`: 41 of the 48 selected attempts (`.b01`).
- `21c30941`: `vllm-enabled-pp4`, `-pp8`, `-tp2-pp4` and `-tp2-ep2-pp4` (`.b02`). Their `.b01` attempts
  hung: a later pipeline stage refused its GDN slot-id group and the other stages waited. They were
  killed from outside the harness (`logs/reaper-*.log`), and `21c30941` fixed the group selection.
- `55d49b8a`: the three CP4 cases (`.b02`). Their `.b01` attempts were refused at build by the
  cp=2-only gather that `55d49b8a` replaced.

The failed attempts are kept. The receipts name three hosts; each case ran on one of them. The
directory holds 427 files, 5.4 MB (0.5 MB gzipped): `inference/` 3.1 MB, `scoring/` 1.3 MB and
`compare/` 0.8 MB, of which `compare/matrices.json` is 0.28 MB.

## 8. Tests

`tests/` runs on a CPU: the case list (`test_cases_cpu.py`), and the row store, comparator and fixture
checks (`test_compare_cpu.py`, `test_review_regressions.py`).
