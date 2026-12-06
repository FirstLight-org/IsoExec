# Parallelism forward matrix (zero optimizer updates)

This experiment checks one claim: with IsoExec enabled, every selected vLLM inference and Megatron
training parallelism layout produces bit-identical full logprobs for the same tokens. It also
measures how far stock vLLM and stock Megatron differ for the same layout when IsoExec is disabled.

It runs on ordered context parallelism (zanderjiang/IsoExec#170): vLLM Model Runner V2, the
ordered-softmax attention core at every CP size, and the `p2p` CP transport.

## 1. Terms

- **Enabled**: every worker executes the IsoExec model and numerical operations. Each case keeps
  evidence that those operations ran. **Native**: stock vLLM / Megatron with IsoExec not imported.
- **Full logprobs**: FP32 log probabilities of every vocabulary entry (248,320) at every valid
  response position.
- **Inference phase**: vLLM generates from the fixed prompt and saves its full logprobs.
- **Scoring phase**: Megatron recomputes full logprobs for tokens an inference case produced.
- **Bit mismatch**: two FP32 values whose raw 32-bit patterns differ.

## 2. Fixed scope

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3.5-35B-A3B` @ `59d61f3ce65a6d9863b86d2e96597125219dc754` (MoE, 256 experts, top-8, 30 GDN + 10 full-attention layers, 16 query / 2 KV heads) |
| Data | `openai/gsm8k` `main/train` row 0 @ `740312add88f781978c0658806c59bc2815b9866` |
| Runtimes | vLLM 0.33.0 (inference, Model Runner V2) and Megatron (scoring) |
| Updates | zero: no backward, no optimizer step |
| Decoding | greedy; generation stops at EOS |
| Lengths | `max_model_len = 262144`; the prompt is never truncated; `max_new_tokens = 262144 - prompt_len` |
| CUDA Graph | vLLM `mode=0`, `FULL_DECODE_ONLY`; Megatron eager (`MegatronModel` refuses `cuda_graph_impl != "none"`) |
| CP transport | `p2p` for every CP / PCP / DCP case (`cases.CP_COMM_TYPE`) |
| Platform | DeltaAI `ghx4`, 4 GH200 per node; 8-GPU cases span 2 nodes |
| Two-node collectives | Enabled: pik's fixed tree over NCCL (`ISOEXEC_PIK_P2P=0`). Native vLLM: stock `VLLM_ALLREDUCE_USE_SYMM_MEM=0` (upstream default 1), recorded in the receipt, because vLLM builds its torch symmetric-memory all-reduce for any TP group and with the default the two-node engine hung at startup (consistent with a cross-node rendezvous hang; inferred). The override is an environment variable, not a vLLM code change, and no bitwise equivalence to the default is claimed |
| Single-GPU Native Megatron | `megatron-native-base` builds and loads on the CPU with the stock `use_cpu_initialization=True` option, then moves the model to the GPU (recorded as `use_cpu_initialization` in the receipt). The stock GPU-side build constructs the decoder twice and ran out of memory on one 95 GiB GH200. Multi-GPU Native cases keep the provider default. The option is a stock setting, not a Megatron code change, and no bitwise equivalence to the GPU-side build is claimed |

## 3. Configuration matrix

`cases.py` is the single source of truth; `python cases.py` prints the ordered plan. Degrees only
grow when a runtime rule requires it; they are never cut.

**vLLM.** Enabled runs every row; Native runs the rows without PCP or SP. vLLM derives EP as
`DP x PCP x TP`, so EP shapes carry TP or PCP. Stock DCP needs `TP % DCP == 0` without PCP, and
for this GQA model `TP > 2` and `DCP <= TP / 2` (`vllm/config/model.py`), so cross-TP DCP shapes
carry TP4 / TP8. Enabled PCP=DCP rows use IsoExec's ordered-CP admission instead, which shards
decode KV along the PCP axis.

| Group | Shapes |
|---|---|
| base | all 1 |
| TP | TP2, TP4, TP8 |
| EP | TP2+EP2, TP4+EP4, TP8+EP8 |
| CP | PCP2, PCP4, TP4+DCP2, TP8+DCP4 |
| combinations | TP2+EP4+PCP2, TP4+PCP2+DCP2, TP4+EP4+DCP2 |
| all on | TP4+EP8+PCP2+DCP2 |
| Enabled only | PCP2+EP2, PCP4+EP4, PCP2+DCP2+EP2, TP2+PCP2+DCP2+EP4, PCP4+DCP4, PCP4+DCP4+EP4 |
| TP+SP | TP2+SP, TP4+SP, TP8+SP |
| SP combinations | TP2+SP+PCP2, TP2+SP+EP4+PCP2, TP8+SP+EP8 |

vLLM SP is IsoExec engine SP (`additional_config.isoexec.engine_sp`,
`isoexec/runtimes/vllm/sequence_parallel.py`): each TP rank keeps ceil(T/TP) rows of the zero-padded
residual stream between components, and the Attention, GDN and MLP output projections reduce-scatter
the same partials with the fixed tree their all-reduce uses. The MoE keeps its all-reduces over the
gathered stream (its shared-expert fc2 and expert trees), and the vocab-parallel embedding and logits
gathers are unchanged. Because consistency needs every runnable Enabled vLLM case, one failing Enabled
vLLM case (an SP row or a first-time CP/EP row) blocks the Enabled Megatron pairs until it is rerun. Stock vLLM SP is an Inductor pass that compilation mode 0 never runs, so the Native
rows of the SP shapes are not run.

**Megatron, Enabled.** SP is on whenever TP>1; EP uses ETP=1 and an implied DP.

| Group | Shapes |
|---|---|
| base | all 1 |
| TP+SP | TP2, TP4, TP8 |
| EP | EP2, EP4, EP8 |
| CP | CP2, CP4 |
| combinations | CP2+EP4, CP4+EP2, CP4+EP4, TP2+SP+CP2, TP2+SP+EP8, TP4+SP+EP8 |
| all on | TP2+SP+EP2+CP2 |

**Megatron, Native.** One case per layout stock vLLM accepts, with the same TP and EP (SP when
TP>1; Megatron has no PCP/DCP): base, TP2+SP, TP2+SP+EP2, TP4+SP, TP4+SP+EP4, TP8+SP, TP8+SP+EP8.
Stock Model Runner V2 PCP supports MLA models only (`vllm/v1/worker/gpu/pcp_manager.py`), so Native
PCP shapes are not run.

Set `PM_MAX_GPUS=4` to restrict a run to the 1/2/4-GPU tier; `consistency`, `inputs` and `pairs`
must use the same value.

## 4. Comparisons and acceptance

- **Enabled inference.** Every vLLM case must be bit-identical to `vllm-enabled-base` in tokens,
  stop reason and full logprobs (`plan.py consistency`).
- **Enabled scoring.** Every Megatron case scores the common Enabled output and must be
  bit-identical to it. `PM_EARLY_SCORING=1` lets the `inputs` command score the reference
  (`vllm-enabled-base`) before every inference case has run; `pairs` always requires a settled,
  current consistency table.
- **Native.** Each Native Megatron case scores only the outputs of the Native vLLM shapes with its
  layout (`cases.native_vllm_sources`). Differences are recorded without a bitwise threshold.
- Every comparison covers every response position x all 248,320 vocabulary entries. It records the
  bit-mismatch count, the first mismatch, and the mean, max, min and standard deviation of both the
  signed (B - A) and absolute difference. Zero compared rows, incomplete coverage or a nonfinite
  value is never a pass.
- Runtime error, OOM, timeout, incomplete comparison and numerical mismatch are recorded separately.
  No negative controls and no unattended retries; failed attempts stay on disk.

## 5. Execution evidence

| Runtime | Evidence a case must show |
|---|---|
| vLLM Enabled | `VllmModel` on every worker, Model Runner V2, decode graph replay on every worker, the IsoExec full-row producer serving every row with no declined, incumbent or partial rows, PCP prefill through the selected transport, DCP `p2p` recorded into the captured decode graph (`probe_worker.py`), and for SP shapes every bound SP gather, scatter and reduce-scatter in each eager forward plus a padded decode graph captured through all of them (`sequence_parallel.STATS`); no SP seam in other cases |
| Megatron Enabled | `MegatronModel`, resolved TP/CP/EP/DP groups, the selected trainer CP transport executing when CP>1, matching rows on every scoring rank, and on two-node cases no pik symmetric-memory P2P call or fallback on any rank (the fixed tree and the SP byte-gather run on NCCL) |
| Native | no `isoexec` module in any process; full rows from the stock forward |

Megatron scoring builds the full FP32 logits of the packed input before chunking rows, so an output
that reaches the length cap ends in a recorded OOM.

## 6. How to run on DeltaAI

Run order: Enabled vLLM 1 -> 2 -> 4 -> 8 GPUs, Enabled Megatron in the same order, then the Native
block in the same order (`cases.ordered`). Each case writes a fresh
`RUN/<phase>/<case_id>.<attempt>/`.

```bash
# Mac, from the repository root, after `hpc-tools/hpc login -c deltaai`:
STAGE=$(examples/parallelism_matrix/deltaai/stage.sh)          # immutable copy of HEAD

# DeltaAI login node:
H="$STAGE/harness/deltaai"
source "$H/env.sh"
RUN="$PM_RESULTS/<run-name>"
mkdir -p "$PM_ROOT/logs" "$RUN/logs"
sbatch --wait --time=01:00:00 --export=ALL,PM_STAGE="$STAGE" "$H/prepare_job.sh"   # model + fixture
export PM_MAX_GPUS=4 PM_EARLY_SCORING=1
"$H/run_case.sh" HOLD "$STAGE" "$RUN" vllm-enabled-base a01          # one case in a held allocation
PM_MODE=enabled "$H/phase.sh" HOLD "$STAGE" "$RUN" inference 2 a01   # every ready case of one size
pm_exec "$STAGE" native "$PM_PY" /stage/harness/plan.py consistency "$RUN"
pm_exec "$STAGE" native "$PM_PY" /stage/harness/plan.py pairs "$RUN"   # RUN/compare/matrices.json
```

Hold jobs come from `deltaai/hold.sh` with an explicit `--time`; release them with `scancel` when
the run ends.
