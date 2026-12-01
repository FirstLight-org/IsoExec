# GLM-5.3-Flash B200 kernel replay

Use the 45-layer Flash FP8 checkpoint. The isolated performance branch is `perf/glm53-flash-kernel-replay` of `FirstLight-org/IsoExec`. SkyRL remains `zanderjiang/SkyRL`, branch `integration/isoexec-b200-models`, commit `2a736b05d00627d31abec33c288bd5f68bbb32f2`. Warm a separate prebuilt store for this revision before starting the four-node job. Record the resolved commits, CUDA/driver, GPU clocks, other compute PIDs, vLLM version, KV dtype and actual selected backend on each arm. [Four-node build and five-step GSM8K runbook](glm53-flash-four-node-gsm8k.md)

## Synchronization and numerical checks

The sparse persistent launch uses 384 threads and three shared-memory ring slots. Warps 0–3 do softmax and the epilogue, 4–7 produce KV, warp 8 issues the tensor-core operations, and warp 11 issues FP8 raw-record gathers. KV readiness, consumption, mask validity and writeback are distinct barriers. The prologue requires at least two tiles. Check both two-tile rows and rows that wrap the three slots repeatedly. Compare output bits and FP32 LSE bits after changing data at fixed addresses between replays. The branch bounds the trainer by each sequence's padded width and the paged engine by its table capacity. Long-context rows still run the full list.

The grouped FP8 DeepGEMM prebuilt kernels for gate/up and down include mainloops with 8, 10 and 11 stages and two-CTA clusters. These are compiled configurations. A production trace must identify which specialization ran. In the scale-factor transpose, `sm100_fp8_fp4_gemm_1d1d.cuh` flags the shared-memory proxy fence for the two-CTA case for review. Clean results on the auxiliary layout kernels cannot clear this path.

The MoE layout partitions routes among CTAs, prefixes the per-expert counts, then scatters to disjoint rows. Three launches on the current stream order all inter-CTA dependencies. Within a CTA the barriers make the shared counts, starts and cursors visible. The small path retains one CTA. The return map restores route order before the policy's ascending expert fold. Check both mapped and implicit source rows, skewed and distributed routes, padding and replays on changing inputs.

On one otherwise idle B200 within the allocation, run from the IsoExec checkout in the built environment.

```bash
set -euo pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
OUT=${RUN_ROOT:?}/kernel-replay
mkdir -p "$OUT"
nvcc -O3 -std=c++17 -lineinfo -arch=sm_100a -Iisoexec/ops/_vendor/deep_gemm/include \
    scripts/bench_glm_flash_layout.cu -o "$OUT/layout"
"$OUT/layout" | tee "$OUT/layout.txt"
for tool in synccheck racecheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 5 "$OUT/layout" 3073 37 --smoke \
        2>&1 | tee "$OUT/layout-$tool.txt"
    compute-sanitizer --tool "$tool" --error-exitcode 5 --kernel-name kns=dualrail_persist_kernel \
        "$PY" scripts/bench_glm_flash_sparse.py --rows 65 --context 129 --heads 8 --kv fp8 --smoke \
        2>&1 | tee "$OUT/sparse-$tool.txt"
done
"$PY" -m pytest -q isoexec/ops/attention/glm_kpool_sm100/tests/test_absorbed_gpu.py -k launch_width
"$PY" -m pytest -q isoexec/ops/attention/glm_kpool_sm100/tests/test_absorbed_bwd_gpu.py
```

Before interpreting a sanitizer run, confirm the selected kernel actually ran. Keep tool/driver errors and any unsupported instrumentation in the report. Run a small routed-MoE replay under the two tools with a filter for `sm100_fp8_fp4_gemm_1d1d_impl`; check that the profiled cluster size is two. Test the grouped gate/up and down outputs against the same-schedule reference and include the baseline comparison if a tool reports a hazard. In the EP8 engine also compare dispatch, grouped GEMM and combine across producer/communication streams, including the return of a pooled exchange buffer to its next owner.

## Performance

Use matched inputs. Time captured CUDA graph replay with warm code and storage. Run timing without the sanitizer or profiler. Report `IsoExec latency / native latency`. The requested large-batch MoE ceiling is 1.10 and the goal is 0.90–1.00. Publish the actual workload histogram along with the stress shapes.

```bash
"$PY" scripts/bench_glm_flash_routed.py "$FP8_MODEL" --tokens 8 64 256 1024 4096 8192 \
    | tee "$OUT/routed-ep1.txt"
for kv in bf16 fp8; do
    for shape in '8 512' '256 512' '256 8192' '1024 1024' '8192 8192'; do
        read -r rows context <<< "$shape"
        for heads in 8 64; do
            log="$OUT/sparse-$rows-$context-$heads-$kv.txt"
            if ! "$PY" scripts/bench_glm_flash_sparse.py --rows "$rows" --context "$context" --heads "$heads" \
                    --kv "$kv" --native > "$log" 2>&1; then
                echo "Cell failed; inspect $log" >&2
                echo "$log" >> "$OUT/failed-cells.txt"
            fi
        done
    done
done
```

Sparse inputs in this microbenchmark are causal chunks of a single request. Both providers receive identical selected keys, FP8-representable values and unit scales. FlashInfer returns the output, and the two IsoExec plans also expose LSE. The native backend may reject a geometry or dtype. Mark that combination unsupported and identify the backend vLLM actually chose in the four-node trace. Report decode over independent KV pages separately from these chunk measurements. The sparse timing excludes the selector, query absorption and output projection.

Routed EP1 includes top-k, activation quantization, routed GEMMs, SwiGLU and combine. It excludes the router GEMM, shared expert and EP transport. Check matched full EP8 dispatch through shared-inclusive combine on the four-node run separately. Preserve raw timing dispersion, mismatch counts and the first failing input. For pipeline tuning record generated tile, stage and cluster configuration per shape, profile barrier stalls and TMA/MMA overlap, then retime each admissible alternative on held-out shapes using the same numerical policy. Run the five-step comparison once these checks pass.

## Local B200 observations

Code revision `81994191`, Torch 2.14.0+cu130, vLLM 0.33.0, FlashInfer 0.7.2.post1. The machine was shared. Foreign compute PIDs were present by the end of both timed runs. Treat the medians as diagnostic observations and repeat them on the allocation before using them for a paper or a pass/fail decision.

| Graph-replayed kernel | Geometry | Median µs |
|---|---|---:|
| IsoExec sparse one CTA, full list | 256 rows, context 512, H8, FP8 KV | 108.806 |
| IsoExec sparse persistent, full list | same | 96.934 |
| IsoExec sparse one CTA, width 512 | same | 37.146 |
| IsoExec sparse persistent, width 512 | same | 32.941 |
| FlashInfer sparse MLA used by the vLLM backend | same rows, keys and input values | 20.883 |
| Old / new MoE integer layout, uniform routes | 65,536 routes, 288 groups | 67.382 / 31.123 |
| Old / new MoE integer layout, skewed routes | 65,536 routes, 288 groups | 65.946 / 32.570 |

The bounded persistent sparse leaf took 1.58 times the native backend latency. Both input sets produced bitwise identical output and LSE across the four IsoExec comparisons. Against native, the output maximum absolute differences were 0.0190 and 0.0273. This measurement covers one FP8-cache prefill chunk. Run the BF16-cache and independent-request cases on the actual engine.

The integer layout checks passed in 36 combinations of route count, expert count and routing skew. Outputs were checked after changing the input across seven rounds, including disjoint row ownership and padding. Compute Sanitizer synccheck reported zero errors for the one-CTA and parallel implementations at 3,073 routes, 37 groups with skewed routing. This test exercises the auxiliary layout kernels. Full routed expert replay versus vLLM, the grouped GEMM proxy fence, EP8, and the four-node five-step run require separate evidence.

A separate B200 synccheck run filtered to `dualrail_persist_kernel` completed with zero errors for 65 query rows, context 129, H8 and FP8 KV. The replay checked both the full 33-tile list and the bounded three-tile list, plus equality of output and LSE after input replacement. The GPU had no other compute PID at the start or end. Racecheck and the grouped GEMM sanitizer run are still open.

## GLM FP8 expert parallelism

The engine can overlap computation of the home shared expert with NCCL communication. `ISOEXEC_GLM53_EP_OVERLAP` selects `serial` (the integration default), `split` (separate shared and routed computation, with waits), `dispatch` (grouped shared expert during input dispatch), `return` (grouped shared expert during the return), or `dispatch_dense` (same shared FP8 projections on the original home rows during dispatch). Dynamic prefill and fixed-capacity decode use the same scheduling option. Configure the same mode for every rank before graph capture. The GSM8K launcher forwards the setting to IsoExec's actors. The simulator and EP1 use their existing transport.

The named input at dispatch is the BF16 token row and its int64 local expert ID. A receiving expert applies the existing per-128-channel activation quantizer. The return payload is the complete, unweighted FP32 result of that expert's down projection. The home rank multiplies by the unchanged FP32 route weight and adds in ascending global expert ID order. The shared FP32 root is added last before the final BF16 rounding. NCCL moves the bytes. The input waits precede the routed GEMM; the return wait precedes the combine. The local write to the shared slot is disjoint from NCCL's output slice. The dense variant uses the same segment counts, scales, SwiGLU clamp, activation rounding and final FP32 root. The benchmark's untimed audit compares both ends of the three transfers, their splits, the FP32 combine table, its canonical slot map, route weights and the returned BF16 words.

The first split implementation exposed the extra cost of running the shared expert as a one-expert group. Its inputs are already in token order. The dense variant removes that layout, padding and output gather. Padding also applies to the EP exchange. For two home tokens, top-8 and EP8, the existing capacity ladder has only 16 slots per peer. A rank allocates 128 route slots for 16 real routes, including its self peer. The engine can now select that single safe capacity without exchanging counts and synchronizing the host. For shapes with multiple capacities it still exchanges counts. Timing the graph alone excludes this host decision.

Measured on two B200s with CUDA graph replay of the fixed-capacity exchange, shared expert included. Per rank there were 36 routed experts plus the shared one, H=4096, I=2048 and top-8. Inputs and FP8 weights were synthetic; row counts are per rank. Each cell is the median over five interleaved rounds of the slowest rank's device time, in microseconds. Each round timed five graph replays. These are measurements on a shared host.

| Home rows per rank | Serial | Separate, waited | Overlap dispatch | Overlap return | Dense shared during dispatch |
|---:|---:|---:|---:|---:|---:|
| 2 | 234.2 | 263.1 | 207.3 | 233.9 | 207.8 |
| 8 | 292.1 | 320.3 | 274.2 | 303.3 | 267.9 |
| 32 | 358.6 | 385.0 | 332.9 | 359.1 | 330.2 |
| 256 | 576.9 | 591.4 | 523.7 | 531.0 | 518.8 |
| 1024 | 1338.2 | 1277.3 | 1205.1 | 1203.1 | 1202.7 |

The full 45-layer Flash program has digest `25def2ebe5a383c3` before and after this change. The 45-layer collective preflight digest is `82baad9f7188a3b1` in both revisions. A separate EP2 audit retained all 288 routed experts (144 per rank) and the replicated shared expert, set `CUDA_DEVICE_MAX_CONNECTIONS=1`, and skewed traffic towards the first eight experts. Two input sets at 2, 17, 128 and 1024 rows per rank matched the serial transport byte for byte, as did the combine operands. All four alternative graphs produced zero BF16 word mismatches after replay. Uneven eager prefill, including a rank with no home tokens, also matched. Other GPU jobs were present by the end of this run and large-row timings fluctuated. These results use synthetic weights. EP8 checkpoint runs and the five-step vLLM comparison are pending. [Per-round measurements for both EP2 runs](glm53-flash-ep2-graph-replay.jsonl)

On one allocated eight-GPU engine node, use its production CUDA connection setting and run both route distributions. The benchmark uses real NCCL and timed graph replays. It also replays after replacing fixed-address inputs, and can exercise uneven eager prefill including a rank with no home tokens. Preserve failed runs.

```bash
cd "$CODE/IsoExec"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
set -euo pipefail
mkdir -p "$RUN_ROOT/kernel-replay"
"$PY" -m torch.distributed.run --standalone --nproc-per-node=8 scripts/bench_glm_flash_ep_overlap.py \
  --rows 2 8 32 256 1024 --check-eager | tee "$RUN_ROOT/kernel-replay/ep8-uniform.log"
"$PY" -m torch.distributed.run --standalone --nproc-per-node=8 scripts/bench_glm_flash_ep_overlap.py \
  --rows 2 17 128 1024 --skew --check-eager | tee "$RUN_ROOT/kernel-replay/ep8-skew.log"
```

The exchange benchmark starts with routed IDs and weights and ends at the home combine. It excludes the router, choosing the capacity and TP home-row gather. Read those costs from the unprofiled five-step run and a separate GPU trace. Compare `serial` and the preferred overlap variant with the same checkpoint, schedule, topology and seeds, in separate run directories. Use the native arm of the four-node runbook for the vLLM comparison.

## Matched FP8 MoE layer on one node

Time one whole checkpoint MoE layer from replicated BF16 hidden states to replicated BF16 hidden states, using equal weights at load and each provider's original FP8 quantization and reduction rules. Both arms include the router projection, top-8 selection, activation quantization, routed and shared experts, and each runtime's communication. IsoExec assigns home rows to ranks, exchanges expert payloads and gathers completed rows. Native calls vLLM's `Glm5NextMoE.forward` with expert parallelism enabled, the real sharded weights and its standard TP/EP collectives. The harness requires a TRT-LLM FP8 backend and records its class, prepare/finalize implementation, degree and experts per rank. It tunes FlashInfer tactics before timing.

Decode replays vLLM's captured layer and IsoExec's production graph segments, including the host-side capacity decision. For prefill, compare both complete eager calls. A third column times the fully captured native layer as a separate diagnostic. IsoExec prefill includes host route counts for uneven exchanges. The input count is global within the TP group. Wall times include dispatch overhead and the final device synchronization, amortized over the replays in one round. Both arms replace the input and compare with their own eager references. The cross-provider relative L2 is reported separately. Only the routed-only EP1 harness starts after the router projection.

```bash
cd "$CODE/IsoExec"
export CUDA_DEVICE_MAX_CONNECTIONS=1 ISOEXEC_GLM53_EP_OVERLAP=dispatch_dense
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
set -euo pipefail
mkdir -p "$RUN_ROOT/kernel-replay"
"$PY" -m torch.distributed.run --standalone --nproc-per-node=8 scripts/bench_glm_flash_ep_layer.py \
    "$FP8_MODEL" --decode 2 8 16 --prefill 64 256 \
    | tee "$RUN_ROOT/kernel-replay/ep8-layer-fp8.jsonl.log"
```

Repeat on the engine's observed decode and chunk-size histogram. Report total tokens per engine, the per-layer latency difference in microseconds and the ratio IsoExec/vLLM. The median uses rounds with no other compute PID on any participating GPU at the two round boundaries. The `isoexec_over_trtllm` entry gives each execution mode’s ratio of clean medians and the range of its paired round ratios. With no clean rounds, the medians and ratios are null and `round_us` retains the raw timings. Reserve rollout or five-step overhead for an engine or training measurement.

### Two B200s, TP2/EP2

Layer index 3 of the Flash release, 288 routed experts, 144 local to each rank, H=4096, I=2048 and a shared expert. The two GPUs had an NV18 link. vLLM selected `TrtLlmFp8ExpertsMonolithic` with `MoEPrepareAndFinalizeNoDPEPMonolithic`; IsoExec used `dispatch_dense`. Each cell is the median of five interleaved rounds of five calls, taking the slower rank in each round. All five rounds at every shape passed the GPU occupancy checks. Latencies are microseconds.

| Phase | Engine tokens | IsoExec | vLLM | IsoExec − vLLM | IsoExec / vLLM | vLLM prefill as a single graph |
|---|---:|---:|---:|---:|---:|---:|
| Decode, replay | 2 | 249.6 | 81.0 | +168.6 | 3.08× | |
| Decode, replay | 8 | 310.9 | 157.6 | +153.2 | 1.97× | |
| Decode, replay | 16 | 462.7 | 227.7 | +235.0 | 2.03× | |
| Prefill, eager | 64 | 1108.5 | 808.9 | +299.6 | 1.37× | 453.0 |
| Prefill, eager | 256 | 1552.1 | 1106.9 | +445.2 | 1.40× | 552.7 |

Every tested IsoExec output matched its serial reference bitwise on two replacement inputs. The vLLM graph matched its own eager result on those inputs. Relative output L2 between implementations was 5.36–7.43%. A separate routed-only single-B200 test used vLLM's shuffled `BlockMajorK` weights and tuned TRT-LLM tactics with top-8 and activation quantization included on both sides. At 256 tokens the single-GPU times were 1058.0 and 931.4 µs, respectively. At the 8192-token stress shape they were 2834.9 and 5059.9 µs. One production rollout engine admits at most 256 tokens per batch. [Per-round measurements and correctness checks](glm53-flash-fp8-moe-matched.jsonl)

### Where TP2/EP2 spends time

`ISOEXEC_GLM53_EP_OVERLAP=dispatch_packed` builds each peer's stable route ordering with per-tile counts and prefix sums, constructs the home combine map and copies the original BF16 words and int64 local expert IDs directly to the wire buffers. It covers dynamic prefill and fixed-capacity decode. The original FP8 projections, FP32 root transfers and ordered home reduction still execute. The optional `dispatch_packed_full` uses the same kernels and reserves the worst-case capacity in decode, eliminating the per-layer host readback at the cost of any additional padded traffic. Set the selected mode before warming the prebuilt store.

The layer harness interleaved the old implementation, the new implementation and stock vLLM in one process per rank on the same checkpoint and inputs. Each measurement is the median of eight rounds of five calls, taking the slower of the two ranks. All rounds passed the occupancy check. Prefill figures here use eager calls on both sides.

| Phase | Engine tokens | Old packing (µs) | Stable packing (µs) | vLLM (µs) |
|---|---:|---:|---:|---:|
| Decode | 2 | 251.0 | 199.0 | 82.5 |
| Decode | 8 | 311.3 | 275.5 | 157.0 |
| Decode | 16 | 486.9 | 444.7 | 226.7 |
| Prefill | 64 | 1256.6 | 1122.1 | 990.0 |
| Prefill | 256 | 1342.4 | 1258.3 | 1031.8 |

In a second unprofiled A/B holding the new packing implementation fixed, 16-token decode took 422.9 µs with adaptive capacity, 363.4 µs with full capacity and 226.8 µs in vLLM. The capacity choice saved 59.5 µs net of padding. With 2 or 8 engine tokens, both choices already used a single rung and differed by at most 2.3 µs. At production EP8, 16 engine tokens mean two home tokens per rank; top-8 yields a single rung of 16 and the adaptive implementation already skips reading the counts.

Nsight Systems captured three 16-token replays per arm on each GPU in separate profiling runs. Old packing issued 63 GPU kernels per rank, stable packing issued 33, and stable packing with full capacity issued 25. The native layer issued 14. Adaptive capacity exchanged counts and read 16 bytes back to the host before continuing the graph. The full-capacity trace had no device-to-host copy. It showed three NCCL send/receive kernels for BF16 rows, integer IDs and FP32 roots, followed by a TP all-gather. Native computed the locally owned experts on replicated input and used a fused all-reduce. The two routed GEMMs took 134.5 + 70.4 µs on IsoExec rank 0 and 133.3 + 69.8 µs on native rank 0. On rank 1 they took 121.6 + 64.2 and 118.2 + 59.9 µs respectively. Collective kernel durations include waiting for the other rank and overlap some local work. Use the unprofiled A/Bs for latency differences.

The real checkpoint outputs matched the serial IsoExec reference bitwise on both replacement inputs. A separate skewed EP2 audit checked send/receive payload bytes, the inverse map, weights, FP32 combine table and BF16 output at 2, 17 and 128 home rows per rank. Uneven and empty-rank prefill passed. [Raw round timings, audits and Nsight kernel measurements](glm53-flash-ep-packing-ab.jsonl)

```bash
export ISOEXEC_GLM53_EP_OVERLAP=dispatch_packed
"$PY" -m torch.distributed.run --standalone --nproc-per-node=8 scripts/bench_glm_flash_ep_layer.py \
    "$FP8_MODEL" --decode 2 8 16 --prefill 64 256 --control-overlap dispatch_dense --rounds 8
```


### Replicated-input FP8 expert experiments

For inference with colocated TP and EP, `ISOEXEC_GLM53_EP_OVERLAP=replicated_decode` routes the replicated hidden rows locally. Each rank builds a stable, aligned layout of its own experts and evaluates the shared expert on one owner per token. Activation quantization runs on the live gate/up rows. The numerical program is the GLM checkpoint schedule, including UE8M0 scales, the BF16 rounding in SwiGLU, the unweighted FP32 down projection, and the ordered FP32 combine. This path covers decode and prefill batches up to 256 rows. At EP1 it uses the same local grouped layout.

On an admitted single-host group the owner publishes FP32 roots to a symmetric buffer. The ordered combine reads the chosen expert's row directly. The experimental `replicated_direct` mode places the down projection's expert-major output in the symmetric buffer and derives each peer's row indices from the same replicated route table. Each region has a barrier before reuse and a barrier before remote reads. The `replicated_nccl` mode exercises the portable transport explicitly. Across hosts it sends FP32 roots to contiguous token homes using NCCL all-to-all, combines there, and gathers completed BF16 rows. Eager cross-host prefill exchanges exactly one FP32 root per live slot, using the replicated routing table to size the splits. Captured steps have fixed-size splits with bounded workspace. Captured batches smaller than the group use a single gather of the FP32 roots.

The hosted engine admits a node-local TP group and EP equal to one or to TP. In `node8x8.json`, eight TP8/EP8 rollout engines each fit on one host. The trainer uses EP64 across eight hosts and its own dispatch and return. The lower-level replicated-input exchange accepts a process group spanning hosts. To check its NCCL payload order on a two-host allocation, run the following on each host with its assigned GPU visible, node ranks 0 and 1, and the same rendezvous address and port. The test compares fixed and variable splits with an ordered reference, including empty owners, and reports the distinct host count.

```bash
"$PY" -m torch.distributed.run --nnodes=2 --nproc-per-node=1 --node-rank="$NODE_RANK" \
    --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    -m isoexec.ops.moe.glm_checkpoint_sm100.tests._replicated_transport --backend nccl
```

The layer benchmark accepts `--rl-events` with rollout replay JSONL files. FULL decode uses the capture size. On PIECEWISE replay the hosted decoder slices the padded input to the scheduled token count before its MoE call. For single-DP runs, pass the rollout’s `--rl-capture-sizes` to include the native graph’s padded input sizes when older events omit them. Each benchmark row records frequencies for the hosted layer size and outer graph size separately. The benchmark generates fresh hidden states for correctness checks and uses real checkpoint weights. `--capture-prefill` adds paired graph measurements to the eager measurements. Hosted GLM prefill currently runs its decoder layer inside an eager break.

For per-projection tuning, `scripts/tune_glm_flash_fp8_grouped.py` measures the gate/up and down GEMMs on a real shard. The grid varies cluster width, pipeline depth and the physical FP8 weight layout. The 128 by 128 packed layout permutes the checkpoint codes. Scales and reduction segments retain their original definitions. `--smoke-only` compares live FP32 roots before timing. Each result records the seed, shard, token count and per-round times. The tuning script's private packed weight copies are scoped to the benchmark.
