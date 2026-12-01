# GLM-5.3-Flash B200 kernel replay

Use the 45-layer Flash FP8 checkpoint. The isolated performance branch is `perf/glm53-flash-kernel-replay` of `FirstLight-org/IsoExec`. SkyRL remains `zanderjiang/SkyRL`, branch `integration/isoexec-b200-models`, commit `2a736b05d00627d31abec33c288bd5f68bbb32f2`. For a fresh checkout, substitute the performance branch in the [four-node build and five-step GSM8K runbook](glm53-flash-four-node-gsm8k.md). Warm a separate prebuilt store for this revision before starting the four-node job. Record the resolved commits, CUDA/driver, GPU clocks, other compute PIDs, vLLM version, KV dtype and actual selected backend on each arm.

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
