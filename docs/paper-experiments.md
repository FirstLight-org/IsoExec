# Paper experiments

The evaluation in [IsoExec, §5](https://arxiv.org/pdf/2612.27534v1) uses the following workloads.
To check either integration on one GPU, run Qwen3.5-0.8B on GSM8K for one GRPO update with
[SkyRL](../README.md#skyrl-example) or [verl](../README.md#verl-example). The examples use the
`main` branches of [FirstLight-org/SkyRL](https://github.com/FirstLight-org/SkyRL/tree/main)
and [FirstLight-org/verl](https://github.com/FirstLight-org/verl/tree/main).

| Paper | Workload and GPUs | Run instructions |
| --- | --- | --- |
| §5.1 | GLM-5.3-Flash BF16, GSM8K, SkyRL, 3 nodes × 8 B200 | [Three-node settings and results](results/glm53-bf16-3x8-run02/README.md#setup) and [runbook](glm53-flash-bf16-four-node.md) |
| §5.1 | DeepSeek-V4.1-Flash low-bit, GSM8K, SkyRL, 3 nodes × 8 B200 | [Three-node settings and results](results/v41-lowbit-3x8-reduced-run06/README.md#setup) and [runbook](v41-flash-lowbit.md#reproducing-the-3x8-comparison) |
| §5.1 | Qwen3.8-27B, GSM8K, SkyRL, veRL and Slime, 8 H100 per run | The three 50-step comparisons need their launch configurations and source, runtime, model and data revisions. |
| §5.1 | Qwen3.5-35B-A3B, DAPO-Math-17k, SkyRL, 8 H100 | The 50-step comparison needs its launch configurations and source, runtime, model and data revisions. |
| §5.2 | Kernel performance, B200 and H100 | Figure 6 needs the benchmark commands and input shapes for each reported point. |
| §5.3 | Qwen3.5-35B-A3B parallelism sweep, 1–8 GH200 and B200 | [B200 sweep](../examples/parallelism_matrix/README.md#6-how-to-run). The GH200 launch instructions and the exact 23-case selection on each GPU type are still needed. |
| §5.4 | Qwen3.8-27B, vLLM rollout on 4 H100 and Megatron scoring on 4 B200 | The separate `examples/hetero_trace` experiment uses `record.py` on H100 and `score.py` on B200. These scripts are outside this checkout. |

The two multi-node SkyRL launchers support `--validate-only` to check configuration before allocating
GPUs and write local logs during a run. For optional W&B tracking, add `--wandb` and provide all three
[W&B settings](../README.md#optional-weights--biases-logging).

Keep the raw run directory private. It contains machine identifiers, network settings, environment variables
and local paths used for verification. Publish a separate copy of the metrics with GPU models and counts.
In the published records, node and device labels preserve placement within each experiment.
Run `python -m pytest tests/scripts/test_published_results_cpu.py` to check the public records before sharing.
