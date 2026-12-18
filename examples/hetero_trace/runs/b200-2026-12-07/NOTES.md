# B200 side of the 2026-12-07 trace (4 x B200, trainer TP4 + SP), rerun with Megatron's opt-in fusions

`run.sh` scores `../h100-2026-12-07/trace` three times (rounds `a`, `b`, `c`), each round running three trainers back
to back on the same packs: IsoExec (`score-sm100-tp4sp`, bit-exact check + timing), stock Megatron with its defaults
(`native-trainer-sm100-tp4sp`), and stock Megatron with its four opt-in fusions on (`native-fused-trainer-sm100-tp4sp`:
`gdn_pre_gated_delta_rule_fusion`, `gdn_gated_output_norm_fusion`, `bias_activation_fusion`, `apply_rope_fusion`, set
through `HT_NATIVE_TC_OVERRIDES` and recorded under `build.tc_overrides` in its `timing.json`). This replaces the
earlier run (878f3f1b / b1d32228), whose native trainer had all four off.

- Host: one 8 x B200 node, cards 0, 1, 2, 4 (`CUDA_DEVICE_ORDER=PCI_BUS_ID`), 2026-12-07 22:53-23:21 EST.
- Code: branch `hetero-trace-b200` at b1d32228 plus the `HT_NATIVE_TC_OVERRIDES` hook of `native_bridge.py`. The
  reports name commit dcada2cc: that is b1d32228 plus `examples/hetero_trace/native_sync/`, a commit of branch
  `native-gdn-sync-b200` only. Its `isoexec/` tree (83c4dc7a) is the one of b1d32228 and of 85a9e82d, the commit
  that added this run.
- Toolchain: torch 2.14.0+cu130, megatron-core 0.21.0+ed9c2c8c1, megatron-bridge 0.8.0+7171584b, transformer-engine
  2.19.0, kernels built with CUDA 13.0 (`CUDA_HOME=/usr/local/cuda-13.0`; on this host `/usr/local/cuda` is 13.5).
- Checkpoint: `/raid/catalyst/models/Qwen3.8-27B`; config and all 18 weight sha256s match the bundle.

| round | IsoExec | mismatches | IsoExec tok/s | native tok/s | native + fusions tok/s | host 1-min load at start (224 cores) |
|---|---|---|---|---|---|---|
| a | pass | 0 / 106,008 | 47,995 | 20,617 | 24,899 | 15 / 22 / 103 |
| b | pass | 0 / 106,008 | 48,051 | 20,248 | 25,539 | 30 / 23 / 33 |
| c | pass | 0 / 106,008 | 47,907 | 20,082 | 24,930 | 36 / 30 / 34 |
| median | | | 47,995 | 20,248 | 24,930 | |

IsoExec / native: 2.37x with Megatron's defaults, 1.93x with its fusions on. Tokens per second are warm-forward
prompt + response tokens (147,578 per pass) over the second pass; spread across rounds is +-0.1% (IsoExec) and +-1.3%
(both natives).

- In every round all four ranks and both passes gave the same bits, and `trainer_logprobs.npy` has sha256 ca111193...,
  the sha256 of the bundle's `logprobs.npy` (the H100 engine's).
- GPU busy (`nvidia-smi` utilization, 1 s samples over the timed pass, mean of the four cards): IsoExec about 97%,
  native about 50%, native + fusions about 55%. The native trainer stays bound by the host issuing kernels; the
  fusions remove some kernels but not that bound (the per-kernel host cost on one card is measured in
  `examples/hetero_trace/native_sync/` of branch `native-gdn-sync-b200`, not in this branch).
- The earlier run reported 32,486 vs 15,048 tok/s at host loads of 83-260; at the lower load here both trainers are
  faster, IsoExec by more.
- Another user's veRL job ran on card 3 during these rounds; cards 0, 1, 2, 4 held only idle 8.8 GB placeholder
  contexts.
