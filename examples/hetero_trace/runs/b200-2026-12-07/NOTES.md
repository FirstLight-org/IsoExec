# B200 side of the 2026-12-07 trace (4 x B200, trainer TP4 + SP)

The README's two commands, run against `../h100-2026-12-07/trace` on one 8 x B200 node (seven cards visible) using cards
1, 2, 4, 5 (`CUDA_DEVICE_ORDER=PCI_BUS_ID`). Setup:

- Code: branch `hetero-trace-b200` at 13105cf4, clean, with isoexec tree 83c4dc7a (the same tree the H100 run used).
- Toolchain: torch 2.14.0+cu130, megatron-core 0.21.0, transformer-engine 2.19.0, CUDA 13.0.
- Checkpoint: `Qwen3.8-27B`. Its config and all 18 weight-file sha256s match the bundle. Its `tokenizer_config.json`
  and `chat_template.jinja` differ from the engine host's copies. The scorer never reads them because it takes token
  ids from the bundle.

`score-sm100-tp4sp/` and `native-trainer-sm100-tp4sp/` are run b. `repeats/a` and `repeats/c` hold the same two
commands run twice more.

| run | start (EST) | host 1-min load (224 cores) | IsoExec | mismatches | IsoExec warm tok/s | native warm tok/s | IsoExec / native |
|---|---|---|---|---|---|---|---|
| a | 18:05 | ~215 to 260, oversubscribed by two CPU test suites (~180 cores) | pass | 0 / 106,008 | 37,404 | 14,098 | 2.65x |
| b | 18:11 | 85 to 119 | pass | 0 / 106,008 | 36,228 | 15,973 | 2.27x |
| c | 18:14 | 83 to 87 | pass | 0 / 106,008 | 32,486 | 15,048 | 2.16x |
| median | | | | | 36,228 | 15,048 | 2.41x |

- In every run, both passes and all four ranks gave the same bits. `trainer_logprobs.npy` has the same sha256 in all
  three runs (ca111193...), and that sha256 is also the engine's `logprobs.npy` in the bundle.
- The native trainer is host-bound. During its forward passes the cards ran at 26 to 55% busy (5 s samples), while
  IsoExec ran at about 95%, so its throughput follows the host CPU. On H100 the same native trainer gives 14,204 tok/s.
- Run-to-run spread is +-8% (IsoExec) and +-6% (native) on a shared host. During every run, card 4 held another
  user's idle pytest contexts (61 processes, about 4 GB), and the 5 s samples showed no foreign GPU work. Another
  user's `nvidia-smi dmon` with GPM metrics sampled cards 1 and 2 throughout.
- Before the runs, a TP1 `--limit 8` score on a fifth card checked the first 8 sequences: 1,389 tokens, 0 mismatches
  (partial_pass).
