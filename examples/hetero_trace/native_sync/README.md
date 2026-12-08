# Where stock Megatron's scoring forward loses time

`xsync.py` replays the hetero trace bundle (`../runs/h100-2026-12-07/trace`, Qwen3.8-27B, 320 sequences,
147,578 forward tokens) through a teacher-forced scoring forward on one GPU (TP1), with `score.py`'s model
builders and packing. Packs hold 2 or 8 sequences (`seqs:N`) or fill 4,096 rows (`tokens:4096`).

- `--mode native` alternates, pass by pass (ABBA), between stock Megatron-Core
  (NVIDIA/Megatron-LM `ed9c2c8c`, the SkyRL pin) and the same model with the packed-THD input checks of its
  Gated DeltaNet layer removed: `_GDNBase._resolve_cu_seqlens` returns the boundaries without
  `cu_seqlens[-1].cpu().item()` and `(seq_lengths % cp_size != 0).any()`. Nothing else changes.
- `--mode enabled` runs IsoExec's trainer forward as the reference.

Each pass records the forward time (device-synchronised), the host time until the forward returns, an exact
integer fingerprint of every logits tensor and the sha256 of the sampled-token fp32 log-probabilities. A census
pass counts the synchronising CUDA calls per forward by call site (`torch.cuda.set_sync_debug_mode`).
`--nsys PREFIX` wraps the run in Nsight Systems; `nsys_analyze.py` reports per pass the kernel-busy time
(union of kernel intervals), GPU idle share, kernels, synchronize calls and device-to-host copies per forward.

```
ISOEXEC_OP_CLASS=sm100_90 python xsync.py --mode enabled --model $HT_MODEL --bundle ../runs/h100-2026-12-07/trace \
    --out isoexec.json --configs seqs:2,seqs:8,tokens:4096 --repeats 4
python xsync.py --mode native ... --out native.json
python xsync.py --mode native ... --limit 64 --repeats 2 --nsys nsys-native   # then nsys export --type sqlite
```

## Result (`runs/b200-2026-12-07`, one B200, warm passes)

| per forward | stock Megatron | without the GDN checks | IsoExec |
|---|---|---|---|
| host-device syncs | 194 (192 in GDN: 48 layers x 2 calls x 2) | 2 | 1 |
| 2 seqs: forward / host ms | 145 / 143 | 127 / 124 | 51 / 29 |
| 2 seqs: kernel-busy ms, GPU idle | 50.5, 70% | 49.6, 67% | 50.6, 3% |
| 8 seqs: forward ms, GPU idle | 222, 25% | 191, 6% | 173, 0.5% |
| 4,096 rows: tokens/s | 15,238 | 17,562 | 19,636 |
| kernels | 2,961 | 2,577 | 957 |

The GDN checks change no bit: within each mode every pass of every packing gives the same logits fingerprints
and the same sampled-token log-probabilities. Idle and kernel figures are from the Nsight traces (profiling adds
host time, so their wall times are higher); the rest is unprofiled.

At 2 sequences per microbatch both systems keep the GPU busy for ~50 ms per forward. Native spends 145 ms: the
192 GDN syncs hold the host in lock step with the GPU, and without them the host still needs 124 ms to issue
2,577 kernels, so the GPU stays 67% idle. At 8 sequences the syncs are most of the native idle time (25% -> 6%).

Host load during the runs was 8-73 (another user's compiles); the two 2-sequence native passes at load 45-68 are
the slow ones in `native.json`. Card 6 stayed at or below 69 C with no thermal slowdown.
