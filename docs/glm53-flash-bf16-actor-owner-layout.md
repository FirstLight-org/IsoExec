# Routed BF16 training on arbitrary local expert loads

IsoExec chooses existing SM100 expert kernels from the actual routed row counts, output width, K reduction tree and number of SMs. The persistent kernel schedules 128-row jobs. A 32- or 64-row CTA processes the job’s smaller token tiles sequentially. A 128-row group uses two CTAs and 512 output columns. The scheduler compares the lower bound on work for separate expert launches and for a common pool. The input-gradient kernel uses 32 × 128 output tiles and compares its wave count to the number of incoming and named-weight tensor descriptors. The grouped implementation retains each named expert’s reduction order and registered BF16 parameters.

Each row below times a complete local forward and backward. The baseline freezes the owner, projection, training-entry, input-gradient and model modules at `e7749d30`. The candidate uses the ordinary trainer entry at `72d36a0f`. Megatron TEGroupedMLP receives the identical sorted rows and weights. The same process rotates the three implementations and the historical `f014cdd2` control over five rounds with three new forward/backward calls per round. Assay weights come from the published layer 3 checkpoint. Synthetic receive layouts use independently seeded activations and cotangents. A second signed sparse cotangent checks the same named gradients.

## Engineering cases

| Layout | Prompt or synthetic rows | Actual owner rows | Nonempty / routed experts | Declared batch | GPU | Pool | IsoExec µs | Frozen µs | Stock µs | Iso / frozen | Iso / stock | Paired stock range |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Even | 513 | 513 | 9 / 9 | 67 | 2 | yes | 2166.70 | 2502.94 | 2513.50 | 0.866× | 0.862× | 0.806–0.882 |
| Skewed | 2051 | 2051 | 9 / 9 | 197 | 2 | yes | 2716.31 | 8820.26 | 2828.02 | 0.308× | 0.961× | 0.924–0.986 |

## Held-out inputs and the previously measured rank

The receive layouts include independent uniform, concentrated, two-active and single-active fixtures, 127 to 4,097 synthetic rows, several routing seeds, and prompt layouts with the released grouped-sigmoid router. The 1,301-row checkpoint input uses a disjoint slice of the 100-request GSM8K activation corpus starting at row 7,200. The 4,096-row source checks a previously measured rank with less concentrated expert loads. Each checkpoint entry distinguishes global prompt rows and locally received rows.

| Layout | Prompt or synthetic rows | Actual owner rows | Nonempty / routed experts | Declared batch | GPU | Pool | IsoExec µs | Frozen µs | Stock µs | Iso / frozen | Iso / stock | Paired stock range |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Two active | 127 | 127 | 2 / 4 | 159 | 5 | yes | 1763.75 | 2120.03 | 1972.93 | 0.832× | 0.894× | 0.482–1.017 |
| Even | 129 | 129 | 6 / 6 | 37 | 2 | yes | 2034.58 | 2213.64 | 2297.62 | 0.919× | 0.886× | 0.871–1.005 |
| Two active | 1023 | 1023 | 2 / 6 | 211 | 5 | yes | 1982.57 | 2425.90 | 1904.63 | 0.817× | 1.041× | 0.998–1.196 |
| One active | 1025 | 1025 | 1 / 9 | 79 | 2 | no | 1859.16 | 2257.18 | 2039.41 | 0.824× | 0.912× | 0.862–0.926 |
| Checkpoint | 1301 | 1449 | 9 / 9 | 239 | 5 | yes | 2065.85 | 2365.07 | 2388.42 | 0.873× | 0.865× | 0.762–0.895 |
| Skewed | 1305 | 1305 | 6 / 6 | 41 | 5 | yes | 2240.28 | 2480.32 | 2465.28 | 0.903× | 0.909× | 0.844–1.026 |
| Checkpoint | 4096 | 1274 | 9 / 9 | 128 | 5 | yes | 2586.28 | 6134.47 | 2623.40 | 0.422× | 0.986× | 0.871–1.065 |
| Even | 4097 | 4097 | 18 / 18 | 271 | 5 | yes | 3983.59 | 14348.83 | 3384.51 | 0.278× | 1.177× | 1.148–1.341 |

## Previously measured owner regression checks

Each replay here uses nine rounds with five fresh forward/backward calls per arm. The source is the real released router and the same inputs used by the earlier ordinary and concentrated owner comparison. All rows use declared batch 128. The row with 4,613 local tokens is the most loaded rank at M4096.

| Layout | Prompt or synthetic rows | Actual owner rows | Nonempty / routed experts | Declared batch | GPU | Pool | IsoExec µs | Frozen µs | Stock µs | Iso / frozen | Iso / stock | Paired stock range |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Checkpoint | 4096 | 4613 | 9 / 9 | 128 | 5 | yes | 2801.99 | 3157.35 | 2596.25 | 0.887× | 1.079× | 0.891–1.081 |

The 1.10× median stock target was exceeded for the 4,097-row even fixture.
The candidate median was lower than the frozen baseline in each comparison.

The timing boundary contains local expert sorting and projection, the activation, return to incoming order, and input and named weight gradients. EP transport, the shared expert, optimizer and SkyRL loss execute outside this boundary. Full distributed training and other devices require their own measurements. The raw record includes all four arms, machine and input identities, per-round samples, checks of empty experts’ named gradients and restoration of stock registrations. [Measurements and qualification](glm53-flash-bf16-actor-owner-layout.jsonl)

Use the canonical benchmark with a BF16 checkpoint, a clean worktree at `e7749d30` for the frozen control, and `f014cdd2` for the historical control. Synthetic fixtures take a run-time row count independent of `--target-batch`. For checkpoint inputs, substitute `--route-layout checkpoint --activation-corpus "$ACTIVATIONS" --activation-offset 7200`.

```bash
python scripts/bench_glm_flash_bf16_actor_owner.py "$CHECKPOINT" --tokens 129 --ep 48 --owner 1 \
  --target-batch 37 --route-layout uniform --seed 3709 --whole-owner-only --rounds 5 --replays 3 \
  --frozen-owner-root "$FROZEN" --released-trainer-root "$HISTORICAL"
```

[Wide-owner dX follow-up with matched frozen and stock controls](glm53-flash-bf16-wide-owner.md)
