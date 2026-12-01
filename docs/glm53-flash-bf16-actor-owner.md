# GLM-5.3-Flash BF16 routed expert training on B200

A B200 executes the complete local expert forward and backward on the rows a particular EP32 rank owns. With 1,024 and 4,096 GSM8K prompt rows, rank 0 takes 0.811× and 0.941× the time of stock Megatron TEGroupedMLP. Rank 1 receives the most work. Its initial per-expert fallback takes 2.761× and 3.148× the stock time. The concentrated-owner implementation in the next section reduces these ratios to 0.990× and 1.186× in nine-round comparisons.

The comparison uses the published layer 3 router and named BF16 expert weights, ETP1, 288 routed experts, top-8, and target batch 128. Each EP32 owner holds nine routed experts and the shared descriptor. The shared expert runs separately. The inputs are disjoint slices of 8,613 recorded causal prompt rows from 100 GSM8K requests. Each program receives the same reproducibly seeded BF16 output gradient. The measured boundary excludes EP dispatch, router, shared-expert compute, optimizer and other layers.

## Concentrated owners at EP32

Commit `2ae857eb` handles an owner whose busiest single expert receives at least 75% of its rows. It keeps each expert’s full ordered token sequence and reuses the stable dispatch order for the saved backward bounds. The published dimensions use target batch 128, FC1 G=2, FC2 G=1 and an SM100 BF16 trainer. The bounds require 2–16 local expert descriptors and 1,025 through min(8,192, 512 × descriptors) input rows. In the nine-route-plus-shared layout, this admits at most 5,120 rows.

Nine round medians on physical B200 GPU 5 are shown below. Each round runs five fresh forward/backward calls per arm and rotates the order of the arms. Rank 2 at M4096 follows the fallback. The qualifying rank 1 covers 1,108, 2,215 and 4,613 rows at M1024, M2048 and M4096.

| Prompt rows | EP rank | Local rows | Largest expert | Physical GPU | f014cdd2 μs | 63296979 μs | 2ae857eb μs | Stock TE μs | Ratio to stock | Paired range |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 1 | 1108 | 856 | 5 | 7928.56 | 7738.47 | 3135.93 | 3167.09 | 0.990× | 0.968–1.083 |
| 2048 | 1 | 2215 | 1689 | 5 | 7563.86 | 7435.79 | 2806.37 | 2785.19 | 1.008× | 0.913–1.136 |
| 4096 | 1 | 4613 | 3555 | 5 | 7381.54 | 6953.35 | 3243.52 | 2734.32 | 1.186× | 1.103–1.412 |
| 4096 | 2 | 1274 | 264 | 5 | 6849.66 | 6937.81 | 6694.96 | 2649.37 | 2.527× | 2.251–3.264 |

The exploratory run below compared sending just the largest expert to the existing dense implementation with projecting all named experts in one grouped call. In both arms the per-expert token-reduction order and all named gradients matched the reference. The ratio column uses the all-grouped arm. These rows use five rounds and five calls per round.

| Prompt rows | EP rank | Local rows | Largest expert | Physical GPU | f014cdd2 μs | 63296979 μs | Dense + grouped μs | All grouped μs | Stock TE μs | Ratio to stock | Paired range |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 1 | 1108 | 856 | 5 | 7310.33 | 7701.46 | 3945.63 | 2830.52 | 2995.04 | 0.945× | 0.924–0.987 |
| 4096 | 1 | 4613 | 3555 | 5 | 7757.54 | 7841.42 | 5658.44 | 3053.58 | 2939.01 | 1.039× | 0.847–1.253 |

The original regular geometry covers 31/32 owners at M1024 and 23/32 owners at M4096. The concentration rule additionally selects rank 1 at both sizes, covering 32/32 owners and 8,192/8,192 slots at M1024, and 24/32 owners and 23,860/32,768 slots at M4096. The eight remaining owners at M4096 receive 1,030–1,274 rows. The table measures rank 2 as a direct example.

## Released ranks with broadly distributed expert rows

These nine-round diagnostic comparisons selected the three ranks nearest the lower boundary, middle and upper boundary of the previously observed fallback cohort. Each pair uses the same published weights, input, cotangent and GPU. The all-grouped arm preserves the independent reference bits. The hybrid arm uses its ordinary fallback when its concentrated-expert rule rejects the input.

| Prompt rows | EP rank | Local rows | Largest expert | Physical GPU | f014cdd2 μs | 63296979 μs | Hybrid μs | All grouped μs | Stock TE μs | Ratio to stock | Paired range |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 2 | 1274 | 264 | 5 | 7428.75 | 7304.31 | 7410.53 | 2688.71 | 2643.56 | 1.017× | 0.878–1.202 |
| 4096 | 11 | 1066 | 226 | 5 | 6569.94 | 6903.69 | 8271.54 | 2575.61 | 2650.62 | 0.972× | 0.777–1.043 |
| 4096 | 23 | 1030 | 298 | 5 | 7670.62 | 8020.98 | 7914.24 | 2550.85 | 2591.77 | 0.984× | 0.824–1.254 |

## TMA input gradients for the busiest expert

The paired FC1 keeps the same two rounded input gradients and changes their loads to hardware TMA. It encodes one tensor descriptor per named weight and one for the incoming output gradient.

Each row uses nine rounds with five complete forward/backward calls per arm. The physical GPU, median ratio and paired ratio range are shown for each shape.

| Prompt rows | EP rank | Local rows | Largest expert | Physical GPU | f014cdd2 μs | 63296979 μs | Grouped μs | Candidate μs | Stock TE μs | Ratio to stock | Paired range |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 1 | 1108 | 856 | 5 | 6440.64 | 6497.27 | 2618.32 | 2642.93 | 2595.21 | 1.018× | 0.945–1.158 |
| 2048 | 1 | 2215 | 1689 | 5 | 7715.53 | 8388.07 | 2770.79 | 2921.86 | 2619.11 | 1.116× | 0.946–1.244 |
| 4096 | 1 | 4613 | 3555 | 5 | 5497.85 | 5448.87 | 2529.98 | 2172.47 | 1775.88 | 1.223× | 1.206–1.562 |

## Stream-local expert tensor maps

Each CUDA stream retains its encoded forward tensor maps and the backward descriptors’ Python metadata. Each forward binds the new microbatch’s autograd aliases. The registered storage and routing may change independently.

Each row uses nine rounds with five complete forward/backward calls per arm. The physical GPU, median ratio and paired ratio range are shown for each shape.

| Prompt rows | EP rank | Local rows | Largest expert | Physical GPU | f014cdd2 μs | 63296979 μs | Grouped μs | Fresh TMA μs | Candidate μs | Stock TE μs | Ratio to stock | Paired range |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 1 | 1108 | 856 | 5 | 6121.23 | 6190.72 | 2464.66 | 2481.31 | 2503.47 | 2479.17 | 1.010× | 0.984–1.151 |
| 2048 | 1 | 2215 | 1689 | 5 | 6467.54 | 6102.17 | 2506.62 | 2445.44 | 2438.73 | 2322.23 | 1.050× | 0.915–1.560 |
| 4096 | 1 | 4613 | 3555 | 5 | 6605.45 | 6506.35 | 2996.73 | 2804.03 | 2703.96 | 2499.47 | 1.082× | 1.014–1.165 |

## Initial complete local owner

Each fresh IsoExec call groups incoming rows, binds its descriptors, evaluates clamped SwiGLU and both projections, restores incoming order, and returns gradients to its named weights. Megatron receives already grouped rows from its dispatcher. Its unit route weights isolate the unweighted expert roots. The released baseline is commit `f014cdd2`. Candidate `63296979` uses the geometry-based default. All arms are interleaved in one process on one physical GPU per row, with five rounds and five fresh calls per arm per round. The range covers the five paired ratios. Smaller is faster.

| Prompt rows | EP owner | Local rows | GPU | Scope | Released µs | Candidate µs | Stock µs | Candidate / stock | Paired range |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 1024 | 0 | 237 | 1 | owner F+B | 6634.20 | 2086.28 | 2573.52 | 0.811× | 0.721–0.927 |
| 1024 | 1 | 1108 | 5 | owner F+B | 7118.81 | 7048.75 | 2553.25 | 2.761× | 2.632–2.908 |
| 4096 | 0 | 926 | 1 | owner F+B | 6622.38 | 2503.86 | 2661.75 | 0.941× | 0.910–0.979 |
| 4096 | 1 | 4613 | 5 | owner F+B | 8194.98 | 8880.14 | 2821.15 | 3.148× | 2.701–3.270 |

## Per-projection times

FC1 contains gate and up. FC2 is down. These rows reuse an already bound projection and the prepared route table. Backward uses a separately saved fresh graph for every call. Forward and backward together include both operations from the same call. Stocks are the corresponding Megatron TEGroupedLinear operators.

| Prompt rows | EP owner | Local rows | GPU | Scope | Released µs | Candidate µs | Stock µs | Candidate / stock | Paired range |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 1024 | 0 | 237 | 4 | FC1 B | 1586.95 | 839.13 | 820.39 | 1.023× | 0.859–1.410 |
| 1024 | 0 | 237 | 4 | FC1 F+B | 2294.39 | 723.24 | 1126.25 | 0.642× | 0.541–0.714 |
| 1024 | 0 | 237 | 4 | FC2 B | 1552.72 | 665.38 | 967.18 | 0.688× | 0.562–1.017 |
| 1024 | 0 | 237 | 4 | FC2 F+B | 2129.55 | 639.75 | 1315.31 | 0.486× | 0.467–0.489 |
| 4096 | 0 | 926 | 1 | FC1 B | 1578.08 | 903.88 | 973.74 | 0.928× | 0.796–1.295 |
| 4096 | 0 | 926 | 1 | FC1 F+B | 2377.65 | 938.70 | 1522.85 | 0.616× | 0.510–0.792 |
| 4096 | 0 | 926 | 1 | FC2 B | 1501.62 | 1251.86 | 1163.27 | 1.076× | 0.804–1.303 |
| 4096 | 0 | 926 | 1 | FC2 F+B | 2222.67 | 1313.09 | 1734.87 | 0.757× | 0.743–0.821 |

## EP32 coverage and numerical checks

The two source shapes contain 8,192 and 32,768 routed slots. The regular layout takes 7,084 slots on 31 of 32 owners at M1024, and 19,247 slots on 23 of 32 owners at M4096. Every remaining owner exceeds the 1,024-row limit. Rank 1 receives 1,108 slots including 856 for one expert, then 4,613 slots including 3,555 for one expert. These are physically single-GPU owner measurements. Cross-host collectives and full SkyRL training throughput require a distributed run.

The default FC1 retains two forward K leaves, two independent BF16 gradient roots, and a BF16 sum. FC2 retains one forward K leaf. Forward outputs, input gradients and each named parameter gradient agree bitwise with the independent per-expert schedule in every reported timing. Separate GPU checks exercise skew, unused experts, three optimizer steps and replacement storage. The normal serving path on published layer 3 invoked persistent MegaMoE for eager and captured M128, preserved graph addresses across a registered weight replacement, and matched the per-expert result after replay.

The attached records contain original round samples, physical GPU UUIDs, all route counts, source hashes, native dispatch checks, CUPTI kernel entries and qualification outputs. [Machine-readable measurements](glm53-flash-bf16-actor-owner.jsonl)

## Reproduce

Use a released BF16 checkpoint and the matching recorded activations. The corpus collector accepts the same tokenized prompt file used by the rollout fixture. Its metadata verifies the checkpoint configuration and tensor index before either benchmark slice is used. A second checkout at `f014cdd2` supplies the published trainer class. Run in fresh single-B200 processes with the standard IsoExec CUDA extension environment and the SkyRL Megatron runtime.

```bash
python scripts/glm_flash_moe_activations.py --checkpoint "$CHECKPOINT" --inputs "$TOKENIZED_PROMPTS" --output "$ACTIVATIONS" --layer 3
for spec in "1024 0" "4096 1024"; do
  read -r tokens offset <<< "$spec"
  for owner in 0 1; do
    python scripts/bench_glm_flash_bf16_actor_owner.py "$CHECKPOINT" --layer 3 --ep 32 --owner "$owner" \
      --tokens "$tokens" --activation-offset "$offset" --activation-corpus "$ACTIVATIONS" \
      --released-trainer-root "$RELEASED_CHECKOUT" --whole-owner-only --rounds 5 --replays 5 --cupti
  done
done
```

For separate FC1 and FC2 measurements, replace `--whole-owner-only` with `--time-forward-backward`.
