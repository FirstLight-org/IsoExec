# Released BF16 shared expert on one B200

Each row uses the official layer 3 shared weights and captured prompt activations. The stock control is the separate shared MLP actually attached to vLLM’s Glm5NextMoE. The IsoExec control binds its named weights to the declared BF16 projections. The standalone gate and up are evaluated independently. The graph of the complete MLP includes both projections, the clamped SwiGLU and the down projection.

| Rows | Operator | Physical GPU | IsoExec µs | Stock µs | Iso / stock | Stock relative L2 | Checked elements |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | Gate and up | 2 | 20.12 | 11.83 | 1.701× | 0.000106556 | 524,288 |
| 128 | Clamped SwiGLU | 2 | 5.43 | 5.44 | 0.999× | 0.00207527 | 262,144 |
| 128 | Down | 2 | 10.19 | 8.25 | 1.235× | 0 | 524,288 |
| 128 | Complete shared MLP | 2 | 28.04 | 18.00 | 1.558× | 0.0023303 | 524,288 |
| 1024 | Gate and up | 5 | 33.81 | 28.30 | 1.195× | 0.00010355 | 4,194,304 |
| 1024 | Clamped SwiGLU | 5 | 7.18 | 7.51 | 0.955× | 0.00235652 | 2,097,152 |
| 1024 | Down | 5 | 18.41 | 18.02 | 1.022× | 0 | 4,194,304 |
| 1024 | Complete shared MLP | 5 | 53.06 | 48.66 | 1.090× | 0.00254577 | 4,194,304 |
| 4096 | Gate and up | 3 | 94.42 | 89.49 | 1.055× | 0.000107442 | 16,777,216 |
| 4096 | Clamped SwiGLU | 3 | 14.30 | 15.29 | 0.935× | 0.00234065 | 8,388,608 |
| 4096 | Down | 3 | 49.70 | 49.62 | 1.002× | 0 | 16,777,216 |
| 4096 | Complete shared MLP | 3 | 151.14 | 146.53 | 1.031× | 0.00253736 | 16,777,216 |

Medians use nine clean same-process rounds, five graph replays per round, and the vLLM serving inference context. The checkpoint programs can have different floating-point schedules. Every candidate stage reproduced the declared IsoExec output bit for bit. The native relative L2 measures the independent stock output against that result.

In the complete single-device persistent MoE, IsoExec schedules the shared expert with routed experts and applies the shared addition last. Stock can execute its separate shared module concurrently with the routed expert kernels. Use the full-layer row to evaluate that overlap. [Raw per-round measurements](glm53-flash-bf16-shared-expert.jsonl) · [Full-layer measurements](glm53-flash-bf16-kernel-status.md)
