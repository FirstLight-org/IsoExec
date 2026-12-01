# Wide-owner BF16 training input gradients

These single-device owner comparisons exercise published layer 3 weights under synthetic even or skewed receives. Each arm runs a fresh complete forward and backward with the same sorted rows, BF16 parameters and two independently seeded dense and sparse signed cotangents. The stock control is Megatron TEGroupedMLP. Every candidate matched the declared output, input gradient and named expert gradients, including empty expert ranges. Each reported median covers five clean same-process rounds of three calls.

The frozen control uses the released grouped trainer code. The first candidate reuses the forward route-tile array and retains named weight addresses on the correct device stream. The second divides a wide owner’s named BF16 weights into contiguous descriptor batches and launches the existing ordered TMA dX kernel on each disjoint range of output rows. The hardware K reduction and the gate/up gradient sum retain their original order.

| Implementation | Owner rows | Routed experts | Layout | Declaration | GPU | Candidate µs | Frozen µs | Stock µs | Candidate / stock | Paired stock range | dX GPU µs, candidate / frozen |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Batched weight descriptors | 2309 | 16 | skew | 83 | 2 | 2887.26 | 3175.82 | 3015.43 | 0.957× | 0.929–1.014 | 492.5 / 769.3 |
| Batched weight descriptors | 3589 | 16 | uniform | 97 | 2 | 3241.57 | 3582.16 | 2960.72 | 1.095× | 1.068–1.219 | 326.2 / 694.6 |
| Batched weight descriptors | 4097 | 18 | uniform | 271 | 5 | 3315.44 | 3742.09 | 3611.56 | 0.918× | 0.886–1.098 | 382.0 / 845.6 |
| Batched weight descriptors | 4351 | 24 | uniform | 223 | 2 | 3863.13 | 4262.88 | 3975.41 | 0.972× | 0.970–1.000 | 408.0 / 864.4 |
| Resident route indices | 2309 | 16 | skew | 83 | 5 | 3134.16 | 3293.50 | 3132.32 | 1.001× | 0.929–1.050 | 774.1 / 763.4 |
| Resident route indices | 3589 | 16 | uniform | 97 | 5 | 3472.57 | 3595.89 | 2834.48 | 1.225× | 1.208–1.273 | 688.3 / 698.4 |
| Resident route indices | 4097 | 18 | uniform | 271 | 5 | 3600.99 | 3655.41 | 2953.84 | 1.219× | 1.164–1.226 | 843.7 / 842.0 |
| Resident route indices | 4351 | 24 | uniform | 223 | 5 | 3942.00 | 4105.23 | 3841.68 | 1.026× | 1.017–1.207 | 865.9 / 866.9 |

CUPTI records dX GPU time in a separate untimed trace. The earlier 4,097-row, 18-expert baseline remains at 1.177× in its original campaign. It is preserved together with same-run controls for all subsequent trials. Communication, the optimizer, the independent shared expert and the SkyRL loss execute outside this benchmark. [Original owner controls](glm53-flash-bf16-actor-owner-layout.md) · [Raw paired results](glm53-flash-bf16-wide-owner.jsonl)
