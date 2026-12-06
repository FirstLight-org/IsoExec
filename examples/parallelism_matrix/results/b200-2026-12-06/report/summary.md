# Parallelism sweep on B200 (FirstLight IsoExec)

Reference: `vllm-enabled-base` (1 GPU). Every comparison covers all 575 response positions x 248,320 vocabulary entries, FP32, compared by raw bits.

| Runtime | Configs | Bitwise identical | Mismatched positions (total) |
|---|---:|---:|---:|
| vLLM inference | 27 | 27 | 0 |
| Megatron trainer (scoring the reference tokens) | 16 | 16 | 0 |
| Megatron CP4 evaluation (zigzag cp=4 admission) | 3 | 3 | 0 |

## IsoExec off (control, 1 GPU): stock vLLM vs stock Megatron on the same tokens

558/558 positions mismatched; 136,657,754 of 138,562,560 values differ; max abs diff 11.5, mean abs diff 0.249.

## vLLM inference (each vs the 1-GPU vLLM reference)

| # | Case | GPUs | Layout | Positions | Bit-mismatched values | Mismatched positions | Max abs diff | Result |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 1 | `vllm-enabled-base` | 1 | base (1 GPU) | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 2 | `vllm-enabled-tp2` | 2 | TP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 3 | `vllm-enabled-tp2-ep2` | 2 | TP2+EP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 4 | `vllm-enabled-ep2-dp2` | 2 | EP2+DP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 5 | `vllm-enabled-pp2` | 2 | PP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 6 | `vllm-enabled-dp2` | 2 | DP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 7 | `vllm-enabled-tp4` | 4 | TP4 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 8 | `vllm-enabled-tp4-ep4` | 4 | TP4+EP4 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 9 | `vllm-enabled-ep4-dp4` | 4 | EP4+DP4 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 10 | `vllm-enabled-tp2-ep4-dp2` | 4 | TP2+EP4+DP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 11 | `vllm-enabled-pp4` | 4 | PP4 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 12 | `vllm-enabled-tp2-pp2` | 4 | TP2+PP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 13 | `vllm-enabled-tp2-ep2-pp2` | 4 | TP2+EP2+PP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 14 | `vllm-enabled-ep2-dp2-pp2` | 4 | EP2+DP2+PP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 15 | `vllm-enabled-dp4` | 4 | DP4 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 16 | `vllm-enabled-tp8` | 8 | TP8 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 17 | `vllm-enabled-tp8-ep8` | 8 | TP8+EP8 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 18 | `vllm-enabled-ep8-dp8` | 8 | EP8+DP8 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 19 | `vllm-enabled-tp2-ep8-dp4` | 8 | TP2+EP8+DP4 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 20 | `vllm-enabled-tp4-ep8-dp2` | 8 | TP4+EP8+DP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 21 | `vllm-enabled-pp8` | 8 | PP8 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 22 | `vllm-enabled-tp2-pp4` | 8 | TP2+PP4 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 23 | `vllm-enabled-tp4-pp2` | 8 | TP4+PP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 24 | `vllm-enabled-tp4-ep4-pp2` | 8 | TP4+EP4+PP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 25 | `vllm-enabled-tp2-ep2-pp4` | 8 | TP2+EP2+PP4 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 26 | `vllm-enabled-tp2-ep4-dp2-pp2` | 8 | TP2+EP4+DP2+PP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 27 | `vllm-enabled-dp8` | 8 | DP8 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |

## Megatron trainer (full-vocabulary scoring of the reference tokens vs the reference vLLM rows)

| # | Case | GPUs | Layout | Positions | Bit-mismatched values | Mismatched positions | Max abs diff | Result |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 1 | `megatron-enabled-base` | 1 | base (1 GPU) | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 2 | `megatron-enabled-tp2-sp` | 2 | TP2+SP | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 3 | `megatron-enabled-ep2` | 2 | EP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 4 | `megatron-enabled-cp2` | 2 | CP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 5 | `megatron-enabled-ep2-cp2` | 2 | EP2+CP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 6 | `megatron-enabled-tp4-sp` | 4 | TP4+SP | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 7 | `megatron-enabled-ep4` | 4 | EP4 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 8 | `megatron-enabled-tp2-sp-cp2` | 4 | TP2+SP+CP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 9 | `megatron-enabled-tp2-sp-ep2-cp2` | 4 | TP2+SP+EP2+CP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 10 | `megatron-enabled-ep4-cp2` | 4 | EP4+CP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 11 | `megatron-enabled-tp2-sp-ep4` | 4 | TP2+SP+EP4 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 12 | `megatron-enabled-tp8-sp` | 8 | TP8+SP | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 13 | `megatron-enabled-ep8` | 8 | EP8 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 14 | `megatron-enabled-tp2-sp-ep8` | 8 | TP2+SP+EP8 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 15 | `megatron-enabled-tp4-sp-ep8` | 8 | TP4+SP+EP8 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 16 | `megatron-enabled-tp4-sp-cp2` | 8 | TP4+SP+CP2 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |

## Megatron CP4 evaluation

| # | Case | GPUs | Layout | Positions | Bit-mismatched values | Mismatched positions | Max abs diff | Result |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 1 | `megatron-enabled-cp4` | 4 | CP4 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 2 | `megatron-enabled-ep2-cp4` | 4 | EP2+CP4 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |
| 3 | `megatron-enabled-ep4-cp4` | 4 | EP4+CP4 | 575 | 0 | 0 | 0 | PASS (bitwise identical) |

Tensors: 27,380,774,912 bytes of FP32 rows (see manifest.json).
