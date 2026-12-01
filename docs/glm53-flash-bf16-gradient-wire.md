# GLM-5.3-Flash BF16 trainer gradient transport

The TP4/DP8/EP32/ETP1 recipe assigns all four hosts to each trainer expert group. Both directions of IsoExec's expert activation backward carry an FP32 vector for every routed slot. The stock Megatron dispatcher sends two BF16 vectors and one FP32 score gradient for the same slot. These widths come from actual all-to-all calls in a one-host Gloo experiment. The byte counts below apply to logical payloads. Physical inter-node traffic depends on which expert owns each slot and the collective implementation.

| Trainer step | IsoExec | Native Megatron |
| --- | --- | --- |
| Dispatch to expert | BF16 token row, int64 owner-local expert ID, int64 peer counts | BF16 token row and separate FP32 router score. Native prepares split metadata before dispatch. |
| Return to token home | One FP32 unweighted result vector per slot. Home multiplies by the FP32 scores, combines the top-eight results in the policy order, adds the shared expert and casts to BF16. | BF16 weighted expert output per slot. The owner applies the score. |
| Backward from home to expert | FP32 weighted slot output gradient. Each slot has a distinct route and score. | BF16 gradient of the weighted expert output. |
| Backward from expert to home | One FP32 input-gradient row per slot. Each gradient of a BF16 input has already been rounded by its local projection backward. Home folds the per-slot rows in order, adds the shared-expert and router derivatives, then casts to BF16. | BF16 token-input gradient and a separate scalar FP32 score gradient. |
| Router and shared-expert weight gradient | Router dW stays FP32 through the ordered EP sum. The three local BF16 shared projection gradients widen to FP32 for their ordered sums. All four gradients are cast to the registered BF16 parameter type after their respective folds. | Ordinary Megatron parameter buckets use the data-parallel gradient dtype. Router and shared-expert placement follows the native model. |
| Routed expert weight gradient | The owner receives the assigned rows from all token homes. Its local BF16 weight gradient enters the optimizer's FP32 main-gradient buffer. ETP1 and expert-DP1 mean there is no second cross-host reduction for that gradient. | ETP1 and expert-DP1 likewise give each routed expert one holder. |

At H4096 and top-8, the two IsoExec EP activation-backward passes each carry 128 KiB per token before removing local sends. Native's two BF16 vectors and scalar score gradient total 128 KiB plus 32 bytes per token. IsoExec's two directions together total 256 KiB. These counts exclude collective envelopes, route metadata and replicated parameter gradients.

## Other cross-host optimizer operations

* Both trainers configure Megatron `grad_reduce_in_fp32=True`. Its `group_params_for_buffers` selects FP32 gradient buckets and the distributed optimizer issues a reduce-scatter for the ordinary DP8 tensors. The stock DP8 rank layout spans four hosts. Parameter all-gather uses each bucket's parameter dtype, including native FP32 islands. Training-to-rollout refresh uses a separate path.
* In IsoExec the shared-expert and router parameters have `allreduce=False` and use the expert-DP group, which is a singleton here. This prevents Megatron from applying a second DP8 sum after the explicit FP32 EP fold. Only the canonical EP replica contributes to global gradient norm and zero-count statistics. Every replica still applies the optimizer update.
* Pinned Megatron `get_grad_norm_fp32` combines the clip statistic as an FP32 scalar with distributed SUM. Counting each parameter once addresses gradient multiplicity. The floating-point reduction order of this stock optimizer collective still depends on the backend and rank placement.
* With the recipe's conventional contiguous rank layout a trainer TP4 group fits within a host. Each TP8 rollout engine fits on its own host. The live Ray worker observation and four-host EP echo establish actual process-group membership for each run. [Rank placement and launch](glm53-flash-bf16-four-node.md)

## Reproduce the measured payload types

The probe runs IsoExec's production BF16 MoE home/owner autograd and transport over real Gloo process groups. A CPU reference router and BF16 linear replace the CUDA compute. Width 16 and top-2 keep the raw per-rank trace small. Every fourth IsoExec rank has zero home rows. Both directions run even on those ranks. The source asserts receipt of a BF16 gradient for each trainable parameter, exactly four ordered sums per rank, and the types and order of every collective.

The native arm calls pinned Megatron `MoEAlltoAllTokenDispatcher.token_dispatch`, `token_combine`, and the actual `_AllToAll.backward` with equal EP splits on Gloo. A BF16 identity expert applies the FP32 scores on its owner. The probe checks the unpermuted result, token gradients and score gradients against independent expressions. This covers native transport and its adjoint. Expert GEMM accuracy and unequal-split native NCCL timings require separate measurements. [32-rank raw trace](glm53-flash-bf16-gradient-wire-ep32.json)

```bash
PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$RUNTIME/venv/bin/python" scripts/check_glm_flash_bf16_ep_wire.py \
  --world-size 32 --include-megatron --output "$RUN_ROOT/gradient-wire-ep32.json"
```

For production transport performance, run the four-host NCCL recipe and capture the actual rank-to-host map. [Communications benchmark and existing hardware receipts](glm53-flash-bf16-communications.md)
