# Time the DeepSeek V4.1 Flash trainer's inter-node expert traffic

Every V4.1 trainer number so far comes from one host, where the expert-parallel exchange and the gradient reductions run over NVLink. On several nodes the same traffic crosses InfiniBand, and IsoExec's share of it could turn out much slower than native's. Run this preflight on the reserved nodes (three for the recipe's 3x8 declaration, four for 4x8) before the end-to-end run. It uses synthetic tensors at the trainer's shapes, needs no checkpoint and finishes in about a minute per layout. It times IsoExec's expert exchange and replicated-gradient reductions beside native Megatron's, projects each arm's communication per optimizer step and flags every item where IsoExec is more than 1.10 times native.

## What it times

The shapes come from the model config. All 40 backbone rows of V4.1 Flash are MoE rows with the learned sqrt-softplus router, 384 routed experts, top-6 routing, one shared expert, hidden size 5,120 and expert intermediate size 2,304. No row routes by hash. The two Engram rows hash n-grams into embedding tables, and their experts are routed like every other row. The DSpark rows are not built. The script reads the released `config.json` pinned in the repository, which is byte for byte the checkpoint's, and `--config` points it at another one.

Each TP rank homes its contiguous 1/TP share of a one-sequence microbatch, which is native's sequence-parallel chunk at TP above 1. It routes those rows with synthetic routing that both arms share. Every rank draws the same lognormal expert popularity (`--skew-sigma 0.5`), and each token takes a Gumbel top-6 over it, so the busiest owner rank receives about 1.4 times the mean. For a 512-token sequence and the 1,536-token maximum, the script times one MoE layer's forward and backward exchange on both arms.

- **IsoExec** runs the fixed-order exchange of `isoexec/ops/moe/deepseek_v41_sm100/ep.py` through `ep_fixed_order` unchanged. The forward plans the routes with a counts all-to-all, sends the BF16 rows and then each route's int32 owner-local expert id and FP32 route weight packed into one more all-to-all, and returns BF16 roots. The backward dispatches BF16 output gradients and returns BF16 input-gradient rows, the precision native's dispatcher carries them in, and FP32 route-weight gradients. The low-bit trainer's exchange is timed as well. Its forward sends only the routed slots, each a BF16 row with its int32 owner-local id, and runs the shared expert at home. Each owner keeps the rows it received for the backward, as native's dispatcher keeps its permuted tokens, so the straight-through backward sends only the BF16 expert-output gradients along the kept routes and returns BF16 input-gradient rows, and it computes the route-weight gradients at home.
- **Native** runs Megatron-Core's own `MoEAlltoAllTokenDispatcher`, SkyRL's default `alltoall` dispatcher, at ETP1 with identity experts. Autograd through the dispatcher gives its backward. The dispatcher uses Transformer Engine's fused permute, as the DeepSeek V4 bridge configures native, whenever the runtime provides it, and the receipt says which permute ran. If the dispatcher cannot be built, the script falls back to plain NCCL collectives with the dispatcher's splits and dtypes and says so in the receipt.

It also times the reductions of the replicated router and shared-expert gradients. Each IsoExec rank accumulates its FP32 partial of the router and shared-expert gradients over the step's microbatches, and the trainer's finalizer sums them once per step over the EP group in fixed rank order (`ep_step_sum`, one site per MoE layer, `ordered_sum`'s owner form of one all-to-all, FP32 adds at each column's owner and one all-gather). The script times that call itself on the 40 layers' FP32 gradients. Native Megatron all-reduces its per-rank shard of the same tensors over DP once per step, the whole router and a 1/TP share of the shared expert in FP32. From these timings the script projects each arm's communication per optimizer step. The projection counts 384 one-sequence microbatches per step (the recipe's 96 prompts with 4 samples each) split over the DP ranks, the forward and backward exchange of all 40 MoE layers, one old-logprob forward pass and the gradient reductions.

## Layouts

The layout is the run's declaration (`--deployment`, `isoexec/models/deepseek_v4_1_flash/deploy/*.json`). Both multi-node declarations train at TP4 with EP over every GPU, the trainer layout of the GLM-5.3 four-node runs, with native using sequence parallelism at TP4: TP4/DP6/EP24/ETP1 on three nodes (`node3x8_gsm8k_lowbit.json`, the default) and TP4/DP8/EP32/ETP1 on four (`node4x8_gsm8k_lowbit.json`). On the trainer an EP group may be any run of whole TP groups in Megatron's order, and each TP rank homes its contiguous 1/TP of the rows. `--tp` and `--ep` override the declaration to time another layout on the same ranks; `--tp 1` times the TP1 layout the declarations used before native SkyRL's V4.1 attention gained TP. The receipt records the declaration and the admission result for its layout. `--ep 8` and `--ep 16` time smaller EP groups of consecutive ranks; EP8 then stays inside one host and EP16 spans two.

This preflight answers a different question from the equal-split fix of the GLM-5.3 preflight (`b473f3db`, one equal split per rank for native's all-to-all). Here the native arm already sends the dispatcher's real splits of the shared synthetic routing, the same rows IsoExec's plan routes, so there is no equal split to correct.

## Run it on the reserved nodes

### 1. Set the node environment

Source the same environment file on every node. Use the IsoExec runtime that the trainer arm uses (for example the virtual environment of `make setup-dev`), whose `torch`, NCCL and `megatron.core` the script exercises. `CODE` is the IsoExec checkout that contains this document. The script always imports `isoexec` from its own checkout. Keep the GPUs idle and Ray stopped while it runs.

```bash
export CODE=/shared/project/v41-code/IsoExec RUNTIME=/local/isoexec-runtime
export PY="$RUNTIME/venv/bin/python" RUN_ROOT=/shared/results/v41-3x8-preflight-01
export HEAD_IP=10.0.0.10 NODE_RANK=0       # node 0's address; this node's rank (0-2)
# The site's NCCL and InfiniBand settings, identical on every node (for example NCCL_IB_HCA,
# NCCL_SOCKET_IFNAME, NCCL_IB_GID_INDEX). The receipt records every NCCL_* variable.
mkdir -p "$RUN_ROOT"
```

### 2. Time the declared layout, then TP1

Launch each command concurrently on every node, the first layout on every node before the second. Each launch takes about a minute. On four nodes use `NODES=4` and `node4x8_gsm8k_lowbit.json`.

```bash
cd "$CODE"
NODES=3 DEPLOYMENT="$CODE/isoexec/models/deepseek_v4_1_flash/deploy/node3x8_gsm8k_lowbit.json"
for TP in 4 1; do
  "$PY" -m torch.distributed.run --nnodes="$NODES" --nproc-per-node=8 --node-rank="$NODE_RANK" \
    --master-addr="$HEAD_IP" --master-port=$((29650 + TP)) scripts/v41_trainer_ep_preflight.py \
    --deployment "$DEPLOYMENT" --tp "$TP" --output "$RUN_ROOT/v41-ep-preflight-tp$TP.json" \
    2>&1 | tee "$RUN_ROOT/v41-ep-preflight-tp$TP.node$NODE_RANK.log"
done
```

The byte counts follow from the shapes and the seeded routing, so they are the same on every cluster, and a CPU computation of the same routing reproduces the receipts' counts exactly. At TP4/EP32 (the 4×8 declaration) node 0 should print one exchange line per sequence length with these totals per MoE layer; the 3×8 receipts carry their own counts. The times, rates and verdict belong to the fabric.

| Layout, tokens | IsoExec forward + backward | IsoExec low-bit | Native forward + backward | Busiest owner rank |
| --- | ---: | ---: | ---: | ---: |
| TP4/EP32, 512 | 17.3 + 17.3 MiB | 17.3 + 17.3 MiB | 17.4 + 17.3 MiB | 1,076 rows |
| TP4/EP32, 1,536 | 51.6 + 51.6 MiB | 51.6 + 51.6 MiB | 51.7 + 51.6 MiB | 3,149 rows |
| TP1/EP32, 512 | 68.5 + 68.5 MiB | 68.5 + 68.5 MiB | 68.6 + 68.5 MiB | 4,207 rows |
| TP1/EP32, 1,536 | 206.4 + 206.4 MiB | 206.4 + 206.4 MiB | 206.5 + 206.4 MiB | 12,721 rows |

A byte is counted when the busiest rank sends it to another rank, and about 78% of these bytes cross hosts at EP32. IsoExec's per-step EP sum sends 10.67 GiB per rank per step at EP24 and 10.78 GiB at EP32 (40 sites, 1.49 billion FP32 elements), at every TP. Native's per-step all-reduce sends 2.69 GiB per rank at TP4/DP6, 2.82 GiB at TP4/DP8, and as much as IsoExec's sum at TP1. At TP4 native sums a quarter of the shared expert, because its shared expert is TP-sharded, while each IsoExec rank holds a whole partial of it.

### 3. Send back

Send the two receipts `v41-ep-preflight-tp4.json` and `v41-ep-preflight-tp1.json` and node 0's two logs from `$RUN_ROOT`. Each receipt already holds the hostnames, GPU UUIDs, NCCL version and `NCCL_*` environment of every rank. If a launch hangs or ends with `FABRIC`, rerun it with `NCCL_DEBUG=INFO` exported on every node and send every node's log as well.

## Acceptance

Flag every item where IsoExec takes more than 1.10 times native. The receipt lists the flagged items in `verdict.flags`, and `items` holds every compared item with both medians and their ratio. The items are the forward, backward and full exchange of one MoE layer at each sequence length, the time the forward and the backward spend inside their collectives (`_a2a` items), the low-bit forward and backward beside native's BF16 forward and backward, the replicated-gradient reductions per step and the projected communication per step. The `_a2a` items compare the two arms' communication without their local permutation and indexing work, which matters most when native's permute runs unfused. IsoExec's backward is almost all collectives, while native's runs its permutation between its collectives, so the backward `_a2a` item can exceed 1.10 while the whole backward ties. Read it beside the whole backward. The verdict is `OK` when nothing is flagged and `REVIEW` otherwise. In both cases continue to the end-to-end run and keep the receipts, since the flagged items bound how much of a training-time gap the fabric can explain. `FABRIC` exits with 1. On more than one host it means the native exchange at 1,536 tokens moved less than 8 GB/s per GPU, so NCCL is not using the inter-node fabric as configured. Correct the site's NCCL and InfiniBand settings on every node and repeat the preflight before starting Ray.

## Reading the receipt

Every timing in `exchange` and `replicated_grads` is the median and 90th percentile over ten iterations of the slowest rank's CUDA-event time after a barrier. `a2a_median_ms` is the part spent inside the all-to-all and all-gather calls, and the rest is each arm's local permutation and indexing work. Each exchange pass also records the busiest rank's bytes to other ranks and to other hosts. `pairs` counts the directed rank pairs inside the EP, DP, TP and EDP groups and how many of them join two hosts. At EP24 on three hosts the EP group has 552 directed pairs, 384 of them between hosts (EP32 on four: 992 and 768). `routing` gives the home, routed and owner rows and the expert and owner-rank imbalance for each sequence length. `projection_s` gives each arm's per-step seconds of exchange, old-logprob forward and gradient reduction. `isoexec_admission` says whether the V4.1 definition at the receipt's `git_commit` admits the layout, and `native_impl` names the native implementation that ran.

## Single-host check

On December 3, 2026, at revision `b6e77938`, the script ran end to end on one host with four B200s at TP4/EP4, TP1/EP4, TP2/EP4 and TP1/EP2, the last with two expert data-parallel groups. It also ran on two B200s at TP1/EP2 and TP2/EP2, and at TP1/EP2 with the NCCL form of the native arm. Megatron's dispatcher ran with Transformer Engine's fused permute. Each launch took 11 to 37 seconds and wrote its receipt with `"single_host": true`. Every byte count matched the CPU computation of the same routing. At that revision the definition refused TP2/EP4 with `EP_GROUP`, and IsoExec summed the router and shared-expert gradients on every MoE layer of every microbatch. One sum took 16.4 ms at EP4, which over 40 MoE layers and 128 microbatches projected to 84 seconds per step, while native's DP4 all-reduce took 17.7 ms once per step. The projected step ratio of IsoExec to native ranged from 1.55 to 7.15.

At revision `a132ac1a`, which times the per-step EP sum, the BF16 dX and the low-bit backward as the trainer runs them, the same four layouts ran again on four B200s. The definition admits all four. The per-step sum took 53 ms once per step at every EP4 layout, and 63 ms plus a 29 ms expert data-parallel sum at TP1/EP2, while native's data-parallel all-reduce took 16 to 35 ms, and nothing at TP4/EP4, where native has one DP replica. IsoExec's backward exchange now moves the same bytes as native's in the same time, 2.43 against 2.47 ms at TP4/EP4 with 512 tokens. The projected step ratio fell to 1.30 to 1.38 for the BF16 recipe and 1.66 to 1.78 for the low-bit recipe, whose straight-through backward dispatches the input rows again and takes about 7.5 ms against native's 2.5 ms. The verdicts stay `REVIEW` because of the forward exchange, the low-bit backward and the per-step sum against native's smaller or absent all-reduce. Other jobs shared the host during both sets of runs and absolute times rose in both arms between them, so the ratios are the comparison to read. NVLink timings say nothing about the inter-node fabric, which only the four-node receipts measure.

At revision `49e7b127` the forward counts the routes per peer without a host sync and sends the rows in one all-to-all and each route's owner-local id and weight packed into one more, and each owner of the low-bit trainer keeps the rows it received for the straight-through backward. On December 3 the four layouts ran on four B200s, each right after a run of `a132ac1a` on the same cards, and every byte count matched the CPU computation of the same routing. Other jobs shared the host, and partway through the runs every collective slowed on both arms from 0.1 to 0.3 ms to about 1.2 ms, so each receipt's ratios are the comparison to read. At TP1/EP2 with 1,536 tokens, where both revisions ran in the slower state, IsoExec's forward exchange fell from 7.57 to 5.22 ms against native's 5.35 ms, and the low-bit backward fell from 7.78 to 2.99 ms against native's 2.94 ms. The projected step ratio fell from 1.31 to 0.96 for the BF16 recipe and from 1.67 to 0.98 for the low-bit recipe. At TP1/EP4 every exchange item lies between 0.92 and 1.01 times native, and the projected step between 0.96 and 0.99 times. At TP4/EP4 and TP2/EP4 the collectives ran fast while native's dispatcher spent about 0.7 to 1 ms of each pass outside its collectives, and every IsoExec exchange item stays below 0.85 times native. The low-bit backward there fell from 0.73 to 1.41 ms to 0.22 to 0.41 ms. The per-step sum, which this revision leaves as it was, stays flagged, and so does the backward `_a2a` item at TP1 in the slower state, at 1.19 to 1.26. There IsoExec's backward spent all but 0.1 ms inside its collectives, native's spent 0.56 to 0.83 ms on its permutation between them, and the whole backward took 0.92 to 0.97 times native's.
