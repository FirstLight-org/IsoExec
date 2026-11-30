"""Check expert parallelism of the GLM FP8 MoE over NCCL against EP = 1, bit for bit, at any group size.

    one node:   torchrun --standalone --nproc-per-node=8 examples/check_glm53_fp8_ep.py CHECKPOINT OUT
    N nodes:    on every node, with the same rendezvous endpoint,
                torchrun --nnodes=N --nproc-per-node=G --rdzv-backend=c10d --rdzv-endpoint=<host0>:29400 \
                    examples/check_glm53_fp8_ep.py CHECKPOINT OUT --tokens 64,512
                NCCL over InfiniBand: NCCL_IB_HCA=<mlx5 devices>, NCCL_SOCKET_IFNAME=<bootstrap interface>,
                NCCL_IB_GID_INDEX as the fabric requires; NCCL_DEBUG=INFO shows "NET/IB" when the fabric is used.
                ISOEXEC_PREBUILT_DIR=<cache> ISOEXEC_PREBUILT_ONLY=1 so that nothing compiles (examples/prebuild_glm53_fp8.py).

CHECKPOINT: the released GLM-5.3-Flash FP8 checkpoint directory (layer 3's MoE is read). OUT: the JSON report.
The transport is ep_fixed_order.DistComm (NCCL all_to_all_single); nothing maps a peer's memory, so a group that
spans hosts runs the same code. The report's "hosts" lists the (hostname, boot id) of every rank.

Every rank holds its own token rows and the experts its placement gives it; rank 0 also loads every expert and runs
EP = 1 on the concatenated batch. Per --tokens value T, every comparison on raw words:

  forward        ep.ep_moe_forward with exact routes, uneven token counts (rank 1 holds no token, the last rank
                 T + T / 2 rows), under the contiguous placement (uneven ownership when the group size does not
                 divide the 288 experts) and under a scrambled placement, against EP = 1;
  --classes      the size-class exchange (ep.ep_moe_forward_classes, T rows on every rank) against EP = 1;
  --static       the forward again on capacity-padded routes (ep_fixed_order static_routes, T rows on every rank);
  training hook  ep.ep_moe_train with the uneven token counts and the contiguous placement against one rank holding
                 every expert: forward words, dx words, the weight gradients of every owned routed expert; the
                 router gradient (summed over the group in rank order) equal on all ranks and within 1e-2 of EP = 1.

A mismatch stops the run on rank 0 with the first differing position.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

from safetensors import safe_open
import torch
import torch.distributed as dist

from isoexec.ops.collectives import node_local
from isoexec.ops.moe import ep_fixed_order as epf
from isoexec.ops.moe.glm_checkpoint_sm100 import ep
from isoexec.ops.moe.glm_checkpoint_sm100 import ue8m0 as moe

E, TOP_K = 288, 8


def same(got, want, what):
    if got.shape != want.shape or got.dtype != torch.bfloat16 or want.dtype != torch.bfloat16:
        raise AssertionError(f"{what}: shape or dtype differs")
    bad = (got.view(torch.int16) != want.view(torch.int16)).nonzero()
    if len(bad):
        i = tuple(bad[0].tolist())
        raise AssertionError(f"{what}: {len(bad)}/{got.numel()} BF16 words differ, first at {i}")
    if not torch.isfinite(got).all() or not torch.count_nonzero(got):
        raise AssertionError(f"{what}: nonfinite or all-zero output")
    return got.numel()


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def token_counts(size, tokens, uneven):
    counts = [tokens] * size
    if uneven and size > 1:
        counts[1] = 0
        if size > 2:
            counts[-1] = tokens + tokens // 2
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tokens", default="64,512", help="token rows per rank, one check per value")
    parser.add_argument("--classes", action="store_true", help="also check the size-class exchange")
    parser.add_argument("--static", action="store_true", help="also check capacity-padded routes")
    parser.add_argument("--no-train", action="store_true", help="skip the training hook")
    args = parser.parse_args()
    plan = SimpleNamespace(top_k=TOP_K, experts=E)
    mapping = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.language_model.layers.3.mlp."

    def load(name):
        with safe_open(args.checkpoint / mapping[prefix + name], framework="pt") as f:
            return f.get_tensor(prefix + name).cuda()

    @lru_cache(maxsize=None)
    def expert(eid):
        pre = "shared_experts." if eid == E else f"experts.{eid}."
        return tuple((load(pre + q + ".weight"), load(pre + q + ".weight_scale_inv")) for q in ("gate_proj", "up_proj", "down_proj"))

    def rows_of(rank, count, width):
        seed = torch.Generator().manual_seed(1000 * count + rank)
        return torch.randn(count, width, dtype=torch.bfloat16, generator=seed).cuda()

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", int(os.environ["LOCAL_RANK"])))
    try:
        me, size = dist.get_rank(), dist.get_world_size()
        hosts = node_local.group_hosts(dist.group.WORLD)
        router, bias = load("gate.weight"), load("gate.e_score_correction_bias")
        width = router.shape[1]
        placements = {"contiguous": ep.contiguous_map(E, size), "scrambled": epf.ExpertMap.permuted(E, size, seed=5)}
        every = moe.PackedExperts.pack(expert, range(E + 1)) if me == 0 else None
        results = []

        def gather(value):
            parts = [None] * size
            dist.all_gather_object(parts, value)
            return parts

        for tokens in [int(t) for t in args.tokens.split(",")]:
            row = {"ep": size, "transport": "NCCL all_to_all_single (ep_fixed_order.DistComm)", "hosts": sorted(set(hosts)),
                   "spans_hosts": len(set(hosts)) > 1, "tokens_per_rank": tokens}
            uneven, even = token_counts(size, tokens, True), token_counts(size, tokens, False)
            row["uneven_token_counts"] = uneven
            want = {}
            if me == 0:
                for label, counts in (("uneven", uneven), ("even", even)):
                    x = torch.cat([rows_of(r, counts[r], width) for r in range(size)])
                    want[label] = moe.moe(x, router, bias, every, plan)

            # ---- forward, exact routes, uneven token counts, both placements ----
            for label, emap in placements.items():
                local = moe.PackedExperts.pack(expert, emap.local_experts(me))
                y = ep.ep_moe_forward(rows_of(me, uneven[me], width), router, bias, local, plan, emap=emap,
                                      comm=epf.DistComm(dist.group.WORLD))
                parts = gather(y.cpu())
                owned = gather(len(emap.local_experts(me)) - 1)
                if me == 0:
                    row[f"forward_{label}_vs_ep1"] = same(torch.cat(parts).cuda(), want["uneven"], f"EP={size} {label} vs EP=1")
                    row[f"routed_experts_per_rank_min_max_{label}"] = [min(owned), max(owned)]
                del local

            emap = placements["contiguous"]
            ids_local = emap.local_experts(me)
            local = moe.PackedExperts.pack(expert, ids_local)
            # ---- forward, fixed-shape exchanges (the same token count on every rank) ----
            if args.classes:
                y, capacity, largest = ep.ep_moe_forward_classes(rows_of(me, tokens, width), router, bias, local, plan,
                                                                 emap=emap, comm=epf.DistComm(dist.group.WORLD))
                parts = gather((y.cpu(), capacity))
                if me == 0:
                    row["forward_size_classes_vs_ep1"] = same(torch.cat([p[0] for p in parts]).cuda(), want["even"],
                                                              f"EP={size} size classes vs EP=1")
                    row["size_class_capacity"] = parts[0][1]
                    row["size_class_same_capacity_on_every_rank"] = len({p[1] for p in parts}) == 1
                    if not row["size_class_same_capacity_on_every_rank"]:
                        raise AssertionError("ranks chose different capacities")
            if args.static:
                y = ep.ep_moe_forward(rows_of(me, tokens, width), router, bias, local, plan, emap=emap,
                                      comm=epf.DistComm(dist.group.WORLD, static_routes=True))
                parts = gather(y.cpu())
                if me == 0:
                    row["forward_static_routes_vs_ep1"] = same(torch.cat(parts).cuda(), want["even"],
                                                               f"EP={size} static routes vs EP=1")

            # ---- training hook, uneven token counts: masters = the forward's dequantized operands ----
            if not args.no_train:
                total = sum(uneven)
                start = sum(uneven[:me])
                dout = torch.randn(total, width, generator=torch.Generator().manual_seed(77)).cuda()
                gate_up, down = (w.clone().requires_grad_() for w in local.dequantized())
                xs = rows_of(me, uneven[me], width).float().requires_grad_()
                rw = router.float().requires_grad_()
                ys = ep.ep_moe_train(xs.bfloat16(), rw.bfloat16(), bias, gate_up, down, local, plan, emap=emap,
                                     comm=epf.DistComm(dist.group.WORLD))
                (ys.float() * dout[start:start + uneven[me]]).sum().backward()
                train = gather((ys.detach().cpu(), xs.grad.cpu(), rw.grad.cpu(), ids_local,
                                [digest(gate_up.grad[i]) for i in range(len(ids_local) - 1)],
                                [digest(down.grad[i]) for i in range(len(ids_local) - 1)]))
                del gate_up, down
                if me == 0:
                    gate_up, down = (w.clone().requires_grad_() for w in every.dequantized())
                    x1 = torch.cat([rows_of(r, uneven[r], width) for r in range(size)]).float().requires_grad_()
                    rw1 = router.float().requires_grad_()
                    yt = ep.ep_moe_train(x1.bfloat16(), rw1.bfloat16(), bias, gate_up, down, every, plan)
                    row["train_forward_ep1_vs_forward_ep1"] = same(yt.detach(), want["uneven"], "training forward vs forward (EP=1)")
                    (yt.float() * dout).sum().backward()
                    row["train_forward_vs_ep1"] = same(torch.cat([p[0] for p in train]).cuda(), want["uneven"],
                                                       f"EP={size} training forward vs EP=1")
                    dx = torch.cat([p[1] for p in train]).cuda()
                    if not torch.equal(dx.view(torch.int32), x1.grad.view(torch.int32)):
                        raise AssertionError(f"EP={size} dx differs from one rank")
                    row["train_dx_vs_ep1_fp32_words"] = dx.numel()
                    owned = 0
                    for _, _, _, ids, gate_up_digests, down_digests in train:
                        for i, e in enumerate(ids[:-1]):
                            if gate_up_digests[i] != digest(gate_up.grad[e]) or down_digests[i] != digest(down.grad[e]):
                                raise AssertionError(f"EP={size} weight gradient of expert {e} differs from one rank")
                            owned += 1
                    row["train_owned_expert_weight_grads_equal_ep1"] = owned
                    error = float((train[0][2].cuda().double() - rw1.grad.double()).norm() / rw1.grad.double().norm())
                    row["train_router_grad_rel_vs_ep1"] = error
                    row["train_router_grad_equal_on_all_ranks"] = all(torch.equal(p[2], train[0][2]) for p in train)
                    if not row["train_router_grad_equal_on_all_ranks"]:
                        raise AssertionError("router gradients differ across ranks")
                    if not math.isfinite(error) or error > 1e-2:
                        raise AssertionError("router gradient differs")
                    del gate_up, down
            del local
            if me == 0:
                results.append(row)
                print(json.dumps(row), flush=True)
        dist.barrier()
        if me == 0:
            args.out.write_text(json.dumps(results, indent=1) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
