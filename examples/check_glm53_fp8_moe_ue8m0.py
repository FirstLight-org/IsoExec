"""Check the GLM FP8 MoE (reducer mxchain32.e4m3_e4m3.ue8m0) on the released layer-4 weights with the real router.

torchrun --standalone --nproc-per-node=4 examples/check_glm53_fp8_moe_ue8m0.py CHECKPOINT EPILOGUES OUT

EPILOGUES: a JSON object {"glm_fp8_expert_combine": {"shape": {"E": 288, "TOPK": 8}}} (examples/glm53_fp8_inputs.py
writes it from the checkpoint's config.json); the check is written for this expert-combine shape and refuses any other.

Inputs: 160 random BF16 rows and one row aimed at every expert (the minimum-norm row whose router logits are +6 at
that expert and -6 elsewhere, plus noise); the run fails unless every one of the 288 routed experts is selected at least once.

Bit for bit on BF16 words (EP = 1 is ``ue8m0.moe`` on one card with every expert):
  EP = 1 against the independently structured reference (plain projection kernel per expert, unfused activation and
  quantizer; the plain kernel is checked against the tensor-core-free reference by check_glm53_fp8_ue8m0.py);
  expert projections scheduled with 1, 4 and 8 segments, each against the reference with the same schedule;
  batch composition (64 rows alone, inside the full batch, single rows, the other rows replaced); token tiles;
  CUDA graph replay against eager for two different batches;
  EP over NCCL (ep_fixed_order.DistComm, all_to_all_single, no symmetric memory) on distinct GPUs: EP = 2 and 4,
  contiguous and scrambled ownership, uneven token counts with an empty rank, against EP = 1 of the concatenated batch;
  EP = 3, 8, 16, 32, 64 with logical ranks multiplexed on one GPU (ep_fixed_order.run_sim: the same per-rank code and
  the same exchange contract, threads instead of NCCL), uneven ownership (288 experts over 64 ranks), empty ranks.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from safetensors import safe_open
import torch
import torch.distributed as dist

from isoexec.ops.collectives import node_local
from isoexec.ops.moe import ep_fixed_order as epf
from isoexec.ops.moe.glm_checkpoint_sm100 import ep
from isoexec.ops.moe.glm_checkpoint_sm100 import ue8m0 as moe
from isoexec.ops.moe.router_sm100.ops import GROUPED, route_fused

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


_T0 = time.time()


def note(rank, what):
    if rank == 0:
        print(f"[{time.time() - _T0:6.1f}s] {what}", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("epilogues", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    # Without torchrun (one process, one GPU): everything except the NCCL part, which needs distinct cards
    distributed = "LOCAL_RANK" in os.environ
    rank = int(os.environ.get("LOCAL_RANK", 0))
    if distributed:
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        world = dist.get_world_size() if distributed else 1
        if distributed and world not in (3, 4):
            raise ValueError("expected three or four local B200 ranks")
        fold = json.loads(args.epilogues.read_text())["glm_fp8_expert_combine"]["shape"]
        if (fold["E"], fold["TOPK"]) != (E, TOP_K):
            raise ValueError("expert combine shape differs")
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
        router, bias = load("gate.weight"), load("gate.e_score_correction_bias")
        width = router.shape[1]
        rng = torch.Generator().manual_seed(251)
        random_rows = torch.randn(160, width, dtype=torch.bfloat16, generator=rng).cuda()
        noise = torch.randn(E, width, generator=rng).cuda()
        # Row e solves router @ row = +6 at expert e and -6 at every other expert (minimum norm), plus unit noise
        r64 = router.double()
        target = torch.full((E, E), -6.0, dtype=torch.float64, device="cuda").fill_diagonal_(6.0)
        aimed = (torch.linalg.solve(r64 @ r64.T, target).T @ r64).float()
        aimed = (aimed + noise * aimed.abs().mean() * 0.05).bfloat16()
        x = torch.cat([random_rows[:64], aimed, random_rows[64:]]).contiguous()          # rows 0..63: the probe rows
        tokens = x.shape[0]
        others = torch.randn(tokens, width, dtype=torch.bfloat16, generator=rng).cuda()
        report = {"nccl_world_size": world, "tokens": tokens, "experts": E, "top_k": TOP_K, "shared_experts": 1, "host": node_local.host_identity()}

        # ---- EP over NCCL on distinct GPUs (collective part first; outputs gathered to rank 0) ----------------------
        note(rank, "inputs ready")
        cuts = [0, 100, 100, 301, tokens] if world == 4 else [0, 100, 100, tokens]      # rank 1 holds no token
        hosts = node_local.group_hosts(dist.group.WORLD) if distributed else [node_local.host_identity()]
        nccl = {}
        report["nccl_ep_on_distinct_gpus"] = "run" if distributed else "NOT RUN (single-GPU invocation)"
        for label, emap in () if not distributed else (("epN_contiguous", ep.contiguous_map(E, world)), ("epN_scrambled", epf.ExpertMap.permuted(E, world, seed=5))):
            local = moe.PackedExperts.pack(expert, emap.local_experts(rank))
            y = ep.ep_moe_forward(x[cuts[rank]:cuts[rank + 1]].contiguous(), router, bias, local, plan, emap=emap,
                                  comm=epf.DistComm(dist.group.WORLD))
            parts = [None] * world
            dist.all_gather_object(parts, y.cpu())
            nccl[label] = torch.cat(parts)
            del local
        if distributed:
            note(rank, f"NCCL EP={world} done")
        # Training over NCCL with contiguous placement and the forward's dequantized operands as masters.
        train = None
        if distributed:
            emap = ep.contiguous_map(E, world)
            ids_local = emap.local_experts(rank)
            local = moe.PackedExperts.pack(expert, ids_local)
            gate_up, down = (w.clone().requires_grad_() for w in local.dequantized())
            xs = x[cuts[rank]:cuts[rank + 1]].float().requires_grad_()
            rw = router.float().requires_grad_()
            dout = torch.randn(tokens, width, generator=torch.Generator().manual_seed(77)).cuda()
            ys = ep.ep_moe_train(xs.bfloat16(), rw.bfloat16(), bias, gate_up, down, local, plan, emap=emap,
                                 comm=epf.DistComm(dist.group.WORLD))
            (ys.float() * dout[cuts[rank]:cuts[rank + 1]]).sum().backward()
            digest = lambda t: hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            parts = [None] * world
            dist.all_gather_object(parts, (ys.detach().cpu(), xs.grad.cpu(), rw.grad.cpu(), ids_local,
                                           [digest(gate_up.grad[i]) for i in range(len(ids_local) - 1)],
                                           [digest(down.grad[i]) for i in range(len(ids_local) - 1)]))
            train = parts
            del local, gate_up, down
        pair = dist.new_group([0, 1]) if distributed else None
        if distributed and rank < 2:
            emap = ep.contiguous_map(E, 2)
            local = moe.PackedExperts.pack(expert, emap.local_experts(rank))
            cut2 = [0, 37, tokens]
            y = ep.ep_moe_forward(x[cut2[rank]:cut2[rank + 1]].contiguous(), router, bias, local, plan, emap=emap,
                                  comm=epf.DistComm(pair))
            parts = [None] * 2
            dist.all_gather_object(parts, y.cpu(), group=pair)
            nccl["ep2_contiguous"] = torch.cat(parts)
            del local
        if distributed:
            dist.barrier()
            note(rank, "NCCL EP=2 done")

        if rank == 0:
            report["nccl_group_hosts"] = sorted(set(hosts))
            every = moe.PackedExperts.pack(expert, range(E + 1))
            y1 = moe.moe(x, router, bias, every, plan)
            torch.cuda.synchronize()
            ids, _ = route_fused(x, router, routing=GROUPED, top_k=TOP_K, expert_bias=bias, routed_scale=2.5)
            report["distinct_routed_experts"] = int(ids.unique().numel())
            if report["distinct_routed_experts"] != E:
                raise AssertionError(f"only {report['distinct_routed_experts']} of {E} experts are routed")
            report["routes_per_expert_min_max"] = [int(v) for v in torch.bincount(ids.long().flatten(), minlength=E).aminmax()]
            note(rank, "EP=1 done, all experts routed")
            want, _ = moe.reference_moe(x, router, bias, expert, expert(E), plan)
            report["ep1_vs_reference"] = same(y1, want, "EP=1 vs reference")
            note(rank, "reference done")
            for segments in ((4, 4), (8, 8)):
                got = moe.moe(x[:128], router, bias, every, plan, segments=segments)
                ref, _ = moe.reference_moe(x[:128], router, bias, expert, expert(E), plan, segments=segments)
                report[f"expert_segments_{segments[0]}_vs_reference_128_tokens"] = same(got, ref, f"segments {segments}")
            for label, y in nccl.items():
                report[f"nccl_{label}_vs_ep1"] = same(y.cuda(), y1, f"NCCL {label} vs EP=1")
            nccl_outputs = dict(nccl)
            note(rank, "segments and NCCL comparisons done")
            if train is not None:
                digest = lambda t: hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                gate_up, down = (w.clone().requires_grad_() for w in every.dequantized())
                x1 = x.float().requires_grad_()
                rw1 = router.float().requires_grad_()
                dout = torch.randn(tokens, width, generator=torch.Generator().manual_seed(77)).cuda()
                yt = ep.ep_moe_train(x1.bfloat16(), rw1.bfloat16(), bias, gate_up, down, every, plan)
                report["train_forward_vs_ep1"] = same(yt.detach(), y1, "training forward vs EP=1 forward")
                (yt.float() * dout).sum().backward()
                report["nccl_epN_train_forward_vs_ep1"] = same(torch.cat([p[0] for p in train]).cuda(), y1, "NCCL training forward")
                distributed_dx = torch.cat([p[1] for p in train]).cuda()
                if not torch.equal(distributed_dx.view(torch.int32), x1.grad.view(torch.int32)):
                    raise AssertionError("NCCL EP dx differs from single rank")
                report["nccl_epN_train_dx_vs_ep1_fp32_words"] = distributed_dx.numel()
                owned = 0
                for _, _, _, ids_local, gu_d, dn_d in train:
                    for i, e in enumerate(ids_local[:-1]):
                        if gu_d[i] != digest(gate_up.grad[e]) or dn_d[i] != digest(down.grad[e]):
                            raise AssertionError(f"NCCL EP weight gradient of expert {e} differs from single rank")
                        owned += 1
                report["nccl_epN_train_owned_expert_weight_grads_equal_ep1"] = owned
                r_err = float((train[0][2].cuda().double() - rw1.grad.double()).norm() / rw1.grad.double().norm())
                report["nccl_epN_train_router_grad_rel_vs_ep1"] = r_err
                report["nccl_epN_train_router_grad_equal_on_all_ranks"] = all(torch.equal(p[2], train[0][2]) for p in train)
                if not report["nccl_epN_train_router_grad_equal_on_all_ranks"]:
                    raise AssertionError("router gradients differ across ranks")
                if not math.isfinite(r_err) or r_err > 1e-2:
                    raise AssertionError("router gradient differs from single rank")
                del gate_up, down
            # logical ranks multiplexed on this GPU
            for size in (2, 3, 4, 8, 16, 32, 64):
                emap = ep.contiguous_map(E, size)
                packs = [every.select(emap.local_experts(r)) for r in range(size)]
                step = tokens // (size - 1) + 1                                          # the last ranks hold no token
                bounds = [min(tokens, r * step) for r in range(size)] + [tokens]
                outs = epf.run_sim(size, lambda comm: ep.ep_moe_forward(
                    x[bounds[comm.rank]:bounds[comm.rank + 1]].contiguous(), router, bias, packs[comm.rank], plan,
                    emap=emap, comm=comm))
                owned = [len(emap.local_experts(r)) - 1 for r in range(size)]
                report[f"sim_ep{size}_vs_ep1"] = same(torch.cat(outs), y1, f"EP={size} (multiplexed) vs EP=1")
                if size == world and "epN_contiguous" in nccl_outputs:
                    report["nccl_epN_vs_multiplexed_same_degree"] = same(nccl_outputs["epN_contiguous"].cuda(), torch.cat(outs),
                                                                         "NCCL EP vs multiplexed EP of the same degree")
                report[f"sim_ep{size}_experts_per_rank_min_max"] = [min(owned), max(owned)]
                report[f"sim_ep{size}_empty_ranks"] = sum(1 for r in range(size) if bounds[r + 1] == bounds[r])
                del packs
            note(rank, "multiplexed EP done")
            # batch composition: the 64 probe rows keep their outputs whatever else is in the batch
            alone = moe.moe(x[:64].contiguous(), router, bias, every, plan)
            report["composition_64_rows_alone_vs_in_batch"] = same(alone, y1[:64], "64 rows alone vs in the batch")
            solo = torch.cat([moe.moe(x[i:i + 1].contiguous(), router, bias, every, plan) for i in (0, 31, 63, 200)])
            report["composition_batch1"] = same(solo, y1[[0, 31, 63, 200]], "batch 1 vs batch")
            replaced = others.clone()
            at = torch.randperm(tokens, generator=rng)[:64].sort().values.cuda()
            replaced[at] = x[:64]
            report["composition_other_tokens_replaced"] = same(moe.moe(replaced, router, bias, every, plan)[at], y1[:64],
                                                               "64 rows scattered among other tokens")
            for alignment in (16, 32, 64, 128):
                for padding in (False, True):
                    report[f"tile_{alignment}_zero_padding_{int(padding)}"] = same(
                        moe.moe(x, router, bias, every, plan, alignment=alignment, ensure_zero_padding=padding), y1,
                        f"token tile {alignment}")
            note(rank, "composition and tiles done")
            # CUDA graph: capture once, replay with two batches
            buf = others.clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                moe.moe(buf, router, bias, every, plan)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = moe.moe(buf, router, bias, every, plan)
            words = 0
            for batch in (x, others):
                buf.copy_(batch)
                graph.replay()
                words += same(result, moe.moe(batch, router, bias, every, plan), "CUDA graph replay vs eager")
            report["cuda_graph_replay_vs_eager"] = words
            report["output_bf16_sha256"] = hashlib.sha256(y1.cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "moe-ue8m0.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report), flush=True)
        if distributed:
            dist.barrier()
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
