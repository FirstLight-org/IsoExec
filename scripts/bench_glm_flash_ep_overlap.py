"""Multi-rank B200 A/B of the shared-inclusive GLM FP8 EP exchange. Run with torchrun."""
import argparse
import json
import os
import statistics
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist

from isoexec.ops.mm.glm_fp8_sm100 import ue8m0 as mm
from isoexec.ops.moe import ep_fixed_order as epf
from isoexec.ops.moe.glm_checkpoint_sm100 import ep
from isoexec.ops.moe.glm_checkpoint_sm100.ue8m0 import PackedExperts


def weight(groups, n, k, generator):
    # Finite E4M3 values, both signs. Generate one expert at a time to bound peak memory.
    codes = torch.empty((groups, n, k), device="cuda", dtype=torch.float8_e4m3fn)
    for matrix in codes:
        matrix.copy_(torch.randn(n, k, dtype=torch.bfloat16, device="cuda", generator=generator))
    exponents = torch.randint(118, 122, (groups, n // 128, k // 128), dtype=torch.uint8,
                              generator=generator, device="cuda")
    return mm.Ue8m0Weight(codes, exponents, mm.pack_weight_scales(exponents))


def inputs(rows, hidden, experts, generator, skew):
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, generator=generator, device="cuda")
    logits = torch.randn((rows, experts), generator=generator, device="cuda")
    if skew:
        logits[:, :8] += 4
    scores, ids = logits.topk(8)
    ids, order = ids.sort()
    return x, ids, torch.softmax(scores, -1).gather(1, order).contiguous()


def run(args, comm):
    rank, size = comm.rank, comm.size
    e = size * args.local_experts
    emap = ep.contiguous_map(e, size)
    local_ids = tuple(emap.local_experts(rank))
    g = torch.Generator(device="cuda").manual_seed(681 + rank)
    shared_g = torch.Generator(device="cuda").manual_seed(894)
    gu = weight(len(local_ids), 2 * args.inter, args.hidden, g)
    dn = weight(len(local_ids), args.hidden, args.inter, g)
    # The shared expert is replicated and has identical codes/scales on every rank.
    for tensor, n, k in ((gu, 2 * args.inter, args.hidden), (dn, args.hidden, args.inter)):
        shared = weight(1, n, k, shared_g)
        for target, value in zip((tensor.codes, tensor.exponents, tensor.scales),
                                 (shared.codes, shared.exponents, shared.scales)):
            target[-1:].copy_(value)
    local = PackedExperts(local_ids, gu, dn)
    schedule = SimpleNamespace(top_k=8)
    plans = ("serial", "split", "dispatch", "return")
    for rows in args.rows:
        batches = [inputs(rows, args.hidden, e, g, args.skew) for _ in range(2)]
        buffers = tuple(t.clone() for t in batches[0])
        ladder = ep.capacity_ladder(rows, 8, size)
        cap = max(ep.choose_capacity(ids, emap, comm, ladder)[0] for _, ids, _ in batches)
        def call(plan):
            return ep.ep_moe_forward_capacity(*buffers, local, schedule, emap=emap, comm=comm, capacity=cap, overlap=plan)

        # Warm the exact addresses and shapes outside capture. Keep one stream/collective order per rank.
        graphs = {}
        for plan in plans:
            call(plan)
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = call(plan)
            graphs[plan] = (graph, out)
        for batch in batches:
            for buf, t in zip(buffers, batch):
                buf.copy_(t)
            ref = call("serial")
            for name, (graph, out) in graphs.items():
                graph.replay()
                neq = (ref.view(torch.int16) != out.view(torch.int16)).sum()
                dist.all_reduce(neq)
                if neq.item():
                    raise RuntimeError(f"{name}, rows={rows}, {neq.item()} BF16 output words differ across ranks")
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        samples = {name: [] for name in plans}
        for rnd in range(args.rounds):
            for name in plans[rnd % len(plans):] + plans[:rnd % len(plans)]:
                dist.barrier()
                graphs[name][0].replay()
                start.record()
                for _ in range(args.replays):
                    graphs[name][0].replay()
                end.record()
                end.synchronize()
                elapsed = torch.tensor(start.elapsed_time(end) * 1000 / args.replays, device="cuda")
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                samples[name].append(elapsed.item())
        if rank == 0:
            print(json.dumps(dict(ep=size, rows_per_rank=rows, hidden=args.hidden, inter=args.inter, local_routed=args.local_experts,
                                  capacity_per_peer=cap, skew=args.skew, input_sets=2, mismatch_words=0,
                                  median_us={k: statistics.median(v) for k, v in samples.items()}, round_us=samples)), flush=True)
        del graphs, graph, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[2, 8, 32, 256, 1024])
    parser.add_argument("--local-experts", type=int, default=36)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--inter", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--replays", type=int, default=10)
    parser.add_argument("--skew", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=3), device_id=torch.device("cuda", torch.cuda.current_device()))
    try:
        if dist.get_world_size() < 2:
            raise ValueError("use two or more ranks to measure EP overlap")
        with torch.inference_mode():
            run(args, epf.DistComm())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
