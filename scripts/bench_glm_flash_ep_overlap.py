"""Multi-rank B200 A/B of the shared-inclusive GLM FP8 EP exchange. Run with torchrun."""
import argparse
import json
import os
import statistics
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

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


class WireAudit:
    """Retain existing tensor references in an untimed pass, without inserting work into NCCL's stream."""
    def __init__(self, transport):
        self.transport = transport
        self.rank, self.size = transport.rank, transport.size
        self.sent = []
        self.received = []

    def a2a(self, x, send, recv):
        self.sent.append((x, tuple(send), tuple(recv)))
        out = self.transport.a2a(x, send, recv)
        self.received.append(out)
        return out

    def a2a_into_async(self, out, x, send, recv):
        self.sent.append((x, tuple(send), tuple(recv)))
        self.received.append(out)
        return self.transport.a2a_into_async(out, x, send, recv)


def audit_wire(run_capacity, comm, plans):
    reference = None
    combine = ep.single.combine
    for name in plans:
        observed = WireAudit(comm)
        operands = []
        def observe(roots, home, scores, width, **kw):
            operands.extend((roots, home, scores))
            return combine(roots, home, scores, width, **kw)
        with patch.object(ep.single, "combine", observe):
            out = run_capacity(name, observed)
        torch.cuda.synchronize()
        tensors = [t for t, _, _ in observed.sent] + observed.received + operands + [out]
        wire_types = (torch.bfloat16, torch.int64, torch.float32)
        types = wire_types * 2 + (torch.float32, torch.int32, torch.float32, torch.bfloat16)
        splits = [(send, recv) for _, send, recv in observed.sent]
        ok = tuple(t.dtype for t in tensors) == types and bool(torch.isfinite(out).all())
        if reference is None:
            reference = tensors, splits
        else:
            ref, ref_splits = reference
            ok = ok and splits == ref_splits and all(
                a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
                for a, b in zip(tensors, ref, strict=True))
        valid = torch.tensor(int(ok), device="cuda")
        dist.all_reduce(valid, op=dist.ReduceOp.MIN)
        if not valid.item():
            raise RuntimeError(f"{name}: wire encoding, payload bits, route mapping, weights, or output differs")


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
    plans = ("serial", "split", "dispatch", "return", "dispatch_dense", "dispatch_packed")
    if args.check_eager:
        # The dynamic prefill path also permits an empty home rank that still owns remote routes.
        common = torch.Generator(device="cuda").manual_seed(1651)
        router = torch.randn(e, args.hidden, generator=common, dtype=torch.bfloat16, device="cuda")
        bias = torch.zeros(e, device="cuda")
        for n in (rank * 5, 9 + rank):
            x = torch.randn(n, args.hidden, generator=g, dtype=torch.bfloat16, device="cuda")
            expected = ep.ep_moe_forward(x, router, bias, local, schedule, emap=emap, comm=comm, overlap="serial")
            for mode in plans[1:]:
                actual = ep.ep_moe_forward(x, router, bias, local, schedule, emap=emap, comm=comm, overlap=mode)
                neq = (expected.view(torch.int16) != actual.view(torch.int16)).sum()
                dist.all_reduce(neq)
                if neq.item():
                    raise RuntimeError(f"{mode}: uneven dynamic prefill differs by {neq.item()} BF16 words")
        if rank == 0:
            print("eager_uneven_and_empty_rank_bitwise=pass", flush=True)
    for rows in args.rows:
        batches = [inputs(rows, args.hidden, e, g, args.skew) for _ in range(2)]
        buffers = tuple(t.clone() for t in batches[0])
        ladder = ep.capacity_ladder(rows, 8, size)
        cap = max(ep.choose_capacity(ids, emap, comm, ladder)[0] for _, ids, _ in batches)
        def call(plan, transport=comm):
            return ep.ep_moe_forward_capacity(*buffers, local, schedule, emap=emap, comm=transport, capacity=cap, overlap=plan)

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
            audit_wire(call, comm, plans)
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
                                  capacity_per_peer=cap, skew=args.skew, input_sets=2, mismatch_words=0, wire_and_combine_bitwise=True,
                                  cuda_device_max_connections=os.getenv("CUDA_DEVICE_MAX_CONNECTIONS", "driver default"),
                                  median_us={k: statistics.median(v) for k, v in samples.items()}, round_us=samples)), flush=True)
        if args.profile:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            for name in plans:
                with torch.cuda.nvtx.range(f"glm_ep/{name}/{rows}"):
                    graphs[name][0].replay()
                    torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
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
    parser.add_argument("--check-eager", action="store_true",
                        help="exercise the real router; its global expert count must be supported (Flash uses 288)")
    parser.add_argument("--profile", action="store_true", help="emit a cudaProfilerApi range and label one replay per plan")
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
