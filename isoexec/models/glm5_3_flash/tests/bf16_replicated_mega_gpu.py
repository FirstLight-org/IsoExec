"""Torchrun check of the replicated-input BF16 MegaMoE (colocated TP = EP): bits, graphs, hang safety.

Every rank holds all rows and the router's output for them; each rank's experts read the rows locally. Calls of at
most 128 rows broadcast every expert output and every rank folds every row; larger calls fold on the home rank
(ascending global expert id, shared expert last) and push the rows to every peer. Checks, per row count:

* bitwise equality with the independently evaluated expert oracle (``bf16_post_down_mega_gpu.oracle``) and with the
  dispatch protocol (``mega.experts`` with ``out_rows``, FP32 returns) on the same inputs;
* CUDA graph replay with changing rows and routes (including rows routed to no expert);
* ``--stress N``: N back-to-back replays of graphs captured at mixed row counts in a seeded random order (no host
  synchronization in between; outputs checked every ``--check-every`` replays), optionally with a kernel on a side
  stream between replays (``--side-stream``).

``--smoke``: zero weights, small geometry, synchronize after every call (first run of a new build).
"""
import argparse
import json
import os
import random

import torch
import torch.distributed as dist

from isoexec.models.glm5_3_flash import bf16
from isoexec.models.glm5_3_flash.tests.bf16_post_down_mega_gpu import oracle
from isoexec.ops.moe.deepgemm_sm100.mega_ep import home_slice
from isoexec.ops.moe.deepseek_v41_sm100 import mega


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--release-shape", action="store_true", help="production geometry in a smoke run")
    parser.add_argument("--experts", type=int, default=0, help="routed experts (default: 8 per rank)")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--rows", type=int, nargs="*", default=[1, 2, 3, 4, 8, 16, 32, 64, 128, 129, 512])
    parser.add_argument("--rows-per-rank", type=int, default=1024, help="workspace capacity per rank")
    parser.add_argument("--no-dispatch-control", action="store_true", help="skip the dispatch-protocol comparison")
    parser.add_argument("--stress", type=int, default=0)
    parser.add_argument("--check-every", type=int, default=97)
    parser.add_argument("--side-stream", action="store_true")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--replicated-one-rank", action="store_true",
                        help="run the replicated-input kernel on a one-rank group (every path but the peer traffic)")
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        world, rank = dist.get_world_size(), dist.get_rank()
        hidden, inter = (512, 256) if args.smoke and not args.release_shape else (4096, 2048)
        count = args.experts or 8 * world
        k = min(args.top_k, count)
        assert count % world == 0
        gen = torch.Generator(device=device).manual_seed(args.seed)
        ws = mega.Workspace.prepare(dist.group.WORLD, device, count, k, hidden, inter,
                                    rows_per_rank=args.rows_per_rank, replicated=world > 1 or args.replicated_one_rank)
        control = None
        if world > 1 and not args.no_dispatch_control and not args.smoke:
            control = mega.Workspace.prepare(dist.group.WORLD, device, count, k, hidden, inter,
                                             rows_per_rank=args.rows_per_rank, fp32_returns=True)
        scheme = mega.ExpertSchedule.post_down(hidden, inter, 128)

        def matrix(*shape):
            if args.smoke:
                return torch.zeros(shape, device=device, dtype=torch.bfloat16)
            return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen).mul_(0.04)

        gu, down = matrix(count + 1, 2 * inter, hidden), matrix(count + 1, hidden, inter)
        per = count // world
        owned_gu, owned_down = gu[rank * per:(rank + 1) * per], down[rank * per:(rank + 1) * per]
        shared = (gu[-1], down[-1])
        ref_model = bf16.Bf16CheckpointProjections(None, 1, 128)
        ref_model.grouped = False
        warm = (mega.warm_replicated if ws.replicated else mega.warm)
        warm(ws, owned_gu, owned_down, 10., shared=shared, schedule=scheme)
        if control is not None:
            mega.warm(control, owned_gu, owned_down, 10., shared=shared, schedule=scheme)
        torch.cuda.synchronize(device)
        if rank == 0:
            print(json.dumps(dict(event="warm", world=world, experts=count, top_k=k, hidden=hidden,
                                  replicated=ws.replicated, cap=ws.cap)), flush=True)

        def make(n):
            x = torch.empty(n, hidden, device=device, dtype=torch.bfloat16)
            ids = torch.empty(n, k + 1, device=device, dtype=torch.int32)    # router layout: k routed + shared slot
            scores = torch.empty(n, k + 1, device=device)
            return x, ids, scores

        def update(x, ids, scores, skew):
            n = x.shape[0]
            x.copy_(torch.randn(x.shape, device=device, dtype=x.dtype, generator=gen))
            if skew:
                # Concentrated routes (one hot expert, as in real decode batches)
                logits = torch.rand(n, count, generator=gen, device=device)
                logits[:, int(torch.randint(count, (1,), generator=gen, device=device))] += 2
            else:
                logits = torch.rand(n, count, generator=gen, device=device)
            ids[:, :k] = logits.topk(k).indices.sort().values
            ids[:, k] = count
            scores.uniform_(generator=gen)
            scores[:, k] = 1
            # A few rows routed to no expert (graph padding rows): -1 ids, zero weights
            drop = torch.rand(n, generator=gen, device=device) < 0.05
            ids[:, :k].masked_fill_(drop.unsqueeze(1), -1)
            scores[:, :k].masked_fill_(drop.unsqueeze(1), 0)
            dist.broadcast(x, 0)
            dist.broadcast(ids, 0)
            dist.broadcast(scores, 0)

        def evaluate(x, ids, scores):
            if ws.replicated:
                return mega.experts_replicated(ws, x, ids, scores, owned_gu, owned_down, shared=shared, limit=10.,
                                               schedule=scheme)
            return mega.experts(ws, x, ids, scores, owned_gu, owned_down, shared=shared, limit=10., schedule=scheme)

        def evaluate_control(x, ids, scores):
            n = x.shape[0]
            lo, hi = home_slice(n, world, rank)
            return mega.experts(control, x[lo:hi], ids[lo:hi], scores[lo:hi], owned_gu, owned_down, shared=shared,
                                width=(n + world - 1) // world, out_rows=n, limit=10., schedule=scheme)

        def check(out, x, ids, scores, label):
            if args.smoke:
                bad = (out.view(torch.int16) != 0).sum()
            else:
                valid = ids[:, :k].clone()
                weights = scores[:, :k].clone()
                none = valid < 0
                valid[none] = 0         # oracle: a dropped row adds expert 0 times weight 0 (+0, the same bits)
                weights[none] = 0
                ref = oracle(x, valid, weights, gu, down, ref_model)
                bad = (out.view(torch.int16) != ref.view(torch.int16)).sum()
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            if bad.item():
                raise AssertionError(f"rank {rank}: {bad.item()} mismatching BF16 words ({label}, M={out.shape[0]})")

        rows = [n for n in args.rows if n <= ws.cap * world]
        if args.smoke:
            rows = [1, world, 3 * world]
        for n in rows:
            x, ids, scores = make(n)
            for skew in (False, True):
                update(x, ids, scores, skew)
                out = evaluate(x, ids, scores)
                torch.cuda.synchronize(device)
                check(out, x, ids, scores, "eager")
                if control is not None:
                    ctl = evaluate_control(x, ids, scores)
                    torch.cuda.synchronize(device)
                    diff = (ctl.view(torch.int16) != out.view(torch.int16)).sum()
                    dist.all_reduce(diff, op=dist.ReduceOp.MAX)
                    if diff.item():
                        raise AssertionError(f"replicated differs from the dispatch protocol in {diff.item()} words, M={n}")
            if not args.smoke:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = evaluate(x, ids, scores)
                for rep in range(3):
                    update(x, ids, scores, rep % 2 == 1)
                    graph.replay()
                    torch.cuda.synchronize(device)
                    check(captured, x, ids, scores, f"graph replay {rep}")
                del graph
            if rank == 0:
                print(json.dumps(dict(rows=n, world=world, checked="oracle" + ("+dispatch" if control else ""),
                                      gate_leaves=scheme.gate_segments)), flush=True)

        if args.stress:
            # decode sizes (expert outputs broadcast, every rank folds every row) mixed with larger calls (home fold
            # + push), so both protocols share the monotonic counters and signal sets across replays
            sizes = [n for n in (1, 2, 5, 8, 16, 32, 64, 128, 129, 384) if n <= ws.cap * world]
            state = {n: make(n) for n in sizes}
            graphs = {}
            for n in sizes:
                update(*state[n], skew=n % 2 == 0)
                evaluate(*state[n])
                torch.cuda.synchronize(device)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = evaluate(*state[n])
                graphs[n] = (g, out)
            side = torch.cuda.Stream(device)
            side_buf = torch.zeros(1 << 20, device=device)
            order = random.Random(args.seed)
            for i in range(args.stress):
                n = order.choice(sizes)
                g, out = graphs[n]
                g.replay()
                if args.side_stream:
                    # an independent kernel that may hold SMs while the next persistent launch starts
                    with torch.cuda.stream(side):
                        side_buf.mul_(1.0001).add_(1)
                if (i + 1) % args.check_every == 0:
                    torch.cuda.synchronize(device)
                    check(out, *state[n], f"stress replay {i}")
                    update(*state[n], skew=i % 2 == 0)
            torch.cuda.synchronize(device)
            if rank == 0:
                print(json.dumps(dict(stress_replays=args.stress, sizes=sizes, side_stream=args.side_stream)), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
