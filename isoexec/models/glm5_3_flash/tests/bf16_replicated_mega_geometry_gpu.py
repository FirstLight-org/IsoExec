"""Torchrun check: replicated-input BF16 MegaMoE across calls of DIFFERENT tile geometries (production GLM shape).

The replicated kernel keeps two sets of per-launch ring signals (by launch-tag parity); each launch clears the set the
previous launch used, for the next one. Every tile geometry (BLOCK_M, chosen from the per-rank row count) shares one
ring of ``num_ring_tokens`` rows, so a small-BLOCK_M call uses more ring blocks than a large-BLOCK_M call has. The
GLM-5.3 shape (288 experts, top-8, 4 ranks; ring 3840 rows) gives BLOCK_M 16 up to 360 rows (240 ring blocks, about
72 used: one per local expert), 32 up to about 870 rows (120), 64 above (60) and 128 for 2048+ rows (30). In a call
of <= 360 rows, then one large call, then another call of <= 360 rows (GRPO with chunked prefill and an engine of ONE
MoE layer: the 4-layer slice), the first call's ring signals past the large call's ring blocks must be cleared before
the third call: a stale signal there means an early TMA read, an early L2 release, and an L2-ring-empty wait that
never ends (``replicated combine timeout ... producers=... expected=...`` and a trap after 60 s).

Checks, every call bitwise against the independently evaluated expert oracle:

* ``sequence``: eager calls whose geometries alternate (1..256 rows, 129-256 included, between 554-4096-row calls),
  with routes that activate every expert (the most ring blocks per small call) and random routes;
* ``graphs``: CUDA graphs captured at vLLM's sizes 1..256 replayed with padded rows (routes of the padding rows as
  the router writes them, or no expert) between eager large calls, in a GRPO step order that reaches that sequence.

  torchrun --nproc-per-node 4 -m isoexec.models.glm5_3_flash.tests.bf16_replicated_mega_geometry_gpu
"""
import argparse
import hashlib
import json
import os
import sys
import time

import torch
import torch.distributed as dist

from isoexec.models.glm5_3_flash import bf16, seams
from isoexec.ops.moe.deepseek_v41_sm100 import mega

#: vLLM's cudagraph capture sizes of the GRPO recipe (max 256)
CAPTURE_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
#: (rows, mode): the 11 engine steps of a GRPO run that reach the stale-signal sequence, then a 12th step of <= 256 rows
GRPO_STEPS = ((192, "graph"), (189, "graph"), (775, "eager"), (190, "graph"), (128, "graph"), (70, "graph"),
              (612, "eager"), (220, "graph"), (554, "eager"), (118, "graph"), (925, "eager"), (200, "graph"),
              (4096, "eager"), (64, "graph"), (2048, "eager"), (256, "graph"), (925, "eager"), (129, "graph"))
#: eager calls: small (BLOCK_M 16), medium (32), large (64, 128) in alternation; the first three form that sequence
SEQUENCE = (128, 925, 200, 1, 925, 256, 554, 129, 2048, 189, 4096, 7, 64, 925, 220, 612, 256, 1024, 190, 925, 128)


def _oracle(x, ids, weights, gu, down, model):
    """``bf16_post_down_mega_gpu.oracle`` streamed over experts (memory: one expert's rows at a time). Routes are sorted
    per row, so ascending expert order is slot order: the same FP32 additions in the same order (dropped slots add
    nothing; the oracle's +0 * root leaves +0), then the shared expert, one rounding."""
    out = torch.zeros_like(x, dtype=torch.float32)

    def root(e):
        gate, up = gu[e].chunk(2)
        return model.mlp(x, seams.MlpWeights(*(seams.ProjWeight(t) for t in (gate, up, down[e])))).float()

    for e in torch.unique(ids[ids >= 0]).tolist():
        r = root(e)
        for slot in range(ids.shape[1]):
            rows = (ids[:, slot] == e).nonzero().flatten()
            if rows.numel():
                out[rows] = out[rows] + r[rows] * weights[rows, slot:slot + 1]
    return (out + root(gu.shape[0] - 1)).bfloat16()


def _complete(device, label, limit):
    """Wait for the stream with a deadline. A call that reads stale ring signals can spin in an unbounded wait (the
    TMA producer's exact-count spin) on every CTA, so the kernel's own 60 s diagnostics never fire: report the hang
    and leave (the context cannot be torn down while the kernel spins)."""
    done = torch.cuda.Event()
    done.record()
    start = time.monotonic()
    while not done.query():
        if time.monotonic() - start > limit:
            print(json.dumps(dict(event="hang", call=label, rank=int(os.environ.get("RANK", 0)), seconds=limit)),
                  flush=True)
            sys.stdout.flush()
            os._exit(3)
        time.sleep(0.01)
    torch.cuda.synchronize(device)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=int, default=288)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--rows-per-rank", type=int, default=1024, help="workspace capacity per rank (engine: 4096 / 4)")
    parser.add_argument("--phases", nargs="*", default=["sequence", "graphs"])
    parser.add_argument("--sequence", type=int, nargs="*", default=list(SEQUENCE))
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--hang-seconds", type=float, default=90., help="a call not complete by then is a hang")
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        world, rank = dist.get_world_size(), dist.get_rank()
        hidden, inter, count, k = 4096, 2048, args.experts, args.top_k
        gen = torch.Generator(device=device).manual_seed(args.seed)
        ws = mega.Workspace.prepare(dist.group.WORLD, device, count, k, hidden, inter,
                                    rows_per_rank=args.rows_per_rank, replicated=True)
        scheme = mega.ExpertSchedule.post_down(hidden, inter, 128)
        gu = torch.randn(count + 1, 2 * inter, hidden, device=device, dtype=torch.bfloat16, generator=gen).mul_(0.04)
        down = torch.randn(count + 1, hidden, inter, device=device, dtype=torch.bfloat16, generator=gen).mul_(0.04)
        dist.broadcast(gu, 0)
        dist.broadcast(down, 0)
        per = count // world
        owned_gu, owned_down = gu[rank * per:(rank + 1) * per], down[rank * per:(rank + 1) * per]
        shared = (gu[-1], down[-1])
        ref_model = bf16.Bf16CheckpointProjections(None, 1, 128)
        ref_model.grouped = False
        mega.warm_replicated(ws, owned_gu, owned_down, 10., shared=shared, schedule=scheme)
        torch.cuda.synchronize(device)
        if rank == 0:
            print(json.dumps(dict(event="warm", world=world, experts=count, top_k=k, cap=ws.cap,
                                  block_m={n: ws.block_m(-(-n // world)) for n in (1, 256, 360, 554, 925, 2048, 4096)})),
                  flush=True)

        def make(n):
            return (torch.empty(n, hidden, device=device, dtype=torch.bfloat16),
                    torch.empty(n, k + 1, device=device, dtype=torch.int32),   # router layout: k routed + shared slot
                    torch.empty(n, k + 1, device=device))

        def fill(x, ids, scores, mode, live=None):
            """Rows and routes, identical on every rank. ``spread``: row r takes experts r*k .. r*k + k - 1 (mod E):
            every expert of every rank active once rows * k >= E (the most ring blocks a small call can use).
            ``live``: rows past it are padding (graph replay of a smaller step): random routes, as the router computes
            them from whatever the padded input rows hold, half of them routed to no expert."""
            n = x.shape[0]
            x.copy_(torch.randn(x.shape, device=device, dtype=x.dtype, generator=gen))
            if mode == "spread":
                base = (torch.arange(n, device=device) * k + int(torch.randint(count, (1,), generator=gen, device=device)))
                chosen = (base[:, None] + torch.arange(k, device=device)[None]) % count
            else:
                chosen = torch.rand(n, count, generator=gen, device=device).topk(k).indices
            ids[:, :k] = chosen.sort(dim=1).values.int()
            ids[:, k] = count
            scores.uniform_(generator=gen)
            scores[:, k] = 1
            drop = torch.rand(n, generator=gen, device=device) < 0.05
            if live is not None:
                drop[:live] = False
                drop[live:] |= torch.rand(n - live, generator=gen, device=device) < 0.5
            ids[:, :k].masked_fill_(drop.unsqueeze(1), -1)
            scores[:, :k].masked_fill_(drop.unsqueeze(1), 0)
            for t in (x, ids, scores):
                dist.broadcast(t, 0)

        def run(x, ids, scores):
            return mega.experts_replicated(ws, x, ids, scores, owned_gu, owned_down, shared=shared, limit=10.,
                                           schedule=scheme)

        def check(out, x, ids, scores, label):
            ref = _oracle(x, ids[:, :k], scores[:, :k], gu, down, ref_model)
            bad = (out.view(torch.int16) != ref.view(torch.int16)).sum()
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            if bad.item():
                raise AssertionError(f"rank {rank}: {bad.item()} mismatching BF16 words ({label}, M={out.shape[0]})")
            if rank == 0:
                # (the digest compares builds call by call: same seed and sequence, same inputs)
                digest = hashlib.sha256(out.view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:16]
                print(json.dumps(dict(event=label, rows=out.shape[0], block_m=ws.block_m(-(-out.shape[0] // world)),
                                      bits="oracle", sha256=digest)), flush=True)

        if "sequence" in args.phases:
            for i, n in enumerate(args.sequence):
                buffers = make(n)
                fill(*buffers, "spread" if i % 2 == 0 else "random")
                out = run(*buffers)
                _complete(device, f"sequence[{i}] {n} rows", args.hang_seconds)
                check(out, *buffers, f"sequence[{i}]")

        if "graphs" in args.phases:
            static = {n: make(n) for n in CAPTURE_SIZES}
            graphs = {}
            for n in CAPTURE_SIZES:
                fill(*static[n], "random")
                run(*static[n])
                torch.cuda.synchronize(device)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = run(*static[n])
                graphs[n] = (g, out)
            for i, (n, mode) in enumerate(GRPO_STEPS):
                if mode == "graph":
                    size = next(s for s in CAPTURE_SIZES if s >= n)
                    fill(*static[size], "spread" if i % 2 == 0 else "random", live=n)
                    g, out = graphs[size]
                    g.replay()
                    _complete(device, f"graph[{i}] {n}->{size}", args.hang_seconds)
                    check(out, *static[size], f"graph[{i}] {n}->{size}")
                else:
                    buffers = make(n)
                    fill(*buffers, "spread" if i % 2 == 0 else "random")
                    out = run(*buffers)
                    _complete(device, f"eager[{i}] {n} rows", args.hang_seconds)
                    check(out, *buffers, f"eager[{i}]")
            del graphs
        if rank == 0:
            print(json.dumps(dict(event="pass", phases=args.phases)), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
