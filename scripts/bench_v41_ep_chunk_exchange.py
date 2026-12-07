"""The expert-parallel exchange cost of ``mlp_chunks_for_training`` on a V4.1 trainer's EP group, one process per GPU:

    torchrun --nnodes N --nproc-per-node 8 ... scripts/bench_v41_ep_chunk_exchange.py --out ep_chunks.json

Each rank holds the rows of one microbatch's MoE call (``--rows``: the 3x8 recipe's 1,728 rows over SP4 = 432) and
routes them uniformly at random over the routed experts (``--experts`` 384 over the EP group, top-``--top-k`` 6,
hidden ``--hidden`` 5,120, BF16). For every chunk count of ``--chunks`` it times, on the trainer's own exchange
(``isoexec.ops.moe.ep_fixed_order``: the fixed-order NCCL transport the 3x8 trainer takes, since the symmetric-memory
admission refuses a group on several hosts), what one MoE call moves:

* ``isoexec_forward``: per piece (``Tensor.tensor_split`` into exactly n, an empty piece still exchanging), the route
  plan's count all-to-all and its host read, the rows' all-to-all and the owner-local ids' all-to-all
  (``dispatch_all``), and the rows' return (``ret``): the IsoExec forward's exchanges, no expert compute;
* ``isoexec_backward``: once per call (the IsoExec backward runs over the call's rows): the route plan, the rows
  again (``route_rows``), the output gradients out (``send_ordered``) and the dX rows back (``ret``);
* ``per_piece_backward``: that backward's exchanges per piece instead, the shape of megatron-core's chunked backward
  (each chunk's autograd graph runs its own dispatcher all-to-alls; native also adds its own TP collectives);

each as the median over ``--iters`` repetitions after ``--warmup``, synchronized, in milliseconds per MoE call, with
the bytes each rank sends. Multiply by 40 layers and by the microbatches of a step for a step's cost. Rank 0 writes
the JSON and prints a table. ``--group-size`` splits the world into EP groups of that size (default: the world).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=432, help="rows per rank of one MoE call (1728 / SP4)")
    ap.add_argument("--chunks", default="1,2,4,8,16,32,64")
    ap.add_argument("--experts", type=int, default=384)
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=5120)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--group-size", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import torch
    import torch.distributed as dist

    from isoexec.ops.moe import ep_fixed_order as epf

    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    world, rank = dist.get_world_size(), dist.get_rank()
    size = a.group_size or world
    if world % size:
        raise SystemExit(f"--group-size {size} does not divide the world {world}")
    groups = [dist.new_group(list(range(g, g + size))) for g in range(0, world, size)]
    group = groups[rank // size]
    comm = epf.DistComm(group)
    if a.experts % comm.size:
        raise SystemExit(f"{a.experts} experts do not split over EP {comm.size}")
    emap = epf.ExpertMap.contiguous(a.experts, comm.size)
    owner_tab, local_tab = emap.tables(comm.rank, torch.device("cuda", local))
    dev = torch.device("cuda", local)
    k, H = a.top_k, a.hidden
    g = torch.Generator(device=dev).manual_seed(1000 + rank)
    x = torch.randn(a.rows, H, generator=g, device=dev).bfloat16()
    dy = torch.randn(a.rows, H, generator=g, device=dev).bfloat16()
    # uniform routing without repeats per token
    ids = torch.argsort(torch.rand(a.rows, a.experts, generator=g, device=dev), dim=1)[:, :k].to(torch.int32)

    def plan(ids_):                                               # ep_lowbit.route_rows's plan (no -1 slots here)
        return epf._plan_routes(ids_.long(), owner_tab, comm)

    def lids(ids_):
        return (local_tab.index_select(0, ids_.long().reshape(-1)) + 1).to(torch.int32)

    def forward_piece(lo, hi):
        rt = plan(ids[lo:hi])
        rows, _ = epf.dispatch_all(rt, comm, x[lo:hi], lids(ids[lo:hi]))
        epf.ret(rt, comm, rows)                                   # the expert outputs travel back (same bytes)
        return rt

    def backward_piece(lo, hi):
        rt = plan(ids[lo:hi])
        rows, _ = epf.dispatch_all(rt, comm, x[lo:hi], lids(ids[lo:hi]))   # route_rows: the rows again
        tok = torch.div(rt.order, rt.S, rounding_mode="floor")
        r_de = epf.send_ordered(rt, comm, dy[lo:hi].index_select(0, tok))  # dE out
        epf.ret(rt, comm, r_de)                                   # dX back (same size)
        return rows

    def pieces(n, parts):
        q, r = divmod(n, parts)
        out, lo = [], 0
        for i in range(parts):
            hi = lo + q + (i < r)
            out.append((lo, hi))
            lo = hi
        return out

    def timed(fn):
        for _ in range(a.warmup):
            fn()
        ts = []
        for _ in range(a.iters):
            torch.cuda.synchronize()
            dist.barrier(group)
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        t = torch.tensor([statistics.median(ts)], dtype=torch.float64, device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)       # the group waits for its slowest rank
        return float(t) * 1e3

    results = []
    row_bytes = H * 2
    for n in [int(c) for c in a.chunks.split(",")]:
        ps = pieces(a.rows, n)
        fwd = timed(lambda: [forward_piece(lo, hi) for lo, hi in ps])
        bwd_once = timed(lambda: backward_piece(0, a.rows))
        bwd_pieces = timed(lambda: [backward_piece(lo, hi) for lo, hi in ps])
        results.append({"chunks": n, "rows_per_piece_max": -(-a.rows // n),
                        "isoexec_forward_ms": fwd, "isoexec_backward_ms": bwd_once,
                        "isoexec_call_ms": fwd + bwd_once, "per_piece_backward_ms": bwd_pieces,
                        "per_piece_call_ms": fwd + bwd_pieces,
                        "sent_mib_per_rank_forward": 2 * a.rows * k * row_bytes / 2**20,
                        "all_to_alls_forward": 4 * n, "host_reads_forward": n})
    base = results[0]
    for r in results:
        r["isoexec_extra_ms_vs_first"] = r["isoexec_call_ms"] - base["isoexec_call_ms"]
        r["per_piece_extra_ms_vs_first"] = r["per_piece_call_ms"] - base["per_piece_call_ms"]
    out = {"world": world, "ep": comm.size, "rows_per_rank": a.rows, "experts": a.experts, "top_k": k, "hidden": H,
           "iters": a.iters, "results": results}
    if rank == 0:
        print(f"EP {comm.size}, {a.rows} rows per rank, top-{k}, H {H}: ms per MoE call (one layer, one microbatch)")
        print(f"{'chunks':>6} {'fwd':>8} {'bwd once':>9} {'call':>8} {'extra':>8} {'bwd/piece':>10} {'call':>8} "
              f"{'extra':>8}")
        for r in results:
            print(f"{r['chunks']:>6} {r['isoexec_forward_ms']:8.2f} {r['isoexec_backward_ms']:9.2f} "
                  f"{r['isoexec_call_ms']:8.2f} {r['isoexec_extra_ms_vs_first']:8.2f} {r['per_piece_backward_ms']:10.2f}"
                  f" {r['per_piece_call_ms']:8.2f} {r['per_piece_extra_ms_vs_first']:8.2f}", flush=True)
        if a.out:
            with open(a.out, "w") as f:
                json.dump(out, f, indent=1)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
