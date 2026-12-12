#!/usr/bin/env python
"""Offline tuner for the fused row-parallel site's node plan (``mm_sm90/rp_fused_plans.json``). Speed only.

Every candidate (push-epilogue onchip configurations, pair / split plans with the pushing combine) computes the
same node bits; each is admitted by the owner's live bit compare before it is timed. Times the WHOLE fused pair
(K1 producer with push + K2 prepushed Lamport add+RMSNorm) in CUDA graphs, slowest rank, and writes the winner
per (M bucket, N, K_local, m, world). Run under torchrun on the TP group:

    torchrun --nproc_per_node 8 isoexec/ops/collectives/pik/tune_rp_fused.py --shapes 4096,2048:64,128,256,512
"""
from __future__ import annotations

import argparse
import json
import os

import torch
import torch.distributed as dist


def candidates(sm90, seg, m, leaf_k, M=0):
    out = []
    for name in sm90.push_ids():
        if sm90._node_plan_ok(name, m, torch.float32, leaf_k):
            out.append(name)
    for name, c in seg._CONFIGS.items():
        if not c.out_fp32:
            continue
        if m in (4, 8) and (1 << c.levels) >= m // 2 and c.levels:
            out.append(sm90.PAIR_PREFIX + name)
        if m > 1 and c.levels == 0:
            out.append(sm90.SPLIT_PREFIX + name)
        if not c.swap and sm90._node_plan_ok(sm90.ROUTE_PREFIX + name, m, torch.float32, leaf_k):
            out.append(sm90.ROUTE_PREFIX + name)
    # token-padded variants where the last token tile is partial (route / pair / split launch the GEMM with the
    # padded TMA extent; the direct push epilogue gains nothing)
    pads = []
    for name in out:
        if name.startswith((sm90.ROUTE_PREFIX, sm90.PAIR_PREFIX, sm90.SPLIT_PREFIX)):
            c = seg._CONFIGS[sm90._base_config(name)]
            if M and M % (c.block_n if c.swap else c.block_m):
                pads.append(sm90.PAD_PREFIX + name)
    return out + pads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", required=True, help="K_full,N:M1,M2,...;...")
    ap.add_argument("--out", default="")
    ap.add_argument("--top", type=int, default=0, help="also print the top-n per shape")
    a = ap.parse_args()
    world, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", device_id=dev)
    group = dist.group.WORLD
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    from pik import owner  # type: ignore
    from pik.plan import ReductionPlan  # type: ignore

    from isoexec.ops.mm.mm_sm90 import ops as sm90
    from isoexec.ops.mm.mm_sm90 import segments as seg
    from isoexec.ops.norms.norms_sm90.ops import add_rms_norm_fused

    owner.set_enabled(True)
    st = owner.state(group, dev)
    owner.lamport_state(st, group, dev)
    plan = ReductionPlan(num_leaves=8, leaf_dtype=None)
    table = {}
    forced = {}
    orig = sm90._fused_table
    sm90._fused_table = lambda: forced  # noqa: E731
    for spec in a.shapes.split(";"):
        kn, ms = spec.split(":")
        K, N = map(int, kn.split(","))
        kl, m = K // world, 8 // world
        for M in map(int, ms.split(",")):
            torch.manual_seed(5)
            xs = torch.randn(M, kl, device=dev).bfloat16()
            ws = (torch.randn(N, kl, device=dev) * 0.02).bfloat16()
            r = torch.randn(M, N, device=dev).bfloat16()
            g = (torch.randn(N, device=dev) * 0.1).bfloat16()
            key = sm90.fused_plan_key(M, N, m, kl, world)

            def pair():
                h = owner.RootHandoff("tune")
                x = owner.row_parallel_deferred(xs, ws, None, plan=plan, tp_size=world, tp_rank=rank, k_full=K,
                                                group=group, out_dtype=torch.bfloat16, handoff=h)
                return owner.add_norm_deferred(x, r, g, 1e-6, norm_mode=2, impl="sm90_add_rms_v2",
                                               unfused=lambda a_, b_, c_, d_: add_rms_norm_fused(a_, b_, c_, d_, True),
                                               handoff=h)

            res = []
            for cand in candidates(sm90, seg, m, kl // m, M):
                forced.clear()
                forced[key] = cand
                ok = 1
                try:
                    if sm90.node_push_plan(M, N, m, kl, world) != cand:
                        ok = 0
                    else:
                        for _ in range(3):
                            pair()
                        c0 = owner.fused_counts()["calls"]
                        pair()
                        ok = int(owner.fused_counts()["calls"] - c0 == 1)
                except Exception:  # noqa: BLE001
                    ok = 0
                f = torch.tensor([ok], device=dev)
                dist.all_reduce(f, op=dist.ReduceOp.MIN)
                if not int(f):
                    continue
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    for _ in range(8):
                        pair()
                ts = []
                for _ in range(25):
                    dist.barrier()
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    gr.replay()
                    e.record()
                    e.synchronize()
                    ts.append(s.elapsed_time(e) * 1000 / 8)
                ts.sort()
                t = torch.tensor([ts[len(ts) // 2]], device=dev)
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                res.append((t.item(), cand))
                del gr
            res.sort()
            default = orig().get(key)
            table[key] = res[0][1]
            if rank == 0:
                top = ", ".join(f"{c} {t:.1f}" for t, c in res[: max(3, a.top)])
                print(f"{key} (M={M}): best {res[0][1]} {res[0][0]:.1f} us | {top}", flush=True)
    if rank == 0 and a.out:
        prev = {}
        if os.path.exists(a.out):
            with open(a.out) as f:
                prev = json.load(f).get("table", {})
        prev.update(table)
        with open(a.out, "w") as f:
            json.dump({"note": "fused row-parallel node plan per (M bucket, N, K_local, m, world); tune_rp_fused.py "
                               "on H100, whole fused pair timed in CUDA graphs; speed only (same bits)",
                       "table": dict(sorted(prev.items()))}, f, indent=1)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
