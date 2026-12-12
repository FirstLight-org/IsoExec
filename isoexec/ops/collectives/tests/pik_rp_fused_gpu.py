#!/usr/bin/env python
"""Fused row-parallel reduction (GEMM push epilogue + prepushed Lamport add+RMSNorm): contract battery, multi-GPU.

pik/owner.py ``row_parallel_deferred`` / ``add_norm_deferred`` with the fused class (K1 = mm_sm90 push epilogue or a
pushing combine, K2 = owner_lamport.cu two-shot with ``prepushed``). Every check is bitwise:

1. contract at the RL sites (fp32_G8 recipe), M over decode sizes and tails: fused (y, h) == unfused deferred pair
   == TP=1 row-parallel + add_rms_norm (TP-equality); each rank's result equal across ranks; repeat-run equal;
2. arrival order: one rank delayed before K1, or between K1 and K2 (its K2 starts late while peers' K2 already
   poll), rotating which rank, both signs;
3. batch invariance: rows of a fused call at M == the same rows run alone / in another batch size;
4. root variant (a consumer the fused norm does not reproduce): K2 without the norm writes the root, then the
   bound unfused norm -- equal to the unfused path;
5. generation interleave: fused calls mixed with plain Lamport all-reduces of other sizes (the shared 3-generation
   counter and re-arm), many rounds;
6. CUDA graph: the fused pair captured and replayed with new operands == eager;
7. the class was really fused (counters), and refusing fusion (ISOEXEC_PIK_RP_FUSED=0) gives the same bits.

    python isoexec/ops/collectives/tests/pik_rp_fused_gpu.py --world 8
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, *[".."] * 4))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

# (K_full, N) of the RL row-parallel sites: 35B o_proj / GDN out, 35B shared fc2, 27B o_proj / GDN out, 27B down
SITES = {"35b_o": (4096, 2048), "35b_fc2": (512, 2048), "27b_o": (6144, 5120), "27b_down": (17408, 5120)}
M_POINTS = (1, 3, 64, 72, 80, 100, 128, 129, 256, 280, 512, 812)
EPS = 1e-6


def _bits(t):
    t = t.contiguous()
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _diff(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return -1
    return int((_bits(a) != _bits(b)).sum())


def _add_rms(x, r, w, zc):
    from isoexec.ops.norms.norms_sm90.ops import add_rms_norm_fused

    return add_rms_norm_fused(x, r, w, EPS, zc)


def _operands(K, N, M, seed, dev):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16, generator=g)
    w = (torch.randn(N, K, device=dev, dtype=torch.bfloat16, generator=g) * 0.02).to(torch.bfloat16)
    r = torch.randn(M, N, device=dev, dtype=torch.bfloat16, generator=g)
    gm = (torch.randn(N, device=dev, generator=g) * 0.1).to(torch.bfloat16)
    return x, w, r, gm


def _sleep_us(us):
    if us > 0:
        torch.cuda._sleep(int(us * 1500))  # ~1.5 cycles/ns at H100 clocks; only the order matters


def worker(rank, world, port, args):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)
    group = dist.group.WORLD
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    from pik import owner  # type: ignore
    from pik.linear import row_parallel_linear  # type: ignore
    from pik.plan import ReductionPlan  # type: ignore

    owner.set_enabled(True)
    owner.reset()
    st = owner.state(group, dev)
    assert st is not None and st.transport == "p2p", "owner p2p path did not engage"
    cfg = owner.lamport_state(st, group, dev)
    assert cfg is not None and cfg.arnorm, "Lamport + fused norm did not engage"
    plan = ReductionPlan(num_leaves=8, leaf_dtype=None)
    fails = checks = 0

    def check(tag, got, ref):
        nonlocal fails, checks
        d = _diff(got, ref)
        checks += 1
        if d:
            fails += 1
            print(f"[rank {rank}] FAIL {tag}: {d if d >= 0 else 'shape/dtype'} differ", flush=True)

    def shard(x, w, K):
        kl = K // world
        return x[:, rank * kl:(rank + 1) * kl].contiguous(), w[:, rank * kl:(rank + 1) * kl].contiguous()

    def pair(xs, ws, K, r, g, *, impl="sm90_add_rms_v1", pre_us=0.0, mid_us=0.0, handoff=None):
        handoff = handoff or owner.RootHandoff("fused-battery")
        _sleep_us(pre_us)
        x = owner.row_parallel_deferred(xs, ws, None, plan=plan, tp_size=world, tp_rank=rank, k_full=K,
                                        group=group, out_dtype=torch.bfloat16, handoff=handoff)
        assert x is not None, "the deferral did not apply"
        _sleep_us(mid_us)
        return owner.add_norm_deferred(x, r, g, EPS, norm_mode=1, impl=impl,
                                       unfused=lambda a, b, c, d: _add_rms(a, b, c, False), handoff=handoff)

    def same_on_all_ranks(tag, t):
        allv = [torch.empty_like(t) for _ in range(world)]
        dist.all_gather(allv, t.contiguous(), group=group)
        for i, o in enumerate(allv):
            check(f"{tag} rank {i} vs rank 0", o, allv[0])

    m_points = M_POINTS if not args.quick else (3, 64, 129, 812)
    for sname, (K, N) in SITES.items():
        for M in m_points:
            x, w, r, g = _operands(K, N, M, 1000 + M + K, dev)
            xs, ws = shard(x, w, K)
            ref1 = row_parallel_linear(x, w, None, plan=plan, tp_size=1, k_full=K, out_dtype=torch.bfloat16)
            ry, rh = _add_rms(ref1, r.clone(), g, False)
            os.environ["ISOEXEC_PIK_RP_FUSED"] = "0"
            uy, uh = pair(xs, ws, K, r.clone(), g)
            os.environ["ISOEXEC_PIK_RP_FUSED"] = "1"
            check(f"{sname} M={M} unfused y vs TP1", uy, ry)
            check(f"{sname} M={M} unfused h vs TP1", uh, rh)
            c0 = owner.fused_counts()["calls"]
            outs = []
            for it in range(args.repeat):
                who = it % world
                pre = 30.0 if (it % 3 == 1 and rank == who) else 0.0
                mid = 30.0 if (it % 3 == 2 and rank == who) else 0.0
                y, h = pair(xs, ws, K, r.clone(), g, pre_us=pre, mid_us=mid)
                check(f"{sname} M={M} it={it} fused y vs TP1", y, ry)
                check(f"{sname} M={M} it={it} fused h vs TP1", h, rh)
                outs.append(y)
            fused_n = owner.fused_counts()["calls"] - c0
            expect = owner._fused_class(cfg, plan, 1, torch.float32, M, N, 8 // world, xs, K, world) is not None
            if rank == 0 and M == m_points[0]:
                print(f"[rank 0] {sname}: fused class at M={M}: {expect}", flush=True)
            if expect and fused_n < args.repeat - 1:  # the first call may be the admission (unfused + compare)
                fails += 1
                print(f"[rank {rank}] FAIL {sname} M={M}: only {fused_n}/{args.repeat} calls fused", flush=True)
            same_on_all_ranks(f"{sname} M={M} y", outs[-1])
            # 3. batch invariance: the first rows alone, and inside a smaller batch
            for sub in sorted({1, max(1, M // 2)}):
                if sub >= M:
                    continue
                y2, h2 = pair(xs[:sub].contiguous(), ws, K, r[:sub].clone(), g)
                check(f"{sname} M={M} rows[:{sub}] y batch-invariant", y2, ry[:sub])
                check(f"{sname} M={M} rows[:{sub}] h batch-invariant", h2, rh[:sub])
            # 4. root variant (a norm program the fused epilogue does not reproduce)
            y3, h3 = pair(xs, ws, K, r.clone(), g, impl="other_norm")
            check(f"{sname} M={M} root-variant y", y3, ry)
            check(f"{sname} M={M} root-variant h", h3, rh)
        print(f"[rank {rank}] {sname}: {checks} checks, {fails} fails", flush=True)

    # 5. generation interleave with plain Lamport all-reduces of other sizes
    K, N = SITES["35b_o"]
    x, w, r, g = _operands(K, N, 64, 7, dev)
    xs, ws = shard(x, w, K)
    ref1 = row_parallel_linear(x, w, None, plan=plan, tp_size=1, k_full=K, out_dtype=torch.bfloat16)
    ry, rh = _add_rms(ref1, r.clone(), g, False)
    for it in range(args.interleave):
        y, h = pair(xs, ws, K, r.clone(), g, mid_us=20.0 if rank == it % world else 0.0)
        check(f"interleave it={it} y", y, ry)
        mm = (1, 3, 40, 200)[it % 4]
        p = torch.randn(1, mm, 2048, device=dev).float()
        got = owner.lamport_all_reduce(p, group, torch.bfloat16, st=st)
        if got is not None:
            want = owner.legacy(p.reshape(1, -1), group, torch.bfloat16).view(mm, 2048)
            check(f"interleave it={it} plain lamport M={mm}", got, want)

    # 6. CUDA graph: capture the fused pair (class admitted above), replay with new operands
    for sname in ("35b_o", "27b_o"):
        K, N = SITES[sname]
        M = 64
        x, w, r, g = _operands(K, N, M, 77, dev)
        xs, ws = shard(x, w, K)
        sx, sr = xs.clone(), r.clone()
        pair(sx, ws, K, sr.clone(), g)  # warm (admitted class)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.cuda.graph(graph, stream=s):
                gy, gh = pair(sx, ws, K, sr, g)
        torch.cuda.current_stream().wait_stream(s)
        for t in range(args.graph_trials):
            x2, _, r2, _ = _operands(K, N, M, 500 + t, dev)
            xs2, _ = shard(x2, w, K)
            sx.copy_(xs2)
            sr.copy_(r2)
            graph.replay()
            ref1 = row_parallel_linear(x2, w, None, plan=plan, tp_size=1, k_full=K, out_dtype=torch.bfloat16)
            ry, rh = _add_rms(ref1, r2.clone(), g, False)
            check(f"graph {sname} trial {t} y", gy, ry)
            check(f"graph {sname} trial {t} h", gh, rh)

    torch.cuda.synchronize()
    print(f"[rank {rank}] fused counts {owner.fused_counts()} lamport {owner.lamport_counts()}", flush=True)
    print(f"[rank {rank}] TOTAL {checks} checks, {fails} fails", flush=True)
    t = torch.tensor([fails], device=dev)
    dist.all_reduce(t)
    dist.barrier()
    dist.destroy_process_group()
    if int(t[0]):
        sys.exit(1)


def _port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeat", type=int, default=6)
    ap.add_argument("--interleave", type=int, default=64)
    ap.add_argument("--graph-trials", type=int, default=4)
    args = ap.parse_args()
    os.environ.setdefault("ISOEXEC_PIK_OWNER_AR", "1")
    t0 = time.time()
    mp.spawn(worker, args=(args.world, _port(), args), nprocs=args.world, join=True)
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
