#!/usr/bin/env python
"""Bitwise battery for the flat owner kernel (pik/owner.py ``flat_*``, csrc/owner_flat.cu).

Multi-rank (``--world N``, one GPU per rank): every branch (one-shot, two-shot, tiled two-shot, reduce-scatter,
tiled reduce-scatter; multicast and unicast pushes) equals the legacy pik tree (``owner.legacy``) and the local
kernel (``owner.reduce_local``) on: the rank's FP32 shard roots of 8 seeded leaves (and the 8-leaf adjacent tree, so
every TP degree gives the same bits), raw fp32 bit patterns including every NaN equal to the sentinel, signed zeros,
infinities and subnormals; repeated calls and CUDA-graph replays interleaved with eager calls of other sizes (the
generations rotate through both); rank skew; and sub-batches (independent(m)).

    CUDA_VISIBLE_DEVICES=0,1 python isoexec/ops/collectives/tests/pik_owner_flat_gpu.py --world 2
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python isoexec/ops/collectives/tests/pik_owner_flat_gpu.py --world 8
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

D_MAX = 8
SHAPES = [(1, 2048), (3, 5120), (8, 4096), (64, 2048), (80, 5120), (129, 2048), (512, 2048), (1000, 4096),
          (2048, 5120), (4096, 2048)]


def _bits(t):
    t = t.contiguous()
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _tree(xs):
    xs = list(xs)
    while len(xs) > 1:
        xs = [xs[i] + xs[i + 1] for i in range(0, len(xs), 2)]
    return xs[0]


def _leaves(M, N, dev, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    L = torch.randn((D_MAX, M, N), generator=g, device=dev)
    L *= torch.exp2(torch.randint(-20, 21, (D_MAX, 1, N), generator=g, device=dev).float())
    return L


def _raw(M, N, dev, seed, rank):
    """Raw fp32 bit patterns: sentinel NaNs, other NaNs, +-0, +-inf, subnormals, ordinary values."""
    g = torch.Generator(device=dev).manual_seed(seed * 31 + rank)
    t = torch.randint(-(2 ** 31), 2 ** 31 - 1, (M, N), generator=g, device=dev, dtype=torch.int64).to(torch.int32)
    specials = torch.tensor([-1, 0x7FFFFFFF, 0x7FC00000, 0, -(2 ** 31), 0x7F800000, -8388608, 1, 0x007FFFFF,
                             -2147483647], dtype=torch.int32, device=dev)
    pick = torch.randint(0, 4, (M, N), generator=g, device=dev) == 0
    idx = torch.randint(0, specials.numel(), (M, N), generator=g, device=dev)
    t = torch.where(pick, specials[idx], t)
    return t.view(torch.float32)


def _worker(rank, world, port, q):
    try:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
        # the kernel is checked at every size: lift the RS speed ceiling (the decline path is checked separately)
        os.environ["ISOEXEC_PIK_OWNER_FLAT_RS_MAX_KB"] = str(1 << 30)
        os.environ["ISOEXEC_PIK_OWNER_FLAT_AR_SKIP_KB"] = "0:0"
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)
        group = dist.new_group(list(range(world)))
        from isoexec.ops.collectives.pik_bootstrap import ensure_pik

        ensure_pik()
        import pik.owner as owner  # type: ignore

        fails = []
        st = owner.state(group, dev)
        cfg = owner.flat_state(st, group, dev)
        assert cfg is not None, "flat kernel refused"
        m = D_MAX // world

        def check(name, got, want):
            bad = int((_bits(got) != _bits(want)).sum()) if got.shape == want.shape else -1
            t = torch.tensor([bad], device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
            if t.item():
                fails.append(f"{name}: {t.item()} elements differ")

        for si, (M, N) in enumerate(SHAPES):
            for kind in ("leaves", "raw"):
                if kind == "leaves":
                    L = _leaves(M, N, dev, 51 + si)
                    part = _tree(L[rank * m:(rank + 1) * m]).contiguous()
                    oracle = _tree(L).to(torch.bfloat16)
                else:
                    part = _raw(M, N, dev, 51 + si, rank)
                    oracle = None
                staged = part.view(1, M, N)
                legacy = owner.legacy(staged.reshape(1, -1), group, torch.bfloat16).view(M, N)
                allp = [torch.empty_like(part) for _ in range(world)]
                dist.all_gather(allp, part, group=group)
                local = owner.reduce_local([p.view(1, -1) for p in allp], torch.bfloat16).view(M, N)
                check(f"{kind} {M}x{N} legacy==local", legacy, local)
                if oracle is not None:
                    check(f"{kind} {M}x{N} legacy==8-leaf oracle", legacy, oracle)
                got = owner.flat_all_reduce(staged, group, torch.bfloat16, st=st)
                if got is None:
                    fails.append(f"{kind} {M}x{N}: flat AR refused")
                    continue
                check(f"{kind} {M}x{N} flat AR", got, legacy)
                for rep in range(3):  # generations rotate
                    if rank == rep % world:
                        time.sleep(0.002)  # rank skew
                    check(f"{kind} {M}x{N} flat AR repeat {rep}", owner.flat_all_reduce(staged, group,
                                                                                          torch.bfloat16, st=st), legacy)
                got32 = owner.flat_all_reduce(staged, group, torch.float32, st=st)
                check(f"{kind} {M}x{N} flat AR fp32 root", got32,
                      owner.legacy(staged.reshape(1, -1), group, torch.float32).view(M, N))
                if M % world == 0 and (M * N // world) % 8 == 0:
                    rs = owner.flat_reduce_scatter(part, group, torch.bfloat16, st=st)
                    check(f"{kind} {M}x{N} flat RS", rs, legacy.view(world, M // world, N)[rank])
                for k in sorted({1, M // 2, M - 1}):
                    if 0 < k < M:
                        sub = part[:k].contiguous().view(1, k, N)
                        check(f"{kind} {M}x{N} sub-batch {k}", owner.flat_all_reduce(sub, group, torch.bfloat16,
                                                                                      st=st), legacy[:k])
        # RS speed ceiling: at or above cfg.rs_max the flat RS declines (None) and the caller's tree RS runs
        cfg = owner.flat_state(st, group, dev)
        keep, cfg.rs_max = cfg.rs_max, 16 * 2048 * 4
        p16 = torch.zeros(16, 2048, device=dev)
        check_none = owner.flat_reduce_scatter(p16, group, torch.bfloat16, st=st)
        cfg.rs_max = keep
        if check_none is not None:
            raise AssertionError("flat RS at the ceiling did not decline")
        keep, cfg.ar_skip = cfg.ar_skip, (0, 1 << 40)   # AR speed window: inside it the flat AR declines
        check_none = owner.flat_all_reduce(p16.view(1, 16, 2048), group, torch.bfloat16, st=st)
        cfg.ar_skip = keep
        if check_none is not None:
            raise AssertionError("flat AR inside the skip window did not decline")
        # CUDA graphs interleaved with eager calls of other sizes
        L = _leaves(512, 2048, dev, 7)
        part = _tree(L[rank * m:(rank + 1) * m]).contiguous().view(1, 512, 2048)
        small = part[:, :17].contiguous()
        ref = owner.legacy(part.reshape(1, -1), group, torch.bfloat16).view(512, 2048)
        ref_s = owner.legacy(small.reshape(1, -1), group, torch.bfloat16).view(17, 2048)
        owner.flat_all_reduce(part, group, torch.bfloat16, st=st)
        owner.flat_all_reduce(small, group, torch.bfloat16, st=st)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs = [owner.flat_all_reduce(part if i % 2 == 0 else small, group, torch.bfloat16, st=st)
                    for i in range(5)]
        for it in range(4):
            g.replay()
            e = owner.flat_all_reduce(small if it % 2 else part, group, torch.bfloat16, st=st)
            check(f"graph eager {it}", e, ref_s if it % 2 else ref)
            torch.cuda.synchronize()
            for i, o in enumerate(outs):
                check(f"graph replay {it} call {i}", o, ref if i % 2 == 0 else ref_s)
        q.put((rank, fails, owner.flat_counts()))
        dist.barrier()
        dist.destroy_process_group()
    except Exception as e:  # noqa: BLE001
        import traceback

        q.put((rank, [f"raised {e!r}\n{traceback.format_exc()}"], {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=2)
    a = ap.parse_args()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, a.world, port, q)) for r in range(a.world)]
    for p in procs:
        p.start()
    res = [q.get(timeout=1800) for _ in procs]
    for p in procs:
        p.join(60)
    bad = [f for _, fs, _ in res for f in fs]
    counts = [c for r, _, c in res if r == 0]
    print("flat counts (rank 0):", counts)
    if bad:
        print("FAIL\n" + "\n".join(sorted(set(bad))[:40]))
        sys.exit(1)
    print(f"PASS world={a.world} (flat AR / RS / fp32 root / sub-batches / graphs == legacy tree == 8-leaf oracle)")


if __name__ == "__main__":
    main()
