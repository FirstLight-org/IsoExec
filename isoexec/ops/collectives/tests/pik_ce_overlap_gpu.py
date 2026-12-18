#!/usr/bin/env python
"""Bitwise battery for the large-M overlapped row-parallel site (pik/ce_overlap.py, mm_sm90_rp_overlap.cuh).

Multi-rank (``--world N``, one GPU per rank). Every call must equal, bit for bit, the TP1 site on the full
operands (the policy tree over 8 fp32 leaves + one bf16 RNE; TP invariance makes it every TP size's answer)
and the serial owner site (``ISOEXEC_PIK_CE_OVERLAP`` path declined). Covered: M not a multiple of the chunk
or of W, partial last owner blocks, chunk counts below and above the slot count (slot reuse), a site that
grows the symmetric buffers, repeated calls interleaved with other shapes, rank skew (one rank sleeps before
its call), operands with infinities (NaN / inf roots), and the routing through ``bind_row_parallel``.

    CUDA_VISIBLE_DEVICES=0,1 python isoexec/ops/collectives/tests/pik_ce_overlap_gpu.py --world 2
"""

from __future__ import annotations

import argparse
import os
import socket
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, *[".."] * 4))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

BF16, FP32 = torch.bfloat16, torch.float32
# (M, N, K): production rows (27B o_proj / down_proj, 35B o_proj) and odd M
SHAPES = [(2048, 5120, 6144), (4096, 5120, 6144), (3001, 2048, 4096), (8192, 2048, 4096), (5000, 5120, 17408),
          (2048, 2048, 4096), (16384, 5120, 6144)]


def _bits(t):
    return t.contiguous().view(torch.int16)


def _operands(M, N, K, dev, seed, inf=False):
    g = torch.Generator(device=dev).manual_seed(seed)
    w = torch.randn(N, K, device=dev, generator=g).to(BF16)
    x = torch.randn(M, K, device=dev, generator=g)
    x *= torch.exp2(torch.randint(-6, 7, (M, 1), generator=g, device=dev).float())
    x = x.to(BF16)
    if inf:
        x[::97, ::13] = float("inf")
        x[5::101, 7::17] = float("-inf")
    return x, w


def _worker(rank, world, port, out_q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    group = dist.group.WORLD
    from isoexec.ops.collectives import tp_tree
    from isoexec.ops.collectives.pik import ce_overlap as ce
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    pik = ensure_pik()
    from pik.linear import row_parallel_linear

    fails = []
    site = tp_tree.bind_row_parallel(tp_group=group, site="ce.test")
    order = SHAPES + SHAPES[::-1][:3]
    for i, (M, N, K) in enumerate(order):
        for inf in ((False, True) if i == 0 else (False,)):
            x, w = _operands(M, N, K, dev, 1000 + i, inf)
            kl = K // world
            xs = x[:, rank * kl:(rank + 1) * kl].contiguous()
            ws = w[:, rank * kl:(rank + 1) * kl].contiguous()
            plan = tp_tree.site_plan(pik.ReductionPlan(num_leaves=8, leaf_dtype=FP32), K, N)
            ref = row_parallel_linear(x, w, plan=plan, tp_size=1, tp_rank=0, k_full=K, out_dtype=BF16)
            n0 = ce.COUNTS["sites"]
            if rank == 0 and i % 2:
                torch.cuda._sleep(20_000_000)  # rank skew: peers wait at the flag barriers
            got = site.fn(xs, ws)
            used = ce.COUNTS["sites"] - n0
            torch.cuda.synchronize()
            ok = torch.equal(_bits(got), _bits(ref))
            want_used = M >= ce._MIN_M[0] and world in ce._TP
            if not ok or used != int(want_used):
                bad = int((_bits(got) != _bits(ref)).sum())
                fails.append(f"M={M} N={N} K={K} inf={inf}: {bad} differing elements, overlap used {used}")
            again = site.fn(xs, ws)  # repeat (slots and epochs carried over from the previous call)
            torch.cuda.synchronize()
            if not torch.equal(_bits(again), _bits(ref)):
                fails.append(f"M={M} N={N} K={K} inf={inf}: repeat differs")
    t = torch.tensor([len(fails)], device=dev)
    dist.all_reduce(t)
    out_q.put((rank, fails, int(t.item()), dict(ce.COUNTS)))
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=2)
    a = ap.parse_args()
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=_worker, args=(r, a.world, port, q)) for r in range(a.world)]
    for p in ps:
        p.start()
    res = sorted(q.get() for _ in ps)
    for p in ps:
        p.join()
    total = res[0][2]
    for rank, fails, _, counts in res:
        for f in fails:
            print(f"rank {rank}: FAIL {f}")
    print(f"world {a.world}: {'PASS' if total == 0 else 'FAIL'} (counts rank0 {res[0][3]})")
    sys.exit(0 if total == 0 else 1)


if __name__ == "__main__":
    main()
