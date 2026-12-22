#!/usr/bin/env python
"""Bitwise battery for the large-M overlapped row-parallel site (pik/ce_overlap.py, mm_sm90_rp_overlap.cuh).

Multi-rank (``--world N``, one GPU per rank). Every call must equal, bit for bit, the TP1 site on the full
operands (the policy tree over 8 fp32 leaves + one bf16 RNE; TP invariance makes it every TP size's answer)
and the serial owner site (``ISOEXEC_PIK_CE_OVERLAP`` path declined). Covered: M not a multiple of the chunk
or of W, partial last owner blocks, chunk counts below and above the slot count (slot reuse), a site that
grows the symmetric buffers, repeated calls interleaved with other shapes, rank skew (one rank sleeps before
its call), operands with infinities (NaN / inf roots), and the routing through ``bind_row_parallel`` (leg ``bits``).
The other legs (world 2, the TP size the site serves) check that the ranks enter and leave the site together; each call
must give the TP1 bits whichever site serves it, and no rank may hang (``--timeout``):

    min_m      The last rank's ISOEXEC_PIK_CE_MIN_M is above M: the group agrees first, so every rank leaves the site.
    skew       The last rank has made one symmetric setup its peer was not in: the first setup is refused on every rank.
    skew_grow  The same before a growth: the larger shape leaves the site, the shape that fits the old buffers stays.
    layout     One rank passes a strided activation: it is copied, every rank takes the site.

    CUDA_VISIBLE_DEVICES=0,1 python isoexec/ops/collectives/tests/pik_ce_overlap_gpu.py --world 2
"""

from __future__ import annotations

import argparse
import os
import queue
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


LEGS = ("bits", "min_m", "skew", "skew_grow", "layout")


def _leg_bits(rank, world, group, dev, fails):
    from isoexec.ops.collectives import tp_tree
    from isoexec.ops.collectives.pik import ce_overlap as ce
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    pik = ensure_pik()
    from pik.linear import row_parallel_linear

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


def _leg_together(leg, rank, world, group, dev, fails):
    from isoexec.ops.collectives import tp_tree
    from isoexec.ops.collectives.pik import ce_overlap as ce
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    pik = ensure_pik()
    from pik import allreduce as ar
    from pik.linear import row_parallel_linear

    serves = world in ce._TP

    def call(what, M, used, seed, N=2048, K=4096, strided=False):
        x, w = _operands(M, N, K, dev, seed)
        kl = K // world
        xs = x[:, rank * kl:(rank + 1) * kl].contiguous()
        ws = w[:, rank * kl:(rank + 1) * kl].contiguous()
        plan = tp_tree.site_plan(pik.ReductionPlan(num_leaves=8, leaf_dtype=FP32), K, N)
        ref = row_parallel_linear(x, w, plan=plan, tp_size=1, tp_rank=0, k_full=K, out_dtype=BF16)
        if strided:
            xs = xs.t().contiguous().t()
        n0 = ce.COUNTS["sites"]
        got = row_parallel_linear(xs, ws, plan=plan, tp_size=world, tp_rank=rank, k_full=K, group=group, out_dtype=BF16)
        torch.cuda.synchronize()
        bad = int((_bits(got) != _bits(ref)).sum())
        if bad or ce.COUNTS["sites"] - n0 != int(used and serves):
            fails.append(f"{leg}, {what}: {bad} differing elements, overlap used {ce.COUNTS['sites'] - n0}")

    def skew():
        if rank == world - 1:
            ar._RENDEZVOUS[0] += 1          # as after a setup with a subgroup the other ranks are not in

    if leg == "min_m":
        for i in range(2):
            call(f"M between the two floors (call {i})", 4096, False, 10)
        call("M above both floors", 8192, False, 11)
    elif leg == "skew":
        skew()
        for i in range(2):
            call(f"first setup refused (call {i})", 4096, False, 20)
    elif leg == "skew_grow":
        call("before the skew", 2048, True, 30, N=1024)
        skew()
        for i in range(2):
            call(f"growth refused (call {i})", 8192, False, 31)
            call(f"a shape that fits (call {i})", 2048, True, 30, N=1024)
    elif leg == "layout":
        call("every rank contiguous", 4096, True, 40)
        call("rank 0 strided", 4096, True, 40, strided=rank == 0)


def _worker(rank, world, port, leg, out_q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "8"         # the site needs more than one hardware queue
    if leg == "min_m" and rank == world - 1:
        os.environ["ISOEXEC_PIK_CE_MIN_M"] = "8192"
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    group = dist.group.WORLD
    from isoexec.ops.collectives.pik import ce_overlap as ce

    fails: list = []
    try:
        if leg == "bits":
            _leg_bits(rank, world, group, dev, fails)
        else:
            _leg_together(leg, rank, world, group, dev, fails)
    except Exception as e:  # noqa: BLE001 -- reported as a failure of the leg
        fails.append(f"{leg}: {type(e).__name__}: {str(e)[:300]}")
    t = torch.tensor([len(fails)], device=dev)
    dist.all_reduce(t)
    out_q.put((rank, fails, int(t.item()), dict(ce.COUNTS)))
    dist.destroy_process_group()


def run(world: int, leg: str, timeout: float) -> int:
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=_worker, args=(r, world, port, leg, q)) for r in range(world)]
    for p in ps:
        p.start()
    try:
        res = sorted(q.get(timeout=timeout) for _ in ps)
    except queue.Empty:
        for p in ps:
            if p.is_alive():
                p.kill()
        print(f"{leg} world {world}: FAIL (timed out after {timeout:.0f} s: a rank hung)")
        return 1
    for p in ps:
        p.join()
    total = res[0][2]
    for rank, fails, _, _ in res:
        for f in fails:
            print(f"rank {rank}: FAIL {f}")
    print(f"{leg} world {world}: {'PASS' if total == 0 else 'FAIL'} (counts rank0 {res[0][3]})")
    return 0 if total == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--leg", choices=LEGS + ("all",), default="all")
    ap.add_argument("--timeout", type=float, default=300)
    a = ap.parse_args()
    legs = LEGS if a.leg == "all" else (a.leg,)
    sys.exit(max(run(a.world, leg, a.timeout) for leg in legs))


if __name__ == "__main__":
    main()
