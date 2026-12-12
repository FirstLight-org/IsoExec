#!/usr/bin/env python
"""Fused row-parallel reduction: a consumer failure after the push is FATAL for the group, multi-GPU.

Once K1 (the push epilogue) has written the peers' wire slots, the generation is committed only by K2. If K2 does
not run, the stale wire would feed the next call's tree, so owner.py must never refuse or fall back there: it
poisons the group's Lamport buffers and raises, and every later call on the group raises (ProtocolPoisoned) instead
of returning data. Three scenarios, each in a fresh process group (the fault is injected on every rank, so no
peer's K2 is left spinning):

  steady    the class is admitted; K2 raises in a later call -> that call raises, the next call raises;
  admit     K2 raises inside the admission compare -> raises (no REFUSED verdict), the next call raises;
  abandon   a pair is pushed and its add+norm never runs -> the next row-parallel call raises.

    python isoexec/ops/collectives/tests/pik_rp_fused_poison_gpu.py --world 2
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

K, N, M, EPS = 4096, 2048, 64, 1e-6


def worker(rank, world, port, scenario, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), ISOEXEC_PIK_RP_FUSED="1")
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)
    group = dist.group.WORLD
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    from pik import owner  # type: ignore
    from pik.plan import ReductionPlan  # type: ignore

    from isoexec.ops.norms.norms_sm90.ops import add_rms_norm_fused

    owner.set_enabled(True)
    owner.reset()
    st = owner.state(group, dev)
    cfg = owner.lamport_state(st, group, dev)
    assert cfg is not None and cfg.arnorm, "Lamport + fused norm did not engage"
    plan = ReductionPlan(num_leaves=8, leaf_dtype=None)
    g = torch.Generator(device=dev).manual_seed(7)
    kl = K // world
    xs = torch.randn(M, kl, device=dev, dtype=torch.bfloat16, generator=g)
    ws = (torch.randn(N, kl, device=dev, generator=g) * 0.02).to(torch.bfloat16)
    r = torch.randn(M, N, device=dev, dtype=torch.bfloat16, generator=g)
    gm = (torch.randn(N, device=dev, generator=g) * 0.1).to(torch.bfloat16)
    unfused = lambda a, b, c, d: add_rms_norm_fused(a, b, c, EPS, False)  # noqa: E731

    def half1(h):
        x = owner.row_parallel_deferred(xs, ws, None, plan=plan, tp_size=world, tp_rank=rank, k_full=K,
                                        group=group, out_dtype=torch.bfloat16, handoff=h)
        assert x is not None, "the deferral did not apply"
        return x

    def pair():
        h = owner.RootHandoff("poison-test")
        x = half1(h)
        return owner.add_norm_deferred(x, r.clone(), gm, EPS, norm_mode=1, impl="sm90_add_rms_v2", unfused=unfused,
                                       handoff=h)

    def raises_poisoned(fn):
        try:
            out = fn()
        except owner.ProtocolPoisoned:
            return True
        torch.cuda.synchronize()
        del out
        return False

    real_k2 = owner._fused_k2

    def broken_k2(*a, **k):
        raise RuntimeError("injected K2 failure")

    errs = []
    if scenario in ("steady", "abandon"):
        for _ in range(3):  # admission, then fused calls
            pair()
        if owner.fused_counts()["calls"] < 1:
            errs.append("the fused class did not engage")
    if scenario == "steady":
        owner._fused_k2 = broken_k2
        if not raises_poisoned(pair):
            errs.append("K2 failure after the push did not raise ProtocolPoisoned")
        owner._fused_k2 = real_k2
    elif scenario == "admit":
        owner._fused_k2 = broken_k2
        rej = owner.fused_counts()["rejected"]
        if not raises_poisoned(pair):
            errs.append("K2 failure inside the admission compare did not raise ProtocolPoisoned")
        if owner.fused_counts()["rejected"] != rej:
            errs.append("the admission failure was recorded as a refusal")
        owner._fused_k2 = real_k2
    elif scenario == "abandon":
        h = owner.RootHandoff("poison-test")
        before = owner.fused_counts()["calls"]
        half1(h)  # K1 pushes; its add+norm never runs
        del before
        if not raises_poisoned(lambda: half1(h)):
            errs.append("an abandoned pushed pair did not poison the next row-parallel call")
    # every later call on the group must raise, never return data
    for _ in range(2):
        if not raises_poisoned(pair):
            errs.append("a call after the poison returned data")
    st2 = owner.state(group, dev)
    staged = torch.zeros(1, M, N, dtype=torch.bfloat16, device=dev)
    if not raises_poisoned(lambda: owner.lamport_all_reduce(staged, group, torch.bfloat16, st=st2)):
        errs.append("a plain Lamport all-reduce after the poison returned data")
    q.put((rank, scenario, errs))
    os._exit(0)  # the peers' kernels saw the same fault; skip the NCCL teardown of a poisoned group


def _port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--scenarios", default="steady,admit,abandon")
    args = ap.parse_args()
    ctx = mp.get_context("spawn")
    bad = 0
    for sc in args.scenarios.split(","):
        q = ctx.SimpleQueue()
        mp.spawn(worker, args=(args.world, _port(), sc, q), nprocs=args.world, join=True)
        for _ in range(args.world):
            rank, scenario, errs = q.get()
            for e in errs:
                print(f"[rank {rank}] FAIL {scenario}: {e}", flush=True)
            bad += len(errs)
            if not errs:
                print(f"[rank {rank}] ok {scenario}", flush=True)
    print(f"TOTAL {bad} fails", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
