"""Multi-rank gate of the low-bit MoE trainer (``lowbit_training.ep_moe_train_lowbit``), one process per GPU:

    torchrun --standalone --nproc-per-node W \
        isoexec/ops/moe/deepseek_v41_sm100/tests/_lowbit_training_ep_child.py --out r.json

Every rank holds all experts for the reference (``moe_train_lowbit`` at EP = 1 on the concatenated batch). Checked on
every rank, at each M (ragged and empty home slices):

* the output and dx of this rank's home rows == EP = 1's rows, bit for bit;
* every owned routed expert's gradient == EP = 1's, bit for bit (the owner's rows keep global token order);
* the replicated router and shared-expert gradients (fixed EP-rank order sum) are identical on every rank, and close to
  EP = 1's (a different reduction tree over the token axis);
* a second backward repeats every gradient bit for bit.
Exit status 1 on any mismatch; the JSON receipt lists every failure and the relative errors.
"""
from __future__ import annotations

import argparse
import json
import os
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--ms", default="1,5,64,300,777")
    args = ap.parse_args()

    import torch
    import torch.distributed as dist

    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    W, R = dist.get_world_size(), dist.get_rank()
    dev = torch.device("cuda", local)
    group = dist.group.WORLD

    from isoexec.ops.moe import ep_fixed_order as epf
    from isoexec.ops.moe.deepgemm_sm100.mega_ep import home_slice
    from isoexec.ops.moe.deepseek_v41_sm100 import lowbit_training as LT
    from isoexec.ops.moe.deepseek_v41_sm100 import mega_lowbit as ml
    from isoexec.ops.moe.deepseek_v41_sm100.tests import _lowbit_case as C

    E, H, I, K, SCALE, L = 256, 1024, 512, 6, 1.5, C.LIMIT
    KW = dict(top_k=K, routed_scale=SCALE, limit=L)
    n = E // W
    ck = C.ckpt(E, H, I, 77, device=dev)
    p_all, p_loc = C.pack(ck), C.pack(C.local(ck, R, W))
    gu, dn = C.decoded_masters(ck)
    loc = list(range(R * n, (R + 1) * n)) + [E]
    gu_loc, dn_loc = gu[loc].contiguous(), dn[loc].contiguous()
    del ck
    g = torch.Generator(device=dev).manual_seed(9)
    rw = (torch.randn(E, H, generator=g, device=dev) * 0.05).bfloat16()
    rb = torch.randn(E, generator=g, device=dev) * 0.01
    ws1 = ml.Workspace.prepare(None, dev, E, K, H, I, rows_per_rank=1024)
    wsW = ml.Workspace.prepare(group, dev, E, K, H, I, rows_per_rank=512)
    comm, emap = epf.DistComm(group), epf.ExpertMap.contiguous(E, W)

    failures, errs = [], {}
    bits = lambda t: t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)  # noqa: E731

    def rel(a, b):
        a, b = a.double(), b.double()
        return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()

    def check(name, a, b):
        if not torch.equal(bits(a), bits(b)):
            failures.append(f"{name}: {int((bits(a) != bits(b)).sum())} elements differ")

    def same_everywhere(name, t):
        got = [torch.empty_like(t) for _ in range(W)]
        dist.all_gather(got, t.contiguous())
        if not all(torch.equal(bits(x), bits(got[0])) for x in got):
            failures.append(f"{name}: ranks disagree")

    def ep1(x, dy):
        leaves = [t.detach().clone().requires_grad_(True) for t in (x, rw, gu, dn)]
        y = LT.moe_train_lowbit(leaves[0], leaves[1], rb, leaves[2], leaves[3], p_all, ws1, **KW)
        y.backward(dy)
        return (y.detach(), *(t.grad for t in leaves))

    def epw(x, dy):
        leaves = [t.detach().clone().requires_grad_(True) for t in (x, rw, gu_loc, dn_loc)]
        y = LT.ep_moe_train_lowbit(leaves[0], leaves[1], rb, leaves[2], leaves[3], p_loc, wsW, emap=emap, comm=comm,
                                   **KW)
        y.backward(dy)
        return (y.detach(), *(t.grad for t in leaves))

    try:
        for M in [int(m) for m in args.ms.split(",")]:
            x = (torch.randn(M, H, device=dev) * 2).bfloat16()
            dy = torch.randn(M, H, device=dev).bfloat16()
            for t in (x, dy):
                dist.broadcast(t, 0)
            y1, dx1, drw1, dgu1, ddn1 = ep1(x, dy)
            lo, hi = home_slice(M, W, R)
            y, dx, drw, dgu, ddn = epw(x[lo:hi].contiguous(), dy[lo:hi].contiguous())
            check(f"M={M} y", y, y1[lo:hi])
            check(f"M={M} dx", dx, dx1[lo:hi])
            check(f"M={M} routed gate_up", dgu[:n], dgu1[R * n:(R + 1) * n])
            check(f"M={M} routed down", ddn[:n], ddn1[R * n:(R + 1) * n])
            for name, t in (("router", drw), ("shared gate_up", dgu[n]), ("shared down", ddn[n])):
                same_everywhere(f"M={M} {name}", t)
            errs[M] = dict(router=rel(drw, drw1), shared_gate_up=rel(dgu[n], dgu1[E]), shared_down=rel(ddn[n], ddn1[E]))
            if max(errs[M].values()) > 1e-2:
                failures.append(f"M={M} replicated gradients far from EP = 1: {errs[M]}")
            again = epw(x[lo:hi].contiguous(), dy[lo:hi].contiguous())
            for name, a, b in zip(("dx", "router", "gate_up", "down"), again[1:], (dx, drw, dgu, ddn)):
                check(f"M={M} repeat {name}", a, b)
            torch.cuda.synchronize()
    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()

    every = [None] * W
    dist.all_gather_object(every, failures)
    failures = [f"rank {r}: {f}" for r, fs in enumerate(every) for f in fs]
    receipt = dict(world=W, failures=failures, replicated_rel_vs_ep1=errs)
    if R == 0:
        print(json.dumps(receipt, indent=1), flush=True)
        if args.out:
            with open(args.out, "w") as f:
                json.dump(receipt, f, indent=1)
    dist.barrier()
    dist.destroy_process_group()
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
