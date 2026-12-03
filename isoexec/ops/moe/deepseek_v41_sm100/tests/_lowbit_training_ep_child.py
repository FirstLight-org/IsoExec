"""Multi-rank gate of the low-bit MoE trainer (``lowbit_training.ep_moe_train_lowbit``), one process per GPU:

    torchrun --standalone --nproc-per-node W \
        isoexec/ops/moe/deepseek_v41_sm100/tests/_lowbit_training_ep_child.py --out r.json

Every rank holds all experts for the reference (``moe_train_lowbit`` at EP = 1 on the concatenated batch). Checked on
every rank, at each M (ragged and empty home slices):

* the output and dx of this rank's home rows == EP = 1's rows, bit for bit;
* every owned routed expert's gradient == EP = 1's, bit for bit (the owner's rows keep global token order);
* the replicated router and shared-expert gradients (fixed EP-rank order sum) are identical on every rank, and close to
  EP = 1's (a different reduction tree over the token axis);
* the replicated-input transport (``mega_lowbit.ReplicatedWorkspace``, M <= REPLICATED_ROWS: every row on every rank)
  == the dispatch transport on the home slices, bit for bit: y, dx, the router, routed and shared gradients;
* a second backward repeats every gradient bit for bit;
* the trainer's per-step EP sum (``ep_step_sum``: the router and shared-expert Parameters registered and planned
  per step, the masters' stacked copies as operands): y, dx and the owned experts unchanged;
  the router's FP32 partial lands in its ``main_grad``, the shared expert's BF16 partial goes to autograd, and after
  ``sum_main_grads`` both are the rank-ordered FP32 sums whose one BF16 rounding is the in-backward sum's bits.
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
    codes_all, codes_loc = C.codes(ck), C.codes(C.local(ck, R, W))
    del ck
    g = torch.Generator(device=dev).manual_seed(9)
    rw = (torch.randn(E, H, generator=g, device=dev) * 0.05).bfloat16()
    rb = torch.randn(E, generator=g, device=dev) * 0.01
    ws1 = ml.Workspace.prepare(None, dev, E, K, H, I, rows_per_rank=1024)
    wsW = ml.Workspace.prepare(group, dev, E, K, H, I, rows_per_rank=512)
    wsR = ml.ReplicatedWorkspace.prepare(group, dev, E, K, H, I, rows_per_rank=ml.REPLICATED_ROWS)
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
        y = LT.moe_train_lowbit(leaves[0], leaves[1], rb, leaves[2], leaves[3], p_all, ws1, codes=codes_all, **KW)
        y.backward(dy)
        return (y.detach(), *(t.grad for t in leaves))

    def epw_per_step(x, dy):
        """One microbatch as the trainer runs it with the per-step EP sum: every local expert's masters as
        Parameters, the operands their stacked copies (``packing.stacked``), the router and the shared expert
        registered and planned per step. ``(y, dx, d_gu, d_dn, partials, sums)``: the masters' gradients restacked,
        and the FP32 main_grads of router, shared w1, w3, w2 before and after the step's sum."""
        from isoexec.ops.collectives import ep_step_sum
        from isoexec.ops.moe.deepseek_v41_sm100.packing import stacked

        experts = [tuple(torch.nn.Parameter(t.detach().clone()) for t in (gu_loc[e, :I], gu_loc[e, I:], dn_loc[e]))
                   for e in range(n + 1)]
        router = torch.nn.Parameter(rw.detach().clone())
        params = [router, *experts[-1]]
        for p in params:
            p.main_grad = torch.zeros(p.shape, dtype=torch.float32, device=dev)
            p.grad_added_to_main_grad = False
        holder = torch.nn.Module()
        holder.params = torch.nn.ParameterList(params)
        ep_step_sum.register(params, group)
        plan = ep_step_sum.plan([holder])
        if plan.mode != ep_step_sum.PER_STEP:
            raise RuntimeError(f"per-step plan did not resolve: {plan}")
        gl = stacked([p for w1, w3, _ in experts for p in (w1, w3)], tuple(gu_loc.shape), 2)
        dl = stacked([w2 for _, _, w2 in experts], tuple(dn_loc.shape), 1)
        xl = x.detach().clone().requires_grad_(True)
        y = LT.ep_moe_train_lowbit(xl, router, rb, gl, dl, p_loc, wsW, codes=codes_loc, emap=emap, comm=comm, **KW)
        y.backward(dy)
        for p in experts[-1]:
            p.main_grad.add_(p.grad)                 # DDP's hook: the shared expert's BF16 partial, widened
        partials = [p.main_grad.clone() for p in params]
        ep_step_sum.sum_main_grads(plan.sites)
        d_gu = torch.stack([torch.cat((w1.grad, w3.grad)) for w1, w3, _ in experts])
        d_dn = torch.stack([w2.grad for _, _, w2 in experts])
        return y.detach(), xl.grad, d_gu, d_dn, partials, [p.main_grad for p in params]

    def epw(x, dy, ws=None, homes=None):
        leaves = [t.detach().clone().requires_grad_(True) for t in (x, rw, gu_loc, dn_loc)]
        y = LT.ep_moe_train_lowbit(leaves[0], leaves[1], rb, leaves[2], leaves[3], p_loc, ws or wsW, codes=codes_loc,
                                   emap=emap, comm=comm, homes=homes, **KW)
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
            if 1 <= M <= ml.REPLICATED_ROWS:
                # the replicated-input transport: every row on every rank, the backward on this rank's home slice
                spans = [home_slice(M, W, r) for r in range(W)]
                ry, rdx, rrw, rgu, rdn = epw(x, dy, wsR, (spans, R, group))
                check(f"M={M} replicated y", ry[lo:hi], y)
                check(f"M={M} replicated dx", rdx[lo:hi], dx)
                for name, a, b in (("router", rrw, drw), ("gate_up", rgu, dgu), ("down", rdn, ddn)):
                    check(f"M={M} replicated {name}", a, b)
                same_everywhere(f"M={M} replicated y", ry)
                same_everywhere(f"M={M} replicated dx", rdx)
            again = epw(x[lo:hi].contiguous(), dy[lo:hi].contiguous())
            for name, a, b in zip(("dx", "router", "gate_up", "down"), again[1:], (dx, drw, dgu, ddn)):
                check(f"M={M} repeat {name}", a, b)
            py, pdx, pgu, pdn, partials, sums = epw_per_step(x[lo:hi].contiguous(), dy[lo:hi].contiguous())
            check(f"M={M} per-step y", py, y)
            check(f"M={M} per-step dx", pdx, dx)
            check(f"M={M} per-step routed gate_up", pgu[:n], dgu[:n])
            check(f"M={M} per-step routed down", pdn[:n], ddn[:n])
            for name, t, ref in zip(("router", "shared w1", "shared w3", "shared w2"), sums,
                                    (drw, dgu[n, :I], dgu[n, I:], ddn[n])):
                same_everywhere(f"M={M} per-step {name}", t)
                # + 0 equates the zeros' signs: main_grad starts at +0, the in-backward sum at the first partial
                check(f"M={M} per-step {name} rounded once", t.to(torch.bfloat16) + 0, ref + 0)
            from isoexec.ops.collectives.ordered_sum import sum_partials
            for name, part, t in zip(("router", "shared w1", "shared w3", "shared w2"), partials, sums):
                got = [torch.empty_like(part) for _ in range(W)]
                dist.all_gather(got, part)
                check(f"M={M} per-step {name} = rank-ordered FP32 sum of the partials", t, sum_partials(got))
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
