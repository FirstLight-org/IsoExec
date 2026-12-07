"""Multi-rank gate of the low-bit MoE trainer's ``mlp_chunks_for_training`` (``lowbit_training.ep_moe_train_lowbit``
with ``parts``), one process per GPU:

    torchrun --standalone --nproc-per-node W \\
        isoexec/ops/moe/deepseek_v41_sm100/tests/_lowbit_training_chunks_child.py --out r.json

Over both EP transports (the MegaMoE workspace over symmetric memory, one host; the fixed-order NCCL exchange, the
3x8 trainer's, any hosts) and for ragged home slices (a rank with no rows, ranks of different lengths, and the slice's
and the 3x8 recipe's SP rows per rank), at every ``parts`` of ``--parts`` (1, 2, a prime, 64, and more pieces than
any rank has rows, so some pieces are empty):

* the output == ``parts = 1``'s == EP = 1's rows (``moe_train_lowbit``, the engine's kernel on the concatenated
  batch), bit for bit;
* dx, the router gradient and every local master gradient (routed and shared) == ``parts = 1``'s, bit for bit;
* a second run repeats every tensor bit for bit;
* every EP rank makes the same number of collective calls, forward and backward, whatever its rows: ``parts``
  MegaMoE workspace calls, or ``parts`` fixed-order exchanges (the count all-to-all, then the rows', the ids' and the
  return all-to-all); the backward's exchange runs once per call;
* the trainer's per-step EP sum (``ep_step_sum``, router and shared expert registered and planned per step): the
  partials and the rank-ordered FP32 sums == ``parts = 1``'s, bit for bit, and the plan is ``per_step``.
Exit status 1 on any mismatch; the JSON receipt lists every failure and the call counts.
"""
from __future__ import annotations

import argparse
import json
import os
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--parts", default="1,2,7,64,1031")
    args = ap.parse_args()

    import torch
    import torch.distributed as dist

    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    W, R = dist.get_world_size(), dist.get_rank()
    dev = torch.device("cuda", local)
    group = dist.group.WORLD

    from isoexec.ops.collectives import ep_step_sum
    from isoexec.ops.moe import ep_fixed_order as epf
    from isoexec.ops.moe.deepseek_v41_sm100 import ep_lowbit
    from isoexec.ops.moe.deepseek_v41_sm100 import lowbit_training as LT
    from isoexec.ops.moe.deepseek_v41_sm100 import mega_lowbit as ml
    from isoexec.ops.moe.deepseek_v41_sm100.packing import stacked
    from isoexec.ops.moe.deepseek_v41_sm100.tests import _lowbit_case as C

    E, H, I, K, SCALE, L = 256, 1024, 512, 6, 1.5, C.LIMIT
    KW = dict(top_k=K, routed_scale=SCALE, limit=L)
    n = E // W
    ck = C.ckpt(E, H, I, 31, device=dev)
    p_all, p_loc = C.pack(ck), C.pack(C.local(ck, R, W))
    gu, dn = C.decoded_masters(ck)
    loc = list(range(R * n, (R + 1) * n)) + [E]
    gu_loc, dn_loc = gu[loc].contiguous(), dn[loc].contiguous()
    codes_all, codes_loc = C.codes(ck), C.codes(C.local(ck, R, W))
    del ck
    g = torch.Generator(device=dev).manual_seed(5)
    rw = (torch.randn(E, H, generator=g, device=dev) * 0.05).bfloat16()
    rb = torch.randn(E, generator=g, device=dev) * 0.01
    ws1 = ml.Workspace.prepare(None, dev, E, K, H, I, rows_per_rank=2048)
    wsW = ml.Workspace.prepare(group, dev, E, K, H, I, rows_per_rank=512)
    comm, emap = epf.DistComm(group), epf.ExpertMap.contiguous(E, W)
    fo = ep_lowbit.FixedOrder.prepare(comm, emap, K, dev, H, I)
    transports = {"mega_workspace": wsW, "fixed_order": fo}

    # call counters: MegaMoE launches (both transports reach ml.experts) and the exchange's all-to-alls
    counts = {"experts": 0, "a2a": 0, "counts": 0}
    real_experts, real_a2a, real_counts = ml.experts, comm.a2a, comm.counts_device

    def experts(*a, **k):
        counts["experts"] += 1
        return real_experts(*a, **k)

    def a2a(*a, **k):
        counts["a2a"] += 1
        return real_a2a(*a, **k)

    def counts_device(*a, **k):
        counts["counts"] += 1
        return real_counts(*a, **k)
    ml.experts, comm.a2a, comm.counts_device = experts, a2a, counts_device

    failures, calls = [], {}
    bits = lambda t: t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)  # noqa: E731

    def check(name, a, b):
        if a.shape != b.shape or not torch.equal(bits(a), bits(b)):
            failures.append(f"{name}: " + (f"shape {tuple(a.shape)} vs {tuple(b.shape)}" if a.shape != b.shape else
                                           f"{int((bits(a) != bits(b)).sum())} elements differ"))

    def ep1(x, dy):
        leaves = [t.detach().clone().requires_grad_(True) for t in (x, rw, gu, dn)]
        y = LT.moe_train_lowbit(leaves[0], leaves[1], rb, leaves[2], leaves[3], p_all, ws1, codes=codes_all, **KW)
        y.backward(dy)
        return y.detach()

    def run(ws, x, dy, parts):
        """One microbatch with plain leaves: ``(y, dx, d_router, d_gate_up, d_down)``; the call counts of its
        forward and its backward."""
        leaves = [t.detach().clone().requires_grad_(True) for t in (x, rw, gu_loc, dn_loc)]
        for key in counts:
            counts[key] = 0
        y = LT.ep_moe_train_lowbit(leaves[0], leaves[1], rb, leaves[2], leaves[3], p_loc, ws, codes=codes_loc,
                                   emap=emap, comm=comm, parts=parts, **KW)
        fwd = dict(counts)
        y.backward(dy)
        bwd = {k: counts[k] - fwd[k] for k in counts}
        return (y.detach(), *(t.grad for t in leaves)), fwd, bwd

    def per_step(ws, x, dy, parts):
        """The trainer's per-step EP sum (masters as Parameters, operands their stacked copies): ``(partials, sums)``
        of the router and the shared w1, w3, w2 FP32 main_grads, and the plan's mode."""
        experts_ = [tuple(torch.nn.Parameter(t.detach().clone()) for t in (gu_loc[e, :I], gu_loc[e, I:], dn_loc[e]))
                    for e in range(n + 1)]
        router = torch.nn.Parameter(rw.detach().clone())
        params = [router, *experts_[-1]]
        for p in params:
            p.main_grad = torch.zeros(p.shape, dtype=torch.float32, device=dev)
            p.grad_added_to_main_grad = False
        holder = torch.nn.Module()
        holder.params = torch.nn.ParameterList(params)
        ep_step_sum.register(params, group)
        plan = ep_step_sum.plan([holder])
        gl = stacked([p for w1, w3, _ in experts_ for p in (w1, w3)], tuple(gu_loc.shape), 2)
        dl = stacked([w2 for _, _, w2 in experts_], tuple(dn_loc.shape), 1)
        xl = x.detach().clone().requires_grad_(True)
        y = LT.ep_moe_train_lowbit(xl, router, rb, gl, dl, p_loc, ws, codes=codes_loc, emap=emap, comm=comm,
                                   parts=parts, **KW)
        y.backward(dy)
        for p in experts_[-1]:
            p.main_grad.add_(p.grad)                 # DDP's hook: the shared expert's BF16 partial, widened
        partials = [p.main_grad.clone() for p in params]
        ep_step_sum.sum_main_grads(plan.sites)
        return plan.mode, partials, [p.main_grad.clone() for p in params]

    # per-rank home rows: ragged with an empty rank, the slice's SP rows (1252 / 4), the 3x8 recipe's (1728 / 4)
    cases = {"ragged": [(37 * r + 3) % 97 if r != W - 1 else 0 for r in range(W)],
             "slice_sp": [313] * W, "node3x8_sp": [432] * W}
    parts_list = [int(p) for p in args.parts.split(",")]
    try:
        for cname, sizes in cases.items():
            M = sum(sizes)
            x = (torch.randn(M, H, device=dev) * 2).bfloat16()
            dy = torch.randn(M, H, device=dev).bfloat16()
            for t in (x, dy):
                dist.broadcast(t, 0)
            lo = sum(sizes[:R])
            hi = lo + sizes[R]
            xr, dyr = x[lo:hi].contiguous(), dy[lo:hi].contiguous()
            y_engine = ep1(x, dy)[lo:hi]
            for tname, ws in transports.items():
                ref, _, _ = run(ws, xr, dyr, 1)
                check(f"{cname}/{tname} parts=1 y == EP 1", ref[0], y_engine)
                ref_mode, ref_partials, ref_sums = per_step(ws, xr, dyr, 1)
                for parts in parts_list:
                    tag = f"{cname}/{tname} parts={parts}"
                    got, fwd, bwd = run(ws, xr, dyr, parts)
                    for name, a, b in zip(("y", "dx", "router", "gate_up", "down"), got, ref):
                        check(f"{tag} {name} == parts=1", a, b)
                    again, _, _ = run(ws, xr, dyr, parts)
                    for name, a, b in zip(("y", "dx", "router", "gate_up", "down"), again, got):
                        check(f"{tag} repeat {name}", a, b)
                    # the collectives every rank must pair: the MegaMoE workspace's kernel (it exchanges over
                    # symmetric memory) and the fixed-order exchange's all-to-alls; the fixed-order owner's MegaMoE
                    # at EP 1 is local (skipped where a piece routes no row to it) and may differ by rank
                    shared = ("experts", "a2a", "counts") if tname == "mega_workspace" else ("a2a", "counts")
                    mine = tuple({key: c[key] for key in shared} for c in (fwd, bwd))
                    every = [None] * W
                    dist.all_gather_object(every, mine)
                    calls[tag] = every[0]
                    if any(e != every[0] for e in every):
                        failures.append(f"{tag}: ranks make different numbers of collective calls {every}")
                    want = ({"experts": parts} if tname == "mega_workspace" else
                            {"a2a": 3 * parts, "counts": parts})       # per piece: counts, rows, ids, return
                    if any(mine[0][key] != v for key, v in want.items()):
                        failures.append(f"{tag}: forward makes {mine[0]}, expected {want}")
                    mode, partials, sums = per_step(ws, xr, dyr, parts)
                    if mode != ep_step_sum.PER_STEP:
                        failures.append(f"{tag}: per-step plan resolved {mode}")
                    for name, a, b in zip(("router", "shared w1", "shared w3", "shared w2"), partials, ref_partials):
                        check(f"{tag} per-step partial {name}", a, b)
                    for name, a, b in zip(("router", "shared w1", "shared w3", "shared w2"), sums, ref_sums):
                        check(f"{tag} per-step sum {name}", a, b)
                if tname == "fixed_order":
                    mega = run(wsW, xr, dyr, 64)[0]
                    fixed = run(fo, xr, dyr, 64)[0]
                    for name, a, b in zip(("y", "dx", "router", "gate_up", "down"), fixed, mega):
                        check(f"{cname} parts=64 fixed order == MegaMoE workspace {name}", a, b)
            torch.cuda.synchronize()
    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()

    every = [None] * W
    dist.all_gather_object(every, failures)
    failures = [f"rank {r}: {f}" for r, fs in enumerate(every) for f in fs]
    receipt = dict(world=W, parts=parts_list, failures=failures, calls=calls)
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
