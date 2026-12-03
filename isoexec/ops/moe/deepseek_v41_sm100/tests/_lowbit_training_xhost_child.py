"""Multi-rank gate of the low-bit MoE trainer's EP forward over either transport
(``lowbit_training.ep_moe_train_lowbit`` with the MegaMoE workspace or with ``ep_lowbit.FixedOrder``), one process per
GPU:

    torchrun --standalone --nproc-per-node W \\
        isoexec/ops/moe/deepseek_v41_sm100/tests/_lowbit_training_xhost_child.py [--ckpt DIR --layer 3] --out r.json

Under autograd, at each M (home slices of a broadcast batch: ragged, and a rank with no rows at M < W), with the
layer's router (``--ckpt``: a release layer at E = 384, H = 5120, I = 2304; else L3's synthetic geometry E = 256,
H = 1024, I = 512) and with a skewed router (bias pushing every route onto the last rank's experts):

* fixed-order forward + L3 backward == MegaMoE forward + L3 backward, bit for bit, on every rank: the output, dx, the
  router gradient and every local master gradient (routed and shared);
* synthetic geometry: also == EP = 1 (``moe_train_lowbit`` on the concatenated batch) for the output, dx and the owned
  routed experts' gradients, bit for bit (the replicated router / shared gradients are a different token-axis tree at
  EP = 1: L3's gate bounds them);
* a second fixed-order step repeats every gradient bit for bit.
Exit status 1 on any mismatch; the JSON receipt lists every failure.
"""
from __future__ import annotations

import argparse
import json
import os
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--ms", default=None)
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
    from isoexec.ops.moe.deepseek_v41_sm100 import ep_lowbit
    from isoexec.ops.moe.deepseek_v41_sm100 import lowbit_training as LT
    from isoexec.ops.moe.deepseek_v41_sm100 import mega_lowbit as ml
    from isoexec.ops.moe.deepseek_v41_sm100.tests import _lowbit_case as C

    K, SCALE, L = 6, 1.5, C.LIMIT
    KW = dict(top_k=K, routed_scale=SCALE, limit=L)
    real = args.ckpt is not None
    if real:
        from isoexec.ops.moe.deepseek_v41_sm100.tests._lowbit_fixed_order_child import load_layer
        ck, (rw, rb), (E, H, I) = load_layer(args.ckpt, args.layer, dev)
        ms = args.ms or "1,7,128,1024"
        source = f"{args.ckpt} layer {args.layer}"
    else:
        E, H, I = 256, 1024, 512
        ck = C.ckpt(E, H, I, 77, device=dev)
        g = torch.Generator(device=dev).manual_seed(9)
        rw = (torch.randn(E, H, generator=g, device=dev) * 0.05).bfloat16()
        rb = torch.randn(E, generator=g, device=dev) * 0.01
        ms = args.ms or "1,5,64,300,777"
        source = "synthetic"
    n = E // W
    ck_loc = C.local(ck, R, W)
    p_loc = C.pack(ck_loc)
    gu_loc, dn_loc = C.decoded_masters(ck_loc)          # [n + 1, ...]: this rank's experts, shared last
    codes_loc = C.codes({k: v.clone() for k, v in ck_loc.items()})     # the backward's bytes (this rank's only)
    if not real:
        p_all = C.pack(ck)
        gu, dn = C.decoded_masters(ck)
        codes_all = C.codes(ck)
        ws1 = ml.Workspace.prepare(None, dev, E, K, H, I, rows_per_rank=1024)
    del ck, ck_loc
    torch.cuda.empty_cache()
    rows = max(int(m) for m in ms.split(","))
    wsW = ml.Workspace.prepare(group, dev, E, K, H, I, rows_per_rank=max(512, (rows + W - 1) // W))
    comm, emap = epf.DistComm(group), epf.ExpertMap.contiguous(E, W)
    fo = ep_lowbit.FixedOrder.prepare(comm, emap, K, dev, H, I)
    skew = rb.clone()
    skew[E - n:] += 1e4                                  # every route on the last rank's experts

    failures = []
    bits = lambda t: t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)  # noqa: E731

    def check(name, a, b):
        if a.shape != b.shape or not torch.equal(bits(a), bits(b)):
            failures.append(f"{name}: {int((bits(a) != bits(b)).sum()) if a.shape == b.shape else 'shape'} differ")

    leaves = [t.detach().clone().requires_grad_(True) for t in (rw, gu_loc, dn_loc)]
    del gu_loc, dn_loc

    def epw(ws, x, dy, bias):
        xl = x.detach().clone().requires_grad_(True)
        for t in leaves:
            t.grad = None
        y = LT.ep_moe_train_lowbit(xl, leaves[0], bias, leaves[1], leaves[2], p_loc, ws, codes=codes_loc, emap=emap,
                                   comm=comm, **KW)
        y.backward(dy)
        out = (y.detach(), xl.grad, *(t.grad for t in leaves))
        for t in leaves:
            t.grad = None
        return out

    def ep1(x, dy, bias):
        ls = [t.detach().clone().requires_grad_(True) for t in (x, rw, gu, dn)]
        y = LT.moe_train_lowbit(ls[0], ls[1], bias, ls[2], ls[3], p_all, ws1, codes=codes_all, **KW)
        y.backward(dy)
        return (y.detach(), *(t.grad for t in ls))

    names = ("y", "dx", "router", "gate_up", "down")
    counts = 0
    try:
        for M in [int(m) for m in ms.split(",")]:
            for kind, bias in (("router", rb), ("skewed", skew)):
                x = (torch.randn(M, H, device=dev) * 2).bfloat16()
                dy = torch.randn(M, H, device=dev).bfloat16()
                for t in (x, dy):
                    dist.broadcast(t, 0)
                lo, hi = home_slice(M, W, R)
                xs, dys = x[lo:hi].contiguous(), dy[lo:hi].contiguous()
                tag = f"M={M} {kind} rows {hi - lo}"
                mega = epw(wsW, xs, dys, bias)
                fixed = epw(fo, xs, dys, bias)
                for name, a, b in zip(names, fixed, mega):
                    check(f"{tag}: fixed order == MegaMoE {name}", a, b)
                    counts += 1
                again = epw(fo, xs, dys, bias)
                for name, a, b in zip(names, again, fixed):
                    check(f"{tag}: fixed order repeat {name}", a, b)
                if not real:
                    y1, dx1, _, dgu1, ddn1 = ep1(x, dy, bias)
                    check(f"{tag}: fixed order == EP1 y", fixed[0], y1[lo:hi])
                    check(f"{tag}: fixed order == EP1 dx", fixed[1], dx1[lo:hi])
                    check(f"{tag}: fixed order == EP1 routed gate_up", fixed[3][:n], dgu1[R * n:(R + 1) * n])
                    check(f"{tag}: fixed order == EP1 routed down", fixed[4][:n], ddn1[R * n:(R + 1) * n])
                del mega, fixed, again
                torch.cuda.synchronize()
            if R == 0:
                print(f"[rank 0] M={M} done, failures so far {len(failures)}", flush=True)
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()

    every = [None] * W
    dist.all_gather_object(every, failures)
    failures = [f"rank {r}: {f}" for r, fs in enumerate(every) for f in fs]
    receipt = dict(world=W, source=source, geometry=[E, H, I], ms=ms, compared=counts, failures=failures)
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
