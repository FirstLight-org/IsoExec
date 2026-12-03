"""Real multi-rank bitwise gate of the low-bit MegaMoE (``mega_lowbit``), one process per GPU:

    torchrun --standalone --nproc-per-node W \
        isoexec/ops/moe/deepseek_v41_sm100/tests/_lowbit_mega_ep_child.py --out r.json

Real geometry (E = 384 routed E2M1 experts + 1 shared E4M3 expert, H = 5120, I = 2304, top-6, L = 10). Every rank also
packs all experts for the reference: the EP = 1 low-bit MegaMoE on the same rows (gated bitwise against the CPU
reference and across batch sizes by ``test_lowbit_mega_gpu.py``). Checked bitwise on every rank:

* EP = W on replicated rows (this rank's canonical home slice, fused NVLink gather) == EP = 1, ranks agree, at M
  (``--ms``), with routing in random slot order;
* skewed routing (every route on the last rank's experts), chunked calls on a small-capacity workspace, a mixed-M
  stress;
* CUDA graph chains with three changed-input replays each (combine-readiness and gather tags across replays).
Exit status 1 on any mismatch; the JSON receipt lists every failure.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback

DEFAULT_MS = "1,2,3,5,8,16,17,31,64,127,128,256,511,512,513,1000,1024,2047,2048,4096"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--ms", default=DEFAULT_MS)
    ap.add_argument("--stress", type=int, default=60)
    args = ap.parse_args()

    import torch
    import torch.distributed as dist

    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    W, R = dist.get_world_size(), dist.get_rank()
    dev = torch.device("cuda", local)
    group = dist.group.WORLD

    from isoexec.ops.moe.deepgemm_sm100.mega_ep import home_slice
    from isoexec.ops.moe.deepseek_v41_sm100 import mega_lowbit as ml
    from isoexec.ops.moe.deepseek_v41_sm100.tests import _lowbit_case as C

    E, H, I, K, L = 384, 5120, 2304, 6, C.LIMIT
    log = (lambda *a: print(f"[rank {R}]", *a, flush=True)) if R == 0 else (lambda *a: None)

    ck = C.ckpt(E, H, I, 1234, device=dev)
    p_all = C.pack(ck)
    p_loc = C.pack(C.local(ck, R, W)) if W > 1 else p_all
    del ck
    torch.cuda.empty_cache()
    ws1 = ml.Workspace.prepare(None, dev, E, K, H, I)
    wsW = ml.Workspace.prepare(group, dev, E, K, H, I) if W > 1 else ws1
    t0 = time.time()
    ml.warm(wsW, p_loc, L)
    log(f"warm EP={W}: {len(wsW.compiled)} geometries in {time.time() - t0:.1f}s, cap {wsW.cap}")

    def inputs(M, seed, owner=None):
        x = C.rows(M, H, seed, device=dev, scale=2.0)
        ids, w = C.routing(M, E if owner is None else E // W, K, seed + 1, device=dev)
        if owner is not None:
            ids += owner * (E // W)
        for t in (x, ids, w):
            dist.broadcast(t, 0)
        return x, ids, w

    def ep1(x, ids, w):
        return ml.experts(ws1, x, ids, w, p_all, limit=L)

    def epw(x, ids, w, workspace=wsW):
        if W == 1:
            return ml.experts(workspace, x, ids, w, p_loc, limit=L)
        M = x.size(0)
        spans = [home_slice(M, W, q) for q in range(W)]
        lo, hi = spans[R]
        return ml.experts(workspace, x[lo:hi], ids[lo:hi], w[lo:hi], p_loc, limit=L,
                          width=max(q1 - q0 for q0, q1 in spans), out_rows=M)

    failures, errors = [], []
    counts = {"checked_elements": 0, "checks": 0}

    def check(name, got, want):
        a, b = got.detach().reshape(want.shape), want.detach()
        counts["checks"] += 1
        counts["checked_elements"] += b.numel()
        if not torch.equal(a.reshape(-1).view(torch.int16), b.reshape(-1).view(torch.int16)):
            failures.append(f"{name}: {int((a.view(torch.int16) != b.view(torch.int16)).sum())} elements differ")

    def same_everywhere(name, y):
        got = [torch.empty_like(y) for _ in range(W)]
        dist.all_gather(got, y.contiguous())
        if not all(torch.equal(t.view(torch.int16), got[0].view(torch.int16)) for t in got):
            failures.append(f"{name}: ranks disagree")

    try:
        with torch.no_grad():
            for M in [int(m) for m in args.ms.split(",")]:
                x, ids, w = inputs(M, 100 + M)
                want = ep1(x, ids, w).clone()
                y = epw(x, ids, w)
                torch.cuda.synchronize()
                check(f"ep{W} M={M}", y, want)
                same_everywhere(f"ep{W} M={M}", y)
            for M in (683, 2048):                       # every route on the last rank's experts
                x, ids, w = inputs(M, 7 + M, owner=W - 1)
                check(f"skew M={M}", epw(x, ids, w), ep1(x, ids, w))
            if W > 1:                                   # chunked calls (per-rank capacity 256)
                small = ml.Workspace(group, dev, E, 256, K, H, I)
                ml.warm(small, p_loc, L)
                for M in (5, 600, 1500):
                    x, ids, w = inputs(M, 77 + M)
                    check(f"chunked cap={small.cap} M={M}", epw(x, ids, w, workspace=small), ep1(x, ids, w))
                del small
            g2 = torch.Generator().manual_seed(99)
            for j in range(args.stress):                # mixed-M stress (tags advance every call)
                M = int(torch.randint(1, 4097, (1,), generator=g2))
                x, ids, w = inputs(M, 5000 + j)
                y = epw(x, ids, w)
                if j % 6 == 0:
                    check(f"stress call {j} M={M}", y, ep1(x, ids, w))
        log(f"eager: {counts}, failures so far {len(failures)}")
    except Exception as exc:
        errors.append(f"eager: {type(exc).__name__}: {exc}")
        traceback.print_exc()

    if not errors:
        try:
            with torch.no_grad():
                for chain in ([2048], [64], [2048, 64, 1024, 8], [1, 3, 4096, 17]):
                    bufs = [inputs(M, 100 + M) for M in chain]
                    bufs = [tuple(t.clone() for t in b) for b in bufs]
                    s = torch.cuda.Stream(device=dev)
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        for _ in range(2):
                            for b in bufs:
                                epw(*b)
                    torch.cuda.current_stream().wait_stream(s)
                    torch.cuda.synchronize()
                    dist.barrier()
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr):
                        ys = [epw(*b) for b in bufs]
                    torch.cuda.synchronize()
                    dist.barrier()
                    for rep in range(3):
                        fresh = [inputs(M, 1000 * rep + M + 17 * j) for j, M in enumerate(chain)]
                        for b, f in zip(bufs, fresh):
                            for dst, src in zip(b, f):
                                dst.copy_(src)
                        gr.replay()
                        torch.cuda.synchronize()
                        for M, y, f in zip(chain, ys, fresh):
                            check(f"graph chain={chain} M={M} replay {rep}", y, ep1(*f))
                    del gr, ys
                    torch.cuda.synchronize()
                    dist.barrier()
            log(f"graphs: {counts}, failures so far {len(failures)}")
        except Exception as exc:
            errors.append(f"graphs: {type(exc).__name__}: {exc}")
            traceback.print_exc()

    flags = [None] * W
    dist.all_gather_object(flags, (failures, errors, counts))
    ok = all(not f and not e for f, e, _ in flags)
    if R == 0:
        result = {"world": W, "pass": ok, "per_rank": [{"failures": f, "errors": e, "counts": c} for f, e, c in flags]}
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(result, fh, indent=1)
        print(json.dumps({"world": W, "pass": ok, "counts": counts}), flush=True)
    dist.destroy_process_group()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
