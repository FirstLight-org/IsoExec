"""Real multi-rank bitwise gate of the low-bit fixed-order exchange (``ep_lowbit``) against the low-bit MegaMoE, one
process per GPU:

    torchrun --standalone --nproc-per-node W \\
        isoexec/ops/moe/deepseek_v41_sm100/tests/_lowbit_fixed_order_child.py --ckpt DIR --layer 3 --out r.json

Real geometry (E = 384, top-6, H = 5120, I = 2304, L = 10) on a release layer's bytes (``--ckpt`` / ``--layer``: the
routed E2M1 experts with their 1x32 UE8M0 scales, the E4M3 shared expert with its 32x32 scales, the router), or
synthetic release-format operands without ``--ckpt``. Every rank packs all experts for the EP = 1 reference. Checked
bitwise on every rank, each at several per-rank token counts (``--ms``; ragged, and a rank with no tokens):

* fixed order at EP = W (``ep_lowbit.experts`` over NCCL) == MegaMoE at EP = W over symmetric memory (partitioned rows,
  agreed width) == MegaMoE at EP = 1 on the same rows (the same kernel, one rank, all experts);
* routing from the layer's router (native weight rule), random distinct ids in random slot order, skewed routing
  (every route on the last rank's experts), padding rows (ids -1);
* each slot's expert output (``with_slots``) == MegaMoE EP = 1's combine-buffer slot;
* replicated rows: home slices through the exchange + rank-ordered all-gather == EP = 1 on all rows;
* captured graphs on the static-capacity routes, three changed-input replays each;
* timing (informational): fixed order vs MegaMoE at EP = W, per rank token counts ``--time-ms``.
Exit status 1 on any mismatch; the JSON receipt lists every failure and the timings.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback

DEFAULT_MS = "1,7,128,4096"


def load_layer(ckpt, layer, device):
    """The release layer's MoE bytes as stored: routed w13 [E, 2I, H/2] int8 / s13 [E, 2I, H/32] UE8M0, w2, s2; the
    shared expert's E4M3 codes and 32x32 scales; the router weight and bias."""
    import torch
    from safetensors import safe_open
    idx = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    pre = f"layers.{layer}.ffn."
    names = [k for k in idx if k.startswith(pre)]
    handles = {f: safe_open(os.path.join(ckpt, f), framework="pt", device=str(device)) for f in {idx[k] for k in names}}

    def get(name):
        return handles[idx[pre + name]].get_tensor(pre + name)

    E = 1 + max(int(k[len(pre):].split(".")[1]) for k in names if k[len(pre):].startswith("experts."))
    I, half = get("experts.0.w1.weight").shape
    H = half * 2
    ck = dict(w13=torch.empty((E, 2 * I, H // 2), dtype=torch.int8, device=device),
              s13=torch.empty((E, 2 * I, H // 32), dtype=torch.uint8, device=device),
              w2=torch.empty((E, H, I // 2), dtype=torch.int8, device=device),
              s2=torch.empty((E, H, I // 32), dtype=torch.uint8, device=device))
    for e in range(E):
        ck["w13"][e, :I].copy_(get(f"experts.{e}.w1.weight").view(torch.int8))
        ck["w13"][e, I:].copy_(get(f"experts.{e}.w3.weight").view(torch.int8))
        ck["s13"][e, :I].copy_(get(f"experts.{e}.w1.scale").view(torch.uint8))
        ck["s13"][e, I:].copy_(get(f"experts.{e}.w3.scale").view(torch.uint8))
        ck["w2"][e].copy_(get(f"experts.{e}.w2.weight").view(torch.int8))
        ck["s2"][e].copy_(get(f"experts.{e}.w2.scale").view(torch.uint8))
    sh = "shared_experts."
    t = {k: get(k) for k in (sh + "w1.weight", sh + "w3.weight", sh + "w1.scale", sh + "w3.scale", sh + "w2.weight",
                             sh + "w2.scale", "gate.weight", "gate.bias")}
    ck["sw13"] = torch.cat((t[sh + "w1.weight"], t[sh + "w3.weight"]), 0).view(torch.float8_e4m3fn)
    ck["ss13"] = torch.cat((t[sh + "w1.scale"].view(torch.uint8), t[sh + "w3.scale"].view(torch.uint8)), 0)
    ck["sw2"] = t[sh + "w2.weight"].view(torch.float8_e4m3fn)
    ck["ss2"] = t[sh + "w2.scale"].view(torch.uint8)
    router = (t["gate.weight"].to(torch.bfloat16), t["gate.bias"].float())
    return ck, router, (E, H, I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--ms", default=DEFAULT_MS)
    ap.add_argument("--time-ms", default="1,128,4096")
    ap.add_argument("--iters", type=int, default=20)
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
    from isoexec.ops.moe.deepseek_v41_sm100 import mega
    from isoexec.ops.moe.deepseek_v41_sm100 import mega_lowbit as ml
    from isoexec.ops.moe.deepseek_v41_sm100.tests import _lowbit_case as C
    from isoexec.ops.quant.deepseek_v41_native.spec import ROUTER_RENORM

    K, L, SCALE = 6, C.LIMIT, 1.5
    log = (lambda *a: print(f"[rank {R}]", *a, flush=True)) if R == 0 else (lambda *a: None)
    t0 = time.time()
    if args.ckpt:
        ck, (rw, rb), (E, H, I) = load_layer(args.ckpt, args.layer, dev)
        source = f"{args.ckpt} layer {args.layer}"
    else:
        E, H, I = 384, 5120, 2304
        ck = C.ckpt(E, H, I, 1234, device=dev)
        g = torch.Generator(device=dev).manual_seed(5)
        rw, rb = (torch.randn(E, H, generator=g, device=dev) * 0.02).bfloat16(), torch.zeros(E, device=dev)
        source = "synthetic"
    p_all = C.pack(ck)
    p_loc = C.pack(C.local(ck, R, W))
    del ck
    torch.cuda.empty_cache()
    log(f"operands ({source}) packed in {time.time() - t0:.1f}s")
    maxm = max(int(m) for m in args.ms.split(",") + args.time_ms.split(","))
    ws1 = ml.Workspace.prepare(None, dev, E, K, H, I, rows_per_rank=maxm)
    wsW = ml.Workspace.prepare(group, dev, E, K, H, I, rows_per_rank=maxm)
    comm, emap = epf.DistComm(group), epf.ExpertMap.contiguous(E, W)
    fo = ep_lowbit.FixedOrder.prepare(comm, emap, K, dev, H, I)
    t0 = time.time()
    ml.warm(wsW, p_loc, L)
    fo.warm(p_loc, L)
    log(f"warm: MegaMoE EP={W} {len(wsW.compiled)}, fixed order {len(fo.routed.compiled)} + {len(fo.shared.compiled)} "
        f"geometries in {time.time() - t0:.1f}s; caps {ws1.cap}/{wsW.cap}/{fo.routed.cap}; "
        f"workspace bytes routed {fo.routed.buffer.buffer.numel() / 2**20:.0f} MiB, shared "
        f"{fo.shared.buffer.buffer.numel() / 2**20:.0f} MiB, MegaMoE EP {wsW.buffer.buffer.numel() / 2**20:.0f} MiB")

    failures, errors, counts, timing = [], [], {"checks": 0, "elements": 0}, {}

    def check(name, got, want):
        a, b = got.detach().contiguous(), want.detach().contiguous()
        counts["checks"] += 1
        counts["elements"] += b.numel()
        if a.shape != b.shape or not torch.equal(a.view(torch.int16), b.view(torch.int16)):
            n = int((a.view(torch.int16) != b.view(torch.int16)).sum()) if a.shape == b.shape else -1
            failures.append(f"{name}: {n} elements differ (shapes {tuple(a.shape)} / {tuple(b.shape)})")

    def rows(M, seed):
        x = C.rows(M, H, seed, device=dev, scale=2.0)
        if M > 4:
            x[1::4] *= 0.05                                   # spread of row magnitudes
            x[2::4] *= 16.0
        return x

    def routing(x, kind, seed):
        M = x.shape[0]
        if kind == "router":
            ids, w = mega.route_select(x, rw, rb, top_k=K, routed_scale=SCALE, renorm=ROUTER_RENORM) if M else \
                (torch.empty((0, K + 1), dtype=torch.int32, device=dev), torch.empty((0, K + 1), device=dev))
            return ids.contiguous(), w.contiguous()
        if kind == "skewed":
            ids, w = C.routing(M, E // W, K, seed, device=dev)
            ids += (W - 1) * (E // W)
        else:
            ids, w = C.routing(M, E, K, seed, device=dev)
        if kind == "padding" and M:
            ids[::3] = -1
            w[::3] = 0.0
        return ids, w

    def agreed(n):
        t = torch.tensor([n], dtype=torch.int64, device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return int(t.item())

    def megaW(x, ids, w):
        return ml.experts(wsW, x, ids if x.shape[0] else None, w if x.shape[0] else None, p_loc, limit=L,
                          width=agreed(x.shape[0]))

    def ep1(x, ids, w):
        return ml.experts(ws1, x, ids, w, p_all, limit=L)

    try:
        with torch.no_grad():
            ms = [int(m) for m in args.ms.split(",")]
            for M in ms:
                for kind in ("router", "random", "skewed", "padding"):
                    for ragged in (False, True):
                        # ragged: rank r holds M * (r + 1) // W rows (rank 0 none when M < W)
                        n = M * (R + 1) // W if ragged else M
                        x = rows(n, 1000 * M + 7 * R + ragged)
                        ids, w = routing(x, kind, 77 * M + R)
                        tag = f"M={M} {kind}{' ragged' if ragged else ''} rank rows {n}"
                        y_fo, ye = fo.experts(x, ids if n else None, w if n else None, p_loc, limit=L, with_slots=True)
                        y_mw = megaW(x, ids, w).clone()
                        if n:
                            y_1 = ep1(x, ids, w).clone()
                            slots = ml.expert_outputs(ws1, n)[:K] if n <= ws1.cap else None
                            check(f"{tag}: fixed order == MegaMoE EP1", y_fo, y_1)
                            if slots is not None and kind != "padding":
                                check(f"{tag}: slots == MegaMoE EP1 slots", ye, slots)
                        check(f"{tag}: fixed order == MegaMoE EP{W}", y_fo, y_mw)
            # replicated rows: home slices + rank-ordered gather (the provider's protocol) == EP = 1 on all rows
            for M in ms:
                x = rows(M, 31 + M)
                dist.broadcast(x, 0)
                lo, hi = home_slice(M, W, R)
                ids, w = routing(x[lo:hi].contiguous(), "router", 0)
                y = fo.experts(x[lo:hi].contiguous(), ids if hi > lo else None, w if hi > lo else None, p_loc,
                               limit=L)
                from isoexec.ops.collectives.parallel_autograd import gather_home_rows
                full = gather_home_rows(y, [home_slice(M, W, q) for q in range(W)], group)
                ids1, w1 = routing(x, "router", 0)
                check(f"replicated M={M}", full, ep1(x, ids1, w1))
            torch.cuda.synchronize()
        log(f"eager: {counts}, failures so far {len(failures)}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"eager: {type(exc).__name__}: {exc}")
        traceback.print_exc()

    if not errors:
        try:                       # captured graphs on the static-capacity routes (every rank the same bucket)
            static = epf.DistComm(group, static_routes=True)
            fs = ep_lowbit.FixedOrder(static, emap, K, fo.routed, fo.shared)
            with torch.no_grad():
                for bucket in (1, 64, 512):
                    bufs = [rows(bucket, 9 + bucket)]
                    bufs += list(routing(bufs[0], "router", 0))
                    bufs = [t.clone() for t in bufs]
                    s = torch.cuda.Stream(device=dev)
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        for _ in range(2):
                            fs.experts(*bufs, p_loc, limit=L)
                    torch.cuda.current_stream().wait_stream(s)
                    torch.cuda.synchronize()
                    dist.barrier()
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr):
                        yg = fs.experts(*bufs, p_loc, limit=L)
                    torch.cuda.synchronize()
                    dist.barrier()
                    for rep in range(3):
                        x = rows(bucket, 100 * rep + bucket + R)
                        kind = ("router", "skewed", "padding")[rep]
                        ids, w = routing(x, kind, rep + R)
                        if ids.shape[1] == K:                  # the router's table shape: the shared column last
                            ids = torch.cat((ids, torch.full_like(ids[:, :1], E)), 1)
                            w = torch.cat((w, torch.ones_like(w[:, :1])), 1)
                        for dst, src in zip(bufs, (x, ids, w)):
                            dst.copy_(src)
                        gr.replay()
                        torch.cuda.synchronize()
                        check(f"graph bucket={bucket} replay {rep} ({kind})", yg, ep1(x, ids, w))
                    del gr, yg
                    torch.cuda.synchronize()
                    dist.barrier()
            log(f"graphs: {counts}, failures so far {len(failures)}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"graphs: {type(exc).__name__}: {exc}")
            traceback.print_exc()

    if not errors:
        try:                       # informational timing at EP = W, one host (eager; the same rows on both paths)
            def clock(fn):
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                dist.barrier()
                times = []
                for _ in range(args.iters):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    fn()
                    b.record()
                    torch.cuda.synchronize()
                    times.append(a.elapsed_time(b) * 1e3)
                times.sort()
                return times[len(times) // 2]

            with torch.no_grad():
                for M in [int(m) for m in args.time_ms.split(",")]:
                    x = rows(M, 5 + M)
                    ids, w = routing(x, "router", 0)
                    t_mw = clock(lambda: ml.experts(wsW, x, ids, w, p_loc, limit=L, width=M))
                    t_fo = clock(lambda: fo.experts(x, ids, w, p_loc, limit=L))
                    rid = ids[:, :K].long()
                    yrows = torch.randn(M * K, H, device=dev).bfloat16()
                    idx = torch.arange(M * K, dtype=torch.int32, device=dev).view(M, K)
                    sh = torch.randn(M, H, device=dev).bfloat16()
                    t_comb = clock(lambda: ep_lowbit.combine(rid, w[:, :K], yrows, idx, sh))
                    t_sh = clock(lambda: ep_lowbit.shared_outputs(fo.shared, x, p_loc, limit=L))
                    timing[M] = {"megamoe_ep_us": round(t_mw, 1), "fixed_order_us": round(t_fo, 1),
                                 "ratio": round(t_fo / t_mw, 2), "combine_us": round(t_comb, 1),
                                 "shared_call_us": round(t_sh, 1)}
                    log(f"timing M={M}/rank: {timing[M]}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"timing: {type(exc).__name__}: {exc}")
            traceback.print_exc()

    flags = [None] * W
    dist.all_gather_object(flags, (failures, errors, counts, timing))
    ok = all(not f and not e for f, e, _, _ in flags)
    if R == 0:
        result = {"world": W, "pass": ok, "source": source,
                  "per_rank": [{"failures": f, "errors": e, "counts": c, "timing_us": t} for f, e, c, t in flags]}
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(result, fh, indent=1)
        print(json.dumps({"world": W, "pass": ok, "counts": counts, "timing_rank0": timing}), flush=True)
    dist.destroy_process_group()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
