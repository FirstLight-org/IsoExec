"""Measure, offline, which admitted pik schedule is fastest per Hopper shape bucket and write ``sm90_schedules.json``.

``_pick_schedule`` reads the table instead of racing the candidates at bind time (the region contract forbids
bind-time autotuning, even among bit-identical schedules). Every candidate is bit-compared with the sm90
segment-tree producer before it is timed; a candidate that differs is an error, not a slower entry. Timing:
CUDA graphs of 8 calls, median of 3 x 20 replays, interleaved.

    python -m isoexec.ops.collectives.pik.tune_sm90_schedules --sites 2048x4096,2048x512,5120x6144,5120x17408 \\
        --tps 1,2,4 [--out isoexec/ops/collectives/pik/sm90_schedules.json]
"""

from __future__ import annotations

import argparse
import json
from statistics import median

import torch

from . import gemm as pg
from .plan import ReductionPlan

M_BUCKETS = [1 << i for i in range(11)]  # 1 .. 1024 (pik.gemm._SM90_STATIC_M_MAX)


def _graph_us(fn, inner=8, reps=20, rounds=3):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    ts = []
    for _ in range(rounds * reps):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e) * 1000 / inner)
    return median(ts)


def tune_shape(N, K, tp, leaves=8, ms=M_BUCKETS):
    plan = ReductionPlan(num_leaves=leaves, leaf_dtype=torch.float32)
    m = plan.leaves_per_rank(tp)
    kl, leaf_k = K // tp, plan.leaf_k(K)
    out_dtype = torch.bfloat16 if tp == 1 else torch.float32
    g = torch.Generator(device="cuda").manual_seed(51)
    w = torch.randn(N, kl, generator=g, device="cuda").bfloat16()
    rows = {}
    for M in ms:
        x = torch.randn(M, kl, generator=g, device="cuda").bfloat16()
        ref = torch.empty(M, N, device="cuda", dtype=out_dtype)
        pg._dispatch(x, w, ref, leaf_k, m, "sm90seg", torch.float32)
        times = {}
        for s in pg._sched_candidates(m, leaf_k):
            out = torch.empty(M, N, device="cuda", dtype=out_dtype)
            try:
                pg._dispatch(x, w, out, leaf_k, m, s, torch.float32)
            except Exception as e:  # noqa: BLE001 -- a schedule may not serve the shape
                times[s] = f"raised {type(e).__name__}"
                continue
            torch.cuda.synchronize()
            bits = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[out_dtype]
            if not torch.equal(out.view(bits), ref.view(bits)):
                raise AssertionError(f"{s} differs from sm90seg at N={N} K_local={kl} m={m} M={M}")
            times[s] = round(_graph_us(lambda s=s, out=out: pg._dispatch(x, w, out, leaf_k, m, s, torch.float32)), 2)
        ok = {s: t for s, t in times.items() if isinstance(t, float)}
        broken = {s: t for s, t in times.items() if isinstance(t, str) and "ModuleNotFoundError" in t}
        if broken:
            raise RuntimeError(f"candidates failed to import, the table would be meaningless: {broken}")
        best = min(ok, key=ok.get)
        key = pg.sm90_schedule_key(M, N, leaf_k, m, out_dtype, torch.float32)
        rows[key] = [best, times]
        print(key, best, ok, flush=True)
    return rows


def main() -> None:
    # The Triton schedules (fused / split*) import the vendored pik package as top-level ``pik``: bootstrap it as the
    # engine does, or every candidate but sm90seg raises ModuleNotFoundError and the table degenerates to sm90seg.
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", required=True, help="comma-separated NxK_full")
    ap.add_argument("--tps", default="1,2,4")
    ap.add_argument("--out", default=str(pg._SM90_TABLE_PATH))
    a = ap.parse_args()
    table = {"schema": "isoexec_pik_sm90_schedules_v1", "device": torch.cuda.get_device_name(), "rows": {}}
    try:
        with open(a.out) as f:
            table["rows"].update(json.load(f).get("rows", {}))
    except FileNotFoundError:
        pass
    for site in a.sites.split(","):
        N, K = (int(v) for v in site.split("x"))
        for tp in (int(t) for t in a.tps.split(",")):
            if 8 // tp < 2:
                continue  # one local leaf: always the sm90 producer, never raced
            table["rows"].update(tune_shape(N, K, tp))
            with open(a.out, "w") as f:
                json.dump(table, f, indent=1, sort_keys=True)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
