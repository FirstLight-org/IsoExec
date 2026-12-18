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
import os
from statistics import median

import torch

from . import autotune_cache
from . import gemm as pg
from .plan import ReductionPlan

M_BUCKETS = [1 << i for i in range(14)]  # 1 .. 8192 (pik.gemm._SM90_STATIC_M_MAX)


def bucket_rows(mb: int) -> int:
    """The M a bucket is timed at: ``gemm.sm90_table_timed_rows`` (the picker reads the same function to know which
    plan of the sm90 producer a row measured)."""
    return pg.sm90_table_timed_rows(mb)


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
    for mb in ms:
        M = bucket_rows(mb)
        x = torch.randn(M, kl, generator=g, device="cuda").bfloat16()
        ref = torch.empty(M, N, device="cuda", dtype=out_dtype)
        pg._dispatch(x, w, ref, leaf_k, m, "sm90seg", torch.float32)
        times, failed = {}, {}
        for s in pg._sched_candidates(m, leaf_k):
            out = torch.empty(M, N, device="cuda", dtype=out_dtype)
            try:
                pg._dispatch(x, w, out, leaf_k, m, s, torch.float32)
            except Exception as e:  # noqa: BLE001 -- collected and fatal below
                failed[s] = f"{type(e).__name__}: {e}"[:300]
                continue
            torch.cuda.synchronize()
            bits = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[out_dtype]
            if not torch.equal(out.view(bits), ref.view(bits)):
                raise AssertionError(f"{s} differs from sm90seg at N={N} K_local={kl} m={m} M={M}")
            times[s] = round(_graph_us(lambda s=s, out=out: pg._dispatch(x, w, out, leaf_k, m, s, torch.float32)), 2)
        if failed:
            # _sched_candidates offers only schedules that serve this leaf: a candidate that raises (an import, a
            # Triton compile error, an OOM, a launch failure) is a broken toolchain or kernel, not a slower entry.
            # Dropping it would publish a row raced over a partial field -- the row would look complete and pick
            # from the survivors. Nothing is written for this shape.
            raise RuntimeError(f"tune_sm90_schedules: candidate(s) failed at N={N} K_local={kl} m={m} M={M}; the "
                               f"table row would race a partial field: {failed}")
        ok = dict(times)
        best = min(ok, key=ok.get)
        key = pg.sm90_schedule_key(mb, N, leaf_k, m, out_dtype, torch.float32)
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
    ap.add_argument("--replace", action="store_true",
                    help="overwrite rows already in --out (default: keep them, only add missing buckets)")
    ap.add_argument("--seed-out", default=str(autotune_cache.SEED_PATH),
                    help="the in-tree Triton config ledger for the tuned shapes (autotune_cache.SEED_PATH)")
    a = ap.parse_args()
    table = {"schema": "isoexec_pik_sm90_schedules_v1", "device": torch.cuda.get_device_name(), "rows": {}}
    try:
        with open(a.out) as f:
            table["rows"].update(json.load(f).get("rows", {}))
    except FileNotFoundError:
        pass
    shapes = [(site, tp) for site in a.sites.split(",") for tp in (int(t) for t in a.tps.split(","))
              if 8 // tp >= 2]  # one local leaf: always the sm90 producer, never raced
    done, timed = [], 0
    for site, tp in shapes:
        N, K = (int(v) for v in site.split("x"))
        try:
            rows = tune_shape(N, K, tp)
        except Exception as e:  # noqa: BLE001 -- a failed candidate, a bit mismatch, a failed reference
            # Coverage, then a non-zero exit: --out holds complete shapes only (each row raced over every
            # candidate); the failed shape and the ones after it are NOT in it.
            raise SystemExit(f"tune_sm90_schedules: ABORTED at site {site} tp {tp}: {e}\n"
                             f"coverage: {len(done)}/{len(shapes)} shapes complete {done}; nothing was written for "
                             f"{[s for s in shapes if s not in done]}") from e
        for key, row in rows.items():
            if a.replace or key not in table["rows"]:
                table["rows"][key] = row
        timed += sum(len(times) for _best, times in rows.values())
        done.append((site, tp))
        tmp = f"{a.out}.tmp"
        with open(tmp, "w") as f:  # whole table or nothing: a killed tuner never leaves a truncated table
            json.dump(table, f, indent=1, sort_keys=True)
        os.replace(tmp, a.out)
    print(f"wrote {a.out}; coverage: {len(done)}/{len(shapes)} shapes, {timed} candidate timings, 0 failed")
    tuned = set()
    for key in table["rows"]:
        _, N, leaf_k, m, *_ = key.split(",")
        tuned.add((int(N), int(leaf_k), int(m)))
    n = write_seed(a.seed_out, tuned)
    print(f"wrote {n} Triton configs to {a.seed_out}")


def write_seed(path: str, tuned: set) -> int:
    """Dump the autotuner winners this process holds for the tuned shapes -- every candidate was dispatched while the
    table was measured, so each schedule's (M bucket, N, LEAF_K, leaves, dtypes) key is in its autotuner's cache --
    into the in-tree seed ledger. ``autotune_cache.register`` seeds every process with it, so a table pick that names
    a Triton schedule launches a known config instead of running Triton's autotuner inside serving or scoring."""
    out = {}
    try:
        with open(path) as f:
            out = json.load(f)
    except FileNotFoundError:
        pass
    n = 0
    for name, kern in autotune_cache._REGISTRY.items():
        entry = out.setdefault(name, {})
        for key, cfg in kern.cache.items():
            if isinstance(key, tuple) and len(key) > 3 and (key[1], key[2], key[3]) in tuned:
                entry[json.dumps(list(key))] = autotune_cache._cfg_to_dict(cfg)
                n += 1
    out = {k: v for k, v in out.items() if v}
    with open(path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    return n


if __name__ == "__main__":
    main()
