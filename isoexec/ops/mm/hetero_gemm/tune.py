"""Measure the launch plans of the Hopper side on the deployment's shapes and write ``tuned_sm90.json``.

    python -m isoexec.ops.mm.hetero_gemm.tune --only row --out /path/part_row.json
    python -m isoexec.ops.mm.hetero_gemm.tune --merge part_col.json part_row.json   # -> tuned_sm90.json
    python -m isoexec.ops.mm.hetero_gemm.tune --challenge --segments 1 --out part.json
                                  # S = 1 cells only: the table's current plan against the vendored family kernel
    python -m isoexec.ops.mm.hetero_gemm.tune --merge tuned_sm90.json part.json     # rows merge per (key, M)

Ownership only (``plans.py``). Every candidate's output is compared bit for bit with upstream's own path on the
cell's operands before it is timed; a candidate that differs is reported and never written.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

import torch

from isoexec.ops.mm import hetero_recipe as recipe
from isoexec.ops.mm.hetero_gemm import binding, plans

HIDDEN = 5120
#: 27B column-parallel / replicated weights [N, K = hidden] at TP 1: engine-packed and trainer-separate forms.
COLUMN_N = {"attn.qkvg": 14336, "attn.q": 6144, "gdn.in_proj": 16480, "mlp.gate_up": 34816, "mlp.gate": 17408,
            "lm_head": 248320}
#: 27B row-parallel weights [N = hidden, K].
ROW_K = {"attn.o|gdn.o": 6144, "mlp.down": 17408}
M_GRID = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
TPS = (1, 2, 4, 8)


def _bench(fn, target=0.04, rounds=3):
    fn(); fn(); torch.cuda.synchronize()
    t = time.perf_counter(); fn(); torch.cuda.synchronize()
    n = max(2, min(200, int(target / max(time.perf_counter() - t, 1e-6))))
    tot = []
    for _ in range(rounds):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        tot.append((time.perf_counter() - t) / n * 1e6)
    return statistics.median(tot)


def _rand(shape, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape, generator=g, device="cuda") * scale).to(torch.bfloat16)


def _bits(t):
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


#: Declared d_max values tuned: the 27B recipe's (4: engine TP 2, trainer TP 4) and the library default (8).
D_MAXES = (4, recipe.DEFAULT_D_MAX)


def cells(only: str, d_maxes=D_MAXES):
    """(label, N, K, S, f32) for every GEMM the 27B model issues under the class at TP 1, 2, 4, 8."""
    seen, out = set(), []
    if only in ("all", "col"):
        for name, n in COLUMN_N.items():
            for tp in TPS:
                c = (n // tp, HIDDEN, recipe.column_segments(HIDDEN), False)
                if c not in seen and (n // tp) % 8 == 0:
                    seen.add(c); out.append((f"{name}/tp{tp}", *c))
    if only in ("all", "row"):
        for name, k in ROW_K.items():
            for d_max in d_maxes:
                for tp in (t for t in TPS if t <= d_max):
                    m, _ = recipe.rank_segments(k, tp, d_max)
                    c = (HIDDEN, k // tp, m, tp > 1)   # TP 1: the rounded root; above: this rank's FP32 node
                    if c not in seen:
                        seen.add(c); out.append((f"{name}/d{d_max}/tp{tp}", *c))
    return out


def tune(only: str, margin: float, m_grid=M_GRID, *, labels=(), segments=None, challenge=False,
         checkpoint=None) -> dict:
    """``challenge``: time only the table's current plan, upstream's heuristic and the vendored family kernel's
    configurations (S = 1 cells), and replace the current plan where a family plan wins by ``margin``."""
    side = binding.side("sm90")
    ext = side.arch_ext()
    fam = side.family_ext()
    f32ext = side.family_f32_ext()
    result, bad = {}, []

    def done():
        return {"schema": plans.SCHEMA, "device": torch.cuda.get_device_name(), "margin": margin, "plans": result,
                "bit_mismatches": bad}

    for label, N, K, S, f32 in cells(only):
        if (labels and not any(sub in label for sub in labels)) or (segments is not None and S != segments):
            continue
        w = _rand((N, K), N + K, K ** -0.5)
        rows = []
        for M in m_grid:
            if M * N > 1 << 29:   # > 1 GiB of bf16 output: not a shape a forward issues in one call
                continue
            a = _rand((M, K), M)
            odt = torch.float32 if f32 else torch.bfloat16
            ref = torch.empty((M, N), dtype=odt, device="cuda")
            ext.gemm(a, w, ref, N, -1, 0, 0, S, 0)
            out = torch.empty_like(ref)
            times = {}

            def call(plan, a=a, out=out):
                if plan == "auto":
                    ext.gemm(a, w, out, N, -1, 0, 0, S, 0)
                    return True
                return plans.run(side, plan, a, w, out, S)

            current = plans.pick(M, N, K, S, f32) or "auto"
            if challenge:
                todo = list(dict.fromkeys(["auto", current, *plans.family_candidates(M, N, K, S, f32, fam),
                                           *plans.family_f32_candidates(M, N, K, S, f32, f32ext)]))
            else:
                todo = plans.candidates(M, N, K, S, f32, ext, fam, f32ext)

            def measure(plan):
                try:
                    out.zero_()
                    if not call(plan):
                        return
                    torch.cuda.synchronize()
                    diff = int((_bits(out) != _bits(ref)).sum())
                    if diff:
                        bad.append((label, M, plan, diff))
                        print(f"BITS DIFFER {label} M={M} {plan}: {diff} elements", flush=True)
                        return
                    times[plan] = _bench(lambda: call(plan))
                except Exception as exc:  # noqa: BLE001 - a capacity refusal of one candidate
                    print(f"   {label} M={M} {plan}: {str(exc)[:100]}", flush=True)

            for plan in todo:
                measure(plan)
            if M >= 512:  # tile-order knobs on the two fastest persistent family tiles
                fastest = sorted((p for p in times if p[0] in "mf"), key=times.get)[:2]
                for plan in [k for p in fastest for k in plans.family_knobs(p, fam)]:
                    measure(plan)
            best = min(times, key=times.get)
            keep = current if challenge and current in times else "auto"
            if times[best] > times[keep] * (1.0 - margin):
                best = keep
            rows.append([M, best, round(times[best], 1), round(times["auto"], 1)])
            top = sorted(times.items(), key=lambda kv: kv[1])[:4]
            print(f"{label:18s} N={N:6d} K={K:5d} S={S} {'f32' if f32 else 'bf16'} M={M:5d}: {best:8s} "
                  f"{times[best]:8.1f} us (auto {times['auto']:8.1f})  top {[(p, round(t, 1)) for p, t in top]}", flush=True)
            del a, ref, out
        result[plans.key(N, K, S, f32)] = rows
        del w
        torch.cuda.empty_cache()
        if checkpoint:  # a job cut short keeps its finished cells
            with open(checkpoint, "w") as f:
                json.dump(done(), f, indent=1)
    return done()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", choices=("all", "col", "row"))
    ap.add_argument("--margin", type=float, default=0.02, help="keep upstream's pick unless a plan wins by this")
    ap.add_argument("--out", default=None)
    ap.add_argument("--merge", nargs="*", default=None)
    ap.add_argument("--label", nargs="*", default=(), help="only cells whose label contains one of these")
    ap.add_argument("--segments", type=int, default=None, help="only cells of this S")
    ap.add_argument("--challenge", action="store_true", help="current plan vs the vendored family kernel only")
    args = ap.parse_args()
    if args.merge is not None:
        merged = {"schema": plans.SCHEMA, "plans": {}}
        for f in args.merge:
            part = json.load(open(f))
            if part.get("bit_mismatches"):
                raise SystemExit(f"{f}: bit mismatches {part['bit_mismatches']}")
            merged["device"] = part["device"]
            for k, rows in part["plans"].items():  # a later file's rows replace the same (key, M)
                by_m = {r[0]: r for r in merged["plans"].get(k, [])}
                by_m.update({r[0]: r for r in rows})
                merged["plans"][k] = [by_m[m] for m in sorted(by_m)]
        merged["plans"] = dict(sorted(merged["plans"].items()))
        rows = ",\n".join(f'  {json.dumps(k)}: {json.dumps(v)}' for k, v in merged["plans"].items())
        text = (f'{{\n "schema": {json.dumps(merged["schema"])},\n "device": {json.dumps(merged["device"])},\n'
                f' "plans": {{\n{rows}\n }}\n}}\n')
        json.loads(text)
        open(args.out or plans.TABLE, "w").write(text)
        return 0
    out = args.out or f"hetero_gemm_plans_{args.only}.json"
    data = tune(args.only, args.margin, labels=tuple(args.label), segments=args.segments, challenge=args.challenge,
                checkpoint=out)
    with open(out, "w") as f:
        json.dump(data, f, indent=1)
    return 1 if data["bit_mismatches"] else 0


if __name__ == "__main__":
    sys.exit(main())
