"""Measure the launch plans of the Blackwell side on the deployment's shapes and write ``tuned_sm100.json``.

    python -m isoexec.ops.mm.hetero_gemm.tune_sm100 --only row --out /path/part_row.json
    python -m isoexec.ops.mm.hetero_gemm.tune_sm100 --merge part_col.json part_row.json   # -> tuned_sm100.json

Ownership only (``plans_sm100.py``). Every candidate's output is compared bit for bit with the vendored path's
(``Side.gemm(path="arch")``, which the B200 oracle certifies) on the cell's operands before it is timed; a candidate
that differs is reported and never written.

Timing: device time per call of a back-to-back stream of calls captured in one CUDA graph, operands rotating over
enough copies that every call reads its weight from DRAM (> 3x L2); the minimum over replays (a co-tenant only ever
slows a replay). Candidates are screened with a few replays and the leaders re-timed with more. Each row also
records the stock path's time on the cell's shape (``F.linear``: cuBLAS) for the report; it does not steer the pick.
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

from isoexec.ops.mm import hetero_recipe as recipe
from isoexec.ops.mm.hetero_gemm import binding, plans_sm100
from isoexec.ops.mm.hetero_gemm.tune import COLUMN_N, HIDDEN, ROW_K, _bits, _rand

#: The 27B deployment on B200: column / row TP 1, 2, 4 at the declared d_max 4 (engine TP 2, trainer TP 4).
TPS = (1, 2, 4)
D_MAX = 4
M_GRID = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
L2_BYTES = 126 << 20


def cells(only: str, d_max: int = D_MAX):
    """(label, N, K, S, f32) for every GEMM the 27B model issues under the class at TP 1, 2, 4 (``tune.cells``'s
    set at one declared d_max)."""
    seen, out = set(), []
    if only in ("all", "col"):
        for name, n in COLUMN_N.items():
            for tp in TPS:
                c = (n // tp, HIDDEN, recipe.column_segments(HIDDEN), False)
                if c not in seen and (n // tp) % 8 == 0:
                    seen.add(c); out.append((f"{name}/tp{tp}", *c))
    if only in ("all", "row"):
        for name, k in ROW_K.items():
            for tp in TPS:
                m, _ = recipe.rank_segments(k, tp, d_max)
                c = (HIDDEN, k // tp, m, tp > 1)   # TP 1: the rounded root; above: this rank's FP32 node
                if c not in seen:
                    seen.add(c); out.append((f"{name}/d{d_max}/tp{tp}", *c))
    return out


def graph_us(call, copies: int, rounds: int, target_us: float = 1500.0) -> float:
    """Per-call device us of ``call(i)`` (operands ``i % copies``) replayed back to back in one CUDA graph."""
    for i in range(copies):
        call(i)
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for i in range(2 * copies):
        call(i)
    en.record()
    en.synchronize()
    est = max(st.elapsed_time(en) * 1e3 / (2 * copies), 1.0)
    n = max(16, copies, int(target_us / est))
    n = -(-n // copies) * copies
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        for i in range(copies):
            call(i)
    torch.cuda.current_stream().wait_stream(side_stream)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(n):
            call(i)
    g.replay()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(rounds):
        st.record()
        g.replay()
        en.record()
        en.synchronize()
        best = min(best, st.elapsed_time(en) * 1e3 / n)
    del g
    return best


def tune(only: str, margin: float, m_grid=M_GRID, *, labels=(), screen_rounds=3, rounds=15, keep=6,
         checkpoint=None) -> dict:
    side = binding.side("sm100")
    configs = [tuple(c) for c in side.sm100_plan_ext().configs()]
    lite_configs = [tuple(c) for c in side.lite_sm100_ext().configs()]
    result, bad = {}, []

    def done():
        return {"schema": plans_sm100.SCHEMA, "device": torch.cuda.get_device_name(), "margin": margin,
                "plans": result, "bit_mismatches": bad}

    for label, N, K, S, f32 in cells(only):
        if labels and not any(sub in label for sub in labels):
            continue
        odt = torch.float32 if f32 else torch.bfloat16
        ms = [M for M in m_grid if M * N <= 1 << 29]   # > 1 GiB of bf16 output: not a shape a forward issues
        per = N * K * 2 + max(ms) * K * 2
        copies = max(2, min(24, -(-3 * L2_BYTES // per)))
        ws = [_rand((N, K), N + K + 7 * i, K ** -0.5) for i in range(copies)]
        xs = [_rand((max(ms), K), 1000 + K + 7 * i) for i in range(copies)]
        rows = []
        for M in ms:
            outs = [torch.empty((M, N), dtype=odt, device="cuda") for _ in range(copies)]
            a0, w0 = xs[0][:M], ws[0]
            ref = side.gemm(a0, w0, odt, segments=S, path="arch")
            times = {}

            def timed(plan, r):
                if plan == "auto":   # the vendored path Side._fast falls back to
                    if M <= binding.DECODE_MAX_M:
                        dec = side.decode_ext().gemm
                        fn = lambda a, w, out: dec(a, w, out, 0, 0, 0, S)  # noqa: E731
                    else:
                        arch = side.arch_ext().gemm
                        fn = lambda a, w, out: arch(a, w, out, 0, 0, 0, 0, 0, S, 0)  # noqa: E731
                else:
                    fn = plans_sm100.launcher(side, plan, M, S)
                    if fn is None:
                        return None
                return graph_us(lambda i: fn(xs[i % copies][:M], ws[i % copies], outs[i % copies]), copies, r)

            for plan in plans_sm100.candidates(M, N, K, S, f32, configs, lite_configs):
                try:
                    if plan != "auto":
                        out = torch.full((M, N), float("nan"), dtype=odt, device="cuda")
                        if not plans_sm100.run(side, plan, a0, w0, out, S):
                            continue
                        diff = int((_bits(out) != _bits(ref)).sum())
                        if diff:
                            bad.append((label, M, plan, diff))
                            print(f"BITS DIFFER {label} M={M} {plan}: {diff} elements", flush=True)
                            continue
                    t = timed(plan, screen_rounds)
                    if t is not None:
                        times[plan] = t
                except Exception as exc:  # noqa: BLE001 - a capacity refusal of one candidate
                    print(f"   {label} M={M} {plan}: {str(exc)[:100]}", flush=True)
            lead = sorted(times, key=times.get)[:keep]
            final = {p: timed(p, rounds) for p in dict.fromkeys([*lead, "auto"])}
            native = graph_us(lambda i: torch.nn.functional.linear(xs[i % copies][:M], ws[i % copies]), copies, rounds)
            best = min(final, key=final.get)
            if final[best] > final["auto"] * (1.0 - margin):
                best = "auto"
            rows.append([M, best, round(final[best], 2), round(final["auto"], 2), round(native, 2)])
            top = sorted(final.items(), key=lambda kv: kv[1])[:4]
            print(f"{label:22s} N={N:6d} K={K:5d} S={S} {'f32' if f32 else 'bf16'} M={M:5d}: {best:18s} "
                  f"{final[best]:8.2f} us (auto {final['auto']:8.2f}, native {native:8.2f}, x{final[best] / native:5.3f})"
                  f"  top {[(p, round(t, 2)) for p, t in top]}", flush=True)
            del outs, ref
        result[plans_sm100.key(N, K, S, f32)] = rows
        del ws, xs
        torch.cuda.empty_cache()
        if checkpoint:  # a job cut short keeps its finished cells
            with open(checkpoint, "w") as f:
                json.dump(done(), f, indent=1)
    return done()


def merge(files, out) -> None:
    merged = {"schema": plans_sm100.SCHEMA, "plans": {}}
    for f in files:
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
            f' "columns": ["M", "plan", "plan_us", "auto_us", "native_us"],\n "plans": {{\n{rows}\n }}\n}}\n')
    json.loads(text)
    open(out, "w").write(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", choices=("all", "col", "row"))
    ap.add_argument("--margin", type=float, default=0.02, help="keep the vendored path unless a plan wins by this")
    ap.add_argument("--out", default=None)
    ap.add_argument("--merge", nargs="*", default=None)
    ap.add_argument("--label", nargs="*", default=(), help="only cells whose label contains one of these")
    ap.add_argument("--m", default=None, help="comma-separated M grid (default: 1 .. 8192)")
    args = ap.parse_args()
    if args.merge is not None:
        merge(args.merge, args.out or plans_sm100.TABLE)
        return 0
    out = args.out or f"hetero_gemm_plans_sm100_{args.only}.json"
    m_grid = tuple(int(x) for x in args.m.split(",")) if args.m else M_GRID
    data = tune(args.only, args.margin, m_grid, labels=tuple(args.label), checkpoint=out)
    with open(out, "w") as f:
        json.dump(data, f, indent=1)
    return 1 if data["bit_mismatches"] else 0


if __name__ == "__main__":
    sys.exit(main())
