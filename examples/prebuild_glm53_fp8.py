"""Record (and compile) every GLM FP8 kernel the deployment can need, for FL's prebuilt cache (no JIT on the cluster).

    ISOEXEC_PREBUILT_DIR=<cache> python examples/prebuild_glm53_fp8.py GEOMETRIES --d-max 1,4,8 --out keys.json
    ISOEXEC_PREBUILT_DIR=<cache> python -m isoexec.ops.prebuilt warm-deepgemm --dir <cache> --max-m <largest rows per GPU>
    ISOEXEC_PREBUILT_DIR=<cache> ISOEXEC_PREBUILT_ONLY=1 python examples/prebuild_glm53_fp8.py GEOMETRIES --d-max .. --verify --max-m N

The first command calls every (shape, schedule) of the deployment declaration (mm/glm_fp8_sm100/deployment.py) once
on zero operands: each call records its signature in <cache>/dg-shapes.jsonl and compiles the kernel of that row
count. The second compiles every row-count-dependent configuration (the projection kernels; the expert program does
not depend on the row count, its four token tiles are compiled by the sweep too). The third repeats the calls with
compilation forbidden, over every row count up to --max-m: any kernel missing from the cache fails with
ISOEXEC_PREBUILT_MISSING. GEOMETRIES: {weight name: {"shape": {"N", "K"}}}, one entry per distinct FP8 projection
shape (examples/glm53_fp8_inputs.py writes it from the checkpoint).

The projection backward adds no DeepGEMM JIT kernel (mm_sm100/general, an ahead-of-time extension of the prebuilt
registry). The expert backward (glm_fp8_moe_bwd) uses the forward's grouped kernel at tile 128 and the grouped BF16
dgrad / wgrad kernels. The k-grouped wgrad's launch configuration is a function of a bucket -- the mean rows per
local expert rounded up onto the fixed ladder 128 * 2^j, j = 0 .. 10, clamped at the top (glm_bf16_wgrad_bucket) --
and every ladder value is built and verified for every local expert count, both gradient dtypes and both weight
shapes: the keys built are exactly the keys any row count can reach. --enumerate prints, for every token count
1 .. --max-m and every local expert count, the buckets reached (CPU only).
The size-class EP exchange (ep.ep_moe_forward_capacity) adds no kernel: one captured graph per capacity uses these.

Keys: projections (name class, N, K, segments, output dtype); expert program (local experts G, H, I, gate / down
segments) for every EP degree of the declaration and every distinct local-expert count of its contiguous placement;
combine (H, top_k, slots).
"""
import argparse
import json
from pathlib import Path

import torch

from isoexec.ops.mm.deepgemm_sm100 import jit_warm
from isoexec.ops.mm.glm_fp8_sm100 import deployment as dep
from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map

EXPERTS, TOP_K = 288, 8


def keys(geometries, d_maxes):
    rows = []
    hidden = inter = None
    for d_max in d_maxes:
        for name, g in geometries.items():
            n, k = g["shape"]["N"], g["shape"]["K"]
            if ".experts." in name:
                if name.endswith("gate_proj"):
                    inter, hidden = n, k
                continue                                   # run by the expert program, not as a plain projection
            schedule = dep.projection_schedule(dep.PRODUCTION, name, n, k, d_max=d_max)
            for tp in (t for t in (1, 2, 4, 8) if schedule.max_tp % t == 0 and (k // t) % 512 == 0):
                for dtype in (("float32",) if tp > 1 else ("bfloat16", "float32")):
                    rows.append({"kind": "glm_fp8_proj", "n": n, "k": k // tp, "segments": schedule.local_segments(n, k // tp, tp),
                                 "dtype": dtype})
    groups = sorted({len(contiguous_map(EXPERTS, size).local_experts(r)) for size in dep.PRODUCTION.ep_degrees for r in range(size)})
    for g in groups:
        rows.append({"kind": "glm_fp8_moe", "groups": g, "hidden": hidden, "inter": inter, "gate_segments": 1,
                     "down_segments": 1, "zero_padding": False})
        rows.append({"kind": "glm_fp8_moe_bwd", "groups": g, "hidden": hidden, "inter": inter})
    rows.append({"kind": "glm_fp8_combine", "width": hidden, "top_k": TOP_K, "slots": TOP_K + 1})
    unique = {json.dumps(r, sort_keys=True) for r in rows}
    return [json.loads(r) for r in sorted(unique)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometries", type=Path)
    parser.add_argument("--d-max", default="1,4,8")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--max-m", type=int, default=1)
    parser.add_argument("--enumerate", action="store_true")
    args = parser.parse_args()
    rows = keys(json.loads(args.geometries.read_text()), [int(v) for v in args.d_max.split(",")])
    if args.enumerate:
        from isoexec.ops._vendor.deep_gemm import load
        from isoexec.ops.moe.glm_checkpoint_sm100.ue8m0 import BACKWARD_TILE
        dg = load()
        ladder = set(dg.glm_bf16_wgrad_buckets())
        for groups in sorted({r["groups"] for r in rows if r["kind"] == "glm_fp8_moe_bwd"}):
            reached = set()
            for tokens in range(1, args.max_m + 1):
                for routes in (tokens * (TOP_K + 1), tokens * TOP_K * 64 + tokens):     # balanced, and every route of 64 ranks
                    capacity = -(-(routes + min(groups, routes) * (BACKWARD_TILE - 1)) // BACKWARD_TILE) * BACKWARD_TILE
                    reached.add(dg.glm_bf16_wgrad_bucket(capacity, groups))
            if not reached <= ladder:
                raise AssertionError(f"local experts {groups}: buckets {sorted(reached - ladder)} are not on the ladder")
            print(f"local experts {groups}: token counts 1..{args.max_m} reach buckets {sorted(reached)}; all on the "
                  f"built ladder {sorted(ladder)}", flush=True)
        return
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.inference_mode():
        for row in rows:
            pool = {}
            for m in range(1, (args.max_m if args.verify else 1) + 1):
                jit_warm.note(row["kind"], **{k: v for k, v in row.items() if k != "kind"})
                jit_warm._call(row, m, pool, device)
            torch.cuda.synchronize()
            print(("loaded without compiling: " if args.verify else "recorded: ") + json.dumps(row, sort_keys=True), flush=True)
    if args.out:
        args.out.write_text(json.dumps({"deployment": dep.PRODUCTION.declaration(), "d_max": args.d_max, "keys": rows}, indent=1))
    print(f"{len(rows)} keys", flush=True)


if __name__ == "__main__":
    main()
