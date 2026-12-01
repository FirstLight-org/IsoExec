"""Capture graph timings for the real-weight suboperations of the generated mHC split."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from bench_glm_flash_bf16_common import inputs, measure
from isoexec.models.glm5_3_flash import config, layers
from isoexec.models.glm5_3_flash.attention import _rms
from isoexec.ops.mm.deepgemm_sm100 import segtree
from isoexec.ops.mm.mm_sm100 import segments
from isoexec.ops.residual.mhc_sm100 import policy_split


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    g = config.geometry(json.loads((a.checkpoint / "config.json").read_text()))
    region = segments.Region(24, segments.TARGET_BATCH)
    group, _, lanes, visits = policy_split.program(g.hidden, region)
    ck = layers.Checkpoint(a.checkpoint)
    with torch.inference_mode(), a.output.open("x") as out:
        (x,), (w, nw) = inputs(ck, g, a.rows, "mhc_pre_norm")
        weight = F.pad(w.fn, (0, 0, 0, 8))
        parts = policy_split.projection_partials(x, w.fn, group.G)
        ext = policy_split.extension()
        tail = lambda: ext.policy_tail(x, parts, w.scale, w.base, lanes, visits, g.rms_norm_eps, g.hc_eps,
                                      g.hc_sinkhorn_iters, False)
        col = tail()[3]
        cases = {
            "weight_pad": lambda: F.pad(w.fn, (0, 0, 0, 8)),
            "projection_padded": lambda: segtree.partials(x.flatten(1), weight, group.G, stable_weight=False),
            "projection_direct": lambda: policy_split.projection_partials(x, w.fn, group.G),
            "independent_sumsq": lambda: ext.policy_sumsq(x, lanes, visits),
            "concurrent_projection_sumsq": lambda: policy_split.projected_inputs(x, w.fn, group.G, lanes, visits),
            "sumsq_sinkhorn_collapse": tail,
            "post_norm": lambda: _rms(col, nw, g.rms_norm_eps),
            "total_unfused": lambda: _rms(layers.mhc_split(x, w, g, region)[2], nw, g.rms_norm_eps),
            "total_fused": lambda: layers.mhc_split_norm(x, w, g, nw, region),
        }
        for name, run in cases.items():
            times, rejected = measure(run, (), 5, 15)
            print(json.dumps(dict(name=name, rows=a.rows, median_us=median(times["graph"]),
                                  graph_us=times["graph"], rejected_rounds=rejected)), file=out, flush=True)


if __name__ == "__main__":
    main()
