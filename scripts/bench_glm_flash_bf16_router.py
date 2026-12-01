"""Compare the GLM grouped gate to the schedule-equivalent shared router on released prompt activations."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch

from glm_flash_moe_activations import corpus_rows
from isoexec.models.glm5_3_flash.layers import Checkpoint
from isoexec.models.glm5_3_flash import seams
from isoexec.ops.moe.router_sm100 import ops


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 8, 32, 128, 256, 1024, 4096])
    args = parser.parse_args()
    ck = Checkpoint(args.checkpoint, torch.device("cuda"))
    stem = "model.language_model.layers.3.mlp.gate."
    weight, bias = ck.get(stem + "weight"), ck.get(stem + "e_score_correction_bias")
    data, meta = corpus_rows(args.corpus, args.checkpoint, 3)
    assert weight.shape == (288, 4096) and ops.mega_serves(*weight.shape)
    kw = dict(routing=ops.GROUPED, top_k=8, expert_bias=bias, routed_scale=seams.ROUTED_SCALE)
    methods = dict(fused=ops.route_fused, selected=ops.route)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for rows in args.rows:
            inputs = [data[:rows].cuda(), data[-rows:].cuda()]
            x = inputs[0].clone()
            graphs, outputs = {}, {}
            for name, fn in methods.items():
                first = fn(x, weight, **kw)
                stream.synchronize()
                if args.smoke:
                    outputs[name] = first
                else:
                    graphs[name] = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graphs[name], stream=stream):
                        outputs[name] = fn(x, weight, **kw)
                    graphs[name].replay()
                    stream.synchronize()

            def check(actual, expected):
                for a, e in zip(actual, expected, strict=True):
                    assert torch.equal(a.contiguous().view(torch.uint8), e.contiguous().view(torch.uint8))
            check(outputs["selected"], outputs["fused"])
            if args.smoke:
                print("SMOKE_PASS", rows, flush=True)
                continue
            for batch in inputs:
                x.copy_(batch)
                ref = ops.route_fused(x, weight, **kw, return_logits=True)
                for name, graph in graphs.items():
                    graph.replay()
                    stream.synchronize()
                    check(outputs[name], ref[:2])
            times = {name: [] for name in methods}
            order = list(methods)
            for rnd in range(9):
                x.copy_(inputs[rnd % 2])
                for name in (order if rnd % 2 == 0 else order[::-1]):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(25):
                        graphs[name].replay()
                    end.record()
                    end.synchronize()
                    times[name].append(1000 * start.elapsed_time(end) / 25)
            print(json.dumps(dict(rows=rows, source=meta["corpus_sha256"], graph_us=times,
                                  median_us={name:median(t) for name,t in times.items()})), flush=True)


if __name__ == "__main__":
    main()
