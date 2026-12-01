"""Explicit and packed official KDA layer 0 rank-local prefill through its FP32 output-projection subtree, including mutable state."""
import argparse
import json
import statistics
from pathlib import Path

import torch

from bench_glm_flash_bf16_attention import compare_bits, cupti_breakdown
from bench_glm_flash_sparse import device_occupancy
from bench_glm_flash_bf16_attention_kda_serving import layer
from isoexec.models.glm5_3_flash.layers import GlmKda
from isoexec.ops.kda.glm_sm100 import engine


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--heads", required=True, choices=(8, 16), type=int)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    if min(args.batch, args.tokens, args.rounds) < 1:
        p.error("batch, tokens and rounds must be positive")
    b, t, h = args.batch, args.tokens, args.heads
    torch.manual_seed(231)
    model = layer(args.checkpoint, h)
    g = model.g
    explicit = GlmKda(g, model.w, model.tp)
    shards = [explicit._build(lambda w: w.detach()), model._shard(False)]
    assert shards[0].w_in is None and shards[1].w_in is not None
    slots = torch.arange(1, b+1, device="cuda", dtype=torch.int32)
    pools = [model.allocate(b+1), model.allocate(b+1)]
    x = torch.randn((b, t, g.hidden), device="cuda", dtype=torch.bfloat16)
    def commands(lo, hi):
        xx = x[:, lo:hi].reshape(-1, g.hidden).contiguous()
        cu = torch.arange(b+1, device="cuda", dtype=torch.int32) * (hi-lo)
        batch = engine.EngineBatch(cu, slots, torch.full((b,), bool(lo), device="cuda"), False)
        def run(index):
            return engine.forward(shards[index], xx, batch, pools[index])
        return (lambda: run(0)), (lambda: run(1))
    outputs = 0
    prefix = 0
    for stop in sorted({min(t, n) for n in (3, 47, 63, 64, 65, t)}):
        before, after = commands(prefix, stop)
        outputs += compare_bits(before(), after(), "official FP32 subtree")
        compare_bits(pools[0].rec.data, pools[1].rec.data, "official KDA record")
        compare_bits(pools[0].conv, pools[1].conv, "official convolution window")
        prefix = stop
    before, after = commands(0, t)
    outputs += compare_bits(before(), after(), "official full prefill subtree")
    compare_bits(pools[0].rec.data, pools[1].rec.data, "official full prefill record")
    compare_bits(pools[0].conv, pools[1].conv, "official full prefill convolutions")
    torch.cuda.synchronize()
    events = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    active = device_occupancy()
    fns = dict(explicit=before, fused=after)
    samples = {n: [] for n in fns}
    clean = []
    for i in range(args.rounds):
        busy = active()
        for n in fns if i % 2 == 0 else reversed(fns):
            events[0].record()
            fns[n]()
            events[1].record()
            events[1].synchronize()
            samples[n].append(1000*events[0].elapsed_time(events[1]))
        clean.append(not (busy or active()))
    profiles = {}
    if args.profile:
        for n, fn in fns.items():
            busy = active()
            profiles[n] = cupti_breakdown(fn, None)
            profiles[n]["clean"] = not (busy or active())
    print(json.dumps({"checkpoint": str(args.checkpoint), "layer": 0, "heads": h, "batch": b, "tokens": t,
                      "scheduled_output_elements": outputs, "record_bytes_checked_per_boundary": pools[0].rec.data.numel(),
                      "convolution_elements_checked_per_boundary": pools[0].conv.numel(), "rank": 0,
                      "provider": "IsoExec engine.forward including FP32 O-projection subtree; excludes TP transport",
                      "rounds_us": samples, "clean": clean, "cupti": profiles,
                      "median_us": {n: statistics.median(v for v,c in zip(u,clean) if c) if any(clean) else None
                                    for n,u in samples.items()}}))


if __name__ == "__main__":
    main()
