"""Compare scheduled fused and explicit decode on official BF16 layer 0, including live weight refresh."""

import argparse
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch

from bench_glm_flash_bf16_attention import compare_bits, cupti_breakdown
from bench_glm_flash_sparse import device_occupancy
from isoexec.models.glm5_3_flash.config import geometry
from isoexec.models.glm5_3_flash.layers import Checkpoint, GlmKda, KdaWeights
from isoexec.ops.kda.glm_sm100 import engine


def layer(checkpoint, heads):
    geom = geometry(json.loads((checkpoint / "config.json").read_text()))
    assert not geom.checkpoint_fp8 and geom.checkpoint_layer(0) == 0
    w = KdaWeights.from_checkpoint(Checkpoint(checkpoint, "cuda"), "model.language_model.layers.0.self_attn")
    channels = heads * 128
    for name in ("q_proj", "k_proj", "v_proj", "f_b_proj", "g_b_proj", "q_conv", "k_conv", "v_conv", "dt_bias"):
        setattr(w, name, getattr(w, name)[:channels].contiguous())
    w.b_proj = w.b_proj[:heads].contiguous()
    w.A_log = w.A_log[:heads].contiguous()
    w.o_proj = w.o_proj[:, :channels].contiguous()
    return GlmKda(geom, w, SimpleNamespace(rank=0, size=geom.linear_num_heads // heads))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--heads", type=int, choices=(8, 16), required=True)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if min(args.batch, args.rounds) < 1:
        parser.error("batch and rounds must be positive")
    torch.manual_seed(809)
    b, h = args.batch, args.heads
    packed = layer(args.checkpoint, h)
    explicit = GlmKda(packed.g, packed.w, packed.tp)
    explicit._held = explicit._build(lambda t: t.detach())
    models = dict(explicit=explicit, fused=packed)
    shards = {n: m._shard(False) for n, m in models.items()}
    assert shards["explicit"].w_in is None and shards["fused"].w_in is not None
    pools = {n: m.allocate(b + 1) for n, m in models.items()}
    slots = torch.arange(1, b + 1, device="cuda", dtype=torch.int32)
    bounds = torch.cat([slots.new_zeros(1), (1 + torch.arange(b, device="cuda") % 64).cumsum(0).int()])
    prompt = torch.randn(int(bounds[-1]), packed.g.hidden, device="cuda", dtype=torch.bfloat16)
    prefill = engine.EngineBatch(bounds, slots, torch.zeros_like(slots), False, 0)
    for n in models:
        engine.forward(shards[n], prompt, prefill, pools[n])
    compare_bits(pools["explicit"].rec.data, pools["fused"].rec.data, "prefill records")
    compare_bits(pools["explicit"].conv, pools["fused"].conv, "prefill conv")
    x = torch.randn(b, packed.g.hidden, device="cuda", dtype=torch.bfloat16)
    batch = engine.EngineBatch(None, slots, None, True, 0)

    def step(n):
        return engine.forward(shards[n], x, batch, pools[n])

    outs = {}
    graphs = {}
    for n in models:
        step(n)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs[n] = step(n)
        graphs[n] = g
    sums = dict(output=0, record_bytes=0, convolution=0)

    def check():
        sums["output"] += compare_bits(outs["explicit"], outs["fused"], "FP32 subtree")
        sums["record_bytes"] += compare_bits(pools["explicit"].rec.data, pools["fused"].rec.data, "record")
        sums["convolution"] += compare_bits(pools["explicit"].conv, pools["fused"].conv, "conv")

    def replay():
        x.normal_()
        for g in graphs.values():
            g.replay()
        check()

    replay()
    pointers = {
        key: getattr(shards["fused"], key).data_ptr() for key in ("w_in", "w_fg", "w_qkv", "w_fb", "w_gb")
    }
    # Both graphs see exactly the same next sequence position before and after
    # the refresh. Restore the official weights for the throughput measurements.
    rec_before = pools["explicit"].rec.data.clone()
    conv_before = pools["explicit"].conv.clone()
    for g in graphs.values():
        g.replay()
    check()
    original = outs["explicit"].clone()

    def flip_and_refresh(old_record, old_conv):
        for name in ("v_proj", "f_a_proj", "g_b_proj"):
            getattr(packed.w, name).neg_()
        for m in models.values():
            m.refresh()
        assert all(getattr(shards["fused"], key).data_ptr() == ptr for key, ptr in pointers.items())
        held = shards["fused"]
        assert torch.equal(held.w_qkv[-h * 128 :], packed.w.v_proj)
        assert torch.equal(held.w_fa, packed.w.f_a_proj) and torch.equal(held.w_fg[1], packed.w.g_b_proj)
        for pool in pools.values():
            pool.rec.data.copy_(old_record)
            pool.conv.copy_(old_conv)
        for graph in graphs.values():
            graph.replay()
        check()

    flip_and_refresh(rec_before, conv_before)
    assert not torch.equal(original, outs["explicit"])
    flip_and_refresh(rec_before, conv_before)
    compare_bits(original, outs["explicit"], "restored released weights")
    del rec_before, conv_before
    for _ in range(3):
        replay()
    busy = device_occupancy()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = {n: [] for n in models}
    clean = []
    for i in range(args.rounds):
        occupied = busy()
        x.normal_()
        for n in models if i % 2 == 0 else reversed(models):
            start.record()
            for _ in range(8):
                graphs[n].replay()
            end.record()
            end.synchronize()
            samples[n].append(start.elapsed_time(end) * 1000 / 8)
        clean.append(not (occupied or busy()))
        check()
    cupti = {}
    if args.profile:
        for n in models:
            occupied = busy()
            cupti[n] = cupti_breakdown(lambda: step(n), None)
            cupti[n]["clean"] = not (occupied or busy())
    print(
        json.dumps(
            dict(
                checkpoint=str(args.checkpoint),
                rank=0,
                heads=h,
                layer=0,
                batch=b,
                initial_positions=list(range(1, min(b, 64) + 1)),
                scope="official KDA FP32 subtree before TP transport",
                checked=sums,
                weight_refresh=True,
                pointers_preserved=list(pointers),
                clean=clean,
                round_us=samples,
                median_us={
                    n: statistics.median([v for v, c in zip(vals, clean) if c]) if any(clean) else None
                    for n, vals in samples.items()
                },
                cupti=cupti,
            )
        )
    )


if __name__ == "__main__":
    main()
