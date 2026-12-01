"""Benchmark the two GLM FP8 MoE GEMMs on one real checkpoint shard, keeping the accumulation schedule fixed."""
import argparse
import json
from itertools import product
import statistics
import os
import pynvml
from pathlib import Path

import torch
from safetensors import safe_open

from isoexec.ops.moe.glm_checkpoint_sm100 import compact, ue8m0
from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map
from isoexec.ops.moe.router_sm100.ops import GROUPED, route_fused


def load(checkpoint, layer, ep, rank):
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"model.language_model.layers.{layer}.mlp."

    def get(name):
        key = prefix + name
        with safe_open(checkpoint / index[key], framework="pt") as f:
            return f.get_tensor(key).cuda()

    router = get("gate.weight")
    bias = get("gate.e_score_correction_bias").float()
    emap = contiguous_map(router.shape[0], ep)

    def expert(e):
        group = "shared_experts" if e == emap.E else f"experts.{e}"
        return tuple((get(f"{group}.{p}.weight"), get(f"{group}.{p}.weight_scale_inv"))
                     for p in ("gate_proj", "up_proj", "down_proj"))

    packed = ue8m0.PackedExperts.pack(expert, emap.local_experts(rank))
    return router, bias, packed, emap


def graph_time(graphs, rounds, replays):
    samples = {key: [] for key in graphs}
    keys = list(graphs)
    clean = []
    pynvml.nvmlInit()
    uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
    handle = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + uuid.removeprefix("GPU-"))
    def free():
        return all(p.pid == os.getpid() for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle))
    for it in range(rounds):
        free_at_start = free()
        for key in keys[it % len(keys):] + keys[:it % len(keys)]:
            graph = graphs[key]
            graph.replay()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            samples[key].append(start.elapsed_time(end) * 1000 / replays)
        clean.append(free_at_start and free())
    pynvml.nvmlShutdown()
    return samples, clean


def projection(args, a, scales, weight, tiled, ends, live, stage, tokens, seed):
    dg = ue8m0.mm._dg()
    out = torch.empty((a.shape[0], weight.n), device=a.device, dtype=torch.float32)
    ref = torch.empty_like(out)
    opts = dict(num_segments=1, grouped_layout=ends, m_alignment=16, ensure_zero_padding=False)
    dg.fp8_ue8m0_gemm_nt(a, scales, weight.codes, weight.scales, ref, **opts)
    torch.cuda.synchronize()
    expected = ref.index_select(0, live).view(torch.int32)
    graphs = {}
    if not args.smoke_only:
        default = torch.cuda.CUDAGraph()
        with torch.cuda.graph(default):
            dg.fp8_ue8m0_gemm_nt(a, scales, weight.codes, weight.scales, out, **opts)
        default.replay()
        torch.cuda.synchronize()
        if not torch.equal(out.index_select(0, live).view(torch.int32), expected):
            raise RuntimeError(f"default graph changed live FP32 roots in {stage}")
        graphs["row/default"] = default
    layouts = (("row", weight.codes), ("tile128", tiled))
    lookups = (False, True) if args.compare_indexed else (False,)
    for (layout, codes), ctas, depth, indexed in product(layouts, args.ctas, args.depths, lookups):
        key = f"{layout}/cta{ctas}/stages{depth}" + ("/indexed" if indexed else "")
        tuning = dict(cluster_ctas=ctas, pipeline_stages=depth, indexed_groups=indexed)
        dg.fp8_ue8m0_gemm_nt(a, scales, codes, weight.scales, out, **opts, **tuning)
        torch.cuda.synchronize()
        if not torch.equal(out.index_select(0, live).view(torch.int32), expected):
            raise RuntimeError(f"FP32 root mismatch in {stage} at {tokens} tokens, {key}, seed {seed}")
        if not args.smoke_only:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                dg.fp8_ue8m0_gemm_nt(a, scales, codes, weight.scales, out, **opts, **tuning)
            graph.replay()
            torch.cuda.synchronize()
            if not torch.equal(out.index_select(0, live).view(torch.int32), expected):
                raise RuntimeError(f"captured FP32 root mismatch in {stage}, {key}")
            graphs[key] = graph
    row = dict(stage=stage, tokens=tokens, seed=seed, live_rows=live.numel(), ep=args.ep, rank=args.rank,
               layer=args.layer, alignment=16, smoke_only=args.smoke_only, root_mismatches=0)
    if graphs:
        samples, clean = graph_time(graphs, args.rounds, args.replays)
        medians = {key: statistics.median([t for t, ok in zip(values, clean) if ok]) if any(clean) else None
                   for key, values in samples.items()}
        row.update(median_us=medians, round_us=samples, clean_rounds=clean)
    print(json.dumps(row), flush=True)
    return ref


@torch.no_grad()
def run(args):
    router, bias, packed, emap = load(args.checkpoint, args.layer, args.ep, args.rank)
    owner, local = emap.tables(args.rank, router.device)
    tiled = [compact.tile_weight(w.codes) for w in (packed.gate_up, packed.down)]
    for t in args.tokens:
        for seed in args.seeds:
            gen = torch.Generator(device=router.device).manual_seed(seed + t)
            x = torch.randn((t, router.shape[1]), dtype=torch.bfloat16, device=router.device, generator=gen)
            ids, _ = route_fused(x, router, routing=GROUPED, top_k=8, expert_bias=bias, routed_scale=2.5)
            if args.smoke_only:
                torch.cuda.synchronize()
            ends, src, dest, _ = compact.layout(ids, owner, local, args.rank, args.ep, packed.count, 16)
            if args.smoke_only:
                torch.cuda.synchronize()
            live = dest[dest >= 0].long()
            a, scales = ue8m0.mm.quantize(x, rows=src)
            if args.smoke_only:
                torch.cuda.synchronize()
            gu = projection(args, a, scales, packed.gate_up, tiled[0], ends, live, "gate_up", t, seed)
            a, scales = compact.swiglu(gu, dest)
            if args.smoke_only:
                torch.cuda.synchronize()
            projection(args, a, scales, packed.down, tiled[1], ends, live, "down", t, seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--layer", type=int, default=3)
    p.add_argument("--ep", type=int, default=4)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--tokens", type=int, nargs="+", default=[2, 8, 16, 46, 91, 256])
    p.add_argument("--seeds", type=int, nargs="+", default=[790, 1271])
    p.add_argument("--ctas", type=int, nargs="+", choices=[1, 2], default=[1, 2])
    p.add_argument("--depths", type=int, nargs="+", default=[0, 4, 7],
                   help="producer ring depths, 0 selects the architecture's maximum")
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--replays", type=int, default=9)
    p.add_argument("--compare-indexed", action="store_true", help="also check and time binary expert lookup")
    p.add_argument("--smoke-only", action="store_true")
    run(p.parse_args())
