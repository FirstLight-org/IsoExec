"""Check the GLM FP8 projection (reducer mxchain32.e4m3_e4m3.ue8m0) on released four-layer weights, four SM100 GPUs.

torchrun --standalone --nproc-per-node=4 examples/check_glm53_fp8_ue8m0.py CHECKPOINT GEOMETRIES OUTPUT_DIR \
    [--d-max 1,4,8] [--all-weights]

GEOMETRIES: a JSON object {weight name: {"shape": {"N": .., "K": ..}}}, one entry per distinct FP8 projection shape
(examples/glm53_fp8_inputs.py writes it from the checkpoint). The schedule of every weight comes from the deployment declaration and the policy
(isoexec/ops/mm/glm_fp8_sm100/deployment.py), once per requested d_max.

Per geometry and d_max, every comparison on raw words and over all outputs:
  the kernel against the independent reference (reference_ue8m0: no tensor core) for 64 rows; the same rows at
  batch 1 and inside a 1024-row batch; the BF16 root; for a divisible projection the d_max K shards computed as
  separate launches (shard i on GPU i mod 4: physical TP = 4 when d_max = 4) merged by the adjacent-pair tree
  against the one-card kernel, and every TP degree dividing d_max formed from them.
--all-weights: a captured CUDA graph per geometry replayed with every released FP8 weight against eager.
A mismatch stops the run with the first differing position.
"""
import argparse
import json
import os
from pathlib import Path

from safetensors import safe_open
import torch
import torch.distributed as dist

from isoexec.ops.mm.glm_fp8_sm100 import merge_partials
from isoexec.ops.mm.glm_fp8_sm100 import deployment as dep
from isoexec.ops.mm.glm_fp8_sm100 import reference_ue8m0 as reference
from isoexec.ops.mm.glm_fp8_sm100 import ue8m0 as kernel

BIG, AT = 1024, 500
WORLD = 1            # ranks of this run: 4 under torchrun, 1 as a plain process (every K shard on the one card)


def gather(value):
    if WORLD == 1:
        return [value]
    parts = [None] * WORLD
    dist.all_gather_object(parts, value)
    return parts


def same(got, want, what):
    view = torch.int32 if got.dtype == torch.float32 else torch.int16
    if got.shape != want.shape or got.dtype != want.dtype:
        raise AssertionError(f"{what}: shape or dtype differs")
    bad = (got.view(view) != want.view(view)).nonzero()
    if len(bad):
        i = tuple(bad[0].tolist())
        raise AssertionError(f"{what}: {len(bad)}/{got.numel()} words differ, first at {i}: "
                             f"{got.view(view)[i].item():#x} != {want.view(view)[i].item():#x}")
    return got.numel()


def check(name, n, k, d_max, load, rank, counts):
    key = f"model.language_model.layers.{name}.weight"
    schedule = dep.projection_schedule(dep.PRODUCTION, name, n, k, d_max=d_max)
    if schedule.max_tp != d_max and d_max != 1:
        return                                             # not divisible: covered by the d_max = 1 pass
    w, s = load(key).cuda(), load(key + "_scale_inv").cuda()
    rng = torch.Generator().manual_seed(k + n)
    x = torch.randn(64, k, dtype=torch.bfloat16, generator=rng).cuda()
    weight = kernel.requantize(w, s)
    c = counts.setdefault(f"{name} d_max={schedule.max_tp}", {"N": n, "K": k, "segments": k // schedule.segment_length})
    a, sa = kernel.quantize(x)
    if rank == 0:
        y = kernel.project_codes(a, sa, weight, schedule=schedule)
        torch.cuda.synchronize()
        if not torch.isfinite(y).all() or not torch.count_nonzero(y):
            raise AssertionError(f"{name}: nonfinite or all-zero projection")
        ra, rea = reference.quantize(x)
        rb, reb = reference.requantize(w, s)
        c["quantizer_codes_and_exponents"] = (same(a.view(torch.uint8).short(), ra.short(), f"{name} activation codes")
                                              + same(kernel.scale_bytes(sa, k).short() - 127, rea.short(), f"{name} activation exponents"))
        c["requantized_codes_and_exponents"] = (same(weight.codes.view(torch.uint8).short(), rb.short(), f"{name} weight codes")
                                                + same(weight.exponents.short() - 127, reb.short(), f"{name} weight exponents"))
        c["vs_reference_fp32"] = same(y, reference.project_codes(ra, rea, rb, reb, k // schedule.segment_length),
                                      f"{name} kernel vs reference")
        c["batch1_fp32"] = same(kernel.project(x[63:], weight, schedule=schedule), y[63:], f"{name} batch 1 vs 64")
        big = torch.randn(BIG, k, dtype=torch.bfloat16, generator=rng).cuda()
        big[AT:AT + 64] = x
        c[f"batch{BIG}_fp32"] = same(kernel.project(big, weight, schedule=schedule)[AT:AT + 64], y, f"{name} batch {BIG} vs 64")
        c["bf16_root"] = same(kernel.project(x, weight, schedule=schedule, dtype=torch.bfloat16), y.bfloat16(), f"{name} BF16 root")
    if schedule.max_tp > 1:
        # d_max K shards as separate launches, shard i on GPU i mod 4 (each rank quantizes its own slice of x)
        degree = schedule.max_tp
        width = k // degree
        mine = []
        for shard in range(rank, degree, WORLD):
            xs = x[:, shard * width:(shard + 1) * width].contiguous()
            mine.append(kernel.project(xs, weight.k_shard(shard, degree), schedule=schedule, tp_degree=degree))
        local = torch.stack(mine) if mine else torch.empty((0, 64, n), device="cuda")
        parts = gather(local.cpu())
        if rank == 0:
            shards = [None] * degree
            for r, part in enumerate(parts):
                for j, shard in enumerate(range(r, degree, WORLD)):
                    shards[shard] = part[j].cuda()
            shards = torch.stack(shards)
            c[f"tp{degree}_shards_fp32"] = same(merge_partials(shards), y, f"{name} {degree} K shards vs one card")
            tp = degree // 2
            while tp > 1:                                  # every smaller TP degree: its shards are subtrees
                per = degree // tp
                local_roots = torch.stack([merge_partials(shards[i * per:(i + 1) * per]) for i in range(tp)])
                first = kernel.project(x[:, :k // tp].contiguous(), weight.k_shard(0, tp), schedule=schedule, tp_degree=tp)
                same(first, local_roots[0], f"{name} TP={tp} shard 0 kernel vs merged shards")
                c[f"tp{tp}_fp32"] = same(merge_partials(local_roots), y, f"{name} TP={tp} vs one card")
                tp //= 2
    if rank == 0:
        print(f"{name} d_max={schedule.max_tp}: {json.dumps(c)}", flush=True)
    if WORLD > 1:
        dist.barrier()


def check_graph_reloads(geometries, mapping, load, rank, d_max):
    """Replay one captured graph per shape with each released code/scale pair."""
    plans = {}
    for name, g in geometries.items():
        n, k = g["shape"]["N"], g["shape"]["K"]
        plans[n, k] = dep.projection_schedule(dep.PRODUCTION, name, n, k, d_max=d_max)
    weights = sorted(key.removesuffix("_scale_inv") for key in mapping if key.endswith(".weight_scale_inv"))
    graphs, words, done = {}, 0, 0
    for key in weights[rank::WORLD]:
        w, s = load(key).cuda(), load(key + "_scale_inv").cuda()
        n, k = w.shape
        weight = kernel.requantize(w, s)
        if (n, k) not in graphs:
            schedule = plans[n, k]
            x = torch.randn(64, k, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(n + k)).cuda()
            # Capture with zero codes, then replace the payload at the same address
            held = kernel.Ue8m0Weight(torch.zeros_like(weight.codes), weight.exponents.clone(), torch.zeros_like(weight.scales))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                kernel.project(x, held, schedule=schedule)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = kernel.project(x, held, schedule=schedule)
            graphs[n, k] = x, held, graph, result
        x, held, graph, result = graphs[n, k]
        held.codes.copy_(weight.codes)
        held.scales.copy_(weight.scales)
        graph.replay()
        expected = kernel.project(x, weight, schedule=plans[n, k])
        words += same(result, expected, f"CUDA graph replay vs eager for {key}")
        if not torch.isfinite(expected).all() or not torch.count_nonzero(expected):
            raise AssertionError(f"nonfinite or all-zero projection for {key}")
        done += 1
    totals = gather((done, words))
    if sum(t[0] for t in totals) != len(weights) or not weights:
        raise AssertionError("incomplete checkpoint replay coverage")
    if rank == 0:
        print(f"d_max={d_max}: CUDA graph replay == eager for all {len(weights)} FP8 weights at batch 64, "
              f"{sum(t[1] for t in totals)} FP32 words", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("geometries", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--d-max", default="1,4,8")
    parser.add_argument("--all-weights", action="store_true")
    args = parser.parse_args()
    global WORLD
    rank = int(os.environ.get("LOCAL_RANK", 0))
    if "LOCAL_RANK" in os.environ:
        WORLD = int(os.environ["WORLD_SIZE"])
        if WORLD not in (3, 4):
            parser.error("the distributed K-sharding comparison uses three or four local ranks")
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        mapping = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
        args.output_dir.mkdir(parents=True, exist_ok=True)

        def load(key):
            with safe_open(args.checkpoint / mapping[key], framework="pt") as shard:
                return shard.get_tensor(key)
        geometries = json.loads(args.geometries.read_text())
        counts, misfits = {}, []
        for d_max in [int(v) for v in args.d_max.split(",")]:
            for name, g in geometries.items():
                n, k = g["shape"]["N"], g["shape"]["K"]
                problem = dep.shard_misfit(k, d_max)
                if problem:
                    misfits.append(f"{name}: {problem}")
                    if dep.is_divisible(dep.PRODUCTION, name):
                        raise ValueError(f"divisible projection cannot be sharded: {name}: {problem}")
                check(name, n, k, d_max, load, rank, counts)
            if args.all_weights:
                check_graph_reloads(geometries, mapping, load, rank, d_max)
        if rank == 0:
            report = {"deployment": dep.PRODUCTION.declaration(), "d_max_checked": args.d_max, "counts": counts,
                      "k_shards_on": f"{WORLD} distinct GPUs (shard i on GPU i mod {WORLD})" if WORLD > 1 else "one GPU, one launch a shard",
                      "shapes_not_cut_into_whole_scale_groups": misfits}
            (args.output_dir / "projection-ue8m0.json").write_text(json.dumps(report, indent=1))
            print("NOT WHOLE SCALE GROUPS (not divisible projections; scheduled with one shard):", misfits, flush=True)
    finally:
        if WORLD > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
