"""Compare physical tile ownership and merge implementations for the same declared BF16 mHC boundary."""

import argparse
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from bench_glm_flash_bf16_common import as_tuple, functions, inputs
from bench_glm_flash_sparse import device_occupancy
from isoexec.models.glm5_3_flash import config, layers
from isoexec.ops.mm.deepgemm_sm100 import segtree
from isoexec.ops.mm.mm_sm100 import segments
from isoexec.ops.residual.mhc_sm100 import ops, policy_split
from isoexec.ops.residual.mhc_sm100._extension import extension


def frozen_extension(path):
    # The CUDA loader uses the public module name. Give the frozen reference a
    # distinct Python package while retaining its compiled PyInit symbol.
    actual = extension()
    if Path(actual.__file__).samefile(path):
        raise ValueError("The previous and candidate merge extensions must be different builds")
    spec = importlib.util.spec_from_file_location("mhc_prior." + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def capture(fn, xs, *, prior, single_tile, packed):
    run_partials = segtree.partials

    def projection(*args, **kwargs):
        return run_partials(*args, **{**kwargs, "single_n_tile": single_tile})

    with ExitStack() as ctx:
        ctx.enter_context(patch.object(segtree, "partials", projection))
        if not packed:
            ctx.enter_context(patch.object(ops, "extension", lambda: prior))
            ctx.enter_context(patch.object(policy_split, "extension", lambda: prior))
        fn(*xs)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = as_tuple(fn(*xs))
    return graph, outputs


def measure(ck, geom, region, rows, op, prior, rounds, replays, busy):
    xs, weights = inputs(ck, geom, rows, op)
    fn, _, _ = functions("isoexec", op, geom, weights, mhc_region=region)
    choices = {"public": (False, False), "single_tile": (True, False), "single_tile_packed": (True, True)}
    captured = {name: capture(fn, xs, prior=prior, single_tile=tile, packed=packed)
                for name, (tile, packed) in choices.items()}
    count = 0
    for _ in range(2):
        for graph, _ in captured.values():
            graph.replay()
        torch.cuda.synchronize()
        expected = captured["public"][1]
        for _, actual in captured.values():
            for a, b in zip(expected, actual, strict=True):
                if not torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)):
                    raise AssertionError(f"{op} disagrees with the original captured program at rows={rows}")
        count += sum(a.numel() for a in expected)
        xs[0].neg_()
    samples = {name: [] for name in choices}
    clean = []
    names = list(choices)
    for rnd in range(rounds):
        occupied = busy()
        for name in names[rnd % len(names):] + names[:rnd % len(names)]:
            graph = captured[name][0]
            graph.replay()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / replays)
        clean.append(not (occupied or busy()))
    medians = {name: median(v for v, keep in zip(seq, clean, strict=True) if keep) if any(clean) else None
               for name, seq in samples.items()}
    return {"op": op, "rows": rows, "words_per_arm": count, "clean_rounds": clean,
            "rounds_us": samples, "median_us": medians}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("scalar_extension", type=Path)
    p.add_argument("--rows", type=int, nargs="+", required=True)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--replays", type=int, default=15)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(*args.rows, args.rounds, args.replays) < 1:
        p.error("Rows, rounds and replays must be positive")
    geom = config.geometry(json.loads((args.checkpoint / "config.json").read_text()))
    ck = layers.Checkpoint(args.checkpoint)
    prior = frozen_extension(args.scalar_extension)
    busy = device_occupancy()
    region = segments.Region(24, segments.TARGET_BATCH)
    with torch.inference_mode():
        results = [measure(ck, geom, region, rows, op, prior, args.rounds, args.replays, busy)
                   for rows in args.rows for op in ("mhc_pre_norm", "mhc_post_pre_norm", "mhc_post")]
    ck.close()
    args.output.write_text(json.dumps({"device_uuid": str(torch.cuda.get_device_properties(0).uuid),
                                      "program": policy_split.declaration(geom.hidden, region),
                                      "runs": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
