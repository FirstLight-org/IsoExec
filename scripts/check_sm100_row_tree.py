"""Compare SM100 local row-parallel roots on released BF16 weights; no inter-rank transport is timed."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
from bench_glm_flash_sparse import device_occupancy
from bench_glm_flash_bindings import BenchmarkBindings

from isoexec.models.glm5_3_flash import config, layers
from isoexec.ops.collectives.pik.plan import ReductionPlan
from isoexec.ops.mm.deepgemm_sm100 import segtree
from isoexec.ops.mm.mm_sm100 import segments


@contextmanager
def physical_layout(value, n_multiple):
    from isoexec.ops.mm.deepgemm_sm100 import ops as dgo

    dg = dgo._dg()
    original = segtree.LEAF_REGS
    try:
        segtree.LEAF_REGS = value
        dg.set_block_size_multiple_of((1, n_multiple))
        yield
    finally:
        segtree.LEAF_REGS = original
        dg.set_block_size_multiple_of((1, 1))


@torch.inference_mode()
def run(weight, full_k, rows, degree, rank, target, args, occupied):
    # PIK constructs architecture-specific autotune candidates at import time.
    from isoexec.ops.collectives.pik import gemm

    local_k = full_k // degree
    w = weight[:, rank * local_k : (rank + 1) * local_k].clone(memory_format=torch.contiguous_format)
    plan = ReductionPlan(
        num_leaves=8 * segments.schedule(full_k, 8, segments.Region(weight.shape[0], target)).G,
        leaf_dtype=torch.float32,
    )
    dtype = torch.bfloat16 if degree == 1 else torch.float32
    x = torch.empty(rows, local_k, device=w.device, dtype=torch.bfloat16)
    gen = torch.Generator(device=x.device).manual_seed(args.seed)
    x.normal_(generator=gen)
    arms = [("public", "sm100seg", False, 1), ("auto", None, False, 1), ("on_chip", "sm100dg", False, 1), ("on_chip_regs", "sm100dg", True, 1)]
    arms.extend((f"on_chip_n_multiple_{n}", "sm100dg", False, n) for n in args.tile_n)
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    native_dispatch = BenchmarkBindings()
    stock = UnquantizedLinearMethod()
    native_layer = SimpleNamespace(weight=w)
    dev = torch.cuda.current_device()
    stock.apply(native_layer, x)
    torch.cuda.synchronize(dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        native_out = stock.apply(native_layer, x)
    captured = {"native_vllm": (graph, native_out)}
    if native_dispatch._dispatch() != native_dispatch.dispatch:
        raise AssertionError("vLLM GEMM CUDA registrations differ from the fresh-process stock")
    for name, schedule, regs, n_multiple in arms:
        out = torch.empty(rows, weight.shape[0], device=w.device, dtype=dtype)
        with physical_layout(regs, n_multiple):

            def launch(out=out, schedule=schedule):
                got = gemm.ti_gemm(
                    x, w, plan=plan, tp_size=degree, tp_rank=rank, k_full=full_k, out=out, schedule=schedule
                )
                if got.data_ptr() != out.data_ptr():
                    raise AssertionError("the producer replaced its caller's destination")

            launch()
            torch.cuda.synchronize(dev)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch()
        captured[name] = graph, out
    fresh = torch.neg(w)
    published = torch.empty_like(w)
    refreshed_root = torch.empty_like(captured["public"][1])

    def update_then_project():
        # This producer is a captured kernel. A dependent GEMM must observe its B stores
        # even when the global EARLY setting normally allows immutable weights to prefetch.
        torch.neg(fresh, out=published)
        gemm.ti_gemm(x, published, plan=plan, tp_size=degree, tp_rank=rank,
                     k_full=full_k, out=refreshed_root)

    update_then_project()
    torch.cuda.synchronize(dev)
    refresh_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(refresh_graph):
        update_then_project()
    verified = 0
    native_errors = []
    with torch.no_grad():
        for pattern in (0, 1, 2):
            x.normal_(generator=gen)
            if pattern == 1:
                x[:, 1::2].neg_()
                x[:, 4::11] *= 16
                x[::17] = 0
            elif pattern == 2:
                x[:, ::7] *= 0.03125
                # Graph must consume this updated weight storage on replay.
                w[::127, ::73].neg_()
            for graph, _ in captured.values():
                graph.replay()
            torch.cuda.synchronize(dev)
            expected = captured["public"][1]
            torch.neg(w, out=fresh)
            published.zero_()
            refresh_graph.replay()
            torch.cuda.synchronize(dev)
            if not torch.equal(expected.view(torch.uint8), refreshed_root.view(torch.uint8)):
                raise AssertionError("the default path failed to consume the preceding captured parameter update")
            for name, (_, actual) in captured.items():
                if name == "native_vllm":
                    delta = actual.float() - expected.float()
                    err = (torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(expected.float()).clamp_min(1e-30)).item()
                    if not err < 0.02:
                        raise AssertionError((name, rows, degree, pattern, err))
                    native_errors.append(err)
                    continue
                if not torch.equal(expected.view(torch.uint8), actual.view(torch.uint8)):
                    wrong = (expected.view(torch.uint8) != actual.view(torch.uint8)).sum().item()
                    raise AssertionError((name, rows, degree, pattern, wrong))
                if not torch.isfinite(actual).all().item():
                    raise AssertionError((name, "nonfinite output"))
            verified += expected.numel()
    w[::127, ::73].neg_()  # Restore the actual published weights for all timing rounds.
    x.normal_(generator=gen)
    keys = list(captured)
    raw = {k: [] for k in keys}
    clean = []
    for i in range(args.rounds):
        busy = occupied()
        for name in keys[i % len(keys) :] + keys[: i % len(keys)]:
            graph = captured[name][0]
            graph.replay()
            torch.cuda.synchronize(dev)
            start = perf_counter()
            for _ in range(args.replays):
                graph.replay()
            torch.cuda.synchronize(dev)
            raw[name].append((perf_counter() - start) * 1e6 / args.replays)
        clean.append(not (busy or occupied()))
    med = {k: median(v for v, ok in zip(raw[k], clean, strict=True) if ok) if any(clean) else None for k in keys}
    return {
        "runtime_rows": rows,
        "logical_tp": degree,
        "local_shard_rank": rank,
        "local_k": local_k,
        "leaf_k": plan.leaf_k(full_k),
        "leaves_per_rank": plan.leaves_per_rank(degree),
        "root_dtype": str(dtype),
        "target_batch": target,
        "preceding_captured_weight_update_words": verified,
        "auto_selected": gemm._pick_schedule(x, w, expected, local_k // (plan.num_leaves // degree),
                                             plan.num_leaves // degree, torch.float32),
        "full_words_checked_per_candidate": verified,
        "native_vllm": {
            "method": type(stock).__name__, "implementation": getattr(stock._gemm_impl, "__name__", repr(stock._gemm_impl)),
            "stock_aten_cuda": native_dispatch.dispatch, "local_output_dtype": str(native_out.dtype),
            "relative_l2_per_input": native_errors,
        },
        "rounds_us": raw,
        "clean_rounds": clean,
        "median_us": med,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--rows", nargs="+", type=int, default=[37, 127, 257, 641, 1024, 1536, 4096])
    p.add_argument("--tp", nargs="+", type=int, default=[1, 4])
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--target-batch", type=int, default=128)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--replays", type=int, default=5)
    p.add_argument("--tile-n", type=int, nargs="*", default=[], choices=(32, 48, 64, 80, 96, 112, 128),
                   help="try legal multiples of the physical output tile width with FP32 partials in TMEM")
    p.add_argument("--weight-shape", type=int, nargs=2, metavar=("OUT", "IN"),
                   help="use a rectangular slice of the published weight to qualify other projector geometries")
    p.add_argument("--seed", type=int, default=2947)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if min(*a.rows, a.rounds, a.replays) < 1 or any(tp not in (1, 2, 4, 8) or not 0 <= a.rank < tp for tp in a.tp):
        p.error("invalid degree, rank or row count")
    torch.cuda.set_device(0)
    geom = config.geometry(json.loads((a.checkpoint / "config.json").read_text()))
    ck = layers.Checkpoint(a.checkpoint)
    weight = ck.get("model.language_model.layers.0.mlp.down_proj.weight")
    ck.close()
    if weight.dtype != torch.bfloat16 or weight.shape != (geom.hidden, geom.intermediate_size):
        raise ValueError("expected the published BF16 dense down projection")
    full_k = geom.intermediate_size
    if a.weight_shape:
        width, full_k = a.weight_shape
        if not (0 < width <= weight.shape[0] and 0 < full_k <= weight.shape[1] and width % 16 == 0
                and all(full_k % degree == 0 for degree in a.tp)):
            p.error("--weight-shape must be a legal rectangle of the released weight")
        weight = weight[:width, :full_k].contiguous()
    active = device_occupancy()
    rec = {
        "device_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "scope": "local root producer on one physical device; logical_tp is the shard geometry",
        "runs": [],
    }
    for tp in a.tp:
        for rows in a.rows:
            rec["runs"].append(run(weight, full_k, rows, tp, a.rank, a.target_batch, a, active))
            a.output.write_text(json.dumps(rec, indent=2) + "\n")
            print(tp, rows, rec["runs"][-1]["median_us"], flush=True)


if __name__ == "__main__":
    main()
