"""Run two independently compiled KDA source trees and stock vLLM on the same layer-0 decode."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import torch

from bench_glm_flash_bf16_attention import cupti_breakdown, rel_error
from bench_glm_flash_bf16_attention_kda_serving import layer
from bench_glm_flash_bf16_attention_kda_stock import metadata, native_layer
from bench_glm_flash_sparse import device_occupancy
from isoexec.ops.kda.glm_sm100 import engine, ops


def frozen_kda_extension(tree):
    from isoexec.ops.build_cache import DIAGNOSTIC_FLAGS, build_sm100_extension
    from isoexec.ops.kda import schedule
    from isoexec.ops.kda.glm_sm100._extension import SOURCES

    tree = tree.resolve()
    package = Path("isoexec/ops/kda/glm_sm100")
    subprocess.run(["git", "-C", str(tree), "diff", "--quiet", "HEAD", "--", str(package / "csrc")], check=True)
    revision = subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"], text=True).strip()
    src = tree / package / "csrc"
    digest = hashlib.sha256()
    for f in sorted(src.iterdir()):
        if f.is_file():
            digest.update(f.name.encode() + b"\0" + f.read_bytes())
    shared = tree / "isoexec/ops/gdn/conv_sm100/csrc"
    headers = (shared,) if "../../../gdn/conv_sm100/csrc" in (src / "decode_rec.cu").read_text() else ()
    for header_dir in headers:
        digest.update((header_dir / "common.cuh").read_bytes())
    digest = digest.hexdigest()
    # Distinct module name allows both literal CUDA sources to remain loaded while capturing graphs.
    mod = build_sm100_extension("kda_control_" + digest[:12], str(src.parent / "_extension.py"), SOURCES,
                                include_csrc=True, extra_sources=headers, extra_cuda_flags=(*DIAGNOSTIC_FLAGS, *schedule.cuda_defines(schedule.CHUNK)))
    assert mod.rec_bytes() == ops.record_layout.REC_BYTES and mod.chunk_len() == ops.CHUNK_LENGTH
    return mod, dict(revision=revision, source_sha256=digest)


def frozen_decode_dispatch(tree):
    """Reconstruct the pinned Python dispatch so both sides capture their actual launch topology."""
    path = "isoexec/ops/kda/glm_sm100/engine.py"
    src = subprocess.check_output(["git", "-C", str(tree), "show", f"HEAD:{path}"], text=True)
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_decode_fused")
    env = dict(vars(engine))
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), env)
    return env["_decode_fused"], hashlib.sha256(ast.get_source_segment(src, node).encode()).hexdigest()


@torch.inference_mode()
def main():
    from vllm.forward_context import override_forward_context

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--control-tree", type=Path, required=True)
    parser.add_argument("--heads", type=int, choices=(8, 16), required=True)
    parser.add_argument("--batch", type=int, default=79)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--decode-history-seed", type=int, default=8191)
    parser.add_argument("--decode-history-range", type=int, nargs=2, default=(1, 191))
    parser.add_argument("--fixed-history", action="store_true", help="restore provider caches and sweep four L2 capacities before each single replay")
    parser.add_argument("--profile", action="store_true", help="collect separate matched CUPTI timings")
    parser.add_argument("--frozen-decode-dispatch", action="store_true")
    a = parser.parse_args()
    lo, hi = a.decode_history_range
    if not 1 <= lo <= hi or min(a.batch, a.rounds) < 1:
        parser.error("expected positive batch and rounds, and 1 <= MIN <= MAX")
    torch.manual_seed(558)
    model = layer(a.checkpoint, a.heads)
    slots = torch.arange(1, a.batch + 1, dtype=torch.int32, device="cuda")
    rng = random.Random(a.decode_history_seed)
    lengths = [rng.randint(lo, hi) for _ in range(a.batch)]
    native, gemm = native_layer(model, a.batch, sum(lengths))
    shard = model._shard(False)
    frozen_mod, frozen_id = frozen_kda_extension(a.control_tree)
    old_dispatch = engine._decode_fused
    if a.frozen_decode_dispatch:
        old_dispatch, frozen_id["decode_dispatch_sha256"] = frozen_decode_dispatch(a.control_tree)
    control, candidate = (model.allocate(a.batch + 1) for _ in range(2))

    def calls(lens, prefill):
        m = metadata(lens, slots, prefill)
        x = torch.randn(sum(lens), model.g.hidden, device="cuda", dtype=torch.bfloat16)
        batch = engine.EngineBatch(m.non_spec_query_start_loc, slots, m.has_initial_state, not prefill, 0)
        context = SimpleNamespace(attn_metadata={native.prefix: m})

        def frozen():
            with patch.object(ops, "extension", return_value=frozen_mod), patch.object(engine, "_decode_fused", old_dispatch):
                return engine.forward(shard, x, batch, control)

        def stock():
            with override_forward_context(context):
                return native.forward(x, None)

        return dict(isoexec=frozen, native=stock, source=lambda: engine.forward(shard, x, batch, candidate))

    def check_caches():
        assert torch.equal(control.rec.data, candidate.rec.data)
        assert torch.equal(control.conv.view(torch.uint8), candidate.conv.view(torch.uint8))

    def check_outputs(providers):
        y, z, new = (fn() for fn in providers.values())
        assert torch.equal(y.view(torch.uint8), new.view(torch.uint8))
        check_caches()
        state = ops.record_state(candidate.rec, slots)
        conv = native.kv_cache[0] if native._conv_state_dim_first else native.kv_cache[0].transpose(1, 2)
        errors = dict(output=rel_error(y, z), state=rel_error(state, native.kv_cache[1][1:].transpose(-1, -2)),
                      convolution=rel_error(candidate.conv[1:], conv[1:]))
        assert all(0 <= err < 0.05 for err in errors.values()), errors
        return errors

    errors = {"prefill": check_outputs(calls(lengths, True))}
    snapshots = {}
    if a.fixed_history:
        arrays = {"isoexec": (control.rec.data, control.conv), "source": (candidate.rec.data, candidate.conv),
                  "native": native.kv_cache}
        snapshots = {arm: [(t, t.clone()) for t in ts] for arm, ts in arrays.items()}
        l2 = torch.cuda.get_device_properties(torch.cuda.current_device()).L2_cache_size
        assert l2 > 0
        eviction = torch.zeros(l2, device="cuda", dtype=torch.int32)

    def prepare(name):
        if a.fixed_history:
            for target, image in snapshots[name]:
                target.copy_(image)
            eviction.add_(1)

    providers = calls([1] * a.batch, False)
    with torch.cuda.nvtx.range("glm_kda_source_next_row"):
        errors["decode"] = check_outputs(providers)
    graphs, outputs = {}, {}
    for name, fn in providers.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs[name] = fn()
        graphs[name] = graph
    for graph in graphs.values():
        graph.replay()
    assert torch.equal(outputs["isoexec"].view(torch.uint8), outputs["source"].view(torch.uint8))
    check_caches()
    errors["graph_output"] = rel_error(outputs["isoexec"], outputs["native"])
    assert errors["graph_output"] < 0.05
    active = device_occupancy()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    replays = 1 if a.fixed_history else 8
    names = list(providers)
    samples, clean = {name: [] for name in names}, []
    for i in range(a.rounds):
        occupied = active()
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            prepare(name)
            start.record()
            for _ in range(replays):
                graphs[name].replay()
            stop.record()
            stop.synchronize()
            samples[name].append(1000 * start.elapsed_time(stop) / replays)
        clean.append(not (occupied or active()))
    check_caches()
    medians = {n: statistics.median(t for t, ok in zip(v, clean) if ok) if any(clean) else None
               for n, v in samples.items()}
    profiles = {}
    if a.profile:
        for name, fn in providers.items():
            occupied = active()
            profiles[name] = cupti_breakdown(fn, lambda: prepare(name))
            profiles[name]["clean"] = not (occupied or active())
    print(json.dumps(dict(checkpoint=str(a.checkpoint), rank=0, layer=0, heads=a.heads, batch=a.batch,
                          prompt_lengths=lengths, fixed_history=a.fixed_history, repetitions_per_interval=replays,
                          cold_sweep_bytes=(eviction.numel() * eviction.element_size() if a.fixed_history else None),
                          scope="rank-local official weights from input through O, before TP communication",
                          native_linear=gemm, frozen_cuda_control=frozen_id, cross_provider=errors,
                          binary_sha256=hashlib.sha256(Path(ops.extension().__file__).read_bytes()).hexdigest(),
                          bitwise_output_and_cache=True, cupti=profiles, rounds_us=samples, clean=clean,
                          median_us=medians)), flush=True)


if __name__ == "__main__":
    main()
