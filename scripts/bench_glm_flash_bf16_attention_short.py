"""Qualify the bounded paged ABS member program against the deployed full selector and native causal fill."""
import argparse
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch

from bench_glm_flash_sparse import capture, device_occupancy
from isoexec.ops.attention.glm_kpool_sm100 import engine


def rand(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


def same(x, y):
    assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
    return x.numel()


def check_members():
    count = torch.tensor([0, 1, 3, 4, 63, 64, 65, 511, 512, 2047, 2048], device="cuda", dtype=torch.int32)
    rows = len(count)
    pages = 32
    cache = engine.allocate(pages * rows)
    cache.pooled.normal_()
    # Reordered physical pages, shared immutable prefix, padded stride between table rows.
    layout = torch.randperm(rows * (pages + 1), device="cuda").int().view(rows, pages + 1) % (rows * pages)
    table = layout[:, :pages]
    table[1:, 0].copy_(table[0, 0].expand(rows - 1).clone())
    q, w = rand(rows, 1, 32, 128), rand(rows, 1, 32)
    slots = torch.arange(2112, device="cuda").expand(rows, -1)
    expected = (table.gather(1, (slots // 64).clamp_max(pages - 1)) * 64 + slots % 64).int()
    expected.masked_fill_(slots >= count[:, None], -1)
    elements = 0
    for mode in ("random", "ties", "nan"):
        if mode == "ties":
            q.zero_()
        if mode == "nan":
            q.fill_(float("nan"))
        logical, physical = engine.select(q, w, cache, table, count)
        proposed = engine.causal_members(table, count - 1)
        elements += same(proposed, physical[:, 0])
        same(proposed, expected)
        # On ties the public score-ranked table resolves by ascending pool index.
        complete = count[:, None] // 4 * 4
        logical_ref = torch.full_like(logical[:, 0], -1)
        full_slots = slots[:, :2048]
        logical_ref[:, :2048] = full_slots.masked_fill(full_slots >= complete, -1)
        tail = complete + torch.arange(3, device="cuda")
        logical_ref[:, 2048:] = tail.masked_fill(tail >= count[:, None], -1)
        if mode == "ties":
            same(logical[:, 0], logical_ref)
        if mode == "random":
            assert (logical[:, 0] != logical_ref).any().item()
    try:
        engine.causal_members(layout, count - 1)
    except RuntimeError as exc:
        assert "causal ABS members" in str(exc)
    else:
        raise AssertionError("unbounded selector admitted")
    return elements


def paired_times(fns, rounds):
    graphs = {key: capture(fn) for key, fn in fns.items()}
    occupancy = device_occupancy()
    clean, samples = [], {key: [] for key in graphs}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(rounds):
        busy = occupancy()
        names = list(graphs)
        for name in names[i % len(names):] + names[:i % len(names)]:
            start.record()
            for _ in range(10):
                graphs[name][0].replay()
            end.record()
            end.synchronize()
            samples[name].append(1000 * start.elapsed_time(end) / 10)
        clean.append(not (busy or occupancy()))
    return dict(clean=clean, samples_us=samples,
                median_us={key: statistics.median(v for v, ok in zip(vals, clean) if ok) if any(clean) else None
                           for key, vals in samples.items()})


def time_members(b, t, ctx, rounds):
    from vllm.models.glm5next.common.sparse_indexer import _fill_causal_indices

    # Bound comes from capture-time max model length, independently of each live position.
    blocks = 32
    cache = engine.allocate(b * blocks)
    cache.pooled.normal_()
    table = torch.arange(b * blocks, device="cuda", dtype=torch.int32).view(b, blocks).repeat_interleave(t, 0)
    pos = torch.arange(ctx - t, ctx, device="cuda", dtype=torch.int32).repeat(b)
    counts = pos + 1
    q, w = rand(b * t, 1, 32, 128), rand(b * t, 1, 32)
    native_buf = torch.empty(b * t, 2176, device="cuda", dtype=torch.int32)

    def native():
        _fill_causal_indices(native_buf, pos)
        return native_buf

    current = lambda: engine.select(q, w, cache, table, counts)[1][:, 0]
    proposed = lambda: engine.causal_members(table, pos)
    same(current(), proposed())
    return paired_times(dict(scored_paged=current, bounded_paged=proposed, native_logical=native), rounds)


def real_layer(checkpoint, heads):
    from isoexec.models.glm5_3_flash.attention import GlmSparseAttention, SparseAttentionWeights
    from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
    from isoexec.models.glm5_3_flash.config import geometry
    from isoexec.models.glm5_3_flash.seams import ProjWeight
    from isoexec.schema import Axis, Placement

    cfg = geometry(json.loads((checkpoint / "config.json").read_text()))
    assert not cfg.checkpoint_fp8
    layer = cfg.checkpoint_layer(cfg.sparse_layers[0])
    weight = SparseAttentionWeights.from_checkpoint(checkpoint, layer)
    degree = cfg.heads // heads
    q_b, out = weight.q_b_proj, weight.o_proj
    weight.q_b_proj = ProjWeight(q_b.master[:heads * cfg.qk_nope_head_dim].contiguous(), name=q_b.name)
    weight.kv_b_proj = weight.kv_b_proj[:heads * 512].contiguous()
    weight.o_proj = ProjWeight(out.master[:, :heads * cfg.v_head_dim].contiguous(), name=out.name, shards=degree)
    # Under no_grad, the sharded q_b is rank-local. The O projection and TP communication are outside this test.
    # make_row_parallel binds this handle, but project_out=False never calls a collective.
    axis, one = Axis(degree, 0, object()), Axis(1, 0)
    placement = Placement(axis, axis, one, one, one, one, "engine", 8, "fp32")
    projections = Bf16CheckpointProjections(placement, 8, 128)
    return GlmSparseAttention(cfg, weight, projections, tp=SimpleNamespace(size=degree)), layer


@torch.no_grad()
def verify_layer(checkpoint, heads, rounds, batch, tokens, context):
    layer, index = real_layer(checkpoint, heads)
    # Prefix creation on req 0, reuse by req 1, append to distinct writable pages, then decode.
    table = torch.tensor([[3, 2], [3, 1]], dtype=torch.int32, device="cuda")
    caches = [layer.allocate(4), layer.allocate(4)]
    outputs, cache_elements = 0, 0

    def calls(req, pos, x, done, tbl=table):
        def call(enabled):
            layer.short_members = enabled
            return layer.engine_step(caches[int(enabled)], tbl, req, pos, x, done, project_out=False)
        return {name: (lambda flag=flag: call(flag)) for name, flag in (("scored", False), ("bounded", True))}

    def compare_cache():
        return sum(same(getattr(caches[0], key), getattr(caches[1], key)) for key in vars(caches[0]))

    for reqs, positions, starts in [([0] * 61, list(range(61)), [0, 0]),
                                    ([0] * 3, [61, 62, 63], [15, 0]),
                                    ([1, 0], [64, 64], [16, 16]),
                                    ([0, 1], [65, 65], [16, 16])]:
        req = torch.tensor(reqs, device="cuda")
        pos = torch.tensor(positions, device="cuda")
        x = rand(len(reqs), layer.g.hidden)
        done = torch.tensor(starts, device="cuda", dtype=torch.int32)
        fns = calls(req, pos, x, done)
        outputs += same(fns["scored"](), fns["bounded"]())
        cache_elements += compare_cache()
    graphs = {k: capture(fn) for k, fn in fns.items()}
    for p in (66, 67, 68, 69, 70):
        pos.fill_(p)
        x.normal_()
        done.fill_(p // 4)
        for graph, _ in graphs.values():
            graph.replay()
        outputs += same(graphs["scored"][1], graphs["bounded"][1])
        cache_elements += compare_cache()
    # Large capacity forces the original scored path, including during short actual positions.
    wide = torch.cat((table, table[:, -1:].expand(2, 31)), 1)
    long_calls = calls(req, pos, x, done, wide)
    outputs += same(long_calls["scored"](), long_calls["bounded"]())
    cache_elements += compare_cache()
    small_timing = paired_times(fns, rounds)
    # Real checkpoint projections on the benchmark request geometry. Seed immutable prefix caches
    # identically, then append this call's actual K/gate/latent and completed pools.
    long_table = torch.randperm(batch * 32, device="cuda").int().view(batch, 32)
    caches = [layer.allocate(batch * 32), layer.allocate(batch * 32)]
    for key in vars(caches[0]):
        source = getattr(caches[0], key)
        source.normal_()
        getattr(caches[1], key).copy_(source)
    req = torch.arange(batch, device="cuda").repeat_interleave(tokens)
    pos = torch.arange(context - tokens, context, device="cuda").repeat(batch)
    x = rand(len(req), layer.g.hidden)
    done = torch.full((batch,), (context - tokens) // 4, device="cuda", dtype=torch.int32)
    large = calls(req, pos, x, done, long_table)
    outputs += same(large["scored"](), large["bounded"]())
    cache_elements += compare_cache()
    return dict(layer=index, heads=heads, equal_output_elements=outputs, equal_cache_elements=cache_elements,
                graph_changed_operands=5, shared_prefix_tokens=64, timing_B2_C71=small_timing, timing_requested_layer=paired_times(large, rounds))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--heads", type=int, choices=(8, 16), default=16)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--tokens", type=int, default=1)
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--rounds", type=int, default=9)
    args = p.parse_args()
    if not 1 <= args.tokens <= args.context <= 2048 or args.batch < 1 or args.rounds < 1:
        p.error("expected batch, rounds >=1 and 1 <= tokens <= context <= 2048")
    torch.manual_seed(138)
    report = {**vars(args), "checkpoint": str(args.checkpoint) if args.checkpoint else None}
    if args.check:
        report["member_elements"] = check_members()
    if args.checkpoint:
        report["official_layer"] = verify_layer(args.checkpoint, args.heads, args.rounds, args.batch, args.tokens, args.context)
    report["selector_graph_replays"] = time_members(args.batch, args.tokens, args.context, args.rounds)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
