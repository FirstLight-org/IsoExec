"""Compare scheduled output projection implementations on the official BF16 KDA layer-0 weights."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch

from bench_glm_flash_bf16_attention import compare_bits, rel_error
from bench_glm_flash_bf16_attention_kda_serving import layer
from bench_glm_flash_sparse import capture, device_occupancy
from isoexec.ops.kda.glm_sm100 import engine
from isoexec.ops.kda.glm_sm100._extension import extension
from isoexec.ops.mm.mm_sm100.general import ops as general
from isoexec.ops.mm.deepgemm_sm100 import segtree
from isoexec.ops.mm.mm_sm100 import ops as tree_ops, segments


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--heads", required=True, type=int, choices=(8, 16, 32, 64))
    parser.add_argument("--rows", required=True, type=int)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--verify-tp-reassembly", action="store_true", help="compare all ranks to the official full 8-leaf tree")
    args = parser.parse_args()
    if min(args.rows, args.rounds) < 1:
        parser.error("rows and rounds must be positive")
    if args.verify_tp_reassembly and args.heads != 64:
        parser.error("--verify-tp-reassembly requires the full 64-head weight")
    torch.manual_seed(8934)
    model = layer(args.checkpoint, args.heads)
    w = model._shard(False)
    z = torch.randn(args.rows, w.w_o.shape[1], device="cuda", dtype=torch.bfloat16)
    leaves = w.leaves

    out_dtype = torch.bfloat16 if w.world == 1 else torch.float32
    width = w.w_o.shape[0]
    left = z.view(args.rows, leaves, -1).permute(1, 0, 2)
    right = w.w_o.view(width, leaves, -1).permute(1, 2, 0)

    def separate():
        partials = general.bmm(left, right, out_dtype=torch.float32)
        out = torch.empty((args.rows, width), dtype=out_dtype, device=z.device)
        extension().leaf_tree(partials.contiguous(), out)
        return out

    calls = {
        "separate": separate,
        "deepgemm_cut": lambda: segtree.linear(z, w.w_o, leaves, out_dtype=out_dtype),
        "deepgemm_onchip": lambda: segtree.leaf_linear(z, w.w_o, leaves, out_dtype=out_dtype),
    }
    plans = segments.root_plans(args.rows, z.shape[1], w.w_o.shape[0], leaves)
    for plan in plans if out_dtype == torch.float32 else []:
        calls[plan.config] = lambda plan=plan: tree_ops.run_plan(z, w.w_o.t(), plan, root_dtype=torch.float32)
    from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
    native = dispatch_unquantized_gemm("auto")
    calls["native"] = lambda: native(None, z, w.w_o, None)
    graphs = {name: capture(fn) for name, fn in calls.items()}
    native_error = []
    checked = 0
    for _ in range(2):
        z.normal_()
        z[::3, :64] = -0.
        z[1::3, :64] *= 1000.
        ref = separate()
        for name, (graph, result) in graphs.items():
            graph.replay()
            if name == "native":
                assert result.dtype == torch.bfloat16 and result.shape == ref.shape
                native_error.append(rel_error(ref.to(torch.bfloat16), result))
                assert native_error[-1] < .01, native_error
            else:
                compare_bits(result, ref, name)
        checked += ref.numel()
    # The rollout weight update rewrites the held O operand behind a captured pointer.
    # Save only a root image. Negating the same BF16 input columns twice restores the released weights exactly.
    original = separate()
    address = w.w_o.data_ptr()
    for restored in (False, True):
        model.w.o_proj[:, :128].neg_()
        model.refresh()
        assert w.w_o.data_ptr() == address
        updated = separate()
        if restored:
            compare_bits(original, updated, "restored released O weight")
        else:
            assert not torch.equal(original, updated), "the test weight update produced no change"
        for name, (graph, result) in graphs.items():
            graph.replay()
            if name == "native":
                assert rel_error(updated.to(torch.bfloat16), result) < .01
            else:
                compare_bits(updated, result, "captured O after weight update: " + name)
    assembled = {}
    if args.verify_tp_reassembly:
        full_leaves = general.bmm(left, right, out_dtype=torch.float32)
        for degree in (2, 4, 8):
            local_leaves = leaves // degree
            local_width = z.shape[1] // degree
            roots = []
            checked_roots = 0
            for rank in range(degree):
                columns = slice(rank * local_width, (rank + 1) * local_width)
                local = engine.o_proj_leaves(z[:, columns].contiguous(), w.w_o[:, columns].contiguous(),
                                             local_leaves, root_fp32=True)
                expected = torch.empty_like(local)
                extension().leaf_tree(full_leaves[rank * local_leaves:(rank + 1) * local_leaves], expected)
                checked_roots += compare_bits(expected, local, f"TP{degree} rank {rank} local FP32 subtree")
                roots.append(local)
            joined = engine.tree_combine(roots)
            assembled[degree] = dict(fp32_rank_elements=checked_roots,
                                     bf16_root_elements=compare_bits(original, joined, f"TP{degree} BF16 root"))
    del original, updated
    active = device_occupancy()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = {name: [] for name in calls}
    clean = []
    names = list(calls)
    replays = 4 if args.rows > 512 else 16
    for i in range(args.rounds):
        busy = active()
        order = names[i % len(names):] + names[:i % len(names)]
        for name in order if i % 2 == 0 else reversed(order):
            graph = graphs[name][0]
            graph.replay()
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            samples[name].append(1000 * start.elapsed_time(end) / replays)
        clean.append(not (busy or active()))
    print(json.dumps(dict(checkpoint=str(args.checkpoint), rank=0, layer=0, heads=args.heads,
                          rows=args.rows, input_width=z.shape[1], output_width=w.w_o.shape[0],
                          leaves=leaves, root_dtype=str(out_dtype), checked_elements_per_scheduled_provider=checked,
                          native_binding=native.__name__, native_dtype="torch.bfloat16",
                          native_output_relative_l2=native_error, live_weight_refresh=True, full_weight_tp_reassembly=assembled, clean=clean,
                          round_us=samples,
                          median_clean_us={n: median(x for x,flag in zip(v,clean) if flag)
                                           if any(clean) else None for n,v in samples.items()})))


if __name__ == "__main__":
    main()
