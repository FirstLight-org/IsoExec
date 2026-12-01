"""GLM-5.3-Flash selected-key attention leaf on B200. Compare graph replays on identical causal pool membership."""
import argparse
import os
import statistics
from contextlib import contextmanager

import torch

from isoexec.ops.attention.glm_kpool_sm100.absorbed import KCAP, launch_width
from isoexec.ops.attention.sparse_sm100.dualrail import dualrail_attn


@contextmanager
def plan(name):
    prev = os.environ.get("ISOEXEC_DUALRAIL_PLAN")
    os.environ["ISOEXEC_DUALRAIL_PLAN"] = name
    try:
        yield
    finally:
        if prev is None:
            del os.environ["ISOEXEC_DUALRAIL_PLAN"]
        else:
            os.environ["ISOEXEC_DUALRAIL_PLAN"] = prev


def capture(call):
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = call()
    graph.replay()
    torch.cuda.synchronize()
    return graph, result


def reference_lists(rows, context, generator):
    # A prefill chunk ends at context. Complete pools compete as a unit, and tail keys always survive.
    lists = torch.full((rows, KCAP), -1, dtype=torch.int32)
    for i in range(rows):
        visible = context - rows + i + 1
        pools, tail = divmod(visible, 4)
        selected = torch.randperm(pools, generator=generator)[:512].sort().values
        ids = (selected[:, None] * 4 + torch.arange(4)).flatten()
        ids = torch.cat((ids, torch.arange(4 * pools, 4 * pools + tail)))
        lists[i, :len(ids)] = ids
    return lists.cuda()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--native", action="store_true", help="include vLLM's FlashInfer sparse MLA backend call")
    parser.add_argument("--smoke", action="store_true", help="run both replay correctness checks and skip timings")
    args = parser.parse_args()
    r, c, h = args.rows, args.context, args.heads
    if not 1 <= r <= c:
        parser.error("set 1 <= rows <= context")
    generator = torch.Generator().manual_seed(73)
    # Inputs are exactly representable by both BF16 and FP8. Unit scales make both cache formats decode to the same values.
    codes = torch.randn((c + 63) // 64 * 64, 512, generator=generator).cuda().to(torch.float8_e4m3fn)
    q8 = torch.randn(r, h, 512, generator=generator).cuda().to(torch.float8_e4m3fn)
    q = q8.bfloat16()
    kv = codes.bfloat16()
    native_kv = kv
    if args.kv == "fp8":
        kv = torch.full((len(codes), 528), 127, dtype=torch.uint8, device="cuda")
        kv[:, :512] = codes.view(torch.uint8)
        native_kv = codes
    lists = reference_lists(r, c, generator)
    native_lists = torch.full((r, 2176), -1, dtype=torch.int32, device="cuda")
    native_lists[:, :KCAP].copy_(lists)
    lens = (lists >= 0).sum(-1, dtype=torch.int32)
    calls = {}
    width = launch_width(c)
    for label, kind, w in (("one_full", "one", KCAP), ("persist_full", "persist", KCAP),
                           ("one_bound", "one", width), ("persist_bound", "persist", width)):
        with plan(kind):
            calls[label] = capture(lambda: dualrail_attn(q, kv, lists[:, :w], 1 / 16))
    if args.native:
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla
        workspace = torch.zeros(394 * 1024 * 1024, dtype=torch.int8, device="cuda")
        def native():
            return trtllm_batch_decode_with_kv_cache_mla(
                query=(q8 if args.kv == "fp8" else q).unsqueeze(1),
                kv_cache=native_kv.view(-1, 1, 64, 512), workspace_buffer=workspace,
                qk_nope_head_dim=512, kv_lora_rank=512, qk_rope_head_dim=0,
                block_tables=native_lists.unsqueeze(1), seq_lens=lens, max_seq_len=2176,
                bmm1_scale=1/16, bmm2_scale=1., sparse_mla_top_k=2176,
                return_lse=False, sparse_mla_top_k_lens=lens)
        calls["flashinfer"] = capture(native)
    def check():
        for graph, _ in calls.values():
            graph.replay()
        torch.cuda.synchronize()
        ref_o, ref_l = calls["one_full"][1]
        for name, (_, output) in calls.items():
            if name == "flashinfer":
                difference = (ref_o.float() - output.reshape_as(ref_o).float()).abs()
                print(f"native_max_abs={difference.max().item():g} native_mean_abs={difference.mean().item():g}", flush=True)
            else:
                assert torch.equal(ref_o.view(torch.int16), output[0].view(torch.int16)), name
                assert torch.equal(ref_l.view(torch.int32), output[1].view(torch.int32)), name
    check()
    q8.copy_(torch.randn(q.shape, generator=generator).cuda().to(q8.dtype))
    q.copy_(q8)
    lists.copy_(reference_lists(r, c, generator))
    native_lists[:, :KCAP].copy_(lists)
    check()
    if args.smoke:
        print("output_lse_bitwise=pass")
        return
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = {k: [] for k in calls}
    names = list(calls)
    for rnd in range(9):
        for name in names[rnd % len(names):] + names[:rnd % len(names)]:
            graph = calls[name][0]
            start.record()
            for _ in range(10):
                graph.replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 100)
    print(f"rows={r} context={c} heads={h} kv={args.kv} width={width} output_lse_bitwise=pass")
    for name, values in samples.items():
        print(f"{name} median_us={statistics.median(values):.3f} range_us={min(values):.3f}..{max(values):.3f}")


if __name__ == "__main__":
    main()
