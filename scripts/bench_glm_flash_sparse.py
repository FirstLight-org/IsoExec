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


def device_occupancy():
    """Return a process check bound to the actual CUDA device, including when visibility is remapped."""
    import pynvml
    pynvml.nvmlInit()
    uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
    handle = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + uuid.removeprefix("GPU-"))
    return lambda: any(p.pid != os.getpid() for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle))


def capture(call):
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = call()
    graph.replay()
    torch.cuda.synchronize()
    return graph, result


def reference_lists(rows, context, generator, *, decode=False):
    # A prefill chunk ends at context. Complete pools compete as a unit, and tail keys always survive.
    lists = torch.full((rows, KCAP), -1, dtype=torch.int32)
    for i in range(rows):
        visible = context if decode else context - rows + i + 1
        pools, tail = divmod(visible, 4)
        selected = torch.randperm(pools, generator=generator)[:512].sort().values
        ids = (selected[:, None] * 4 + torch.arange(4)).flatten()
        ids = torch.cat((ids, torch.arange(4 * pools, 4 * pools + tail)))
        lists[i, :len(ids)] = ids + (i * ((context + 63) // 64) * 64 if decode else 0)
    return lists


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--decode", action="store_true", help="one query per request, each with disjoint KV pages")
    parser.add_argument("--table-context", type=int, help="runtime block-table capacity in tokens (e.g. 2048)")
    parser.add_argument("--compare-live", action="store_true", help="also run the leaf using device-resident per-row member lengths")
    parser.add_argument("--native", action="store_true", help="include vLLM's FlashInfer sparse MLA backend call")
    parser.add_argument("--smoke", action="store_true", help="run both replay correctness checks and skip timings")
    args = parser.parse_args()
    r, c, h = args.rows, args.context, args.heads
    if r < 1 or c < 1 or (not args.decode and r > c):
        parser.error("positive rows/context required; a prefill chunk must fit its context")
    if args.table_context is not None and args.table_context < c:
        parser.error("table capacity must cover the visible context")
    generator = torch.Generator().manual_seed(73)
    # vLLM re-views its resident row storage in gcd(page_stride, block_size, 64) rows.
    # Packed logical request rows start on separate 64-token pages in decode.
    total = ((c + 63) // 64) * 64 * (r if args.decode else 1)
    kv = torch.randn(total, 512, generator=generator).cuda().bfloat16()
    q = torch.randn(r, h, 512, generator=generator).cuda().bfloat16()
    native_kv, native_q = kv, q
    if args.kv == "fp8":
        native_kv, native_q = kv.to(torch.float8_e4m3fn), q.to(torch.float8_e4m3fn)
        q.copy_(native_q)
        kv = torch.full((total, 528), 127, dtype=torch.uint8, device="cuda")
        kv[:, :512] = native_kv.view(torch.uint8)
    lists = reference_lists(r, c, generator, decode=args.decode).cuda()
    native_lists = torch.full((r, 2176), -1, dtype=torch.int32, device="cuda")
    native_lists[:, :KCAP].copy_(lists)
    lens = (lists >= 0).sum(-1, dtype=torch.int32)
    calls = {}
    width = launch_width(c)
    for label, kind, w in (("one_full", "one", KCAP), ("persist_full", "persist", KCAP),
                           ("one_bound", "one", width), ("persist_bound", "persist", width)):
        with plan(kind):
            calls[label] = capture(lambda: dualrail_attn(q, kv, lists[:, :w], 1 / 16))
    table_width = launch_width(args.table_context if args.table_context is not None else c)
    calls["engine_default"] = capture(lambda: dualrail_attn(q, kv, lists[:, :table_width], 1 / 16))
    if args.compare_live:
        calls["live_lengths"] = capture(lambda: dualrail_attn(q, kv, lists[:, :table_width], 1/16, topk_length=lens))
    if args.native:
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla
        workspace = torch.zeros(394 * 1024 * 1024, dtype=torch.int8, device="cuda")
        def native():
            return trtllm_batch_decode_with_kv_cache_mla(
                query=native_q.unsqueeze(1),
                kv_cache=native_kv.view(-1, 1, 64, 512), workspace_buffer=workspace,
                qk_nope_head_dim=256, kv_lora_rank=512, qk_rope_head_dim=0,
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
    native_q.copy_(torch.randn(q.shape, generator=generator).cuda().to(native_q.dtype))
    if args.kv == "fp8":
        q.copy_(native_q)
    probe_context = max(1 if args.decode else r, c - 63) if args.compare_live else c
    lists.copy_(reference_lists(r, probe_context, generator, decode=args.decode))
    native_lists[:, :KCAP].copy_(lists)
    lens.copy_((lists >= 0).sum(-1, dtype=torch.int32))
    check()
    if probe_context != c:
        lists.copy_(reference_lists(r, c, generator, decode=args.decode))
        native_lists[:, :KCAP].copy_(lists)
        lens.copy_((lists >= 0).sum(-1, dtype=torch.int32))
        check()
    if args.smoke:
        print("output_lse_bitwise=pass")
        return
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = {k: [] for k in calls}
    names = list(calls)
    clean = []
    occupied = device_occupancy()
    for rnd in range(9):
        before = occupied()
        for name in names[rnd % len(names):] + names[:rnd % len(names)]:
            graph = calls[name][0]
            start.record()
            for _ in range(10):
                graph.replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 100)
        clean.append(not (before or occupied()))
    print(f"rows={r} context={c} heads={h} decode={args.decode} kv={args.kv} qk_nope=256 kv_lora=512 width={width} engine_list_width={table_width} output_lse_bitwise=pass")
    medians = {}
    for name, values in samples.items():
        good = [v for v, ok in zip(values, clean) if ok]
        medians[name] = statistics.median(good) if good else None
        print(f"{name} median_clean_us={medians[name]} all_round_us={values}")
    print(f"clean_round={clean}")
    if "flashinfer" in medians and any(clean):
        print(f"engine_default_over_flashinfer={medians['engine_default'] / medians['flashinfer']:.5f}")
        print(f"persist_bound_over_flashinfer={medians['persist_bound'] / medians['flashinfer']:.5f}")


if __name__ == "__main__":
    main()
