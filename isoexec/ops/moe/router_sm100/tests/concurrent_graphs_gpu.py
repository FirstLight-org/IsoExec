"""Record both stock-policy MegaGate graphs on one stream and replay them from independent callers."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch

from isoexec.models.glm5_3_flash import seams
from isoexec.models.glm5_3_flash.layers import Checkpoint
from isoexec.ops._vendor.deep_gemm._extension import extension
from isoexec.ops.moe.router_sm100 import ops


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda", 0)
    generator = torch.Generator(device=device).manual_seed(398472)
    ck = Checkpoint(args.checkpoint, device)
    prefix = "model.language_model.layers.3.mlp.gate."
    router, bias = ck.get(prefix + "weight"), ck.get(prefix + "e_score_correction_bias")
    ck.close()
    capture = torch.cuda.Stream()
    cases = []
    for index, rows in enumerate((1, 1)):
        w = router.clone() if index == 0 else -router
        correction = bias.clone() if index == 0 else -bias
        kw = dict(routing=ops.GROUPED, top_k=8, expert_bias=correction, routed_scale=seams.ROUTED_SCALE)
        fixtures = []
        for _ in range(4):
            x = torch.randn(rows, w.shape[1], device=device, generator=generator, dtype=torch.bfloat16)
            want_ids, want_scores, _ = ops.route_fused(x, w, return_logits=True, **kw)
            fixtures.append((x, want_ids, want_scores))
        x = fixtures[0][0].clone()
        ops.route(x, w, **kw)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        repeats = 1 if args.smoke else 8
        with patch.object(ops, "route_mega", wraps=ops.route_mega) as selected:
            with torch.cuda.graph(graph, stream=capture):
                for _ in range(repeats):
                    ids, scores = ops.route(x, w, **kw)
            assert selected.call_count == repeats, "the capture did not select the warmed MegaGate binary"
        cases.append((torch.cuda.Stream(), graph, x, ids, scores, fixtures,
                      torch.zeros((), device=device, dtype=torch.int32)))
    torch.cuda.synchronize()
    def start_together():
        # Hold the GPU start until both graph launches have reached their streams.
        # A single small sleeping block delays only the diagnostic event. Without
        # it, profiler/Python launch overhead can exceed the entire router graph.
        ready = torch.cuda.Event()
        torch.cuda._sleep(5_000_000)
        ready.record()
        for caller, *_ in cases:
            caller.wait_event(ready)
        return ready

    rounds = 2 if args.smoke else 64
    ready = None if args.smoke else start_together()
    for turn in range(rounds):
        for i, (caller, graph, x, ids, scores, fixtures, errors) in enumerate(cases):
            image, want_ids, want_scores = fixtures[(turn + i) % len(fixtures)]
            with torch.cuda.stream(caller):
                x.copy_(image)
                graph.replay()
                errors.add_(torch.count_nonzero(ids != want_ids))
                errors.add_(torch.count_nonzero(scores.view(torch.int32) != want_scores.view(torch.int32)))
            if args.smoke:
                caller.synchronize()
    torch.cuda.synchronize()
    assert all(case[-1].item() == 0 for case in cases)

    overlap = []
    if not args.smoke:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            ready = start_together()
            for caller, graph, *_ in cases:
                with torch.cuda.stream(caller):
                    graph.replay()
            torch.cuda.synchronize()
        spans = [(e.device_resource_id, e.time_range.start, e.time_range.end)
                 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA and "mega_gate_impl" in e.name]
        assert len(spans) == 2 * repeats
        for i, (s1, b1, e1) in enumerate(spans):
            for s2, b2, e2 in spans[i+1:]:
                if s1 != s2 and max(b1, b2) < min(e1, e2):
                    overlap.append(min(e1, e2) - max(b1, b2))
        print(json.dumps(dict(kind="megagate_physical_overlap", kernel_intervals_us=spans,
                              cross_stream_overlaps_us=overlap)), flush=True)
        if os.getenv("CUDA_DEVICE_MAX_CONNECTIONS") == "8":
            assert overlap, "the two complete router grids must overlap in this qualification"
    print(json.dumps(dict(kind="megagate_concurrent_replay", exact_route_id_and_weight_words=2 * rounds * 16,
                          distinct_graphs=2, captured_stream=capture.cuda_stream, repeats_per_graph=repeats,
                          replay_streams=[case[0].cuda_stream for case in cases], rounds=rounds,
                          max_connections=os.getenv("CUDA_DEVICE_MAX_CONNECTIONS"),
                          gpu=str(torch.cuda.get_device_properties(device).uuid), extension=extension().__file__,
                          intersecting_kernel_pairs=len(overlap))), flush=True)


if __name__ == "__main__":
    main()
