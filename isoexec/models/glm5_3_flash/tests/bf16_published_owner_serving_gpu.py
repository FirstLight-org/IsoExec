"""Qualify the registered, published routed layer through the engine preparation and update hooks."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from isoexec.compiler.realization.storage import allocate_tensors
from isoexec.compiler.realization.weights import load_weights
from isoexec.compiler.source import ModelSource
from isoexec.models.glm5_3_flash import bf16, config, layers, runtime
from isoexec.schema import Axis, Placement


def concurrent_local_graphs(block, ordinary, width):
    """Exercise the registered router, both projection streams and the shared-last fold together."""
    from isoexec.ops.moe.router_sm100 import ops

    dev = block.w.ffn.router.device
    capture = torch.cuda.Stream(device=dev)
    gen = torch.Generator(device=dev).manual_seed(43127)
    cases = []
    for i in range(2):
        fixtures = []
        for j in range(3):
            image = torch.randn((1, width), device=dev, dtype=torch.bfloat16, generator=gen)
            want = ordinary.moe(image, block.w.ffn, block.ep, block.tp)
            fixtures.append((image, want))
        x = fixtures[0][0].clone()
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with patch.object(ops, "route_mega", wraps=ops.route_mega) as selected:
            with torch.cuda.graph(graph, stream=capture):
                output = block.p.moe(x, block.w.ffn, block.ep, block.tp, decode=True)
            assert selected.call_count == 1
        cases.append((torch.cuda.Stream(device=dev), graph, x, output, fixtures,
                      torch.zeros((), device=dev, dtype=torch.int32)))
    torch.cuda.synchronize()
    ready = torch.cuda.Event()
    torch.cuda._sleep(5_000_000)
    ready.record()
    for caller, *_ in cases:
        caller.wait_event(ready)
    for turn in range(64):
        for i, (caller, graph, x, output, fixtures, errors) in enumerate(cases):
            image, want = fixtures[(turn + i) % len(fixtures)]
            with torch.cuda.stream(caller):
                x.copy_(image)
                graph.replay()
                errors.add_(torch.count_nonzero(output.view(torch.int16) != want.view(torch.int16)))
    torch.cuda.synchronize()
    assert all(c[-1].item() == 0 for c in cases)
    print(json.dumps(dict(kind="registered_concurrent_moe", graphs=2, distinct_caller_streams=2,
                          same_capture_stream=True, exact_bf16_words=2*64*width, replays_per_graph=64,
                          router="MegaGate", routed_experts=block.w.ffn.count, active_slots=block.w.ffn.top_k)),
          flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--concurrent-single-token", action="store_true")
    args = parser.parse_args()
    raw = json.loads((args.checkpoint / "config.json").read_text())
    source = ModelSource("isoexec.models.glm5_3_flash")
    geometry = config.geometry(raw)
    deployment = config.Deployment(nodes=1, gpus_per_node=1, engine=config.EnginePlacement(tp=1, ep=1),
                                  trainer=config.TrainerPlacement(tp=1, ep=1, dp=1),
                                  projection="bf16_master", target_batch=128, max_num_batched_tokens=256)
    one = Axis(1, 0)
    placement = Placement(one, one, one, one, one, one, "engine", 8, "fp32")
    layer = runtime.GlmLayer(geometry, deployment, 3)
    layer.apply_placement(placement, site="layers.3")
    holder = nn.Module()
    holder.layers = nn.ModuleDict({"3": layer})
    device = torch.device("cuda", 0)
    allocate_tensors(holder, device=device)
    ck = layers.Checkpoint(args.checkpoint, device="cpu")
    names = sorted(n for n in ck.index if n.startswith(layer.checkpoint_prefix() + "."))
    try:
        loaded = load_weights(holder, ((n, ck.get(n)) for n in names), source=source,
                              hf_config=source.build_config(raw), side="engine")
    finally:
        ck.close()
    assert {name for name, _ in holder.named_parameters()} == loaded
    layer.prepare_engine_execution()
    block = layer.body()
    bound = block.p.persistent
    assert bound is not None and bound.weights is block.w.ffn
    ordinary = bf16.Bf16CheckpointProjections(placement, 8, 128)
    ordinary.grouped = False
    if args.concurrent_single_token:
        assert bound.slots is not None
        concurrent_local_graphs(block, ordinary, geometry.hidden)
        return
    calls = []
    original = type(bound).__call__

    def observed(instance, x):
        calls.append(x.size(0))
        return original(instance, x)
    graph = torch.cuda.CUDAGraph()
    generator = torch.Generator(device=device).manual_seed(7331)
    x = torch.randn((128, geometry.hidden), device=device, dtype=torch.bfloat16, generator=generator)
    with patch.object(type(bound), "__call__", observed):
        y = block.p.moe(x, block.w.ffn, block.ep, block.tp)
        torch.cuda.synchronize()
        expected = ordinary.moe(x, block.w.ffn, block.ep, block.tp)
        assert torch.equal(y.view(torch.int16), expected.view(torch.int16))
        initial = y.clone()
        with torch.cuda.graph(graph):
            replayed = block.p.moe(x, block.w.ffn, block.ep, block.tp)
    assert calls == [128, 128]
    addresses = bound.gate_up.data_ptr(), bound.down.data_ptr()
    # Replace registered storage through the same live Parameter the streaming update accepts.
    p = layer.get_parameter("mlp.shared_experts.down_proj.weight")
    p.data = torch.zeros_like(p)
    layer.refresh_derived_weights()
    graph.replay()
    torch.cuda.synchronize()
    refreshed = ordinary.moe(x, block.w.ffn, block.ep, block.tp)
    assert torch.equal(replayed.view(torch.int16), refreshed.view(torch.int16))
    assert not torch.equal(initial.view(torch.int16), refreshed.view(torch.int16))
    assert addresses == (bound.gate_up.data_ptr(), bound.down.data_ptr())
    print(json.dumps(dict(layer=3, published_parameters=len(loaded), observed_persistent_rows=calls,
                          replacement_replayed=True, schedule=bound.schedule)), flush=True)


if __name__ == "__main__":
    main()
