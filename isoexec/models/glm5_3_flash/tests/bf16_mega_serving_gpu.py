"""Exercise engine preparation, named weight replacement and old graph replay through the BF16 provider."""
import argparse
from contextlib import nullcontext
from unittest.mock import patch
import json
import os

import torch
import torch.distributed as dist

from isoexec.models.glm5_3_flash import bf16, parallel, seams
from isoexec.ops.moe.ep_fixed_order import DistComm


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--release-shape", action="store_true")
    p.add_argument("--capacity", type=int, default=128)
    args = p.parse_args()
    world = int(os.getenv("WORLD_SIZE", "1"))
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        count, k, hidden, inter = (288, 8, 4096, 2048) if args.release_shape else (64, 4, 512, 256)
        ep = parallel.EpGroup.of(count, DistComm(dist.group.WORLD)) if world > 1 else None
        tp = parallel.DistTp(dist.group.WORLD) if world > 1 else None
        ids = ep.local if ep is not None else tuple(range(count + 1))
        gen = torch.Generator(device=device).manual_seed(979)
        def tensor(*shape, dtype=torch.bfloat16):
            if args.smoke:
                return torch.zeros(shape, dtype=dtype, device=device)
            return torch.randn(shape, dtype=dtype, generator=gen, device=device).mul_(0.04)
        router = tensor(count, hidden)
        bias = tensor(count, dtype=torch.float32)
        experts = []
        for e in ids:
            gen.manual_seed(e + 1)
            experts.append(seams.MlpWeights(*(seams.ProjWeight(tensor(*shape)) for shape in
                                               ((inter, hidden), (inter, hidden), (hidden, inter)))))
        w = seams.MoeWeights(router, bias, experts, k, ids=ids)
        engine = bf16.Bf16CheckpointProjections(None, 1, 128)
        sync_each = nullcontext()
        if args.smoke:
            from contextlib import ExitStack
            from isoexec.ops.moe.deepseek_v41_sm100 import mega
            sync_each = ExitStack()
            for name in ("_call", "_call_replicated"):
                def synchronized(*args, _call=getattr(mega, name), **kwargs):
                    out = _call(*args, **kwargs)
                    torch.cuda.synchronize(device)
                    return out
                sync_each.enter_context(patch.object(mega, name, synchronized))
        with sync_each:
            engine.prepare_engine_experts(w, tp, ep, args.capacity)
        assert engine.persistent is not None
        oracle = bf16.Bf16CheckpointProjections(None, 1, 128)
        oracle.grouped = False
        gen.manual_seed(654)
        graphs = []
        for n in ([world] if args.smoke else [1, 7, 128]):
            x = tensor(n, hidden)
            out = engine.moe(x, w, ep, tp)
            torch.cuda.synchronize()
            if args.smoke:
                assert out.eq(0).all()
                break
            reference = oracle.moe(x, w, ep, tp)
            assert torch.equal(out.view(torch.int16), reference.view(torch.int16))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = engine.moe(x, w, ep, tp)
            graphs.append((x, graph, result))
        if graphs:
            # Simulate both an in-place streamed update and a fresh Parameter storage.
            w.experts[-1].gate.master.neg_()
            w.experts[-1].down.master.data = torch.zeros_like(w.experts[-1].down.master)
            w.router.data = w.router.neg()
            previous = engine.persistent.gate_up.data_ptr(), engine.persistent.down.data_ptr()
            assert engine.persistent.refresh(w) == 2
            for x, graph, out in graphs:
                x.copy_(tensor(*x.shape))
                graph.replay()
                torch.cuda.synchronize()
                ref = oracle.moe(x, w, ep, tp)
                assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
            assert previous == (engine.persistent.gate_up.data_ptr(), engine.persistent.down.data_ptr())
        print(json.dumps(dict(rank=ep.rank if ep else 0, ranks=world, routed_experts=count, hidden=hidden,
                              shared_schedule=engine.persistent.schedule, graph_rows=[len(x) for x, _, _ in graphs],
                              checked_eager=True, updated_storages=2 if graphs else 0)), flush=True)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
