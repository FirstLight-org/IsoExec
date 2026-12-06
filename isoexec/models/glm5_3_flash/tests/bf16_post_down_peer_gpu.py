"""Torchrun check of FP32 NVLink expert returns and the ordered post-down home fold."""
import argparse
import json
import os

import torch
import torch.distributed as dist

from isoexec.models.glm5_3_flash import bf16
from isoexec.models.glm5_3_flash.tests.bf16_post_down_mega_gpu import oracle
from isoexec.ops.moe.deepgemm_sm100.mega_ep import home_slice
from isoexec.ops.moe.deepseek_v41_sm100 import mega


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--release-shape", action="store_true", help="use the production projection geometry in a smoke run")
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        world, rank = dist.get_world_size(), dist.get_rank()
        hidden, inter = (512, 256) if args.smoke and not args.release_shape else (4096, 2048)
        count, k = 8, 2
        assert world in (2, 4) and count % world == 0
        gen = torch.Generator(device=device).manual_seed(55)
        ws = mega.Workspace.prepare(dist.group.WORLD, device, count, k, hidden, inter, rows_per_rank=128,
                                    fp32_returns=True)
        scheme = mega.ExpertSchedule.post_down(hidden, inter, 128)

        def matrix(*shape):
            if args.smoke:
                return torch.zeros(shape, device=device, dtype=torch.bfloat16)
            return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen).mul_(0.04)

        gu, down = matrix(count + 1, 2 * inter, hidden), matrix(count + 1, hidden, inter)
        begin, end = rank * (count // world), (rank + 1) * (count // world)
        owned_gu, owned_down = gu[begin:end], down[begin:end]
        ref_model = bf16.Bf16CheckpointProjections(None, 1, 128)
        ref_model.grouped = False
        for n in ([world] if args.smoke else [1, 3, 8, 32, 128]):
            lo, hi = home_slice(n, world, rank)
            x = torch.empty(n, hidden, device=device, dtype=torch.bfloat16)
            ids = torch.empty(n, k, device=device, dtype=torch.int32)
            scores = torch.empty(n, k, device=device)

            def update():
                x.copy_(torch.randn(x.shape, device=device, dtype=x.dtype, generator=gen))
                # Include rows whose two FC2 outputs must cross to a different home.
                ids.copy_(torch.rand(n, count, generator=gen, device=device).topk(k).indices.sort().values)
                scores.uniform_(generator=gen)

            def evaluate():
                return mega.experts(ws, x[lo:hi], ids[lo:hi], scores[lo:hi], owned_gu, owned_down,
                                    shared=(gu[-1], down[-1]), width=(n + world - 1) // world,
                                    out_rows=n, limit=10., schedule=scheme)

            def check(out):
                if args.smoke:
                    torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)
                    return
                ref, roots = oracle(x, ids, scores, gu, down, ref_model, return_roots=True)
                assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
                # Inspect the actual FP32 rows received at this home before multiplication.
                wire_bytes = (k + 1) * ws.cap * hidden * 4
                wire = ws.buffer.buffer[-wire_bytes:].view(torch.float32).view(k + 1, ws.cap, hidden)
                home = torch.arange(lo, hi, device=device)
                for slot in range(k):
                    expected = roots[ids[lo:hi, slot].long(), home]
                    assert torch.equal(wire[slot, :hi-lo].view(torch.int32), expected.view(torch.int32))
                assert torch.equal(wire[k, :hi-lo].view(torch.int32), roots[-1, lo:hi].view(torch.int32))

            update()
            out = evaluate()
            torch.cuda.synchronize(device)
            check(out)
            if not args.smoke:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = evaluate()
                for _ in range(2):
                    update()
                    graph.replay()
                    torch.cuda.synchronize(device)
                    check(captured)
                del graph
            print(json.dumps(dict(rank=rank, tokens=n, gate_leaves=scheme.gate_segments,
                                  output_words=n*hidden, wire_dtype="float32",
                                  checked_return_words=0 if args.smoke else (hi-lo)*(k+1)*hidden)), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
