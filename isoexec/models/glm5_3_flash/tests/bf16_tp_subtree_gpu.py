"""Check physical TP KDA subtree transport, rank order, graph replay, output lifetime and its adjoint."""
import argparse
import json
import os

import torch
import torch.distributed as dist

from isoexec.models.glm5_3_flash import parallel
from isoexec.ops.kda.glm_sm100.engine import tree_combine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        tp = parallel.DistTp(dist.group.WORLD)
        for m, n in ([(1, 256)] if args.smoke else [(m, 4096) for m in (1, 7, 37, 95, 128, 259)] + [(23, 257)]):
            g = torch.Generator(device=device).manual_seed(481 + m)
            # Replicated base, rank-dependent magnitude and sign expose changes in tree shape at TP4+.
            x = torch.randn(m, n, generator=g, device=device) * (1.0, 2**-20, -1.0, -(2**-20))[tp.rank % 4]
            x[:, :2] = -0.0
            x[:, 2] = (2.0**24, 1.0, -(2.0**24), 1.0)[tp.rank % 4]
            if n > 8:
                x[:, 3:7] = torch.tensor([1, -2147483647, 0x7f800001, 0x7fc00001],
                                         device=device, dtype=torch.int32).view(torch.float32)
            def reference():
                return tree_combine(tp.gather(x))
            got = parallel.leaf_tree(x, tp)
            torch.cuda.synchronize()
            want = reference()
            assert torch.equal(got.view(torch.int16), want.view(torch.int16))
            if not args.smoke:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    replayed = parallel.leaf_tree(x, tp)
                for _ in range(3):
                    x.neg_()
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(replayed.view(torch.int16), reference().view(torch.int16))
                    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
                x.requires_grad_()
                dy = torch.randn(m, n, generator=g, device=device).bfloat16()
                (grad,) = torch.autograd.grad(parallel.leaf_tree(x, tp), (x,), dy)
                torch.testing.assert_close(grad, dy.float(), rtol=0, atol=0)
                del graph
            if tp.rank == 0:
                print(json.dumps(dict(tokens=m, hidden=n, tp=tp.size, equal_bf16_words=m * n,
                                      changed_input_replays=0 if args.smoke else 3)), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
