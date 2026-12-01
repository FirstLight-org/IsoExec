"""Verify the two-rank FP32 gradient chain on NCCL and the unchanged fallback on odd tails."""
import argparse
import json
import os

import torch
import torch.distributed as dist

from isoexec.ops.collectives.ordered_sum import ordered_sum, sum_partials


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", device_id=dev)
    try:
        rank = dist.get_rank()
        assert dist.get_world_size() == 2
        for n in ([256] if args.smoke else [8, 37, 4096, 262144, 1048576, 1048579]):
            generator = torch.Generator(device=dev).manual_seed(n+rank)
            x = torch.randn(n, device=dev, generator=generator)
            x[::8] = -0.
            x[1::8] = 2.0 ** -149
            x[2::8] = 2.0**30 if rank == 0 else -(2.0**30)
            x[3::8] = float("inf") if rank == 0 else -float("inf")
            x.view(torch.int32)[4::8] = 0x7fc00001 + rank
            x.view(torch.int32)[5::8] = 0x7f800001 + rank

            def reference():
                parts = [torch.empty_like(x), torch.empty_like(x)]
                dist.all_gather(parts, x)
                return sum_partials(parts)

            got = ordered_sum(x)
            expected = reference()
            assert torch.equal(got.view(torch.int32), expected.view(torch.int32)), n
            if not args.smoke:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    replayed = ordered_sum(x)
                for _ in range(3):
                    x.neg_()
                    graph.replay()
                    assert torch.equal(replayed.view(torch.int32), reference().view(torch.int32)), n
                    assert torch.equal(got.view(torch.int32), expected.view(torch.int32)), n
                del graph
            if rank == 0:
                print(json.dumps(dict(elements=n, exact=True, changed_replays=0 if args.smoke else 3)),flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
