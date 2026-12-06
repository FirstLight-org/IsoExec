"""Check the ordered FP32 exchange under torchrun with CPU Gloo or one GPU per NCCL rank."""
import argparse
import os
import socket

import torch
import torch.distributed as dist

from isoexec.ops.moe.glm_checkpoint_sm100 import compact, replicated, ue8m0
from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    args = parser.parse_args()
    if args.backend == "gloo" and os.getenv("TRITON_INTERPRET") != "1":
        raise ValueError("this CPU test requires TRITON_INTERPRET=1")
    device = torch.device("cpu")
    if args.backend == "nccl":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group(args.backend)
    rank, world = dist.get_rank(), dist.get_world_size()
    hosts = [None] * world
    dist.all_gather_object(hosts, socket.gethostname())
    k, width = 8, 37
    emap = contiguous_map(29, world)
    owner, local = emap.tables(rank, device)
    for tokens in (1, 2, 3, 4, 5, 8, 15):
        for skew in (True, False):
            gen = torch.Generator(device=device).manual_seed(92 + tokens + skew)
            ids = torch.randint(emap.E, (tokens, k), generator=gen, dtype=torch.int32, device=device).sort().values
            if skew:
                ids.zero_()
            scores = torch.randn(tokens, k, generator=gen, device=device)
            canonical = torch.randn(tokens * (k + 1), width, generator=gen, device=device)
            _, source, dest, rows = compact.layout(ids, owner, local, rank, world, len(emap.local_experts(rank)), 16)
            roots = torch.zeros(source.numel(), width, device=device)
            roots[dest[dest >= 0].long()] = canonical[dest >= 0]
            full_rows = torch.arange(dest.numel(), dtype=torch.int32, device=device).reshape(tokens, k + 1)
            ref = ue8m0.combine(canonical, full_rows, scores, width, glue="triton")
            for ragged in (False, True):
                got = replicated.nccl_combine(roots, dest, rows, scores, dist.group.WORLD, world, rank,
                                              glue="triton", ragged=ragged)
                assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), (tokens, rank, skew, ragged)
    dist.destroy_process_group()
    if rank == 0:
        print(f"{world} {args.backend} ranks on {len(set(hosts))} host(s) passed 28 ordered fixed/ragged FP32-return cases")


if __name__ == "__main__":
    main()
