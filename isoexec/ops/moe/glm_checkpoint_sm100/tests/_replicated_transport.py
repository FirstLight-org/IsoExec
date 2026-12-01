"""Run with CPU Gloo and TRITON_INTERPRET=1 under torchrun to verify the cross-host transport algebra."""
import os

import torch
import torch.distributed as dist

from isoexec.ops.moe.glm_checkpoint_sm100 import compact, replicated, ue8m0
from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map


def main():
    if os.getenv("TRITON_INTERPRET") != "1":
        raise ValueError("this CPU test requires TRITON_INTERPRET=1")
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    k, width = 8, 37
    emap = contiguous_map(29, world)
    owner, local = emap.tables(rank, "cpu")
    for tokens in (1, 2, 3, 4, 5, 8, 15):
        for skew in (True, False):
            gen = torch.Generator().manual_seed(92 + tokens + skew)
            ids = torch.randint(emap.E, (tokens, k), generator=gen, dtype=torch.int32).sort().values
            if skew:
                ids.zero_()
            scores = torch.randn(tokens, k, generator=gen)
            canonical = torch.randn(tokens * (k + 1), width, generator=gen)
            _, source, dest, rows = compact.layout(ids, owner, local, rank, world, len(emap.local_experts(rank)), 16)
            roots = torch.zeros(source.numel(), width)
            roots[dest[dest >= 0].long()] = canonical[dest >= 0]
            full_rows = torch.arange(dest.numel(), dtype=torch.int32).reshape(tokens, k + 1)
            ref = ue8m0.combine(canonical, full_rows, scores, width, glue="triton")
            for ragged in (False, True):
                got = replicated.nccl_combine(roots, dest, rows, scores, dist.group.WORLD, world, rank,
                                              glue="triton", ragged=ragged)
                assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), (tokens, rank, skew, ragged)
    dist.destroy_process_group()
    if rank == 0:
        print(f"{world} real Gloo ranks passed 28 ordered fixed/ragged FP32-return cases")


if __name__ == "__main__":
    main()
