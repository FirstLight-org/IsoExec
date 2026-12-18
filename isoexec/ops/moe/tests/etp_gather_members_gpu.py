"""``expert_parallel._gather_members`` over NCCL: uneven, empty and equal member sizes, BF16 rows and int32 ids.

``torchrun --nproc-per-node 2 etp_gather_members_gpu.py`` (one GPU per rank); exits non-zero on any mismatch."""

from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist


def main() -> int:
    from isoexec.ops.moe.expert_parallel import _gather_members

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", device_id=dev)
    group = dist.new_group(list(range(world)))
    bad = 0
    cases = [[5, 0], [0, 6], [3, 7], [4, 4], [1, 0], [4096, 17]]
    for sizes in cases:
        sizes = (sizes * world)[:world]
        for dtype, width in ((torch.bfloat16, 2048), (torch.int32, 1)):
            mine = (torch.arange(sizes[rank] * width, device=dev).view(sizes[rank], width) + 100000 * rank).to(dtype)
            got = _gather_members(mine, sizes, group)
            want = torch.cat([(torch.arange(s * width, device=dev).view(s, width) + 100000 * q).to(dtype)
                              for q, s in enumerate(sizes)])
            ok = got.shape == want.shape and torch.equal(got, want)
            bad += not ok
            if rank == 0:
                print(f"[ETP-GATHER] sizes={sizes} {dtype}: {'ok' if ok else 'MISMATCH'}", flush=True)
    t = torch.tensor([bad], device=dev)
    dist.all_reduce(t)
    dist.destroy_process_group()
    if rank == 0:
        print(f"[ETP-GATHER] {'PASS' if not t.item() else 'FAIL'}", flush=True)
    return int(t.item() != 0)


if __name__ == "__main__":
    sys.exit(main())
