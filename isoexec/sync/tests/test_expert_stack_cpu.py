"""EP-held experts gather into one stack in global expert order (two gloo ranks)."""

from __future__ import annotations

import torch

from isoexec.sync.weights import gather_expert_stack


def _stack_rank(rank, rendezvous):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        experts = torch.arange(4 * 6, dtype=torch.float32).reshape(4, 2, 3)
        held = [experts[index].clone() for index in range(2 * rank, 2 * rank + 2)]
        assert torch.equal(gather_expert_stack(held, dist.group.WORLD), experts)
        # low-bit codes and E8M0 scales travel as their bytes and come back in their dtype
        for dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
            codes = torch.arange(4 * 6, dtype=torch.uint8).reshape(4, 2, 3).view(dtype)
            out = gather_expert_stack([codes[index].clone() for index in range(2 * rank, 2 * rank + 2)],
                                      dist.group.WORLD)
            assert out.dtype == dtype and torch.equal(out.view(torch.uint8), codes.view(torch.uint8))
    finally:
        dist.destroy_process_group()


def test_expert_stack_gather_orders_contiguous_ranges_globally(tmp_path):
    torch.multiprocessing.spawn(_stack_rank, args=((tmp_path / "gloo").as_uri(),), nprocs=2, join=True)


def test_trainer_only_roles_stay_off_the_stream():
    from isoexec.sync.weights import trainer_only
    holder = torch.nn.Module()
    holder.weight, holder.master = (torch.nn.Parameter(torch.zeros(2)) for _ in range(2))
    holder.trainer_only_roles = ("master",)
    root = torch.nn.Module()
    root.proj = holder
    assert trainer_only(root, "proj.master") and not trainer_only(root, "proj.weight")
