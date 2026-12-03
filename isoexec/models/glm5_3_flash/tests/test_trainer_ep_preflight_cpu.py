"""The trainer EP preflight's native-equivalent all-to-all uses one equal split on every rank (real Gloo ranks).

Routing leaves each rank its own routed and owner row counts. A split taken from a rank's own counts differs between
ranks, and an all_to_all_single whose ranks disagree on the split never completes on NCCL (the preflight hung in its
first native timing). The split is the busiest rank's larger direction over the world, on every rank."""
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from scripts import glm53_trainer_ep_preflight as preflight

#: rows rank i routes to rank j: every rank routes 8 rows, the owners receive unequal shares
ROUTES = {2: ((5, 3), (4, 4)), 3: ((1, 4, 3), (2, 2, 4), (0, 5, 3))}


def _rank(rank, world, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=60))
    try:
        routes = ROUTES[world]
        rows_out, rows_in = sum(routes[rank]), sum(row[rank] for row in routes)
        per = preflight.equal_split_rows(rows_out, rows_in, world, device="cpu")
        agreed = [None] * world
        dist.all_gather_object(agreed, per)
        busiest = max(max(sum(routes[r]), sum(row[r] for row in routes)) for r in range(world))
        assert agreed == [-(-busiest // world)] * world, agreed
        y = torch.arange(per * world, dtype=torch.float32) + 1000 * rank
        out = torch.empty_like(y)
        dist.all_to_all_single(out, y)
        want = torch.cat([torch.arange(rank * per, (rank + 1) * per, dtype=torch.float32) + 1000 * src
                          for src in range(world)])
        assert torch.equal(out, want)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", sorted(ROUTES))
def test_native_split_is_one_size_on_every_rank(tmp_path, world):
    mp.spawn(_rank, args=(world, f"file://{tmp_path / 'rendezvous'}"), nprocs=world)
