"""Real Gloo transport: fixed order, subgroup isolation, and replicated EP gradients."""
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from isoexec.ops.collectives.ordered_sum import ordered_sum, sum_partials
from isoexec.ops.moe.ep_fixed_order import SUM_HERE, DistComm, ExpertMap, reduce_replicated_grads


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=3,
                            timeout=timedelta(seconds=45))
    try:
        # Reassociation changes the answer: ((2**24 + 1) - 2**24) == 0 in FP32.
        values = [2**24, 1, -(2**24)]
        local = torch.full((3, 5), float(values[rank])).t()
        for _ in range(3):
            assert torch.equal(ordered_sum(local, chunk_elements=4), torch.zeros_like(local))
        assert torch.equal(local, torch.full_like(local, float(values[rank])))
        assert ordered_sum(torch.empty(0, 2)).shape == (0, 2)
        for dtype in (torch.bfloat16, torch.float32, torch.float64):
            result = ordered_sum(torch.full((7,), float(rank), dtype=dtype), chunk_elements=3)
            assert result.dtype == dtype and torch.equal(result, torch.full_like(result, 3))
        # Owner-distributed transport must preserve every column and the sign/cancellation-sensitive
        # source order, including a multi-block transfer whose final stripe needs padding.
        t = torch.arange(31, dtype=torch.float32)
        terms = [(t - 15) * 2**24, t + 1, (15 - t) * 2**24]
        expected = (terms[0] + terms[1]) + terms[2]
        assert torch.equal(ordered_sum(terms[rank], chunk_elements=3), expected)
        subgroup = dist.new_group([0, 2])
        if rank != 1:
            assert ordered_sum(torch.tensor([rank + 1.0]), subgroup).item() == 4

        comm = DistComm()
        for shared in ("home", 2):
            emap = ExpertMap.contiguous(6, 3, shared=shared)
            groups = len(emap.local_experts(rank))
            # Rank 1 represents a zero-token rank, but must join every reduction.
            contribution = (1, 0, 3)[rank]
            router = torch.full((2, 3), float(contribution))
            gu = torch.full((groups, 4, 3), float(contribution))
            dn = torch.full((groups, 3, 2), float(contribution))
            result, gu, dn = reduce_replicated_grads(comm, emap, router, gu, dn, deferral=SUM_HERE)
            assert torch.equal(result, torch.full_like(router, 4))
            assert torch.equal(gu[:2], torch.full_like(gu[:2], contribution))
            assert torch.equal(dn[:2], torch.full_like(dn[:2], contribution))
            if shared == "home":
                assert torch.equal(gu[-1], torch.full_like(gu[-1], 4))
                assert torch.equal(dn[-1], torch.full_like(dn[-1], 4))
            elif rank == 2:
                assert torch.equal(gu[-1], torch.full_like(gu[-1], contribution))
    finally:
        dist.destroy_process_group()


def test_rank_order_and_ep_replicated_gradients(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=3, join=True)


def _all_gather_form(tensor, group, chunk_elements):
    """The all-gather form ``ordered_sum`` ran before the owner form: every rank gathers every rank's chunk and adds
    them in rank order (``sum_partials``). The reference the owner form must reproduce bit for bit."""
    world = dist.get_world_size(group)
    flat = tensor.contiguous().view(-1)
    result = torch.empty_like(flat)
    for start in range(0, flat.numel(), chunk_elements):
        local = flat[start:start + chunk_elements]
        parts = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(parts, local, group=group)
        result[start:start + local.numel()].copy_(sum_partials(parts))
    return result.view_as(tensor)


def _bits(t):
    return t.contiguous().view({torch.float64: torch.int64, torch.float32: torch.int32,
                                torch.bfloat16: torch.int16}[t.dtype])


def _owner_worker(rank, world, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=60))
    from isoexec.ops.collectives import ordered_sum as module

    owner_form, calls = module._sum_at_owners, []
    module._sum_at_owners = lambda *args: calls.append(args[-1]) or owner_form(*args)
    try:
        g = torch.Generator().manual_seed(1009 + rank)
        for dtype in (torch.float32, torch.bfloat16, torch.float64):
            # sizes: below the group size (all-gather form), one exact block, a padded tail, several blocks
            for n, chunk in ((world - 1, 4), (7 * world, 7), (7 * world + 3, 7), (1000, 9), (4099, 64), (1, 1)):
                x = (torch.randn(n, generator=g, dtype=torch.float64) * 2.0 ** torch.randint(
                    -30, 30, (n,), generator=g).double()).to(dtype)
                if n >= 8:
                    # cancellation, signed zeros, subnormals, infinities (inf - inf: NaN) at fixed columns
                    x[0] = 2.0 ** 24 if rank % 2 == 0 else -(2.0 ** 24)
                    x[1] = -0.0
                    x[2] = torch.finfo(dtype).tiny / 4 if dtype != torch.bfloat16 else 2.0 ** -133
                    x[3] = float("inf") if rank == 0 else (-float("inf") if rank == world - 1 else 1.0)
                    x[4] = 1.0 if rank == 1 else 2.0 ** -30
                got = ordered_sum(x, chunk_elements=chunk)
                want = _all_gather_form(x, None, chunk)
                assert got.dtype == dtype and torch.equal(_bits(got), _bits(want)), (dtype, n, chunk)
                # and the definition: the ascending rank-order chain of every rank's tensor
                parts = [torch.empty_like(x) for _ in range(world)]
                dist.all_gather(parts, x)
                assert torch.equal(_bits(got), _bits(sum_partials(parts))), (dtype, n, chunk)
        # a strided [rows, cols] gradient view, summed whole (the per-step site of several parameters)
        m = torch.randn(64, 33, generator=g).t()
        assert torch.equal(_bits(ordered_sum(m, chunk_elements=-(-m.numel() // world))),
                           _bits(_all_gather_form(m, None, 262144)))
        assert len(calls) == 3 * 4 + 1          # every case at or above the group size and chunk ran the owner form
    finally:
        module._sum_at_owners = owner_form
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [3, 4, 5])
def test_owner_form_is_the_all_gather_form_bit_for_bit(tmp_path, world):
    """``_sum_at_owners`` (one all-to-all of columns, rank-ordered FP32 adds at each column's owner, one all-gather)
    returns exactly the bits of the all-gather form on every dtype, size and padding: each column is the same
    ``sum_partials`` chain over the same rank-ordered values, wherever it is computed."""
    mp.spawn(_owner_worker, args=(world, (tmp_path / "rendezvous").as_uri()), nprocs=world, join=True)


def test_local_sum_validation():
    x = torch.ones(3)
    assert ordered_sum(x) is x
    with pytest.raises(ValueError, match="positive"):
        ordered_sum(x, chunk_elements=0)
    with pytest.raises(TypeError, match="floating"):
        ordered_sum(torch.ones(3, dtype=torch.long))
