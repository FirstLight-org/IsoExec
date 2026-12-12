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


# ---- uneven ownership, placement by GLOBAL expert id (``ids`` / ``num_experts``) ---------------------------------
def _owned(experts: int, world: int, rank: int) -> list[int]:
    """Contiguous ownership whose counts need not divide: expert e on rank floor(e * world / experts)."""
    return [e for e in range(experts) if e * world // experts == rank]


def _stamped(experts: int) -> torch.Tensor:
    """One distinct tensor per global expert id."""
    return (torch.arange(experts, dtype=torch.float32)[:, None, None] * 100
            + torch.arange(6, dtype=torch.float32).reshape(1, 2, 3))


def _uneven_rank(rank, rendezvous, world, experts, mode):
    import torch.distributed as dist

    from isoexec.schema import ShardError

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
    try:
        want = _stamped(experts)
        ids = _owned(experts, world, rank)
        if mode == "reversed":                   # ranks hold the ranges in reverse rank order: ids do not ascend
            ids = _owned(experts, world, world - 1 - rank)
        held = [want[e].clone() for e in ids]
        if mode == "permuted" and rank == 1:
            # a permuted LOCAL index: the rank's tensors are not in the order of the ids it states. Placement is
            # by the stated id, so the two experts come out exchanged -- visible per global id, never a silent
            # shift of the ranks behind it.
            held[0], held[1] = held[1], held[0]
        if mode == "duplicate" and rank == world - 1:
            ids = [ids[0] - 1] + ids[1:]         # states an id another rank holds; its own first id is held by none
        try:
            got = gather_expert_stack(held, dist.group.WORLD, ids=ids, num_experts=experts)
        except ShardError as refusal:
            assert mode == "duplicate" and "held by no rank" in str(refusal) and "by several" in str(refusal), refusal
            return
        assert mode != "duplicate", "a duplicated global id must be refused"
        assert got.shape == want.shape
        wrong = [e for e in range(experts) if not torch.equal(got[e], want[e])]
        if mode == "permuted":
            first = _owned(experts, world, 1)[:2]
            assert wrong == first and torch.equal(got[first[0]], want[first[1]]), wrong
        else:
            assert wrong == [], wrong
    finally:
        dist.destroy_process_group()


def _run(tmp_path, world, experts, mode):
    torch.multiprocessing.spawn(_uneven_rank, args=((tmp_path / f"gloo-{mode}").as_uri(), world, experts, mode),
                                nprocs=world, join=True)


def test_expert_stack_gather_places_uneven_ownership_by_global_id(tmp_path):
    # 7 experts over 3 ranks: 3, 2, 2
    assert [len(_owned(7, 3, r)) for r in range(3)] == [3, 2, 2]
    _run(tmp_path, 3, 7, "contiguous")
    _run(tmp_path, 3, 7, "reversed")


def test_expert_stack_gather_detects_a_permuted_local_index_and_refuses_a_bad_partition(tmp_path):
    _run(tmp_path, 3, 7, "permuted")
    _run(tmp_path, 3, 7, "duplicate")


def test_expert_stack_gather_at_ep_64_with_288_experts(tmp_path):
    """The GLM-5.3-Flash trainer placement: 288 experts over 64 EP ranks, 5, 4, 5, 4, ... per rank."""
    counts = [len(_owned(288, 64, r)) for r in range(64)]
    assert sorted(set(counts)) == [4, 5] and sum(counts) == 288 and counts[:4] == [5, 4, 5, 4]
    _run(tmp_path, 64, 288, "contiguous")
def test_trainer_only_roles_stay_off_the_stream():
    from isoexec.sync.weights import trainer_only
    holder = torch.nn.Module()
    holder.weight, holder.master = (torch.nn.Parameter(torch.zeros(2)) for _ in range(2))
    holder.trainer_only_roles = ("master",)
    root = torch.nn.Module()
    root.proj = holder
    assert trainer_only(root, "proj.master") and not trainer_only(root, "proj.weight")
