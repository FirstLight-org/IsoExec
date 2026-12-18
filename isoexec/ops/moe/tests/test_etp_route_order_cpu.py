"""The expert-tensor group's route order at EP>1, ETP>1 (``expert_parallel.etp_route_order``).

Each member of an owner's expert-tensor group receives routes from its own EP peers; the group computes every route
it received as one batch, ordered by source global rank (Megatron's dense ``tp-cp-ep-dp`` order: data shard, then TP
slice), so an expert's routes reach the grouped GEMM in the token order of the concatenated shards at every ETP.
"""

import pytest

from isoexec.ops.moe.expert_parallel import etp_route_order


def _megatron_sources(world: int, ep: int, etp: int, owner: int, replica: int) -> list[list[int]]:
    """For the owner group (EP rank ``owner``, expert-DP ``replica``): each member's EP peers by global rank."""
    from megatron.core.parallel_state import RankGenerator

    expert = RankGenerator(tp=etp, ep=ep, dp=world // (etp * ep), pp=1, cp=1, order="tp-cp-ep-dp-pp")
    etp_group = next(g for g in expert.get_ranks("tp") if g[0] == replica * etp * ep + owner * etp)
    return [next(g for g in expert.get_ranks("ep") if member in g) for member in etp_group]


@pytest.mark.parametrize(("world", "ep", "etp"), [(4, 2, 2), (8, 2, 4), (8, 4, 2), (8, 2, 2)])
def test_routes_ordered_by_source_global_rank(world, ep, etp):
    for owner in range(ep):
        for replica in range(world // (ep * etp)):
            sources = _megatron_sources(world, ep, etp, owner, replica)
            # member q receives 1 + q + j rows from its peer j; tag each row with (source rank, index)
            recv = [[1 + q + j for j in range(ep)] for q in range(etp)]
            positions, slots, total, nmax = etp_route_order(recv, sources)
            assert total == sum(map(sum, recv)) and nmax == max(map(sum, recv))
            assert sorted(positions) == list(range(total)) and len(set(slots)) == total
            tags = [None] * total
            k = 0
            for q in range(etp):
                for j in range(ep):
                    for i in range(recv[q][j]):
                        tags[positions[k]] = (sources[q][j], i)
                        assert slots[k] // nmax == q  # gathered slot of member q
                        k += 1
            assert tags == sorted(tags)  # source global rank, then the peer's own order


def test_member_slots_are_contiguous_in_receive_order():
    positions, slots, total, nmax = etp_route_order([[2, 0], [1, 3]], [[0, 2], [1, 3]])
    assert (total, nmax) == (6, 4)
    assert slots == [0, 1, 4, 5, 6, 7]
    # order by source: rank 0 (member 0, 2 rows), 1 (member 1, 1 row), 2 (none), 3 (member 1, 3 rows)
    assert positions == [0, 1, 2, 3, 4, 5]


def test_a_source_serving_two_members_is_refused():
    from isoexec.schema import ShardError

    with pytest.raises(ShardError, match="serves two members"):
        etp_route_order([[1, 1], [1, 1]], [[0, 2], [0, 3]])


@pytest.mark.parametrize("seed", range(6))
def test_route_index_tensors_match_the_reference_order_unpadded(seed):
    """``etp_route_index`` (the dispatch's device path) == ``etp_route_order`` with slots in the unpadded gather;
    skewed and empty members included."""
    import random

    import torch

    from isoexec.ops.moe.expert_parallel import etp_route_index

    rng = random.Random(seed)
    etp, ep = rng.choice([(2, 2), (4, 2), (2, 4), (4, 8)])
    sources = [[q + etp * j for j in range(ep)] for q in range(etp)]
    rng.shuffle(sources)
    recv = [[rng.choice([0, 0, 1, 7, 300]) for _ in range(ep)] for _ in range(etp)]
    recv[0] = [rng.randint(1000, 5000) for _ in range(ep)]  # one hot member
    if seed % 2:
        recv[-1] = [0] * ep  # an empty member
    positions, slots, total, nmax = etp_route_order(recv, sources)
    pos, slot, total2, sizes = etp_route_index(recv, sources, torch.device("cpu"))
    starts = [sum(sizes[:q]) for q in range(etp)]
    assert total2 == total and sizes == [sum(r) for r in recv]
    assert pos.tolist() == positions
    assert slot.tolist() == [starts[s // nmax] + s % nmax for s in slots]


def test_route_index_host_work_is_per_block(monkeypatch):
    """A 35B-scale group (ETP4, EP8, 131072 routes, one hot member): what is built on the host and copied to the
    device is three integers per (member, peer) block, whatever the route count."""
    import torch

    from isoexec.ops.moe import expert_parallel
    from isoexec.ops.moe.expert_parallel import etp_route_index

    etp, ep = 4, 8
    sources = [[q + etp * j for j in range(ep)] for q in range(etp)]
    built: list[int] = []
    real = torch.tensor

    def spy(data, *args, **kw):
        t = real(data, *args, **kw)
        built.append(t.numel())
        return t

    monkeypatch.setattr(expert_parallel.torch, "tensor", spy)
    for routes in (64, 131072):
        built.clear()
        recv = [[routes // ep if q == 0 else 0 for _ in range(ep)] for q in range(etp)]
        pos, slot, total, sizes = etp_route_index(recv, sources, torch.device("cpu"))
        assert total == routes and pos.numel() == slot.numel() == routes and sizes == [routes, 0, 0, 0]
        assert built == [3 * etp * ep], built
