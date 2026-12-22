"""DCP token ownership and head selection, plus failure agreement over all engine ranks."""

from types import SimpleNamespace

import pytest
import torch

from isoexec.ops.collectives.tests._gloo_harness import run_world
from isoexec.runtimes.sglang._binding import _dcp_kv
from isoexec.runtimes.sglang.patches import _agree


def _dcp_worker(rank, world, results, init_method):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world)
    # Token t has two deliberately distinct heads, 10*t and 10*t+1.
    full = torch.arange(6)[:, None, None] * 10 + torch.arange(2)[None, :, None]
    owned = torch.arange(rank, 6, world)
    pool = full[owned].clone()

    def all_gather(value, dim):
        peers = [torch.empty_like(value) for _ in range(world)]
        dist.all_gather(peers, value)
        return torch.cat(peers, dim=dim)

    plan = SimpleNamespace(rows=torch.arange(3), dest_owned=owned, owner=torch.arange(6) % world,
                           total=6, group=SimpleNamespace(all_gather=all_gather))
    actual = _dcp_kv(pool, slice(rank, rank + 1), plan)
    model = SimpleNamespace(_weight_update_cpu_group=dist.group.WORLD)
    error = _agree(model, "missing parameter on PP/CP peer" if rank == 1 else None)
    results[rank] = {"heads": torch.equal(actual, full[:, rank:rank + 1]),
                     "contiguous": actual.is_contiguous(), "error": error}
    dist.destroy_process_group()


def test_dcp_receives_its_own_heads_from_every_token_owner_and_agrees_on_peer_failure(tmp_path):
    results = run_world(_dcp_worker, world=2, rendezvous=tmp_path / "dcp", timeout_s=30)
    for result in results.values():
        assert result["heads"] and result["contiguous"]
        assert result["error"] == "rank1: missing parameter on PP/CP peer"


@pytest.mark.parametrize("rank", [0, 1])
def test_zigzag_output_restores_only_real_rows_then_pads(monkeypatch, rank):
    import sys
    from types import ModuleType

    from isoexec.runtimes.sglang._binding import cp_local

    # Five tokens split into four chunks [2, 1, 1, 1]: rank 0 holds 0,1,4;
    # rank 1 holds 2,3 and must pad to rank 0's three rows.
    indices = torch.tensor(([0, 1, 4], [2, 3])[rank])
    module = ModuleType("sglang.srt.layers.cp.base")
    module.get_cp_strategy = lambda: SimpleNamespace(local_q_indices=lambda n, batch: indices)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    full = torch.arange(10).reshape(5, 2)
    actual = cp_local(full, 3, SimpleNamespace(forward_batch=object()))
    assert torch.equal(actual[:len(indices)], full[indices])
    assert not torch.count_nonzero(actual[len(indices):])
