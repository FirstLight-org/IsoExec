"""The IsoExec trainer's NCCL measures (``integrations/skyrl/nccl.py``) on CPU: NVLS off in the trainer process, the
world's communicator shared by the groups whose ranks are the world's (refused unless synchronous and unoverlapped),
and the warm-up's table."""
from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace as NS

import pytest

from isoexec.integrations.skyrl import nccl


def test_the_trainer_process_turns_nvls_off():
    env = {}
    nccl.trainer_process_env(env)
    assert env == {"NCCL_NVLS_ENABLE": "0"}


def _share_body(rank, world, out, init_method):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world)
    whole, half = dist.new_group(list(range(world))), dist.new_group([0, 1])
    res = {}
    pgc = NS(ep=whole, tp_dp_cp=dist.new_group(list(range(world))), intra_dist_opt=whole, tp=half, dp_cp=half)
    for name, kw in (("async", dict(synchronous=False, overlap=False)),
                     ("overlap", dict(synchronous=True, overlap=True))):
        try:
            nccl.share_world(pgc, **kw)
            res[name] = "shared"
        except RuntimeError as e:
            res[name] = "ISOEXEC_SHARED_COMMUNICATOR" in str(e)
    res["untouched_after_refusal"] = pgc.ep is whole
    res["shared"] = nccl.share_world(pgc, synchronous=True, overlap=False)
    W = dist.group.WORLD
    res["objects"] = [pgc.ep is W, pgc.tp_dp_cp is W, pgc.intra_dist_opt is W, pgc.tp is half, pgc.dp_cp is half]
    res["again"] = nccl.share_world(pgc, synchronous=False, overlap=True)      # nothing left to share: no refusal
    res["uses"] = [u.name for u in nccl.GROUP_USES if u.name != "dp" and u.group(pgc) is W]   # dp: Megatron's
    dist.destroy_process_group()
    out[rank] = res


def test_groups_of_the_worlds_ranks_share_its_communicator_only_when_synchronous():
    from isoexec.ops.collectives.tests._gloo_harness import run_world
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        res = run_world(_share_body, world=4, rendezvous=os.path.join(d, "rdv"))
    for r in range(4):
        assert res[r]["async"] is True and res[r]["overlap"] is True and res[r]["untouched_after_refusal"]
        assert res[r]["shared"] == ["ep", "tp_dp_cp", "intra_dist_opt"]
        assert res[r]["objects"] == [True, True, True, True, True]
        assert res[r]["again"] == []
        assert res[r]["uses"] == ["world", "ep", "tp_dp_cp", "intra_dist_opt"]


def test_the_warm_up_runs_each_kind_at_each_size_and_skips_non_nccl_groups(monkeypatch):
    calls = []
    monkeypatch.setattr(nccl, "_run", lambda op, nbytes, group: calls.append((op, nbytes, group)))
    monkeypatch.setattr(nccl, "_nccl_backend", lambda g: None if g == "gloo" else NS(_is_initialized=lambda: False))
    monkeypatch.setattr(nccl, "_device_used", lambda: 0)
    import torch
    import torch.distributed as dist
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(dist, "get_world_size", lambda g: 4)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(nccl, "_WARMED", {})
    uses = (nccl.GroupUse("a", lambda pgc: "g1", ("all_reduce",), ""),
            nccl.GroupUse("b", lambda pgc: "g1", ("all_gather", "all_reduce"), ""),
            nccl.GroupUse("c", lambda pgc: "gloo", ("all_reduce",), ""),
            nccl.GroupUse("d", lambda pgc: None, ("all_reduce",), ""))
    rows = nccl.warm_communicators(None, uses, log=lambda s: None)
    assert [(r["name"], r["ops"], r["created"]) for r in rows] == [("a+b", ["all_reduce", "all_gather"], True)]
    assert calls == [(op, n, "g1") for op in ("all_reduce", "all_gather") for n in nccl.WARM_BYTES]


@pytest.mark.parametrize("op", nccl.OPS)
def test_every_kind_is_known(op):
    assert op in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all", "broadcast")
