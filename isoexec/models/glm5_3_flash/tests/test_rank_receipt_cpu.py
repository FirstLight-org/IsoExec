"""Physical topology admission and a multi-process subgroup receipt on CPU/Gloo."""
from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from isoexec.models.glm5_3_flash import config, preflight


def rows_for(hosts):
    return [{"rank": rank, "host": host, "gpu_uuid": f"GPU-{rank}", "cuda_ordinal": rank % 8}
            for rank, host in enumerate(hosts)]


def test_four_nodes_eight_distinct_devices_per_host_and_trainer_ep32():
    dep = config.Deployment.load(Path(config.__file__).parent / "deploy/node4x8_gsm8k.json")
    rows = rows_for([f"host{r // 8}" for r in range(32)])
    tp, ep = preflight.check_placement(dep, "trainer", rows)
    assert len(tp) == 8 and tp[-1] == [28, 29, 30, 31] and ep == [list(range(32))]
    for row in rows:
        r = row["rank"]
        row.update(ep_members=ep[0], tp_members=tp[r // 4])
    preflight.check_memberships(rows, tp, ep)
    zeros = [{"received_bad": 0, "returned_bad": 0}] * 32
    echo = preflight.echo_receipt(ep[0], rows, zeros)
    assert echo["cross_host_directed_pairs"] == 768 and echo["directed_pairs"] == 1024
    assert preflight.check_placement(dep, "engine", rows[:8]) == ([list(range(8))], [list(range(8))])
    row = rows[-1]
    with patch.dict(row, gpu_uuid=rows[0]["gpu_uuid"]), pytest.raises(config.GlmConfigError, match="LAYOUT_DUPLICATE_GPU"):
        preflight.check_placement(dep, "trainer", rows)
    with patch.dict(row, gpu_uuid=""), pytest.raises(config.GlmConfigError, match="LAYOUT_GPU_UUID"):
        preflight.check_placement(dep, "trainer", rows)
    with patch.dict(row, host=rows[0]["host"]), pytest.raises(config.GlmConfigError, match="LAYOUT_HOST_OCCUPANCY"):
        preflight.check_placement(dep, "trainer", rows)
    with patch.dict(rows[0], host=row["host"]), patch.dict(row, host="host0"), \
            pytest.raises(config.GlmConfigError, match="LAYOUT_TP_SPANS_HOSTS"):
        preflight.check_placement(dep, "trainer", rows)
    with patch.dict(row, rank=0), pytest.raises(config.GlmConfigError, match="LAYOUT_RANKS"):
        preflight.check_placement(dep, "trainer", rows)
    with patch.dict(row, ep_members=list(range(8))), pytest.raises(config.GlmConfigError, match="LAYOUT_GROUP_MEMBERS"):
        preflight.check_memberships(rows, tp, ep)
    # A host can be shared by two separately launched engines. Only one engine participates here.
    packed = replace(dep, engine=replace(dep.engine, count=8, per_node=2, tp=4, ep=4))
    assert preflight.check_placement(packed, "engine", rows[:4]) == ([list(range(4))], [list(range(4))])


def probe_subgroups(rank, rendezvous, receipt):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=30))
    try:
        dep = config.Deployment(nodes=2, gpus_per_node=2, trainer=config.TrainerPlacement(tp=1, ep=2, dp=4))
        # Only the identities are synthetic. Groups, global membership and addressed transfers are real Gloo.
        from isoexec.ops.collectives import node_local
        rep = preflight.Report(rank)
        with patch("torch.cuda.is_available", return_value=False), \
                patch.object(node_local, "host_identity", return_value=f"synthetic-host-{rank % 2}"), \
                patch.object(node_local, "device_identity", return_value=(f"synthetic-GPU-{rank}", 0)):
            preflight.check_ranks(rep, dep, "digest", ("trainer",), receipt)
        assert not rep.failed
    finally:
        dist.destroy_process_group()


def test_actual_ep_subgroup_address_and_return_receipts(tmp_path):
    receipt = tmp_path / "rank-map.json"
    mp.start_processes(probe_subgroups, args=((tmp_path / "group").as_uri(), receipt),
                       nprocs=4, join=True, start_method="fork")
    data = json.loads(receipt.read_text())["trainer"]
    assert data["passed"] and data["backend"] == "gloo" and data["source"] == "torchrun_preflight"
    assert [r["ep_members"] for r in data["ranks"]] == [[0, 1]] * 2 + [[2, 3]] * 2
    assert [r["tp_members"] for r in data["ranks"]] == [[r] for r in range(4)]
    assert data["world_echo"]["directed_pairs"] == 16
    for g, members in zip(data["ep_echo_groups"], ([0, 1], [2, 3]), strict=True):
        assert g["members"] == members and g["bytes_per_peer"] == 4096
        assert g["directed_pairs"] == 4 and g["cross_host_directed_pairs"] == 2
        assert g["received_bad"] == g["returned_bad"] == 0
        assert g["symmetric_memory"] == {"admitted": False, "reason": "multi_host"}
