import json
from pathlib import Path

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from . import check_placement, runtime_placement


def deployment():
    return dict(nodes=4, gpus_per_node=8, engine=dict(tp=8, ep=8, count=4, per_node=1), trainer=dict(tp=4, ep=32))


def examples():
    events = []
    for rank in range(32):
        host, local = divmod(rank, 8)
        common = dict(event="runtime_placement", hostname=f"n{host}", gpu_uuid=f"GPU-{rank}")
        world = tuple(range(32))
        tp = tuple(range(rank//4*4, rank//4*4+4))
        def group(members):
            return dict(members=members, source="torch process group")
        events.append(dict(common, side="trainer", rank=rank, world=group(world), tp=group(tp), ep=group(world),
                           endpoint="tcp://n0:1234"))
        group8 = group(tuple(range(8)))
        events.append(dict(common, side="engine", rank=local, world=group8, tp=group8, ep=group8,
                           endpoint="tcp://127.0.0.1:1250"))
    return events


def test_four_host_actor_map():
    result = check_placement.verify(examples(), deployment())
    assert result["trainer"]["ep_groups"][0]["hosts"] == ["n0", "n1", "n2", "n3"]
    assert result["engine"]["worlds"] == 4
    assert all(len(group["hosts"]) == 1 for group in result["engine"]["ep_groups"])


@pytest.mark.parametrize("failure,match", [
    ("missing", "expected 32 workers"), ("duplicate", "duplicate GPU UUID"),
    ("uneven", "uneven host occupancy"), ("subgroup", "peers disagree"),
    ("different-device", "GPU placement differs"), ("error", "observer errors")])
def test_reject_incomplete_actor_evidence(failure, match):
    events = examples()
    if failure == "missing":
        events.pop()
    elif failure == "duplicate":
        events[2]["gpu_uuid"] = events[0]["gpu_uuid"]
    elif failure == "uneven":
        events[0]["hostname"] = "n1"
    elif failure == "subgroup":
        events[0]["tp"]["members"] = (0, 1, 2, 7)
    elif failure == "different-device":
        events[1]["gpu_uuid"] = "GPU-extra"
    else:
        events.append(dict(event="runtime_placement_error"))
    with pytest.raises(ValueError, match=match):
        check_placement.verify(events, deployment())


def worker(rank, rendezvous, out):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=f"file://{rendezvous}")
    a, b = dist.new_group([0]), dist.new_group([1])
    try:
        record = dict(rank=rank, endpoint=runtime_placement._store_endpoint(dist),
                      world=runtime_placement._group(dist, dist.group.WORLD),
                      ep=runtime_placement._group(dist, dist.group.WORLD),
                      tp=runtime_placement._group(dist, a if rank == 0 else b))
        (out / f"{rank}.json").write_text(json.dumps(record))
    finally:
        dist.destroy_process_group()


def test_real_process_groups_without_collectives(tmp_path):
    mp.start_processes(worker, args=(tmp_path / "store", tmp_path), nprocs=2, start_method="fork")
    for rank in range(2):
        receipt = json.loads((tmp_path / f"{rank}.json").read_text())
        assert receipt["endpoint"] == "file://" + str(tmp_path / "store")
        assert receipt["world"] == receipt["ep"] == {"members":[0, 1], "source":"torch process group"}
        assert receipt["tp"]["members"] == [rank]
