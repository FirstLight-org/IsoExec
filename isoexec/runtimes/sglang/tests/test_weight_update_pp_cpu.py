"""PP must relay a weight request before every stage enters the model's world collective."""

from __future__ import annotations

import json
import socket
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


class _WeightRequest:
    def __init__(self, step: int) -> None:
        self.step = step


def test_pp2_tp2_consumes_each_serialized_producer_once():
    from isoexec.runtimes.sglang.patches import _serialized_named_tensor_index

    indices = [
        _serialized_named_tensor_index(
            SimpleNamespace(pp_size=2, tp_size=2, pp_rank=rank // 2, tp_rank=rank % 2),
            count=4,
        )
        for rank in range(4)
    ]
    assert indices == [0, 1, 2, 3]
    # Other SGLang requests can provide only the TP entries.
    assert _serialized_named_tensor_index(
        SimpleNamespace(pp_size=2, tp_size=2, pp_rank=1, tp_rank=1), count=2
    ) == 1


class _SendWork:
    def __init__(self, work, tensor: torch.Tensor) -> None:
        self.work, self.tensor = work, tensor


class _Model:
    _weight_update_cpu_group = dist.group.WORLD

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self._weight_update_failed = False

    def start_weight_update(self) -> None:
        pass


class _WeightUpdater:
    def __init__(self, model: _Model) -> None:
        self.model = model

    def get_model(self) -> _Model:
        return self.model

    def update_weights_from_tensor(self, recv_req):
        if self.model.rank == 3:
            raise ValueError("PP1 rejected tensor")
        return True, "Success"


class _Scheduler:
    def __init__(self, rank: int, tp_group) -> None:
        self.rank = rank
        self.tp_group = tp_group
        self.pp_group = SimpleNamespace(world_size=2, is_last_rank=rank >= 2)
        self.send_req_work: list[_SendWork] = []
        self.sends = 0
        self.handled = 0

    def _pp_commit_comm_work(self, work: list[_SendWork]) -> None:
        for item in work:
            item.work.wait()
        work.clear()

    def _pp_send_pyobj_to_next_stage(self, data, async_send=False):
        assert async_send
        if self.rank != 0:
            return []
        tensor = torch.tensor([data[0].step], dtype=torch.int64)
        self.sends += 1
        return [_SendWork(dist.isend(tensor, dst=2), tensor)]

    def process_input_requests(self, recv_reqs) -> None:
        from isoexec.runtimes.sglang.model import WEIGHT_RECEIPT_NAME, SglangModel
        from isoexec.runtimes.sglang.patches import _agree, _safe_tensor_update

        self.handled += 1
        if recv_reqs[0].step == 2:
            # Receipt inspection is another world collective called from the
            # scheduler's request handler, after the weight update itself.
            model = SimpleNamespace(_weight_update_cpu_group=dist.group.WORLD,
                                    weight_receipt={"rank": self.rank, "pp_rank": self.rank // 2})
            raw = SglangModel.get_weights_by_name(model, WEIGHT_RECEIPT_NAME, 4096)
            assert [item["rank"] for item in json.loads(bytes(raw))["ranks"]] == [0, 1, 2, 3]
            return
        error = None
        if recv_reqs[0].step == 1:
            model = _Model(self.rank)
            updater = _WeightUpdater(model)
            success, message = _safe_tensor_update(_WeightUpdater.update_weights_from_tensor)(updater, recv_reqs[0])
            # SGLang's manager reaches this barrier after the runner's update call.
            dist.barrier(group=self.tp_group)
            assert model._weight_update_failed == (self.rank == 3)
            error = None if success else message
        # A PP1 load error must reach PP0, which alone answers the HTTP request.
        result = _agree(SimpleNamespace(_weight_update_cpu_group=dist.group.WORLD), error)
        assert ("rank3: ValueError: PP1 rejected tensor" in result) if recv_reqs[0].step == 1 else result is None


def _rank(rank: int, rendezvous: str, results) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4)
    groups = [dist.new_group((0, 1)), dist.new_group((2, 3))]
    from isoexec.runtimes.sglang.patches import _relay_pp_weight_requests

    _relay_pp_weight_requests(_Scheduler, (_WeightRequest,))
    scheduler = _Scheduler(rank, groups[rank // 2])
    for step in range(3):
        if rank == 2:
            value = torch.empty(1, dtype=torch.int64)
            dist.recv(value, src=0)
            assert value.item() == step
        payload = [_WeightRequest(step)] if rank in (0, 2) else [None]
        dist.broadcast_object_list(payload, src=0 if rank < 2 else 2, group=groups[rank // 2])
        request = payload
        scheduler.process_input_requests(request)
        if rank < 2:
            # The PP loop's ordinary relay must not send the list a second time.
            scheduler._pp_commit_comm_work(scheduler.send_req_work)
            scheduler.send_req_work = scheduler._pp_send_pyobj_to_next_stage(request, async_send=True)
            assert scheduler.send_req_work == []
    dist.barrier()
    results[rank] = (scheduler.handled, scheduler.sends)
    dist.destroy_process_group()


def test_pp2_cp2_relay_precedes_world_agreement_and_sends_once():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(_rank, args=(f"tcp://127.0.0.1:{port}", results), nprocs=4, join=True)
        assert dict(results) == {0: (3, 3), 1: (3, 0), 2: (3, 0), 3: (3, 0)}
