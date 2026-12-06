"""The V4.1 trainer's MoE row over NCCL ranks in Megatron's layout (TP groups inside EP groups, ETP 1), on the SM100
kernels: the gates of ``test_trainer_ep_sum_cpu`` (``_trainer_ep_case``) at E 256 / top-6 / H 512 / I 256. Each
layout needs ``world`` visible GPUs; skipped otherwise. Writes each rank's report to ``$ISOEXEC_TRAINER_EP_REPORT``
(``.w<world>_tp<tp>_ep<ep>.<rank>.json``) when set."""
from __future__ import annotations

import json
import os
from datetime import timedelta

import pytest
import torch

from isoexec.core.arch import live_device_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100",
                                reason="needs leased SM100 GPUs")


def _rank(rank, world, tp, ep, port, out):
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=timedelta(seconds=300), device_id=torch.device("cuda", rank))
    try:
        from isoexec.models.deepseek_v4_1_flash.tests import _trainer_ep_case as case

        ok, report = case.check(case.GEOMETRY["cuda"], world=world, tp=tp, ep=ep, device="cuda")
        with open(f"{out}.{rank}", "w") as f:
            json.dump({"ok": ok, "report": report}, f)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world,tp,ep", [(2, 1, 2), (2, 2, 2), (4, 2, 2), (4, 2, 4), (4, 1, 4), (4, 4, 4)],
                         ids=["tp1_ep2", "w2_tp2_ep2", "tp2_ep2", "tp2_ep4", "tp1_ep4", "tp4_ep4"])
def test_per_step_ep_sum_over_nccl(tmp_path, world, tp, ep):
    if torch.cuda.device_count() < world:
        pytest.skip(f"requires a {world}-GPU lease")
    import torch.multiprocessing as mp

    port = 29700 + (os.getpid() + 7 * world + tp) % 90
    out = tmp_path / "result"
    mp.spawn(_rank, args=(world, tp, ep, port, str(out)), nprocs=world, join=True)
    keep = os.environ.get("ISOEXEC_TRAINER_EP_REPORT")
    for rank in range(world):
        result = json.loads((tmp_path / f"result.{rank}").read_text())
        if keep:
            with open(f"{keep}.w{world}_tp{tp}_ep{ep}.{rank}.json", "w") as f:
                json.dump(result, f)
        failed = [gate for gate, passed in result["ok"].items() if not passed]
        assert not failed, (rank, failed, result["report"])
