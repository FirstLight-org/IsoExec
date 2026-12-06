"""The V4.1 trainer's MoE row over Gloo ranks in Megatron's layout (TP groups inside EP groups, ETP 1), with the
kernels' CPU stand-ins: the per-step EP sum of the router and shared-expert gradients against the single-copy recipe
and against the per-microbatch sum it replaces (``_trainer_ep_case``). Microbatches carry uneven DP replicas,
replicas with no rows, and one-row replicas (one TP rank homes nothing)."""
from __future__ import annotations

import json
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank, world, tp, ep, rendezvous, out):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=120))
    try:
        from isoexec.models.deepseek_v4_1_flash.tests import _trainer_ep_case as case
        from isoexec.ops.moe.deepseek_v41_sm100.tests import _cpu_kernels

        with _cpu_kernels.installed():
            ok, report = case.check(case.GEOMETRY["cpu"], world=world, tp=tp, ep=ep, device="cpu")
        with open(f"{out}.{rank}", "w") as f:
            json.dump({"ok": ok, "report": report}, f)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world,tp,ep", [(2, 1, 2), (2, 2, 2), (4, 1, 4), (4, 2, 2), (4, 2, 4), (4, 4, 4)],
                         ids=["tp1_ep2", "w2_tp2_ep2", "tp1_ep4", "tp2_ep2", "tp2_ep4", "tp4_ep4"])
def test_per_step_ep_sum_reproduces_the_single_copy_gradients(tmp_path, world, tp, ep):
    """Every rank, both modes: forward and input gradient bitwise the single-rank recipe on the EP group's rows;
    owned experts' gradients bitwise its gradients (per step = per microbatch there); the router's FP32 partial is
    the recipe's router gradient on the rank's home rows before its BF16 rounding, the shared expert's partial is
    the recipe's; the per-step sum is the rank-ordered sum of the accumulated partials, the same bits on every EP
    rank and on a repeat; per step differs from per microbatch only by the per-microbatch BF16 rounding."""
    out = tmp_path / "result"
    mp.spawn(_worker, args=(world, tp, ep, (tmp_path / "rendezvous").as_uri(), str(out)), nprocs=world, join=True)
    for rank in range(world):
        result = json.loads((tmp_path / f"result.{rank}").read_text())
        failed = [gate for gate, passed in result["ok"].items() if not passed]
        assert not failed, (rank, failed, result["report"])
