"""DP batches remain distinct through the placement-bound MoE exchange (real Gloo groups)."""
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _run(rank, rendezvous):
    from unittest.mock import patch

    from isoexec.ops.moe.expert_parallel import engine_home_exchange
    from isoexec.runtimes.vllm._binding import engine_expert_group, placement_from_groups
    from vllm import distributed

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4)
    try:
        tps = [dist.new_group(r) for r in ([0, 1], [2, 3])]
        dps = [dist.new_group(r) for r in ([0, 2], [1, 3])]
        replica, lane = divmod(rank, 2)
        tp, dp = tps[replica], dps[lane]
        with patch.object(distributed, "get_ep_group", return_value=SimpleNamespace(device_group=dist.group.WORLD)):
            ep = engine_expert_group(tp, dp)
        place = placement_from_groups(tp_group=tp, dp_group=dp, ep_group=ep, pp_group=dist.ProcessGroup(0, 1))
        assert (place.tp.rank, place.dp.rank, place.ep.rank) == (lane, replica, rank)
        for counts in ([5, 3], [0, 4], [1, 0], [0, 0]):
            inputs = torch.arange(counts[replica] * 3, dtype=torch.float32).reshape(-1, 3) + 100 * replica
            def exchange(home):
                # The remote owner transforms each home row; the return sends it to its exact origin.
                wire = home.expand(4, *home.shape).contiguous()
                received = torch.empty_like(wire)
                dist.all_to_all_single(received, wire, group=ep)
                received.add_(rank)
                back = torch.empty_like(received)
                dist.all_to_all_single(back, received, group=ep)
                return back[(rank + 1) % 4]
            result = engine_home_exchange(inputs, place.tp, max(counts), exchange)
            split = counts[replica] // 2
            expected = inputs.clone()
            expected[:split] += (2 * replica + 1) % 4
            expected[split:] += (2 * replica + 2) % 4
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_nested_engine_groups_exchange_uneven_and_empty_batches(tmp_path):
    mp.spawn(_run, (f"file://{tmp_path / 'rendezvous'}",), nprocs=4)
