"""Direct BF16 deployment and expert exchange regressions, including ranks with no home tokens."""
from pathlib import Path
import json

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from isoexec.models.glm5_3_flash import config, parallel, seams
from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
from isoexec.ops.mm.mm_sm100 import segments
from isoexec.ops.moe.ep_fixed_order import DistComm


def test_direct_checkpoint_has_one_schedule_across_engine_placements():
    from dataclasses import replace

    raw = json.loads((Path(__file__).parent / "fixtures/config.json").read_text())
    del raw["quantization_config"]
    geometry = config.geometry(raw)
    single = config.Deployment(projection="bf16_master", target_batch=128)
    distributed = replace(single, gpus_per_node=4, engine=config.EnginePlacement(tp=4, ep=4),
                          trainer=config.TrainerPlacement(dp=4))
    config.admit(geometry, distributed)
    assert config.projection_identity(geometry, single) == config.projection_identity(geometry, distributed)
    binding = seams.projections(distributed, geom=geometry)
    assert isinstance(binding, Bf16CheckpointProjections)
    assert segments.schedule(4096, 1, binding.region(2048)).G == 2
    assert segments.schedule(4096, 1, segments.Region(2048, None)).G == 1
    with pytest.raises(config.GlmConfigError, match="GLM_BF16_TRAINER_PARALLEL"):
        config.admit(geometry, replace(distributed, trainer=config.TrainerPlacement(tp=4, ep=4)))


def _test_rank(rank, rendezvous):
    from unittest.mock import patch
    from datetime import timedelta

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        torch.set_num_threads(1)
        ep = parallel.EpGroup.of(4, DistComm())
        g = torch.Generator().manual_seed(102)
        def tensor(*shape):
            return torch.randn(*shape, generator=g).bfloat16()
        def expert(i):
            return seams.MlpWeights(*(seams.ProjWeight(tensor(16, 16), name=f"mlp.experts.{i}.{name}_proj")
                                      for name in ("gate", "up", "down")))
        global_experts = [expert(i) for i in range(5)]
        full = seams.MoeWeights(tensor(4, 16), torch.zeros(4), global_experts, 2)
        local = seams.MoeWeights(full.router, full.bias, [global_experts[i] for i in ep.local], 2, ids=ep.local)
        binding = Bf16CheckpointProjections(None, 8, 128)
        def router(x, w):
            logits = x.float() @ w.router.float().T
            ids = torch.topk(logits, w.top_k).indices.sort().values
            return ids.int(), logits.gather(1, ids).softmax(1)
        with patch.object(seams, "route", router), patch.object(seams.Bf16MasterProjections, "linear",
                lambda self, x, weight, tp=None: torch.nn.functional.linear(x, weight.master)):
            for counts in ((7, 2), (0, 4), (3, 0), (0, 0)):
                x = tensor(counts[rank], 16)
                actual = binding.moe(x, local, ep=ep)
                expected = binding.moe(x, full)
                assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    finally:
        dist.destroy_process_group()


def test_experts_return_each_root_to_its_slot_on_gloo(tmp_path):
    mp.spawn(_test_rank, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2)
