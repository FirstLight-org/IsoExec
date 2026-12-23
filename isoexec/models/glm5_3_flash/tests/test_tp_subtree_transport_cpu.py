"""Carry the real rank-major payload over Gloo and check the declared tree and gradient."""
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from isoexec.models.glm5_3_flash.parallel import DistTp, leaf_tree


def _tree(rows):
    while len(rows) > 1:
        rows = rows[::2] + rows[1::2]
    return rows[0].bfloat16()


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4)
    try:
        tp = DistTp(dist.group.WORLD)
        # Check the transport separately from the device kernel. Adjacent-pair = +0, rank chain = 1.
        terms = (2.0**30, 1.0, -(2.0**30), 1.0)
        for rows, width in [(0, 8), (7, 13), (31, 64)]:
            base = torch.arange(rows * width, dtype=torch.float32).view(width, rows).T
            local = (base + rank).contiguous().T.contiguous().T
            local[:, 0] = terms[rank]
            local[:, 1] = -0.0
            local.requires_grad_(True)
            expected = _tree(torch.stack(tp.gather(local.detach())))
            with patch("isoexec.ops.kda.glm_sm100.engine.tree_combine_stacked", _tree):
                got = leaf_tree(local, tp)
            assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
            if rows:
                assert got[0, 0].item() == 0 and got[0, 1].signbit().item()
            gradient = torch.arange(got.numel(), dtype=torch.float32).view_as(got).bfloat16()
            got.backward(gradient)
            assert torch.equal(local.grad, gradient.float())
    finally:
        dist.destroy_process_group()


def test_four_ranks_move_declared_subtrees_and_preserve_the_adjoint(tmp_path):
    mp.start_processes(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4,
                       join=True, start_method="fork")
