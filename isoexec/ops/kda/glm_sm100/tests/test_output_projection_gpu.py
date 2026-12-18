"""The KDA output projection agrees with the explicit FP32 leaf tree across its execution threshold."""
import pytest
import torch

from isoexec.ops.kda.glm_sm100 import engine
from isoexec.ops.kda.glm_sm100._extension import extension
from isoexec.ops.kda.tests._fixtures import require_sm100
from isoexec.ops.mm.mm_sm100.general import ops


@pytest.mark.parametrize("leaves", [1, 2, 4, 8])
@torch.inference_mode()
def test_output_projection_tree_boundaries(leaves):
    require_sm100()
    generator = torch.Generator(device="cuda").manual_seed(864 + leaves)
    weight = torch.randn(128, leaves * 1024, device="cuda", dtype=torch.bfloat16, generator=generator)
    right = weight.view(128, leaves, 1024).permute(1, 2, 0)
    threshold = engine.o_onchip_min_rows(leaves)
    for rows in sorted({max(1, threshold - 1), threshold, threshold + 1, 64, 65}):
        x = torch.randn(rows, leaves * 1024, device="cuda", dtype=torch.bfloat16, generator=generator)
        x[::2, :128] = -0.
        x[1::3, 128:256] *= 1000.
        left = x.view(rows, leaves, 1024).permute(1, 0, 2)
        partials = ops.bmm(left, right, out_dtype=torch.float32)
        root_fp32 = leaves < 8
        expected = torch.empty((rows, 128), dtype=torch.float32 if root_fp32 else torch.bfloat16, device="cuda")
        extension().leaf_tree(partials.contiguous(), expected)
        actual = engine.o_proj_leaves(x, weight, leaves, root_fp32)
        assert actual.dtype == expected.dtype and torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("leaves", [1, 2, 8])
def test_trainable_output_subtree_matches_the_scheduled_projection_vjp(leaves):
    from isoexec.ops.kda.glm_sm100.engine_training import backward_mm

    require_sm100()
    rows, width = (65 if leaves <= 2 else 257), 128
    generator = torch.Generator(device="cuda").manual_seed(743 + leaves)
    x = torch.randn(rows, leaves * 1024, device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_()
    w = torch.randn(width, leaves * 1024, device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_()
    root = engine.o_proj_leaves(x, w, leaves, root_fp32=leaves < 8)
    dout = torch.randn(root.shape, device="cuda", dtype=root.dtype, generator=generator)
    dx, dw = torch.autograd.grad(root, (x, w), dout)
    with torch.no_grad():
        left = x.reshape(rows, leaves, 1024).permute(1, 0, 2)
        right = w.reshape(width, leaves, 1024).permute(1, 2, 0)
        parts = ops.bmm(left, right, out_dtype=torch.float32)
        expected_root = torch.empty_like(root)
        extension().leaf_tree(parts.contiguous(), expected_root)
        dy = dout.to(torch.bfloat16).contiguous()
        for observed, expected in ((root, expected_root), (dx, backward_mm(dy, w)), (dw, backward_mm(dy.t(), x))):
            assert torch.equal(observed.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
