"""The fused q/k norm's reduction: the declared reducer is the policy's segment, and the one-warp-per-row plan's
add order (in-lane adjacent levels over E = d / 32 contiguous leaves, then ``warp_tree``'s ascending offsets read
at lane 0) is the oracle's balanced tree, evaluated here in fp32 and compared bit for bit."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from isoexec.ops import schedule_policy as policy
from isoexec.ops.attention.rope_sm90 import reference as R
from isoexec.ops.attention.rope_sm90 import spec

SRC = (Path(__file__).resolve().parents[1] / "csrc" / "qknorm.cu").read_text()


@pytest.mark.parametrize("d", (64, 128, 256))
def test_the_segment_is_the_policy_output(d):
    r = spec.QK_REDUCER
    assert (r["min_segment"], r["max_segments"], r["occupancy"]) == (None, None, None)
    assert policy.reduce(d, b=r["block"], min_segment=r["min_segment"]) == policy.Segments(d, 1, "tree")


def _warp_plan(v: torch.Tensor) -> torch.Tensor:
    """The warp plan's adds on v [M, d] (fp32 squares): lane l holds columns E l .. E l + E - 1."""
    d = v.shape[-1]
    e = d // 32
    a = v.view(-1, 32, e).clone()
    span = 1
    while span < e:  # in-lane levels: a[i] = a[i] + a[i + span], i a multiple of 2 span
        a[:, :, 0::2 * span] = a[:, :, 0::2 * span] + a[:, :, span::2 * span]
        span *= 2
    acc = a[:, :, 0].clone()
    for s in range(5):  # warp_tree: lanes with (lane & (2^(s+1) - 1)) == 0 add lane + 2^s, own value on the left
        lanes = torch.arange(0, 32, 2 << s)
        acc[:, lanes] = acc[:, lanes] + acc[:, lanes + (1 << s)]
    return acc[:, 0]


def test_the_kernel_text_is_the_simulated_plan():
    assert "for (int span = 1; span < E; span *= 2)" in SRC
    assert "a[e] = __fadd_rn(a[e], a[e + span]);" in SRC
    assert "__shfl_sync(0xffffffffu, warp_tree(a[0], lane), 0)" in SRC
    assert re.search(r"if \(sh\.pred && \(tid & \(\(2 << s\) - 1\)\) == 0\)\s+acc = __fadd_rn\(acc, sh\.data\);", SRC)


@pytest.mark.parametrize("d", (64, 128, 256))
def test_the_warp_plan_is_the_balanced_tree(d):
    g = torch.Generator().manual_seed(d)
    x = (torch.randn(512, d, generator=g) * torch.logspace(-18, 18, d)[None]).to(torch.bfloat16).float()
    v = x * x
    assert torch.equal(_warp_plan(v).view(torch.int32), R.tree_sum(v).view(torch.int32))
