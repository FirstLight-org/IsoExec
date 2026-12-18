"""An operand's address or strides never change the q/k norm + RoPE result, nor fault the warp plan.

The one-warp-per-row forward reads q / k rows and the weights 16 bytes at a time and, for 1-D positions, the
cos/sin table as ``float2``. A legal contiguous fp32 table on a 4-byte offset (``buf[1:].view(P, rot)``) used to
reach those loads unchanged and the launch died with ``CUDA error: misaligned address``; q / k /
weight views short of 16-byte alignment silently ran the other (CTA) plan. Now the plan is a function of the
switch, the dtype and the shapes only, and an operand the loads cannot address is copied to an aligned buffer.

Every layout below must give the bits of the same values in fresh (aligned, contiguous) tensors, forward and
backward, under both plans (``ISOEXEC_ROPE_SM90_QK_WARP`` is read once per process). Each plan runs in a child
process: a regression here is a device-side fault, which would poison this process's CUDA context.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.attention.rope_sm90 import RopeTable, build_table, qk_norm_rope

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires H100/SM90"
)
# (hq, hk, d, rot, mrope): full and partial rotation, 1-D and interleaved M-RoPE positions, every lane width
SHAPES = ((4, 1, 128, 128, False), (2, 1, 256, 64, False), (2, 1, 256, 64, True), (3, 2, 64, 64, False))
TOKENS = (2, 37)
POSITIONS = 300


def _offset_view(t: torch.Tensor, elements: int) -> torch.Tensor:
    """The same values as a contiguous view ``elements`` elements into a fresh buffer."""
    buf = torch.empty(t.numel() + elements, dtype=t.dtype, device=t.device)
    buf[elements:].copy_(t.reshape(-1))
    v = buf[elements:].view(t.shape)
    assert v.is_contiguous() and v.data_ptr() == buf.data_ptr() + elements * t.element_size()
    return v


def _strided_view(t: torch.Tensor) -> torch.Tensor:
    """The same values with a lane stride of 2 (not contiguous)."""
    buf = torch.zeros(t.shape[:-1] + (2 * t.shape[-1],), dtype=t.dtype, device=t.device)
    buf[..., ::2] = t
    return buf[..., ::2]


def _operands(hq, hk, d, rot, mrope, t, w32):
    g = torch.Generator(device="cuda").manual_seed(hq * 1000 + hk * 100 + d + rot + t + w32)
    q = (torch.randn(t, hq, d, device="cuda", generator=g) * 3).bfloat16()
    k = (torch.randn(t, hk, d, device="cuda", generator=g) * 3).bfloat16()
    wq, wk = (torch.randn(d, device="cuda", generator=g) * 0.2 for _ in range(2))
    if not w32:
        wq, wk = wq.bfloat16(), wk.bfloat16()
    tab = build_table(1e7, rot, POSITIONS, "cuda", mrope_section=(11, 11, 10) if mrope else None,
                      mrope_interleaved=mrope)
    pos = torch.randint(0, POSITIONS, (3, t) if mrope else (t,), device="cuda", generator=g)
    return q, k, wq, wk, pos, tab


def _run(q, k, wq, wk, pos, tab):
    """Forward and backward through the trainer's (autograd) entry; the no-grad entry must agree."""
    with torch.no_grad():
        eq, ek = qk_norm_rope(q, k, wq, wk, pos, tab, 1e-6, zero_centered=True)
    leaves = [v.detach().requires_grad_() for v in (q, k, wq, wk)]
    yq, yk = qk_norm_rope(*leaves, pos, tab, 1e-6, zero_centered=True)
    assert bitwise_equal(yq.detach(), eq) and bitwise_equal(yk.detach(), ek)
    g = torch.Generator(device="cuda").manual_seed(7)
    gq = torch.randn(yq.shape, device="cuda", generator=g).bfloat16()
    gk = torch.randn(yk.shape, device="cuda", generator=g).bfloat16()
    grads = torch.autograd.grad([yq, yk], leaves, [gq, gk])
    torch.cuda.synchronize()
    return (eq, ek) + tuple(grads)


def _layouts(q, k, wq, wk, tab):
    """``name -> (q, k, wq, wk, table)``: one operand at a time moved off the loads' alignment."""
    table = tab.table
    out = {
        # a contiguous fp32 table 4 bytes off an 8-byte boundary
        "table+4B": (q, k, wq, wk, _offset_view(table, 1)),
        "table+12B": (q, k, wq, wk, _offset_view(table, 3)),
        # q / k: 2 bytes (below pair alignment), 4 and 8 bytes (pair-aligned, short of 16)
        "q+2B": (_offset_view(q, 1), k, wq, wk, table),
        "q+4B": (_offset_view(q, 2), k, wq, wk, table),
        "k+8B": (q, _offset_view(k, 4), wq, wk, table),
        "q,k lane stride 2": (_strided_view(q), _strided_view(k), wq, wk, table),
        "wq+1el": (q, k, _offset_view(wq, 1), wk, table),
        "wk+2el": (q, k, wq, _offset_view(wk, 2), table),
        "wq,wk stride 2": (q, k, _strided_view(wq), _strided_view(wk), table),
        "all": (_offset_view(q, 2), _offset_view(k, 1), _offset_view(wq, 1), _offset_view(wk, 3),
                _offset_view(table, 1)),
    }
    assert out["table+4B"][4].data_ptr() % 8 == 4 and out["q+4B"][0].data_ptr() % 16 == 4
    return out


def _check_all() -> int:
    n = 0
    for hq, hk, d, rot, mrope in SHAPES:
        for t in TOKENS:
            for w32 in (False, True):
                q, k, wq, wk, pos, tab = _operands(hq, hk, d, rot, mrope, t, w32)
                want = _run(q, k, wq, wk, pos, tab)
                for name, (lq, lk, lwq, lwk, ltable) in _layouts(q, k, wq, wk, tab).items():
                    ltab = RopeTable(ltable, tab.rotary_dim, tab.theta, tab.m1, tab.m2)
                    got = _run(lq, lk, lwq, lwk, pos, ltab)
                    for i, (a, b) in enumerate(zip(got, want)):
                        assert bitwise_equal(a, b), ((hq, hk, d, rot, mrope), t, w32, name, i)
                    n += 1
    return n


if __name__ == "__main__":
    print(f"layouts checked: {_check_all()}")
    sys.exit(0)


@pytest.mark.parametrize("warp", ("1", "0"))
def test_operand_layout_never_changes_the_bits(warp):
    env = dict(os.environ, ISOEXEC_ROPE_SM90_QK_WARP=warp)
    done = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True)
    assert done.returncode == 0, (done.stdout[-2000:], done.stderr[-4000:])
    assert "layouts checked: 160" in done.stdout, done.stdout[-2000:]
