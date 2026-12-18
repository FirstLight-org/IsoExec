"""An fp32 operand's address never changes ``rope`` nor faults it.

With a partial rotary dim the out-of-place kernel bit-copies the lanes past ``rotary_dim`` two elements at a
time, as one word: a 64-bit load for 4-byte elements. The operand check asked for 4-byte alignment only, so a
legal contiguous fp32 q or k on an odd element offset (``buf[1:].view(T, H, D)``, base 4 bytes off an 8-byte
boundary) reached that load and the launch died with ``CUDA error: misaligned address``. Such an operand is now
copied to an aligned buffer when the copy pass runs; ``inplace=True`` never runs it and still takes the view.

Every layout must give the bits of the same values in fresh tensors, forward and backward. The check runs in a
child process: a regression here is a device-side fault, which would poison this process's CUDA context.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.attention.rope_sm90 import build_table
from isoexec.ops.attention.rope_sm90.ops import rope

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires H100/SM90"
)
# (hq, hk, d, rot): partial rotation (the copy pass) at every lane width, and a full rotation (no copy pass)
SHAPES = ((3, 1, 128, 64), (2, 2, 64, 32), (2, 1, 256, 64), (2, 1, 128, 128))
TOKENS = (2, 37)
POSITIONS = 300
STYLES = (("neox", None), ("interleaved", None), ("neox", "interleaved"))


def _offset_view(t: torch.Tensor, elements: int) -> torch.Tensor:
    buf = torch.empty(t.numel() + elements, dtype=t.dtype, device=t.device)
    buf[elements:].copy_(t.reshape(-1))
    v = buf[elements:].view(t.shape)
    assert v.is_contiguous() and v.data_ptr() % 8 == (4 * elements) % 8
    return v


def _run(q, k, pos, tab, style, out_style):
    q = q.detach().requires_grad_()
    k = k.detach().requires_grad_()
    yq, yk = rope(q, k, pos, tab, style=style, out_style=out_style)
    g = torch.Generator(device="cuda").manual_seed(5)
    gq, gk = torch.randn(yq.shape, device="cuda", generator=g), torch.randn(yk.shape, device="cuda", generator=g)
    dq, dk = torch.autograd.grad((yq, yk), (q, k), (gq, gk))
    with torch.no_grad():
        nq, nk = rope(q, k, pos, tab, style=style, out_style=out_style)
    torch.cuda.synchronize()
    return yq.detach(), yk.detach(), nq, nk, dq, dk


def _check_all() -> int:
    n = 0
    for hq, hk, d, rot in SHAPES:
        tab = build_table(1e7, rot, POSITIONS, "cuda")
        for t in TOKENS:
            g = torch.Generator(device="cuda").manual_seed(hq * 1000 + hk * 100 + d + rot + t)
            q = torch.randn(t, hq, d, device="cuda", generator=g) * 3
            k = torch.randn(t, hk, d, device="cuda", generator=g) * 3
            pos = torch.randint(0, POSITIONS, (t,), device="cuda", generator=g)
            layouts = {
                "q + 1 element": (_offset_view(q, 1), k),
                "k + 1 element": (q, _offset_view(k, 1)),
                "q + 3, k + 1 elements": (_offset_view(q, 3), _offset_view(k, 1)),
                "q + 2 elements": (_offset_view(q, 2), k),
            }
            for style, out_style in STYLES:
                want = _run(q, k, pos, tab, style, out_style)
                for name, (lq, lk) in layouts.items():
                    got = _run(lq, lk, pos, tab, style, out_style)
                    for i, (a, b) in enumerate(zip(got, want)):
                        assert bitwise_equal(a, b), ((hq, hk, d, rot), t, style, out_style, name, i)
                    n += 1
            # in place: no copy pass, the 4-byte-offset view itself is rotated
            lq, lk = _offset_view(q, 1), _offset_view(k, 1)
            with torch.no_grad():
                want = rope(q, k, pos, tab)
                rope(lq, lk, pos, tab, inplace=True)
            torch.cuda.synchronize()
            assert bitwise_equal(lq, want[0]) and bitwise_equal(lk, want[1]), ((hq, hk, d, rot), t, "inplace")
            n += 1
    return n


if __name__ == "__main__":
    print(f"layouts checked: {_check_all()}")
    sys.exit(0)


def test_fp32_operand_offset_never_changes_the_bits():
    done = subprocess.run([sys.executable, __file__], capture_output=True, text=True)
    assert done.returncode == 0, (done.stdout[-2000:], done.stderr[-4000:])
    assert "layouts checked: 104" in done.stdout, done.stdout[-2000:]
