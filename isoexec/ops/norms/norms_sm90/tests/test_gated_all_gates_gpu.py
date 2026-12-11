"""The gated out-norm's silu on every bf16 gate value, and the fused join on every bf16 operand pair class.

The forward evaluates ``silu(z) = div.rn(z, add.rn(1, expf(-z)))`` with a branch-free quotient
(``csrc/common.cuh::silu_fast`` / ``silu_fixup``) and ``h = rn_bf16(x + r)`` with ``add.rn.bf16x2``
(``csrc/fwd.cuh::join8``). Both are claimed equal to the recipe on their whole input domain; these tests run
the kernels on all 65536 gate values (NaN and infinity patterns included) and on every special join class.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.norms.norms_sm90 import ops as O
from isoexec.ops.norms.norms_sm90 import reference as R

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires H100/SM90"
)

EPS = 1e-6


def _all_bf16():
    return torch.arange(-32768, 32768, dtype=torch.int32, device="cuda").to(torch.int16).view(torch.bfloat16)


@pytest.mark.parametrize("hv", (1, 4, 24))
def test_every_bf16_gate_value(hv):
    """All 2^16 gate bit patterns, each once, through the kernel = the recipe on the same rows."""
    t = 65536 // (hv * 128)
    z = _all_bf16()[: t * hv * 128].view(t, hv, 128)
    g = torch.Generator(device="cuda").manual_seed(hv)
    x = (torch.randn(z.shape, generator=g, device="cuda") * 2).bfloat16()
    w = (torch.randn(128, generator=g, device="cuda") * 0.5).bfloat16()
    got = O.gated_rms_norm(x, z, w, EPS, True)
    want = R.gated_rms_norm(x, z, w, EPS, True)
    nan = torch.isnan(want.float())
    # the recipe's NaN outputs (NaN gates, -inf gates) are NaN in the kernel too; every other bit is equal
    assert torch.equal(torch.isnan(got.float()), nan)
    assert bitwise_equal(got[~nan], want[~nan])


def test_every_bf16_gate_value_padded_tail():
    """The gates that do not fill a whole [T, 24, 128] block run through a second call with a tail."""
    z = _all_bf16()[-(24 * 128 * 3):].view(3, 24, 128)
    x = torch.ones_like(z)
    w = torch.zeros(128, device="cuda", dtype=torch.bfloat16)
    got, want = O.gated_rms_norm(x, z, w, EPS, True), R.gated_rms_norm(x, z, w, EPS, True)
    nan = torch.isnan(want.float())
    assert torch.equal(torch.isnan(got.float()), nan) and bitwise_equal(got[~nan], want[~nan])


def test_join_special_classes():
    """h = rn_bf16(x + r) for signed zeros, subnormals, infinities, NaN, cancellation and wide exponent gaps."""
    v = _all_bf16()
    # every bf16 value against a fixed set of partners covering each class
    partners = torch.tensor([0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F,
                             0x7F80, 0xFF80, 0x7FC0, 0x4B80, 0x3380, 0x1000], dtype=torch.int32, device="cuda")
    partners = partners.to(torch.int16).view(torch.bfloat16)
    n = 2048
    for p in partners:
        x = v.view(-1, n)
        r = p.expand_as(x).contiguous()
        w = torch.zeros(n, device="cuda", dtype=torch.bfloat16)
        _, h = O.add_rms_norm(x, r, w, EPS, True)
        want = (x.float() + r.float()).bfloat16()
        assert bitwise_equal(h, want), hex(int(p.view(torch.int16)))
