"""The vendored batch-invariant GEMMs widen their offsets by the view's address span, not its element count.

A strided view can address past 2**31 elements while holding few of them (a batch stride of 2**30, a row stride
of 2**27). The kernels form ``index * stride`` offsets in int32 unless the ``*_LARGE`` flag is set, so deciding the
flag by ``numel`` let such a view wrap and read the wrong rows without any error. Each case here reads a view whose
span passes 2**31 and compares it with its compact copy, bit for bit (the flag changes index width, not the K order).
Needs about 9 GB of free device memory per case.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.ops.mm import mm_batch_invariant as V

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")

N30 = 1 << 30


def _pattern(view, fill_base):
    """Write distinct values into ``view``'s elements and a different value into the storage's first rows."""
    fill_base.fill_(27)
    g = torch.Generator(device="cuda").manual_seed(0)
    view.copy_(torch.randn(view.shape, generator=g, device="cuda").to(view.dtype))


def test_bmm_batch_stride_past_int32_matches_compact():
    base = torch.empty(4 * N30 + 1024, dtype=torch.bfloat16, device="cuda")
    a = base.as_strided((3, 16, 64), (N30, 64, 1), storage_offset=2 * N30)  # 3072 elements, span ~2**31
    _pattern(a, base[:1024])
    b = torch.randn(3, 64, 16, device="cuda").to(torch.bfloat16)
    assert a.numel() <= 2**31 and V._int64_offsets(a)
    got, ref = V.bmm_batch_invariant(a, b), V.bmm_batch_invariant(a.contiguous(), b)
    assert torch.equal(got, ref), [(got[i] != ref[i]).sum().item() for i in range(3)]


def test_bmm_strided_out_past_int32():
    base = torch.empty(4 * N30 + 1024, dtype=torch.bfloat16, device="cuda")
    out = base.as_strided((3, 16, 16), (N30, 16, 1), storage_offset=2 * N30)
    a = torch.randn(3, 16, 64, device="cuda").to(torch.bfloat16)
    b = torch.randn(3, 64, 16, device="cuda").to(torch.bfloat16)
    base[:1024].fill_(27)
    V.bmm_batch_invariant(a, b, out=out)
    assert torch.equal(out, V.bmm_batch_invariant(a, b))
    assert torch.all(base[:1024] == 27), "the store wrapped into the storage's first rows"


def test_mm_row_stride_past_int32_matches_compact():
    rows, k = 32, 64
    stride = 1 << 27  # 31 * 2**27 > 2**31: the last row's offset wraps in int32
    base = torch.empty(rows * stride + 1024, dtype=torch.bfloat16, device="cuda")
    a = base.as_strided((rows, k), (stride, 1), storage_offset=0)
    _pattern(a, base[stride * rows:])
    b = torch.randn(k, 128, device="cuda").to(torch.bfloat16)
    assert V._int64_offsets(a)
    got, ref = V.matmul_persistent(a, b), V.matmul_persistent(a.contiguous(), b)
    assert torch.equal(got, ref), (got != ref).sum().item()


def test_mla_split_q_nope_view_matches_compact():
    """The trainer's own operand: ``q_nope, q_pe = q.split((192, 64), -1)`` of a ``[T, H, 256]`` query, read by
    ``mla_sm90/ops._absorb_fwd`` as ``q_nope.transpose(0, 1)``. Its 1.61e9 elements (H = 128 heads, T = 65600 rows,
    T * H inside (2**31 / 256, 2**31 / 192)) stay under 2**31 while its last offset is past it. ~25 GB."""
    T, H = 65600, 128
    q = torch.empty(T, H, 256, dtype=torch.bfloat16, device="cuda").normal_()
    q_nope = q.split((192, 64), dim=-1)[0].transpose(0, 1)
    assert q_nope.numel() < 2**31 and V._int64_offsets(q_nope)
    w = torch.randn(H, 192, 512, device="cuda").to(torch.bfloat16) * 0.05
    got = V.bmm_batch_invariant(q_nope, w)
    ref = V.bmm_batch_invariant(q_nope.contiguous(), w)
    assert torch.equal(got[:, -64:], ref[:, -64:]), (got[:, -64:] != ref[:, -64:]).sum().item()
    del got, ref
