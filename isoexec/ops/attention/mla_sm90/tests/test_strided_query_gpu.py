"""The public MLA op reads a strided ``q_nope`` (a view whose address span passes 2**31) bit for bit.

``_absorb_fwd`` hands the vendored Triton bmm ``q_nope`` through a transposed view; the kernel widened its offsets
only by element count, so a view with few elements and a head stride of 2**30 wrapped and read wrong rows for the
third head (3755 / 4096 outputs of that head differed, no error). Needs about 9 GB free.
"""

import pytest
import torch

from isoexec.ops.attention.mla_sm90.tests._harness import cuda_ok

pytestmark = pytest.mark.skipif(not cuda_ok(), reason="requires an SM90 (H100) device")


def test_strided_q_nope_matches_compact():
    try:
        from isoexec.ops.attention.mla_sm90 import fwd, ops

        fwd.extension()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"mla_sm90 forward kernels not importable: {exc}")
    n = 1 << 30
    T, H = 16, 3
    base = torch.empty(4 * n + T * 192, dtype=torch.bfloat16, device="cuda")
    q = base.as_strided((T, H, 192), (192, n, 1), storage_offset=2 * n)
    base[:T * 192].fill_(27)
    g = torch.Generator().manual_seed(1234)

    def r(*s, sc=1.0):
        return (torch.randn(*s, generator=g) * sc).to("cuda", torch.bfloat16)

    q.copy_(r(T, H, 192))
    qpe, c, pe, wuk, wuv = r(T, H, 64), r(T, 512), r(T, 64), r(H, 192, 512, sc=0.05), r(H, 256, 512, sc=0.05)
    with torch.no_grad():
        def call(x):
            return ops.mla_sm90_attention(x, qpe, c, pe, wuk, wuv, seq_lens=[T], scale=0.0625,
                                          seg_tokens=fwd.segment_span())

        y, ref = call(q), call(q.contiguous())
    assert torch.equal(y, ref), [(y[:, h] != ref[:, h]).sum().item() for h in range(H)]
