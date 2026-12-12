"""Round-2 changes: the softmax-scale domain guard and the LPT tile order of the split kernel.

* Scale: the kernel computes FP32 ``scale * log2(e)`` (and the scale itself) with flush-to-zero arithmetic. A
  positive binary64 scale whose FP32 value, or FP32 ``scale * log2(e)``, is zero, subnormal, infinite or NaN
  would make a masked ``-inf`` score times zero a NaN (README counterexample, scale = 2**-150). Every forward
  and backward entry refuses such a scale; the smallest admitted scale gives finite output.
* LPT: with one CTA-sized prepare, the split kernel walks its (sequence, head, segment) tiles longest first. It
  is a schedule of whole tiles; no bit may change. Qwen3.5-35B-A3B's TP8 engine shape (2 q heads, 1 KV head,
  D 256, page 272) at the decode capture sizes: every path equals every other, each row equals itself alone,
  and the CUDA-graph workspace call (where the list lives in the reserved workspace) equals the eager call.
"""

from __future__ import annotations

import math

import pytest
import torch

from isoexec.ops._testing import bitwise_equal

from .test_segsplit_gpu import _cu, _paged

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires an SM90 GPU")

FLT_MIN = 2.0 ** -126
BAD_SCALES = [2.0 ** -150, math.nextafter(2.0 ** -150, 1.0), 2.0 ** -127, FLT_MIN / math.log2(math.e) / 2, 0.0, -0.1, float("nan"), float("inf"), 1e39]


def _small(seed=0, lens=(5, 300)):
    g = torch.Generator(device="cuda").manual_seed(seed)
    T = sum(lens)
    q, k, v = (torch.randn(T, h, 128, device="cuda", generator=g).to(torch.bfloat16) for h in (4, 2, 2))
    return q, k, v, _cu(list(lens)), max(lens)


@pytest.mark.parametrize("scale", BAD_SCALES)
def test_a_scale_outside_the_fp32_domain_is_refused_by_every_entry(scale):
    from isoexec.ops.attention.gqa_sm90 import ops

    q, k, v, cu, mx = _small()
    with pytest.raises((RuntimeError, ValueError), match="scale"):
        ops.varlen_fwd(q, k, v, cu, cu, mx, mx, scale)
    kc, vc, table = _paged(k, v, [5, 300], 272, 0)
    with pytest.raises((RuntimeError, ValueError), match="scale"):
        ops.paged_fwd(q, kc, vc, cu, torch.tensor([5, 300], dtype=torch.int32, device="cuda"), table, mx, mx, scale,
                      seg_tokens=2560)
    out, lse = ops.varlen_fwd(q, k, v, cu, cu, mx, mx, 128 ** -0.5)
    dout = torch.randn_like(out)
    with pytest.raises((RuntimeError, ValueError), match="scale"):
        ops.varlen_bwd(dout, q, k, v, out, lse, cu, cu, mx, mx, scale)


def test_the_smallest_admitted_scale_gives_finite_output():
    from isoexec.ops.attention.gqa_sm90 import ops

    q, k, v, cu, mx = _small()
    out, lse = ops.varlen_fwd(q, k, v, cu, cu, mx, mx, FLT_MIN)
    assert torch.isfinite(out.float()).all() and torch.isfinite(lse).all()


def _decode35(B, seed):
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(1000, 10001, (B,), generator=g).tolist()
    gd = torch.Generator(device="cuda").manual_seed(seed)
    T = sum(lens)
    k = torch.randn(T, 1, 256, device="cuda", generator=gd).to(torch.bfloat16)
    v = torch.randn(T, 1, 256, device="cuda", generator=gd).to(torch.bfloat16)
    q = (2.0 * torch.randn(B, 2, 256, device="cuda", generator=gd)).to(torch.bfloat16)
    kc, vc, table = _paged(k, v, lens, 272, seed)
    return q, kc, vc, table, lens


@pytest.mark.parametrize("B", [64, 80, 128, 256, 512])
def test_lpt_order_changes_no_bit_at_the_35b_decode_capture_sizes(B):
    from isoexec.ops.attention.gqa_sm90 import ops

    q, kc, vc, table, lens = _decode35(B, B)
    sk = torch.tensor(lens, dtype=torch.int32, device="cuda")
    cu = _cu([1] * B)
    outs = {p: ops.paged_fwd(q, kc, vc, cu, sk, table, 1, 10240, 256 ** -0.5, seg_tokens=2560, seg_path=p)
            for p in ("auto", "split", "fold", "hybrid")}
    for p, (o, l) in outs.items():
        assert bitwise_equal(o, outs["fold"][0]) and bitwise_equal(l, outs["fold"][1]), p
    # each row alone (no list ordering to speak of) == the row in the batch
    for i in range(0, B, max(1, B // 8)):
        o, l = ops.paged_fwd(q[i:i + 1], kc, vc, _cu([1]), sk[i:i + 1], table[i:i + 1], 1, 10240, 256 ** -0.5,
                             seg_tokens=2560, seg_path="split")
        assert bitwise_equal(o, outs["split"][0][i:i + 1]) and bitwise_equal(l, outs["split"][1][:, i:i + 1]), i
    # the graph-safe workspace call: the list is carved from the workspace
    n = ops.workspace_floats(B, 2, B, 256, torch.cuda.get_device_properties(0).multi_processor_count, segments=4,
                             partial_floats=4 * 2 * B * 257 + 2 + 2 * B * 2 * 4)
    ws = torch.empty(n, dtype=torch.float32, device="cuda")
    o, l = ops.paged_fwd(q, kc, vc, cu, sk, table, 1, 10240, 256 ** -0.5, seg_tokens=2560, seg_path="split",
                         workspace=ws)
    assert bitwise_equal(o, outs["split"][0]) and bitwise_equal(l.view(2, B), outs["split"][1])
