"""Backward of the absorbed attention (trainer): gradients of q, the latent and kv_b_proj against float64 autograd of
the same function over the reals (numerical agreement, a named tolerance), exact zeros where nothing flows, and
repeat-run bitwise determinism. The selector is no-grad (as upstream): the lists are integers."""

from __future__ import annotations

import pytest
import torch

from ._common import requires_sm100, tally
from .test_absorbed_gpu import P, TOPK, make

pytestmark = requires_sm100

from isoexec.ops.attention.glm_kpool_sm100 import absorbed as ab  # noqa: E402
from isoexec.ops.attention.glm_kpool_sm100 import ops  # noqa: E402

BAT = "absorbed_bwd"


def _lists(c):
    _, lists = ops.glm_kpool_select(c["q_idx"], c["k"], c["gate"], c["ape"], c["w_idx"], c["mask"], topk=TOPK,
                                    pool_size=P, abs_list_stride=c["t"])
    return lists.reshape(c["b"] * c["t"], -1)


def _ref64(q, latent, weight, lists, dout, d_head=256):
    r, h, _ = q.shape
    q64 = q.double().requires_grad_()
    c64 = latent.double().requires_grad_()
    w64 = weight.double().requires_grad_()
    w = w64.view(h, 2 * d_head, -1)
    valid = lists >= 0
    idx = lists.clamp(min=0).long()
    qa = torch.einsum("rhd,hdc->rhc", q64, w[:, :d_head])
    total = q64.new_zeros(())
    for r0 in range(0, r, 64):                                   # chunked: [rows, K, 512] gathers
        sl = slice(r0, min(r, r0 + 64))
        cg = c64[idx[sl]]                                        # [n, K, 512]
        s = torch.einsum("rhc,rkc->rhk", qa[sl], cg) * d_head ** -0.5
        s = s.masked_fill(~valid[sl][:, None], float("-inf"))
        p = torch.softmax(s, -1)
        p = torch.where(valid[sl].any(-1)[:, None, None], p, torch.zeros_like(p))
        o = torch.einsum("rhk,rkc->rhc", p, cg)
        out = torch.einsum("rhc,hdc->rhd", o, w[:, d_head:])
        total = total + (out * dout[sl].double()).sum()
    total.backward()
    return q64.grad, c64.grad, w64.grad


def _rel(a, b):
    return float((a.double() - b).abs().max() / b.abs().max().clamp_min(1e-30))


def _run(c, lists, dout, fp8=False, rows=None, max_members=None, causal_sequence_length=None):
    b, t, h = c["b"], c["t"], c["h"]
    q = c["q"].reshape(b * t, h, 256)
    if rows is not None:
        q, lists = q[rows].contiguous(), lists[rows].contiguous()
    q = q.clone().requires_grad_()
    lat = c["latent"].reshape(b * t, 512).clone().requires_grad_()
    w = c["weight"].clone().requires_grad_()
    out = ab.glm_abs_attention(q, lat, w, lists, fp8=fp8, max_members=max_members, causal_sequence_length=causal_sequence_length)
    out.backward(dout)
    return out.detach(), q.grad, lat.grad, w.grad


@pytest.mark.parametrize("h,t,pads", [(64, 300, [(0, 0), (7, 3)]), (64, 2130, [(0, 0)]), (8, 400, [(0, 0), (0, 9)]),
                                      (32, 260, [(5, 0)])])
def test_gradients_vs_float64(h, t, pads):
    c = make(len(pads), t, h=h, seed=h + t, pads=pads)
    lists = _lists(c)
    rows = None
    if t > 1000:                                 # the long case: the last rows (full 2051-member lists) only
        rows = torch.arange(t - 96, t, device="cuda")
    g = torch.Generator().manual_seed(1)
    n = (rows.numel() if rows is not None else c["b"] * t)
    dout = torch.randn(n, h, 256, generator=g).to("cuda", torch.bfloat16)
    out, dq, dlat, dw = _run(c, lists, dout, rows=rows)
    q = c["q"].reshape(-1, h, 256)
    ls = lists
    if rows is not None:
        q, ls = q[rows], lists[rows]
    rq, rl, rw = _ref64(q, c["latent"].reshape(-1, 512), c["weight"], ls, dout)
    e = (_rel(dq, rq), _rel(dlat, rl), _rel(dw, rw))
    tally(BAT, f"grad_vs_fp64_h{h}_t{t}", dq.numel() + dlat.numel() + dw.numel(), int(max(e) > 2e-2))
    assert max(e) <= 2e-2, e
    # nothing flows to keys no query selected, nor to padded queries
    used = torch.zeros(c["b"] * t, dtype=torch.bool, device="cuda")
    used[ls[ls >= 0].long()] = True
    assert (dlat[~used] == 0).all()
    empty = (ls >= 0).sum(-1) == 0
    assert (dq[empty] == 0).all()


@pytest.mark.parametrize("fp8", [False, True])
def test_backward_repeat_bitwise(fp8):
    c = make(2, 700, seed=31, pads=[(0, 0), (11, 0)])
    lists = _lists(c)
    dout = torch.randn(1400, 64, 256, generator=torch.Generator().manual_seed(2)).to("cuda", torch.bfloat16)
    first = _run(c, lists, dout, fp8=fp8)
    n = 0
    for _ in range(3):
        again = _run(c, lists, dout, fp8=fp8)
        for a, b in zip(first, again):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16))
            n += a.numel()
    tally(BAT, f"backward_repeat_{'fp8' if fp8 else 'bf16'}", n, 0)


def test_fp8_backward_is_bf16_backward_on_dequantization():
    c = make(1, 500, seed=33)
    lists = _lists(c)
    dout = torch.randn(500, 64, 256, generator=torch.Generator().manual_seed(3)).to("cuda", torch.bfloat16)
    o8, dq8, dl8, dw8 = _run(c, lists, dout, fp8=True)
    deq = ab.dequantize_latent(ab.quantize_latent(c["latent"][0].contiguous()))
    ob, dqb, dlb, dwb = _run(c | {"latent": deq.view(1, -1, 512)}, lists, dout)
    for a, b in ((o8, ob), (dq8, dqb), (dl8, dlb), (dw8, dwb)):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    tally(BAT, "fp8_bwd_eq_bf16_bwd_on_dequant", o8.numel() + dq8.numel() + dl8.numel() + dw8.numel(), 0)


@pytest.mark.parametrize("fp8,heads,length", [(False, 8, 131), (True, 8, 131), (False, 16, 512), (False, 64, 131)])
def test_bounded_trainer_keeps_output_and_all_gradients(fp8, heads, length):
    c = make(2, length, h=heads, seed=91, pads=[(5, 0), (0, 3)])
    lists = _lists(c)
    rng = torch.Generator(device="cuda").manual_seed(162)
    dout = torch.randn(c["b"] * length, heads, 256, dtype=torch.bfloat16, device="cuda", generator=rng)
    full = _run(c, lists, dout, fp8=fp8)
    bounded = _run(c, lists, dout, fp8=fp8, max_members=c["t"])
    for old, new in zip(full, bounded, strict=True):
        assert torch.equal(old.contiguous().view(torch.uint8), new.contiguous().view(torch.uint8))


@pytest.mark.parametrize("batch,length,heads,fp8", [
    (1, 1024, 8, False), (1, 1536, 16, False), (2, 1025, 32, False),
    (1, 1025, 64, False), (2, 1025, 8, True), (1, 2113, 8, False),
])
def test_causal_chunks_keep_all_vjp_words(batch, length, heads, fp8):
    c = make(batch, length, h=heads, seed=209, pads=[(7, 3)] * batch)
    lists = _lists(c)
    gen = torch.Generator(device="cuda").manual_seed(177)
    dout = torch.randn(batch * length, heads, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
    baseline = _run(c, lists, dout, fp8=fp8, max_members=length)
    candidate = _run(c, lists, dout, fp8=fp8, max_members=length, causal_sequence_length=length)
    for original, changed in zip(baseline, candidate, strict=True):
        assert torch.equal(original.contiguous().view(torch.uint8), changed.contiguous().view(torch.uint8))
