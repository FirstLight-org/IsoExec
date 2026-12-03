"""Trainer form of the low-bit MegaMoE (``lowbit_training.moe_train_lowbit``, EP = 1; EP = W in
``_lowbit_training_ep_child.py``):

* the forward is the rollout's: router_sm100's selection (``route``'s table under the same weight rule) and
  ``mega_lowbit.experts``, bit for bit, also under autograd;
* the backward against a float64 autograd reference of the straight-through program (values at the forward's points:
  the decoded ``q_fi(x)`` for FC1, the forward's BF16 expert outputs for the weight gradient; derivatives of the
  exact SwiGLU / FC1 / FC2 on the decoded masters, native's weight rule; weight gradients on the pre-quantization
  BF16 x and the unweighted pre-quantization h);
* bitwise repeatable; ``fi_decode`` == ``lowbit_reference.q_fi``'s values."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from isoexec.core.arch import live_device_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100",
                                reason="needs a leased SM100 GPU")

from isoexec.ops.moe.deepseek_v41_sm100 import lowbit_reference as LR  # noqa: E402
from isoexec.ops.moe.deepseek_v41_sm100 import lowbit_training as LT  # noqa: E402
from isoexec.ops.moe.deepseek_v41_sm100 import mega_lowbit as ml  # noqa: E402
from isoexec.ops.moe.deepseek_v41_sm100.tests import _lowbit_case as C  # noqa: E402

DEV = "cuda"
E, K, H, I, SCALE, L = 256, 6, 1024, 512, 1.5, C.LIMIT
KW = dict(top_k=K, routed_scale=SCALE, limit=L)


def _bits(t):
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


@pytest.fixture(scope="module")
def case():
    ck = C.ckpt(E, H, I, 5, device=DEV)
    p = C.pack(ck)
    gu, dn = C.decoded_masters(ck)
    ws = ml.Workspace.prepare(None, torch.device(DEV, torch.cuda.current_device()), E, K, H, I, rows_per_rank=512)
    g = torch.Generator(device=DEV).manual_seed(9)
    rw = (torch.randn(E, H, generator=g, device=DEV) * 0.05).bfloat16()
    rb = torch.randn(E, generator=g, device=DEV) * 0.01
    return p, ws, gu, dn, rw, rb, C.codes(ck)


def _train(case, x, dy, T=None, masters=None):
    p, ws, gu, dn, rw, rb, codes = case
    gu, dn = (gu, dn) if masters is None else masters
    leaves = [t.detach().clone().requires_grad_(True) for t in (x, rw, gu, dn)]
    y = LT.moe_train_lowbit(leaves[0], leaves[1], rb, leaves[2], leaves[3], p, ws, codes=codes, **KW)
    y.backward(dy)
    return (y.detach(), *(t.grad for t in leaves))


def _reference(case, x, dy, ids, ye):
    """float64 gradients of the straight-through program."""
    _, _, gu, dn, rw, rb, _ = case
    x64, rw64, gu64, dn64 = (t.detach().double().requires_grad_(True) for t in (x, rw, gu, dn))
    xq = LT.fi_decode(x).double()
    s = F.softplus(F.linear(x64, rw64)).sqrt().gather(-1, ids.long())
    wts = s * (SCALE / s.sum(-1, keepdim=True))                          # native's rule (sum > 0 here)

    def expert(e, t=None, y_fwd=None):
        z, zq = (x64, xq) if t is None else (x64[t], xq[t])
        proj = F.linear(z, gu64[e])                                      # q_fi straight through: the value at the
        proj = proj + (F.linear(zq, gu64[e]) - proj).detach()            # decoded q_fi(x), dW13 on the BF16 x
        h = F.silu(proj[:, :I].clamp_max(L)) * proj[:, I:].clamp(-L, L)  # unweighted, pre-quantization
        y = F.linear(h, dn64[e])
        return y if y_fwd is None else y + (y_fwd.double() - y).detach()
    out = expert(E)
    for e in ids.unique().tolist():
        t, j = torch.where(ids == e)
        out = out.index_add(0, t, wts[t, j, None] * expert(e, t, ye[j, t]))
    (out * dy.double()).sum().backward()
    return x64.grad, rw64.grad, gu64.grad, dn64.grad


def test_fi_decode_is_the_reference_quantizer():
    x = C.rows(300, H, 3, device=DEV, scale=2.0)
    x[5, :32] = 0
    codes, e = LR.q_fi(x.cpu())
    want = codes.to(torch.float32) * torch.exp2(e.to(torch.float32) - 127).repeat_interleave(32, 1)
    assert torch.equal(_bits(LT.fi_decode(x).cpu()), _bits(want.to(torch.bfloat16)))


@pytest.mark.parametrize("T", [1, 77, 300])
def test_forward_bits_and_backward_vs_float64_ste(case, T):
    p, ws, gu, dn, rw, rb, _ = case
    g = torch.Generator(device=DEV).manual_seed(T)
    x = (torch.randn(T, H, generator=g, device=DEV) * 2).bfloat16()
    dy = torch.randn(T, H, generator=g, device=DEV).bfloat16()
    from isoexec.ops.moe.router_sm100 import ops as router
    with torch.no_grad():
        ids, w = router.route(x, rw, routing=LT.ROUTING, top_k=K, expert_bias=rb, routed_scale=SCALE, num_shared=1,
                              renorm=LT.RENORM)
        want = ml.experts(ws, x, ids, w, p, limit=L).clone()
        _, ye = LT.experts_with_outputs(ws, x, ids, w, p, limit=L)
    y, dx, drw, dgu, ddn = _train(case, x, dy)
    assert torch.equal(_bits(y), _bits(want))                            # the rollout's bits, under autograd
    rx, rrw, rgu, rdn = _reference(case, x, dy, ids[:, :K], ye)
    used = ids.unique().long().tolist()
    errs = dict(x=rel(dx, rx), router=rel(drw, rrw), gate_up=rel(dgu[used], rgu[used]),
                down=rel(ddn[used], rdn[used]))
    unused = [e for e in range(E + 1) if e not in used]
    assert not dgu[unused].any() and not ddn[unused].any()
    assert max(errs.values()) < 3e-2, errs
    again = _train(case, x, dy)
    assert all(torch.equal(_bits(a), _bits(b)) for a, b in zip(again[1:], (dx, drw, dgu, ddn)))
    print(f"\nlow-bit MoE T={T} backward vs float64 STE: " + ", ".join(f"{k} {v:.2e}" for k, v in errs.items())
          + "; forward == rollout bits; repeat bitwise")


def test_chunked_forward_and_empty_batch(case):
    """Rows beyond one workspace chunk (copies of each chunk's expert outputs); T = 0 defined."""
    p, ws, gu, dn, rw, rb, _ = case
    T = ws.cap + 100
    g = torch.Generator(device=DEV).manual_seed(1)
    x = (torch.randn(T, H, generator=g, device=DEV) * 2).bfloat16()
    dy = torch.randn(T, H, generator=g, device=DEV).bfloat16()
    y, dx, drw, dgu, ddn = _train(case, x, dy)
    lo = _train(case, x[:200], dy[:200])
    assert torch.equal(_bits(y[:200]), _bits(lo[0]))
    assert torch.isfinite(dx).all() and torch.isfinite(dgu).all()
    z = _train(case, x[:0], dy[:0])
    assert z[1].shape == (0, H) and not z[2].any() and not z[3].any()


def test_backward_decodes_the_codes_not_the_masters(case):
    """The straight-through weight is the decode of the codes the forward ran: masters an optimizer moved away from
    them (the requantization comes at the next sync) change no gradient bit; the decode is the exact one."""
    p, ws, gu, dn, rw, rb, codes = case
    g = torch.Generator(device=DEV).manual_seed(4)
    x = (torch.randn(77, H, generator=g, device=DEV) * 2).bfloat16()
    dy = torch.randn(77, H, generator=g, device=DEV).bfloat16()
    want = _train(case, x, dy)
    moved = _train(case, x, dy, masters=(gu * 1.5 + 0.25, dn - 0.5))
    assert all(torch.equal(_bits(a), _bits(b)) for a, b in zip(moved, want))
    dgu, ddn = LT.decoded_experts(codes)
    assert torch.equal(_bits(dgu), _bits(gu)) and torch.equal(_bits(ddn), _bits(dn))
