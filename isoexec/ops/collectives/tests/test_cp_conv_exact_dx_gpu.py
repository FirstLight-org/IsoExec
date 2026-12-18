"""Contiguous CP conv tail on the trainer's sm90 conv: every row's input gradient equals CP=1's bitwise.

The conv is the trainer binding (``conv_sm90`` ``gdn_native_conv``: fused VJP kernels ``varlen_bwd`` /
``varlen_bwd2`` with token tiles chosen by the call's row count), so CP=1, a CP rank and the cut window run
different kernels and tiles. The claim holds because the per-element dx (SiLU-derivative dz of the rows that
read it, then ``w3*dz + w2*dz1 + w1*dz2 + w0*dz3``) is one expression in both kernels, and the cut rows are
recomputed over the outputs on both sides (``isoexec/ops/gdn/cp.py``, ``_CpConvExact``). Ranks are simulated on one
GPU through the in-process mailbox. Packs are CPR-aligned (every sequence padded to a multiple of
lcm(tp*cp, 64)) plus unaligned packs whose cuts land 1-2 rows into a sequence.
"""
from __future__ import annotations

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.collectives.cp_contiguous import ContiguousPlan, register_plan
from isoexec.ops.collectives.cp_transport import MailboxTransport, cp_region
from isoexec.ops.gdn.cp import exact_links, make_cp_conv

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires an SM90 GPU")

DEV, W = "cuda", 4
#: conv channels of one trainer rank: Qwen3.5-35B-A3B GDN at TP4 (2*4*128 + 8*128) and Qwen3.8-27B at TP2.
CHANNELS = (2048, 2 * 8 * 128 + 24 * 128)
PACKS = {
    "mixed": [1104, 5200, 344, 2560, 7000, 16],
    "one_long": [16384],
    "many_short": [24, 400, 72, 1032, 8, 600, 2048, 104, 512, 1296],
}


@pytest.fixture(autouse=True)
def _env():
    from isoexec.ops.gdn.conv_sm90 import integration as conv

    conv.install()
    yield


def _conv(x, w, cu):
    from isoexec.ops.gdn.conv_sm90.integration import gdn_native_conv

    return gdn_native_conv(x.contiguous(), w.squeeze(1), None, cu_seqlens=cu)


def _aligned(lens, cp, align=64):
    import math

    a = math.lcm(cp, align)
    out = [0]
    for n in lens:
        out.append(out[-1] + -(-n // a) * a)
    total = -(-out[-1] // (cp * align)) * (cp * align)
    if total != out[-1]:
        out.append(total)
    return out


def _unaligned(cp, local=96):
    """Cuts at 1, 2 and 3+ rows into a sequence (tails shorter than w-1 carry the true sequence start)."""
    total = local * cp
    cuts = sorted({local - 1, 2 * local - 2, *[r * local - 40 for r in range(1, cp)]} - {0})
    return [0, *[c for c in cuts if 0 < c < total], total]


def _run(cu, cp, x, w, dout, mode=None, sync_check=False):
    plans = [ContiguousPlan.build(cu, cp, r) for r in range(cp)]
    box, cus = {}, []
    for p in plans:
        local = torch.tensor(p.local_cu, dtype=torch.int32, device=DEV)
        register_plan(local, p)
        cus.append(local)
    rows = [slice(p.lo, p.lo + p.local) for p in plans]
    convs = []
    for r in range(cp):
        t = MailboxTransport(box, cp, r)
        convs.append(make_cp_conv(_conv, transport_factory=lambda t=t: t, cp=cp, rank=r, site="g.conv"))
    leaves = [x[rows[r]].detach().clone().requires_grad_(True) for r in range(cp)]
    wp = w.detach().clone().requires_grad_(True)
    if sync_check:  # the harness's own uploads above are done; from here on only the CP conv runs
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
    try:
        return _run_ranks(cp, convs, leaves, wp, cus, rows, dout, plans, mode)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def _run_ranks(cp, convs, leaves, wp, cus, rows, dout, plans, mode):
    if mode == "recompute":
        with torch.no_grad(), cp_region("record"):
            [convs[r](leaves[r], wp, cus[r]) for r in range(cp)]
        with cp_region("replay"):
            outs = [convs[r](leaves[r], wp, cus[r]) for r in reversed(range(cp))][::-1]
    else:
        outs = [convs[r](leaves[r], wp, cus[r]) for r in range(cp)]
    for r in reversed(range(cp)):
        torch.autograd.backward(outs[r], dout[rows[r]])
    exact = all(exact_links(p, W) for p in plans)
    return torch.cat([o.detach() for o in outs]), torch.cat([leaf.grad for leaf in leaves]), wp.grad, exact


def _inputs(T, C, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    r = lambda *s, sc=1.0: (sc * torch.randn(*s, generator=g, device=DEV)).to(torch.bfloat16)  # noqa: E731
    return r(T, C), r(C, 1, W, sc=0.4), r(T, C)


def _ref(cu, x, w, dout):
    xl = x.detach().clone().requires_grad_(True)
    wl = w.detach().clone().requires_grad_(True)
    y = _conv(xl, wl, torch.tensor(cu, dtype=torch.int32, device=DEV))
    y.backward(dout)
    return y.detach(), xl.grad, wl.grad


@pytest.mark.parametrize("C", CHANNELS)
@pytest.mark.parametrize("pack", sorted(PACKS) + ["unaligned"])
@pytest.mark.parametrize("cp", (2, 4, 8))
def test_conv_input_gradient_bitwise_vs_cp1(cp, pack, C):
    cu = _unaligned(cp) if pack == "unaligned" else _aligned(PACKS[pack], cp)
    x, w, dout = _inputs(cu[-1], C, seed=cp * 7 + len(cu))
    ref_y, ref_dx, ref_dw = _ref(cu, x, w, dout)
    y, dx, dw, exact = _run(cu, cp, x, w, dout)
    assert exact, "every cut of these packs has its tail and readers on the neighbouring ranks"
    assert bitwise_equal(y, ref_y), "forward rows differ from CP=1"
    bad = (dx != ref_dx).any(dim=1).nonzero().flatten()
    assert bad.numel() == 0, f"cp={cp} {pack}: dx rows differ from CP=1: {bad[:8].tolist()} (cuts {cu[:6]}...)"
    rel = ((dw.float() - ref_dw.float()).abs().max() / ref_dw.float().abs().max()).item()
    assert rel < 2e-2, f"dw (a token sum, not bitwise across splits) off by {rel}"
    y2, dx2, dw2, _ = _run(cu, cp, x, w, dout)
    y3, dx3, dw3, _ = _run(cu, cp, x, w, dout, mode="recompute")
    assert all(bitwise_equal(a, b) for a, b in ((y2, y), (dx2, dx), (dw2, dw), (y3, y), (dx3, dx), (dw3, dw)))


def test_conv_hand_off_steady_state_has_no_host_sync():
    """After a warm-up microbatch, a new microbatch (fresh plans: no per-plan device tensor of
    the warm-up is reused) runs every rank's conv forward and exact backward -- including the window across each
    cut -- under ``torch.cuda.set_sync_debug_mode("error")``, with the same bits as without it."""
    cp = 2
    cu = _aligned(PACKS["mixed"], cp)
    x, w, dout = _inputs(cu[-1], CHANNELS[0], seed=3)
    y0, dx0, dw0, exact = _run(cu, cp, x, w, dout)  # warm-up
    assert exact
    y, dx, dw, _ = _run(cu, cp, x, w, dout, sync_check=True)
    assert bitwise_equal(y, y0) and bitwise_equal(dx, dx0) and bitwise_equal(dw, dw0)
