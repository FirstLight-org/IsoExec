"""The low-bit MoE trainer's EP entry takes either transport (CPU): ``ep_moe_train_lowbit`` accepts the group's
``ep_lowbit.FixedOrder`` as well as the MegaMoE workspace, refuses a transport of another group, expert map or top-k
before any collective, and keeps EP = 1 (``moe_train_lowbit``) on the MegaMoE workspace. The bits of both transports
under autograd are GPU-gated (``_lowbit_training_xhost_child.py``)."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
import torch

from isoexec.ops.moe import ep_fixed_order as epf
from isoexec.ops.moe.deepseek_v41_sm100 import ep_lowbit
from isoexec.ops.moe.deepseek_v41_sm100 import lowbit_training as LT
from isoexec.ops.moe.deepseek_v41_sm100 import mega_lowbit as ml

E, H, I, W = 8, 64, 32, 2


def _operands(rows=3):
    x = torch.zeros(rows, H, dtype=torch.bfloat16)
    gu = torch.zeros(E // W + 1, 2 * I, H, dtype=torch.bfloat16)
    dn = torch.zeros(E // W + 1, H, I, dtype=torch.bfloat16)
    return x, gu, dn


def _codes(experts=E // W + 1):
    fp4 = lambda n, k: (torch.zeros(n, k // 2, dtype=torch.int8), torch.zeros(n, k // 32, dtype=torch.uint8))  # noqa
    return [(fp4(I, H), fp4(I, H), fp4(H, I))] * experts


def _fixed_order(rank=1, emap=None, top_k=6):
    ws = NS(E=E // W, hidden=H)
    return ep_lowbit.FixedOrder(NS(rank=rank, size=W), emap or epf.ExpertMap.contiguous(E, W), top_k, ws, ws)


def test_ep_entry_takes_the_fixed_order_transport(monkeypatch):
    seen = []
    monkeypatch.setattr(LT._LowbitEPTrain, "apply", lambda *a: seen.append(a[-1]) or "y")
    x, gu, dn = _operands()
    packed = ml.Packed(None, None, None, None)
    emap = epf.ExpertMap.contiguous(E, W)
    fo = _fixed_order(emap=emap)
    kw = dict(top_k=6, routed_scale=1.5, limit=10.0, emap=emap, comm=NS(rank=1, size=W), codes=_codes())
    assert LT.ep_moe_train_lowbit(x, None, None, gu, dn, packed, fo, **kw) == "y"
    assert seen[0][1] is fo                                        # the forward's transport is the one passed
    with pytest.raises(ValueError, match="same EP group"):
        LT.ep_moe_train_lowbit(x, None, None, gu, dn, packed, fo, **dict(kw, comm=NS(rank=0, size=W)))
    with pytest.raises(ValueError, match="another expert map or top-k"):
        LT.ep_moe_train_lowbit(x, None, None, gu, dn, packed, _fixed_order(top_k=4), **kw)
    other = epf.ExpertMap([1, 1, 1, 1, 0, 0, 0, 0, -1], W)
    with pytest.raises(ValueError, match="another expert map"):
        LT.ep_moe_train_lowbit(x, None, None, gu, dn, packed, _fixed_order(emap=other), **kw)
    with pytest.raises(TypeError, match="FixedOrder"):
        LT.ep_moe_train_lowbit(x, None, None, gu, dn, packed, object(), **kw)
    with pytest.raises(TypeError, match="Workspace"):                # EP = 1 stays on the MegaMoE workspace
        LT.moe_train_lowbit(x, None, None, gu, dn, packed, fo, top_k=6, routed_scale=1.5, limit=10.0,
                            codes=_codes())
    with pytest.raises(ValueError, match="codes"):                 # one entry per master expert
        LT.ep_moe_train_lowbit(x, None, None, gu, dn, packed, fo, **dict(kw, codes=_codes(2)))
    assert len(seen) == 1


def test_replicated_transport_needs_its_home_slices(monkeypatch):
    """The replicated-input transport takes every row of the call (1..REPLICATED_ROWS) with the home slices over the EP
    group, and hands the forward both."""
    seen = []
    monkeypatch.setattr(LT._LowbitEPTrain, "apply", lambda *a: seen.append(a[-1]) or "y")
    x, gu, dn = _operands(rows=5)
    emap = epf.ExpertMap.contiguous(E, W)
    rep = ml.ReplicatedWorkspace.__new__(ml.ReplicatedWorkspace)
    rep.world, rep.rank = W, 1
    kw = dict(top_k=6, routed_scale=1.5, limit=10.0, emap=emap, comm=NS(rank=1, size=W), codes=_codes())
    homes = ([(0, 2), (2, 5)], 1, None)
    packed = ml.Packed(None, None, None, None)
    assert LT.ep_moe_train_lowbit(x, None, None, gu, dn, packed, rep, homes=homes, **kw) == "y"
    assert seen[0][1] is rep and seen[0][-2] == homes and seen[0][-1] is None
    with pytest.raises(ValueError, match="home slices"):
        LT.ep_moe_train_lowbit(x, None, None, gu, dn, packed, rep, **kw)
    with pytest.raises(ValueError, match="home slices"):
        LT.ep_moe_train_lowbit(x, None, None, gu, dn, packed, rep, homes=([(0, 2), (2, 4)], 1, None), **kw)
    big = torch.zeros(ml.REPLICATED_ROWS + 1, H, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="serves"):
        LT.ep_moe_train_lowbit(big, None, None, gu, dn, packed, rep, homes=([(0, 64), (64, 129)], 1, None), **kw)


def test_decode_is_the_exact_checkpoint_decode():
    """``decoded_experts`` (the backward's straight-through weight) == the gates' exact decode of the same bytes."""
    from isoexec.ops.moe.deepseek_v41_sm100.tests import _lowbit_case as C
    ck = C.ckpt(4, 128, 64, 3, device="cpu")
    gu, dn = LT.decoded_experts(C.codes(ck))
    want_gu, want_dn = C.decoded_masters(ck)
    assert torch.equal(gu.view(torch.int16), want_gu.view(torch.int16))
    assert torch.equal(dn.view(torch.int16), want_dn.view(torch.int16))


def test_batched_decode_has_every_projections_bits():
    """``decoded_experts`` decodes the routed experts in batches (``DECODE_EXPERTS``), crossing batch edges and the
    shared expert's E4M3 at the end: the same bits as ``decode`` per projection, every scale byte included."""
    g = torch.Generator().manual_seed(7)
    I, H, G = 64, 96, 11
    fp4 = lambda n, k: (torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8),
                        torch.randint(0, 256, (n, k // 32), generator=g, dtype=torch.uint8))
    fp8 = lambda n, k: (torch.randint(0, 256, (n, k), generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn),
                        torch.randint(100, 150, (n // 32, k // 32), generator=g, dtype=torch.uint8))
    codes = [(fp4(I, H), fp4(I, H), fp4(H, I)) for _ in range(G - 1)] + [(fp8(I, H), fp8(I, H), fp8(H, I))]
    gu, dn = LT.decoded_experts(codes)
    for e, ((w1, s1), (w3, s3), (w2, s2)) in enumerate(codes):
        assert torch.equal(gu[e, :I].view(torch.int16), LT.decode(w1, s1).view(torch.int16))
        assert torch.equal(gu[e, I:].view(torch.int16), LT.decode(w3, s3).view(torch.int16))
        assert torch.equal(dn[e].view(torch.int16), LT.decode(w2, s2).view(torch.int16))


def test_decode_has_decodes_bits_for_every_code_and_scale_byte():
    """Every E2M1 code byte times every UE8M0 scale byte (subnormal, overflowing and NaN scales included) through the
    batched BF16 decode: the bits of ``decode``'s FP32 product rounded once."""
    I, H = 256, 512
    rows = lambda n, k: torch.arange(256, dtype=torch.uint8).repeat(n * (k // 2) // 256).view(n, k // 2)
    scales = lambda n, k: torch.arange(n, dtype=torch.int64).remainder(256).to(torch.uint8)[:, None].expand(n, k // 32)
    expert = lambda: ((rows(I, H), scales(I, H).contiguous()), (rows(I, H).flip(0), scales(I, H).flip(0).contiguous()),
                      (rows(H, I), scales(H, I).contiguous()))
    codes = [expert(), expert()]
    gu, dn = LT.decoded_experts(codes)
    for e, ((w1, s1), (w3, s3), (w2, s2)) in enumerate(codes):
        assert torch.equal(gu[e, :I].view(torch.int16), LT.decode(w1, s1).view(torch.int16))
        assert torch.equal(gu[e, I:].view(torch.int16), LT.decode(w3, s3).view(torch.int16))
        assert torch.equal(dn[e].view(torch.int16), LT.decode(w2, s2).view(torch.int16))


def test_derived_operands_decode_to_the_held_codes_decode():
    """Routed experts the trainer derives on use (``derive.Derived`` in ``codes``): ``decoded_experts`` gives the bits of
    the held codes' decode, under the release rule (the master itself) and under native's (after a requantization);
    the shared expert's held FP8 codes alongside. ``_save`` / ``_saved`` keep the derived operands and the held tensors
    in their places."""
    from isoexec.ops.quant.deepseek_v41_native import requant
    from isoexec.ops.quant.deepseek_v41_native.derive import Derived
    g = torch.Generator().manual_seed(8)
    I, H, G = 64, 96, 5

    def fp4(n, k):
        return (torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8).view(torch.int8),
                torch.randint(110, 135, (n, k // 32), generator=g, dtype=torch.uint8).view(torch.float8_e8m0fnu))

    fp8 = lambda n, k: (torch.randint(0, 120, (n, k), generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn),  # noqa
                        torch.randint(110, 135, (n // 32, k // 32), generator=g, dtype=torch.uint8))
    held = [(fp4(I, H), fp4(I, H), fp4(H, I)) for _ in range(G - 1)] + [(fp8(I, H), fp8(I, H), fp8(H, I))]
    derived, want = [], []
    for e, expert in enumerate(held[:-1]):
        ops, pairs = [], []
        for j, (w, s) in enumerate(expert):
            master = LT.decode(w, s)
            native = (e + j) % 2 == 1
            if native:                              # a requantized master: the codes are native's export
                master = (master.float() * 1.03).bfloat16()
                w, s = requant.requant_fp4_1x32(master)
            ops.append(Derived.of("fp4", master, s, native))
            pairs.append((w, s))
        derived.append(tuple(ops))
        want.append(tuple(pairs))
    derived.append(held[-1])
    want.append(held[-1])
    gu, dn = LT.decoded_experts(derived)
    ref_gu, ref_dn = LT.decoded_experts(want)
    assert torch.equal(gu.view(torch.int16), ref_gu.view(torch.int16))
    assert torch.equal(dn.view(torch.int16), ref_dn.view(torch.int16))
    ctx = NS(save_for_backward=lambda *t: setattr(ctx, "saved_tensors", t))
    x, w_, b_ = torch.zeros(2, H), torch.zeros(3, H), torch.zeros(3)
    LT._save(ctx, x, w_, b_, gu, dn, derived)
    assert len(ctx.saved_tensors) == 3 + 6                 # rows, router, bias and the shared expert's held bytes
    _, _, _, back = LT._saved(ctx)
    assert all(a is b for e, f in zip(back[:-1], derived[:-1]) for a, b in zip(e, f))
    assert all(a is b for p, q in zip(back[-1], derived[-1]) for a, b in zip(p, q))
