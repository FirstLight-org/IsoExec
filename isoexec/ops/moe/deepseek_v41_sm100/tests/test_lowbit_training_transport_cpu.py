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
    kw = dict(top_k=6, routed_scale=1.5, limit=10.0, emap=emap, comm=NS(rank=1, size=W))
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
        LT.moe_train_lowbit(x, None, None, gu, dn, packed, fo, top_k=6, routed_scale=1.5, limit=10.0)
    assert len(seen) == 1
