"""Engine path == trainer path on the same rows, at the GDN layer's own granularity and at the 27B's TP layouts.

Engine: the vLLM-facing state machine (``engine_state.HeteroGDN`` / ``HopperGDN``: conv with carried windows, the
record pool, prefill then decode steps) on a TP2 rank's heads. Trainer: the packed conv and the trainer core with
gradients enabled (the autograd forward) on each TP4 rank's heads. Every row must agree bit for bit; the
trainer's backward then runs on the same graph.

Every test runs once per execution the live device's side binds (``_gate.EXECUTIONS``: on Hopper the side's own
pool and trainer core -- the Hopper execution -- and the portable one Blackwell runs), and the engine of each
execution is also held to the trainer of the other.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from isoexec.ops.gdn.hetero_gdn import corpus
from isoexec.ops.gdn.hetero_gdn.tests._gate import EITHER, EXECUTIONS, build_pool, trainer_core

pytestmark = EITHER

DEV = "cuda"
BF = torch.bfloat16
D, W = 128, 4
CAP = 64


@pytest.fixture(autouse=True)
def _flags(monkeypatch):
    for k, v in {"ISOEXEC_GDN_KERNEL": "cpr", "ISOEXEC_GDN_NATIVE_KERNELS": "1", "ISOEXEC_GDN_NATIVE_STATE": "0",
                 "ISOEXEC_GDN_CPR_SLEEP": "0", "ISOEXEC_GDN_CPR_APC": "0"}.items():
        monkeypatch.setenv(k, v)
    from isoexec.ops.gdn.hetero_gdn import conv_integration

    conv_integration.install()
    yield
    conv_integration.uninstall()


@pytest.fixture(params=EXECUTIONS)
def execution(request):
    return request.param


def _layer(hk, hv, lens, seed):
    """Pre-conv q|k|v rows, gates and parameters of one rank holding ``hk`` key and ``hv`` value heads."""
    T, dqkv = sum(lens), (2 * hk + hv) * D
    bits = lambda s, shape, scale=1.0: corpus.to_bf16(corpus.bf16_bits(corpus.normalish(s, shape) * scale), DEV)  # noqa: E731
    return dict(x=bits(seed, (T, dqkv), 1.3), a=bits(seed + 1, (T, hv), 2.0), b=bits(seed + 2, (T, hv), 2.0),
                cw=bits(seed + 3, (dqkv, W), 0.4),
                A_log=corpus.to_bf16(corpus.bf16_bits(corpus.uniform(seed + 4, (hv,)) * 4.0 - 3.0), DEV),
                dt=bits(seed + 5, (hv,), 0.5), hk=hk, hv=hv, lens=list(lens))


def _shard(L, parts, t):
    """Rank ``t`` of ``parts`` equal head shards of layer ``L`` (the columns a TP rank holds)."""
    hk, hv = L["hk"] // parts, L["hv"] // parts
    kd, KD = hk * D, L["hk"] * D
    cols = torch.cat([torch.arange(t * kd, (t + 1) * kd), KD + torch.arange(t * kd, (t + 1) * kd),
                      2 * KD + torch.arange(t * hv * D, (t + 1) * hv * D)]).to(DEV)
    heads = slice(t * hv, (t + 1) * hv)
    return dict(x=L["x"][:, cols].contiguous(), a=L["a"][:, heads].contiguous(), b=L["b"][:, heads].contiguous(),
                cw=L["cw"][cols].contiguous(), A_log=L["A_log"][heads].contiguous(), dt=L["dt"][heads].contiguous(),
                hk=hk, hv=hv, lens=L["lens"]), heads


def _engine(L, tail, execution):
    """Prefill all but the last ``tail`` tokens of every sequence, then one decode step a token."""
    pool = build_pool(execution, max_num_seqs=CAP, chunk_size=64, conv_weight=L["cw"], conv_bias=None,
                      A_log=L["A_log"], dt_bias=L["dt"], num_k_heads=L["hk"], head_k_dim=D, num_v_heads=L["hv"],
                      head_v_dim=D, activation="silu", dtype=BF, device=DEV)
    lens, n = L["lens"], len(L["lens"])
    start = [0, *np.cumsum(lens).tolist()]
    live = list(range(3, 3 + n))
    pre = [max(x - tail, 0) for x in lens]
    out = torch.empty(sum(lens), L["hv"], D, device=DEV, dtype=BF)
    act = [s for s in range(n) if pre[s] > 0]
    if act:
        idx = torch.cat([torch.arange(start[s], start[s] + pre[s], device=DEV) for s in act])
        qsl = [0, *np.cumsum([pre[s] for s in act]).tolist()]
        slots = [live[s] for s in act]
        out[idx] = pool.prefill(torch.tensor(slots, device=DEV, dtype=torch.int32), slots, L["x"][idx].contiguous(),
                                L["a"][idx].contiguous(), L["b"][idx].contiguous(), qsl)
    fresh = [s for s in range(n) if pre[s] == 0]
    if fresh:   # a request with no prefill tokens left still claims its slot through a one-token prefill
        idx = torch.tensor([start[s] for s in fresh], device=DEV)
        slots = [live[s] for s in fresh]
        out[idx] = pool.prefill(torch.tensor(slots, device=DEV, dtype=torch.int32), slots, L["x"][idx].contiguous(),
                                L["a"][idx].contiguous(), L["b"][idx].contiguous(), list(range(len(fresh) + 1)))
        for s in fresh:
            pre[s] = 1
    pos = list(pre)
    while any(pos[s] < lens[s] for s in range(n)):
        act = [s for s in range(n) if pos[s] < lens[s]]
        idx = torch.tensor([start[s] + pos[s] for s in act], device=DEV)
        slots = torch.tensor([live[s] for s in act], device=DEV, dtype=torch.int32)
        out[idx] = pool.decode(slots, L["x"][idx].contiguous(), L["a"][idx].contiguous(), L["b"][idx].contiguous())
        for s in act:
            pos[s] += 1
    return out


def _trainer(L, execution, *, grad=True):
    from isoexec.ops.gdn.hetero_gdn import conv_integration

    hk, hv = L["hk"], L["hv"]
    kd = hk * D
    cu = torch.tensor([0, *np.cumsum(L["lens"]).tolist()], device=DEV, dtype=torch.int32)
    x = L["x"].clone().requires_grad_(grad)
    with torch.set_grad_enabled(grad):
        y = conv_integration.gdn_native_conv(x, L["cw"], None, cu_seqlens=cu)
        q = y[:, :kd].unflatten(-1, (hk, D))
        k = y[:, kd:2 * kd].unflatten(-1, (hk, D))
        v = y[:, 2 * kd:].unflatten(-1, (hv, D))
        o = trainer_core(execution)(q, k, v, L["a"], L["b"], L["A_log"], L["dt"], cu, cu_seqlens_cpu=cu.cpu())
    return o, x


def _biteq(a, b):
    return a.shape == b.shape and bool(torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)))


@pytest.mark.parametrize("tail", [1, 9, 70])
def test_engine_tp2_rank_equals_trainer_tp4_ranks(tail, execution):
    """27B: the engine runs TP2 (8 key / 24 value heads a rank), the trainer TP4 (4 / 12)."""
    L = _layer(8, 24, [1, 63, 64, 65, 130, 17, 200], seed=4100 + tail)
    eng = _engine(L, tail, execution)
    for other in EXECUTIONS:      # the engine's rows do not depend on which execution's records it keeps
        if other != execution:
            assert _biteq(_engine(L, tail, other), eng), f"{other} pool rows != {execution} pool rows (tail {tail})"
    for t in range(2):
        shard, heads = _shard(L, 2, t)
        tr, x = _trainer(shard, execution)
        assert tr.requires_grad, "the trainer path under test is the autograd forward"
        assert _biteq(tr.detach(), eng[:, heads]), f"TP4 rank {t} of TP2 rank: trainer rows != engine rows (tail {tail})"
        tr.float().square().sum().backward()
        assert x.grad is not None and bool(torch.isfinite(x.grad.float()).all()) and float(x.grad.float().abs().max()) > 0
        for other in EXECUTIONS:
            assert _biteq(_trainer(shard, other, grad=False)[0], eng[:, heads]), f"{other} no-grad forward != engine rows"
            assert _biteq(_trainer(shard, other)[0].detach(), eng[:, heads]), f"{other} autograd forward != engine rows"


@pytest.mark.parametrize("hk,hv", [(2, 6), (16, 48)])
def test_engine_equals_trainer_at_the_other_rank_widths(hk, hv, execution):
    L = _layer(hk, hv, [5, 64, 129, 70], seed=4200 + hk)
    eng = _engine(L, 6, execution)
    tr, _ = _trainer(L, execution)
    assert _biteq(tr.detach(), eng)


def test_the_engine_prefill_alone_equals_the_trainer_forward(execution):
    L = _layer(4, 12, [200, 1, 64, 77], seed=4300)
    assert _biteq(_engine(L, 0, execution), _trainer(L, execution)[0].detach())


def test_the_engine_refuses_a_conv_that_is_not_the_class_s(execution):
    """Without the class's install the conv attribute is the vendored Triton conv: the pool must not serve it."""
    from isoexec.ops.gdn.hetero_gdn import conv_integration

    L = _layer(2, 6, [70, 5], seed=4400)
    want = _engine(L, 2, execution)
    conv_integration.uninstall()
    try:
        with pytest.raises(RuntimeError, match="not the class's"):
            _engine(L, 2, execution)
    finally:
        conv_integration.install()
    assert _biteq(_engine(L, 2, execution), want)


def test_the_live_side_s_seam_binds_its_own_pool_and_trainer_core():
    """What ``ISOEXEC_OP_CLASS`` resolves on this device is the first execution of ``_gate.EXECUTIONS``."""
    import importlib

    from isoexec.ops.gdn.hetero_gdn import _extension, engine_state

    side = {"sm90": "gdn_sm90_100", "sm100": "gdn_sm100_90"}[_extension.live_arch()]
    pkg = importlib.import_module(f"isoexec.ops.gdn.{side}")
    L = _layer(2, 6, [70, 5], seed=4500)
    pool = pkg.build_state_pool(max_num_seqs=CAP, chunk_size=64, conv_weight=L["cw"], conv_bias=None, A_log=L["A_log"],
                                dt_bias=L["dt"], num_k_heads=2, head_k_dim=D, num_v_heads=6, head_v_dim=D,
                                activation="silu", dtype=BF, device=DEV)
    want = {"hopper": engine_state.HopperGDN, "tcgen05": engine_state.HopperGDN, "portable": engine_state.HeteroGDN}[EXECUTIONS[0]]
    assert type(pool) is want
    cu = torch.tensor([0, 70, 75], device=DEV, dtype=torch.int32)
    q = corpus.to_bf16(corpus.bf16_bits(corpus.normalish(4501, (75, 2, D))), DEV)
    v = corpus.to_bf16(corpus.bf16_bits(corpus.normalish(4502, (75, 6, D))), DEV)
    g = corpus.to_bf16(corpus.bf16_bits(corpus.normalish(4503, (75, 6))), DEV)
    got = pkg.gdn_core(q, q, v, g, g, L["A_log"], L["dt"], cu)
    assert _biteq(got, trainer_core(EXECUTIONS[0])(q, q, v, g, g, L["A_log"], L["dt"], cu))
