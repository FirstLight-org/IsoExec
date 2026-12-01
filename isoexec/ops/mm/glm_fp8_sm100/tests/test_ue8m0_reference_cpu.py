"""CPU gate of the tensor-core-free reference of the reducer ``mxchain32.e4m3_e4m3.ue8m0`` (``reference_ue8m0``),
of the deployment declaration and of the uneven expert placement: the reference's vectorised step against a rational
statement of the same arithmetic, its E4M3 rounding against torch's cast, and the policy's schedules for d_max 1/4/8."""
from fractions import Fraction
import math
import struct

import pytest
import torch

from isoexec.ops.mm.glm_fp8_sm100 import deployment as dep
from isoexec.ops.mm.glm_fp8_sm100 import reference_ue8m0 as ref


def _value(code):
    exponent, mantissa = (code >> 3) & 15, code & 7
    v = Fraction(mantissa, 512) if exponent == 0 else Fraction(8 + mantissa) * Fraction(2) ** (exponent - 10)
    return -v if code & 128 else v


def _floor_log2(q):
    e = math.floor(math.log2(q))
    while Fraction(2) ** e > q:
        e -= 1
    while Fraction(2) ** (e + 1) <= q:
        e += 1
    return e


def _rz32(s):
    if s == 0:
        return 0.0
    e = _floor_log2(abs(s))
    m = int(abs(s) / Fraction(2) ** (e - 23))
    return float(m * Fraction(2) ** (e - 23)) * (1 if s > 0 else -1)


def _step(d, a, b, se):
    """``reference_ue8m0.tc05_step``'s arithmetic for one output element, in rationals."""
    d = Fraction(d)
    products, top = [], None
    for ca, cb in zip(a, b):
        va, vb = _value(ca), _value(cb)
        p = va * vb * Fraction(2) ** se
        products.append(p)
        if p != 0:
            pe = max(_floor_log2(abs(va)), -6) + max(_floor_log2(abs(vb)), -6) + se
            top = pe if top is None else max(top, pe)
    if d != 0:
        top = _floor_log2(abs(d)) if top is None else max(top, _floor_log2(abs(d)))
    lsb = Fraction(2) ** ((0 if top is None else top) - 25)
    trunc = lambda v: (int(abs(v) / lsb) * lsb) * (1 if v >= 0 else -1)
    return _rz32(trunc(d) + sum(trunc(p) for p in products))


def test_e4m3_table_and_rounding_match_torch_cast():
    codes = torch.arange(256, dtype=torch.uint8)
    codes = codes[(codes & 0x7f) != 0x7f]
    values = ref.e4m3_values(codes)
    assert values.abs().max() == 448 and torch.equal(values.float(), codes.view(torch.float8_e4m3fn).float())
    g = torch.Generator().manual_seed(1)
    q = torch.cat([torch.randn(20000, generator=g) * 100, torch.randn(20000, generator=g) * 0.01, values.float(),
                   (values[:-1].float() + values[1:].float()) / 2, torch.tensor([448.0, -448.0, 0.0, 1e-9, 447.99])])
    q = q.clamp(-448, 448)
    assert torch.equal(ref.rn_e4m3(q.double()), q.to(torch.float8_e4m3fn).view(torch.uint8))


def test_step_matches_rational_statement():
    g = torch.Generator().manual_seed(2)
    a = torch.randint(0, 256, (6, 32), generator=g, dtype=torch.uint8)
    b = torch.randint(0, 256, (5, 32), generator=g, dtype=torch.uint8)
    a[(a & 0x7f) == 0x7f] = 0
    b[(b & 0x7f) == 0x7f] = 0
    a[0] = 0                                                   # an all-zero row: E comes from D alone
    a[1, 4:] = 0
    se = torch.randint(-30, 4, (6, 5), generator=g)
    d = torch.zeros(6, 5, dtype=torch.float64)
    for _ in range(3):                                         # a short chain, D carried
        new = ref.tc05_step(d, a, b, se)
        for i in range(6):
            for j in range(5):
                want = _step(d[i, j].item(), a[i].tolist(), b[j].tolist(), int(se[i, j]))
                assert struct.pack("<f", new[i, j].item()) == struct.pack("<f", want), (i, j)
        d = new


def test_quantizers_are_power_of_two_and_saturating():
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(4, 512, generator=g) * torch.tensor([1e-6, 1.0, 37.0, 3e4])[:, None]).bfloat16()
    codes, e = ref.quantize(x)
    amax = x.float().view(4, 4, 128).abs().amax(-1).clamp(min=1e-4)
    assert bool((torch.pow(2.0, e.double()) * 448 >= amax).all()) and bool((torch.pow(2.0, (e - 1).double()) * 448 < amax * 1.0000002).all())
    assert bool((ref.e4m3_values(codes).abs() <= 448).all())
    w = torch.randint(0, 126, (256, 256), generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)
    s = torch.rand(2, 2, generator=g) * 0.01 + 1e-3
    wc, we = ref.requantize(w, s)
    dq = w.float().view(2, 128, 2, 128) * s.view(2, 1, 2, 1)
    back = ref.e4m3_values(wc).view(2, 128, 2, 128) * torch.pow(2.0, we.double()).view(2, 1, 2, 1)
    assert float(((back - dq.double()).abs() / dq.abs().amax()).max()) < 0.07


def test_deployment_schedules():
    d = dep.PRODUCTION
    assert d.gpus == 64 and max(d.ep_degrees) == 64 and d.batch == "independent"
    for d_max in (1, 4, 8):
        s = dep.projection_schedule(d, "3.self_attn.o_proj", 4096, 16384, d_max=d_max)
        assert s.max_tp == d_max and s.segment_length == 16384 // d_max and s.local_segments(4096, 16384, 1) == d_max
        for tp in (t for t in (1, 2, 4, 8) if d_max % t == 0):
            assert s.local_segments(4096, 16384 // tp, tp) == d_max // tp
        local = dep.projection_schedule(d, "3.mlp.experts.0.down_proj", 4096, 2048, d_max=d_max)
        assert local.max_tp == 1 and local.segment_length == 2048       # experts are local under EP
    assert dep.shard_misfit(1536, 8) and not dep.shard_misfit(1536, 4) and not dep.shard_misfit(12288, 8)
    with pytest.raises(ValueError):
        dep.projection_schedule(d.with_d_max(8), "0.mlp.down_proj", 4096, 1536)


def test_expert_gemm_segments_follow_the_deployment(monkeypatch):
    from dataclasses import replace

    for max_tp in (1, 4, 8):
        assert dep.expert_segments(dep.PRODUCTION.with_d_max(max_tp), 4096, 2048) == (1, 1)
    original = dep.projection_schedule

    def changed_down(deployment, name, n, k):
        schedule = original(deployment, name, n, k)
        if name.endswith("down_proj"):
            return replace(schedule, segment_length=k // 2)
        return schedule

    monkeypatch.setattr(dep, "projection_schedule", changed_down)
    with pytest.raises(ValueError, match="got .*1, 2"):
        dep.expert_segments(dep.PRODUCTION, 4096, 2048)


def test_expert_combine_refuses_a_different_policy_merge(monkeypatch):
    rule = dep.policy()
    monkeypatch.setattr(rule, "selected", lambda: rule.Segments(1, None, "tree"))
    with pytest.raises(ValueError, match="ordered chain"):
        dep.expert_segments(dep.PRODUCTION, 4096, 2048)


def test_uneven_expert_placement():
    from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map
    for size in (1, 2, 4, 8, 16, 32, 64):
        emap = contiguous_map(288, size)
        owned = [emap.local_experts(r) for r in range(size)]
        assert all(ids[-1] == 288 for ids in owned)                     # the shared expert at home, last
        routed = [e for ids in owned for e in ids[:-1]]
        assert routed == list(range(288)) and max(len(i) for i in owned) - min(len(i) for i in owned) <= 1
