"""IsoExec's deterministic head-dim-256 backward (spec.ISO_BWD): correctness against float64, bitwise
run-to-run, batch invariance (a sequence alone vs packed among others), TP head-split invariance, the trainer's
packed rows, and the refusals of geometries it does not serve."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires an SM90 GPU")

D = 256
SCALE = D ** -0.5


def _bits(t):
    return t.contiguous().view(torch.int16)


def _cu(lens):
    out = torch.zeros(len(lens) + 1, dtype=torch.int32, device="cuda")
    out[1:] = torch.tensor(lens, device="cuda").cumsum(0)
    return out


def _inputs(hq, hk, lens, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    T = sum(lens)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g).to(torch.bfloat16)  # noqa: E731
    return r(T, hq, D), r(T, hk, D), r(T, hk, D), r(T, hq, D)


@pytest.fixture
def ops():
    from isoexec.ops.attention.gqa_sm90 import ops

    ops.require_deterministic_backward(True)
    yield ops
    ops.require_deterministic_backward(False)


def _fwd_bwd(ops, q, k, v, do, lens):
    cu, m = _cu(lens), max(lens)
    o, lse = ops.varlen_fwd(q, k, v, cu, cu, m, m, SCALE)
    return ops.varlen_bwd(do, q, k, v, o, lse, cu, cu, m, m, SCALE), (o, lse, cu, m)


def _ref(q, k, v, do, lens):
    hq, hk = q.shape[1], k.shape[1]
    out = ([], [], [])
    s = 0
    for n in lens:
        sl = slice(s, s + n)
        s += n
        qq, kk, vv = (t[sl].double().transpose(0, 1).requires_grad_() for t in (q, k, v))
        o = torch.nn.functional.scaled_dot_product_attention(
            qq, kk.repeat_interleave(hq // hk, 0), vv.repeat_interleave(hq // hk, 0), is_causal=True, scale=SCALE)
        o.backward(do[sl].double().transpose(0, 1))
        for acc, t in zip(out, (qq, kk, vv)):
            acc.append(t.grad.transpose(0, 1))
    return tuple(torch.cat(a) for a in out)


def _rel(a, b):
    return ((a.double() - b).norm() / b.norm()).item()


@pytest.mark.parametrize(("hq", "hk", "lens"), [
    (4, 1, (200,)), (4, 1, (1000, 77, 513)), (6, 1, (130, 64, 81, 300)), (2, 2, (700,)), (8, 2, (333, 1024)),
    (4, 1, (1, 2, 79, 80, 81, 64, 65)),
])
def test_matches_float64_as_closely_as_fa3s_atomic_backward(ops, hq, hk, lens):
    q, k, v, do = _inputs(hq, hk, lens, seed=len(lens))
    got, (o, lse, cu, m) = _fwd_bwd(ops, q, k, v, do, lens)
    atomic = ops.varlen_bwd(do, q, k, v, o, lse, cu, cu, m, m, SCALE, allow_nondeterministic=True)
    ref = _ref(q, k, v, do, lens)
    for name, a, f, r in zip(("dq", "dk", "dv"), got, atomic, ref):
        assert _rel(a, r) <= 1.5 * _rel(f, r) + 1e-3, (name, _rel(a, r), _rel(f, r))


def test_bitwise_run_to_run(ops):
    lens = (4096, 1500, 2600)
    q, k, v, do = _inputs(4, 1, lens, seed=3)
    ref, (o, lse, cu, m) = _fwd_bwd(ops, q, k, v, do, lens)
    for _ in range(4):
        got = ops.varlen_bwd(do, q, k, v, o, lse, cu, cu, m, m, SCALE)
        for name, a, b in zip(("dq", "dk", "dv"), got, ref):
            assert torch.equal(_bits(a), _bits(b)), name


@pytest.mark.parametrize("hq", [4, 6])
def test_batch_invariance_a_sequence_alone_or_packed(ops, hq):
    """A sequence's dq/dk/dv bits do not depend on what it is packed with, nor where."""
    lens = (1737, 5000, 81, 2635)
    q, k, v, do = _inputs(hq, 1, lens, seed=4)
    packed, _ = _fwd_bwd(ops, q, k, v, do, lens)
    s = 0
    for n in lens:
        sl = slice(s, s + n)
        s += n
        alone, _ = _fwd_bwd(ops, q[sl], k[sl], v[sl], do[sl], (n,))
        for name, a, b in zip(("dq", "dk", "dv"), alone, packed):
            assert torch.equal(_bits(a), _bits(b[sl])), (n, name)
    # and reordered
    order = (2, 0, 3, 1)
    starts = [sum(lens[:i]) for i in range(len(lens))]
    idx = torch.cat([torch.arange(starts[i], starts[i] + lens[i], device="cuda") for i in order])
    re, _ = _fwd_bwd(ops, q[idx], k[idx], v[idx], do[idx], tuple(lens[i] for i in order))
    for name, a, b in zip(("dq", "dk", "dv"), re, packed):
        assert torch.equal(_bits(a), _bits(b[idx])), name


def test_tp_head_split_invariance(ops):
    """TP shards heads by KV group: a TP4 rank's (4 q heads, 1 KV head) slice of a TP1 (16, 4) call gives the
    same bits; dq per query head, dk/dv per KV head."""
    lens = (3000, 1100)
    q, k, v, do = _inputs(16, 4, lens, seed=5)
    full, _ = _fwd_bwd(ops, q, k, v, do, lens)
    for r in range(4):
        hs, ks = slice(4 * r, 4 * r + 4), slice(r, r + 1)
        part, _ = _fwd_bwd(ops, q[:, hs].contiguous(), k[:, ks].contiguous(), v[:, ks].contiguous(),
                           do[:, hs].contiguous(), lens)
        assert torch.equal(_bits(part[0]), _bits(full[0][:, hs]))
        assert torch.equal(_bits(part[1]), _bits(full[1][:, ks]))
        assert torch.equal(_bits(part[2]), _bits(full[2][:, ks]))


# the trainer's packed rows (attention_sweep bundle: 35B TP4 Hq 4 / Hkv 1, 27B TP4 Hq 6 / Hkv 1)
TRAINER_ROWS = [
    (4, (8196, 3456, 2635, 1737, 360)),
    (4, (7915, 1019, 2014, 4643, 4889)),
    (6, (8196, 3456, 2635, 1737, 1311, 3145)),
    (6, (758, 1297, 333, 1250, 1165, 502, 1116, 589, 1182)),
]


@pytest.mark.parametrize(("hq", "lens"), TRAINER_ROWS)
def test_trainer_packed_rows(ops, hq, lens):
    q, k, v, do = _inputs(hq, 1, lens, seed=7)
    got, (o, lse, cu, m) = _fwd_bwd(ops, q, k, v, do, lens)
    again = ops.varlen_bwd(do, q, k, v, o, lse, cu, cu, m, m, SCALE)
    atomic = ops.varlen_bwd(do, q, k, v, o, lse, cu, cu, m, m, SCALE, allow_nondeterministic=True)
    for name, a, b, f in zip(("dq", "dk", "dv"), got, again, atomic):
        assert torch.equal(_bits(a), _bits(b)), name
        assert torch.isfinite(a).all(), name
        assert _rel(a, f.double()) < 1e-2, (name, _rel(a, f.double()))


def test_autograd_uses_it_and_needs_no_torch_determinism_flag(ops):
    lens = (900, 2100)
    q, k, v, do = _inputs(4, 1, lens, seed=8)
    cu, m = _cu(lens), max(lens)
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        leaves = [t.clone().requires_grad_(True) for t in (q, k, v)]
        ops.varlen_attention(*leaves, cu, cu, m, m, SCALE).backward(do)
        direct, _ = _fwd_bwd(ops, q, k, v, do, lens)
        for a, b in zip((t.grad for t in leaves), direct):
            assert torch.equal(_bits(a), _bits(b))
    finally:
        torch.use_deterministic_algorithms(previous)


@pytest.mark.parametrize("hq,lens", [(4, (4096,)), (6, (2000, 2048, 48)), (3, (1, 79, 80, 81, 160))])
def test_every_grid_layout_gives_the_same_bits(ops, hq, lens):
    """run_iso_bwd picks the dK / dV grid layout (separate dK and dV grids at key tile 48, one grid at 64 or 80) from
    the SM count; sm_margin shrinks that count, so the same inputs run every layout. Only the CTA that owns each
    output changes, never its chain: the bits must not."""
    q, k, v, do = _inputs(hq, 1, lens, seed=11)
    cu, m = _cu(lens), max(lens)
    o, lse = ops.varlen_fwd(q, k, v, cu, cu, m, m, SCALE)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    n80 = -(-sum(lens) // 80)
    margins = sorted({0, sms - n80, sms - n80 + 1, sms - 2 * n80 + 1} & set(range(0, sms)))
    outs = []
    for margin in margins:
        g = (torch.empty_like(q), torch.empty_like(k), torch.empty_like(v))
        ops._ops().bwd(do, q, k, v, o, lse, *g, cu, cu, None, None, m, m, SCALE, True, -1, 0, 0.0, True, margin)
        outs.append(g)
    assert len(margins) >= 2
    for g in outs[1:]:
        for a, b in zip(outs[0], g):
            assert torch.equal(_bits(a), _bits(b))


def test_library_refuses_what_it_does_not_serve(ops):
    lens = (300,)
    q, k, v, do = _inputs(4, 1, lens, seed=9)
    cu, m = _cu(lens), max(lens)
    o, lse = ops.varlen_fwd(q, k, v, cu, cu, m, m, SCALE)
    lib = ops._ops()
    args = lambda cu_k: (do, q, k, v, o, lse, torch.empty_like(q), torch.empty_like(k), torch.empty_like(v),  # noqa: E731
                         cu, cu_k, None, None, m, m, SCALE)
    with pytest.raises(RuntimeError, match="self-attention"):
        lib.bwd(*args(cu.clone()), True, -1, 0, 0.0, True, 0)
    with pytest.raises(RuntimeError, match="causal"):
        lib.bwd(*args(cu), False, -1, -1, 0.0, True, 0)
    with pytest.raises(RuntimeError, match="causal"):
        lib.bwd(*args(cu), True, -1, 0, 30.0, True, 0)
