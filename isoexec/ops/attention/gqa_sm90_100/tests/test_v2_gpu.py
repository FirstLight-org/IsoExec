"""``gqa_sm90_100`` at recipe ``hetero_attn_segtree_v2``: head dim 256 (key tile 64) and ``Hq / Hkv`` that are not
powers of two -- Qwen3.8-27B's attention (24 x 4 heads of 256; 12 x 2 on the engine's TP2 rank, 6 x 1 on the
trainer's TP4 rank).

The oracle is the literal mma.sync reference on every sequence alone (``battery.dense_reference``): upstream's
vendored reference at head dim 128 (every ratio), the v2 tree's reference at head dim 256, whose accuracy
against float64 is checked first. Everything else is bitwise.

GPU-only (skips without an sm90 device). ``-s`` prints the counts.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="gqa_sm90_100 runs on sm90 (Hopper) devices only",
)

OP_CLASS = "sm90_100"


def _side():
    from isoexec.ops.attention.hetero_attn import binding

    side = binding.side("sm90")
    side.require_device()
    return side


def _eq(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


def test_the_reference_is_accurate_at_both_head_dims():
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.accuracy(_side())
    print(f"\n[gqa_sm90_100] ACCURACY vs float64: {out}")
    err = out["max_rel_out_and_abs_lse_error"]
    # head dim 256 (64-key tiles) is no less accurate than head dim 128 by more than a small factor
    assert max(e[0] for g, e in err.items() if g.endswith("d256")) <= 2.5 * max(e[0] for g, e in err.items() if g.endswith("d128"))


@pytest.mark.parametrize("name", ["RATIOS", "D256", "27B"])
def test_kernels_equal_the_reference_bitwise(name):
    """Lengths around every tile / segment boundary, extreme logits, masks with empty borders (Sq > Sk), SEG
    and exp-variant sweeps, pages with hostile garbage: ratios 3 and 6 at head dim 128; ratios 1 / 2 / 4 / 8 at
    head dim 256; the 27B geometries."""
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.in_kernel(_side(), geometries=getattr(battery, f"VARLEN_GEOMETRIES_{name}"), progress=print)
    print(f"\n[gqa_sm90_100] IN-KERNEL {name}: {out}")
    assert out["checks"] > 1500


def test_ownership_switches_change_no_bit():
    """PackGQA on / off at every ratio (6 and 3 included) and both head dims, fold / split of multi-segment rows,
    the per-row output store: kernel == literal reference under each."""
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.ownership(_side(), progress=print)
    print(f"\n[gqa_sm90_100] OWNERSHIP: {out}")
    assert len(out["switches"]) == 5 and out["checks"] > 5 * 2000


@pytest.mark.parametrize("name", ["27B", "V2"])
def test_invariance_matrix_v2(name):
    """trainer rows == paged prefill == chunked prefill == continuation == decode rows; batch size, row
    position, batch composition; head-shard TP 2 / 4 of the 27B model."""
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.invariance(_side(), geometries=getattr(battery, f"INVARIANCE_GEOMETRIES_{name}"), progress=print)
    print(f"\n[gqa_sm90_100] INVARIANCE {name}: {out}")
    assert out["checks"] > (150 if name == "27B" else 250)
    if name == "27B":
        assert {"h24x4d256:tp2", "h24x4d256:tp4", "h12x2d256:tp2"} <= set(out["head_shard_tp_cases"])


@pytest.mark.parametrize("span", [640, 1280, 2560, 5120, 10240, 8192])
def test_invariance_at_every_policy_span(span):
    """Every span the schedule policy can bind (target batch 1-4 ... none / >= 64) and upstream's 8192: lengths
    one below / at / one past each segment boundary, 1 to 33 segments per row, both head dims."""
    from isoexec.ops.attention import hetero_recipe as recipe
    from isoexec.ops.attention.hetero_attn import battery

    with recipe.bound_span(span):
        out = battery.invariance(_side(), geometries=battery.INVARIANCE_GEOMETRIES_SPANS, seed0=span)
    print(f"\n[gqa_sm90_100] INVARIANCE span {span}: {out}")
    assert out["checks"] > 120


def test_scenarios_at_every_span_equal_the_committed_bundle():
    from isoexec.ops.attention.hetero_attn import battery, corpus

    out = battery.scenarios(_side(), spans="bundle")
    print(f"\n[gqa_sm90_100] SCENARIOS per span: {out}")
    assert out["spans"] == list(corpus.bundle_spans()) and out["twin_bundle_present"]
    assert out["twin_bundle_hashes_compared"] >= 6 * len(corpus.SCENARIOS) * 8


def test_host_bounds_change_no_bit_and_an_understated_bound_is_loud():
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.bounds(_side(), progress=print)
    print(f"\n[gqa_sm90_100] BOUNDS: {out}")
    assert out["checks"] > 700


@pytest.mark.parametrize("hq,hk", [(12, 2), (6, 1)])
def test_capture_at_the_27b_rank_geometries(hq, hk):
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.capture(_side(), Hq=hq, Hkv=hk, head_dim=256)
    print(f"\n[gqa_sm90_100] CAPTURE {hq}x{hk} d256: {out}")
    assert out["replays"] >= 15


@pytest.mark.parametrize("hq,hk", [(24, 4), (12, 2), (6, 1)])
def test_the_class_serves_the_27b_attention(monkeypatch, hq, hk):
    """``ISOEXEC_OP_CLASS=sm90_100`` no longer refuses the 27B geometry: the trainer's bound op and the engine's
    paged core run the class's kernels (no arch-family fallback), agree bitwise, and the backward (FA3's) runs."""
    from isoexec.ops import _dispatch, _op_class, _resolve
    from isoexec.ops.attention import hetero_recipe as recipe
    from isoexec.ops.attention.hetero_attn import battery, corpus

    monkeypatch.setenv("ISOEXEC_OP_CLASS", OP_CLASS)
    monkeypatch.delenv("ISOEXEC_OP_CLASS_INCOMPLETE", raising=False)
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    _op_class._reset_for_tests()
    try:
        bound = _resolve.resolve("attention.core.gqa", site="test.attn.27b")
        assert (bound.impl, bound.version, bound.provider) == (recipe.TRAINER_IMPL, 2, "ops.attention.gqa_sm90_100")
        integ = _dispatch.backend_module("gqa", "integration")
        lens = [1, 65, 130, 700, 2049]
        q, k, v, cu = corpus.packed(lens, hq, hk, seed=2727, D=256)
        scale = 256 ** -0.5
        want = battery.dense_reference(_side(), q, k, v, lens, lens, scale)[0]
        assert _eq(bound.fn(q, k, v, cu, max(lens), scale), want)
        kc, vc, table = corpus.paged(k, v, lens, recipe.PAGE_MULTIPLE, seed=1, garbage="hostile", stacked=True)
        eng = torch.empty_like(q)
        integ.paged_core(q, kc, vc, cu_seqlens_q=cu, seqused_k=torch.tensor(lens, dtype=torch.int32, device="cuda"),
                         block_table=table, max_seqlen_q=max(lens), max_seqlen_k=max(lens), scale=scale, out=eng)
        assert _eq(eng, want)
        assert not _op_class.fell_back()
        # backward (FA3's, on the saved out and lse; not a cross-device twin) vs float64 autograd, on short rows
        short = [5, 65, 129, 300, 1]
        qs, ks, vs, cus = corpus.packed(short, hq, hk, seed=2728, D=256)
        qg, kg, vg = (t.clone().requires_grad_(True) for t in (qs, ks, vs))
        out = bound.fn(qg, kg, vg, cus, max(short), scale)
        assert _eq(out.detach(), battery.dense_reference(_side(), qs, ks, vs, short, short, scale)[0])
        dout = torch.randn(out.shape, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16).cuda()
        out.backward(dout)
        qd, kd, vd = (t.double().requires_grad_(True) for t in (qs, ks, vs))
        outs, at, rep = [], 0, hq // hk
        for L in short:
            a = qd[at:at + L].permute(1, 0, 2)
            b = kd[at:at + L].repeat_interleave(rep, dim=1).permute(1, 0, 2)
            c = vd[at:at + L].repeat_interleave(rep, dim=1).permute(1, 0, 2)
            sc = torch.matmul(a, b.transpose(-1, -2)) * scale
            sc = sc.masked_fill(torch.triu(torch.ones(L, L, dtype=torch.bool, device="cuda"), 1), float("-inf"))
            outs.append(torch.matmul(torch.softmax(sc, dim=-1), c).permute(1, 0, 2))
            at += L
        (torch.cat(outs) * dout.double()).sum().backward()
        for name, got, exact in zip("qkv", (qg.grad, kg.grad, vg.grad), (qd.grad, kd.grad, vd.grad)):
            rel = (got.double() - exact).norm().item() / exact.norm().item()
            assert rel < 2e-2, (name, rel)
    finally:
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()
