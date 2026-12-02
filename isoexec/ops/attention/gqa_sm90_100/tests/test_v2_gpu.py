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
        qg, kg, vg = (t.clone().requires_grad_(True) for t in (q, k, v))
        out = bound.fn(qg, kg, vg, cu, max(lens), scale)
        assert _eq(out.detach(), want)
        out.float().square().sum().backward()
        for grad in (qg.grad, kg.grad, vg.grad):
            assert grad is not None and torch.isfinite(grad.float()).all() and grad.float().abs().sum() > 0
    finally:
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()
