"""The Hopper side's norm battery (``norms_sm90_100``). GPU-only: skips without an sm90 device.

Everything goes through the class's entry points: the op table resolved under ``ISOEXEC_OP_CLASS=sm90_100`` and
this package's ``ops``. The kernels are ``norms_sm90/csrc`` built for sm_90a under the class profile, a separate
build from the ``norms_sm90`` family's (asserted)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="norms_sm90_100 runs on sm90 (Hopper) devices only",
)


def _side():
    from isoexec.ops.norms.hetero_norms import binding

    return binding.side("sm90")


def test_the_kernels_were_built_from_this_tree_for_this_arch():
    from isoexec.ops import _hetero_source as hs
    from isoexec.ops.norms import hetero_recipe as recipe
    from isoexec.ops.norms.norms_sm90_100 import ops

    path = ops.build()
    assert str(hs.build_dir("norms", "sm90", recipe.source_digest())) in path and "isoexec_hetero_norms_sm90" in path
    ext = ops.extension()
    assert ext is _side().ext()
    assert tuple(ext.recipe(5120))[:2] == (32, 20) and tuple(ext.recipe(128))[:2] == (16, 1)


def test_kernels_equal_the_literal_reference():
    from isoexec.ops.norms.hetero_norms import battery

    out = battery.reference(_side())
    print(f"\n[norms_sm90_100] REFERENCE: {out}")
    assert out["checks"] >= 20


def test_invariance_matrix():
    from isoexec.ops.norms.hetero_norms import battery

    out = battery.invariance(_side())
    print(f"\n[norms_sm90_100] INVARIANCE: {out}")
    assert out["checks"] > 150


def test_27b_scenarios_reproduce_the_committed_bundle():
    from isoexec.ops.norms.hetero_norms import battery

    out = battery.scenarios(_side())
    print(f"\n[norms_sm90_100] 27B SCENARIOS: {out}")
    assert out["twin_bundle_hashes_compared"] == out["records"] > 15


def test_the_op_table_binds_the_class_kernels(monkeypatch):
    """``ISOEXEC_OP_CLASS=sm90_100``: the resolved norm ops are this package's and compute the battery's bits;
    the arch family's bound op, resolved without the class, is the SAME program at 5120 on Hopper (32 lanes)."""
    from isoexec.core import op_class_env as env
    from isoexec.ops import _dispatch, _hetero_corpus as C, _op_class, _resolve
    from isoexec.ops.norms import hetero_recipe as recipe

    def clear():
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()

    x, r = C.bf16("tbl|x", (300, 5120), 3.0).cuda(), C.bf16("tbl|r", (300, 5120), 3.0).cuda()
    w = C.bf16("tbl|w", (5120,), 0.5, specials=False).cuda()
    kw = dict(site="t", convention="rms_zero_centered", width=5120)
    monkeypatch.delenv(env.INCOMPLETE_ENV, raising=False)
    monkeypatch.setenv(env.CLASS_ENV, "sm90_100")
    clear()
    try:
        norm = _resolve.resolve("norms.rms.pre_attn", **kw)
        add = _resolve.resolve("norms.rms.pre_mlp", residual="residual.add.attn", **kw)
        assert (norm.impl, add.impl, norm.provider) == (recipe.RMS_IMPL, recipe.ADD_RMS_IMPL, "ops.norms.norms_sm90_100")
        with torch.no_grad():
            y, (ya, ha) = norm.fn(x, w, 1e-6), add.fn(x, r, w, 1e-6)
        assert C.same(y, _side().ops.rms_norm(x, w, 1e-6, True)) and C.same(ha, r + x)
        assert C.same(ya, norm.fn(r + x, w, 1e-6))
        monkeypatch.delenv(env.CLASS_ENV)
        clear()
        native = _resolve.resolve("norms.rms.pre_attn", **kw)
        assert native.impl == "sm90_rms_v1"
        with torch.no_grad():
            assert C.same(native.fn(x, w, 1e-6), y)
    finally:
        clear()
