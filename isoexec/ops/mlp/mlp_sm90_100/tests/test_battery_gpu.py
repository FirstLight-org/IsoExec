"""The Hopper side's ``mlp.act`` battery (``mlp_sm90_100``). GPU-only: skips without an sm90 device."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="mlp_sm90_100 runs on sm90 (Hopper) devices only",
)


def _side():
    from isoexec.ops.mlp.hetero_act import binding

    return binding.side("sm90")


def test_the_kernel_was_built_from_this_tree_for_this_arch():
    from isoexec.ops import _hetero_source as hs
    from isoexec.ops.mlp import hetero_recipe as recipe
    from isoexec.ops.mlp.mlp_sm90_100 import ops

    path = ops.build()
    assert str(hs.build_dir("mlp_act", "sm90", recipe.source_digest())) in path and "isoexec_hetero_mlp_act_sm90" in path


def test_kernel_equals_the_literal_reference():
    from isoexec.ops.mlp.hetero_act import battery

    out = battery.reference(_side())
    print(f"\n[mlp_sm90_100] REFERENCE: {out}")
    assert out["checks"] >= 16


def test_invariance_matrix():
    from isoexec.ops.mlp.hetero_act import battery

    out = battery.invariance(_side())
    print(f"\n[mlp_sm90_100] INVARIANCE: {out}")
    assert out["checks"] > 40


def test_27b_scenarios_reproduce_the_committed_bundle():
    from isoexec.ops.mlp.hetero_act import battery

    out = battery.scenarios(_side())
    print(f"\n[mlp_sm90_100] 27B SCENARIOS: {out}")
    assert out["twin_bundle_hashes_compared"] == out["records"] > 10


def test_the_op_table_binds_the_class_kernel_and_it_is_the_family_program(monkeypatch):
    """Under ``ISOEXEC_OP_CLASS=sm90_100`` the resolved ``mlp.act`` is this package's; it equals the sm90 family's
    bound op and the trainer's eager statement on the same operands (one program, three bindings)."""
    from isoexec.core import op_class_env as env
    from isoexec.ops import _dispatch, _hetero_corpus as C, _op_class, _resolve
    from isoexec.ops.mlp import hetero_recipe as recipe
    from isoexec.ops.mlp.eager import silu_mul_megatron

    def clear():
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()

    g, u = C.bf16("tbl|g", (300, 17408), 4.0).cuda(), C.bf16("tbl|u", (300, 17408), 2.0).cuda()
    monkeypatch.delenv(env.INCOMPLETE_ENV, raising=False)
    monkeypatch.setenv(env.CLASS_ENV, "sm90_100")
    clear()
    try:
        bound = _resolve.resolve("mlp.act", site="t", activation="silu_mul")
        assert (bound.impl, bound.provider) == (recipe.IMPL_ID, "ops.mlp.mlp_sm90_100")
        with torch.no_grad():
            y = bound.fn(g, u)
            assert C.same(y, silu_mul_megatron(g, u))
        with pytest.raises(ValueError, match="bf16 CUDA operands"):
            bound.fn(g.float(), u.float())
        monkeypatch.delenv(env.CLASS_ENV)
        clear()
        native = _resolve.resolve("mlp.act", site="t", activation="silu_mul")
        assert native.impl == "sm90_fused_v1"
        with torch.no_grad():
            assert C.same(native.fn(g, u), y)
    finally:
        clear()
