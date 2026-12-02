"""The Hopper side's ``attention.gate`` battery (``gate_sm90_100``). GPU-only: skips without an sm90 device."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="gate_sm90_100 runs on sm90 (Hopper) devices only",
)


def _side():
    from isoexec.ops.attention.hetero_gate import binding

    return binding.side("sm90")


def test_the_kernel_was_built_from_this_tree_for_this_arch():
    from isoexec.ops import _hetero_source as hs
    from isoexec.ops.attention import hetero_recipe_gate as recipe
    from isoexec.ops.attention.gate_sm90_100 import ops

    path = ops.build()
    assert str(hs.build_dir("attn_gate", "sm90", recipe.source_digest())) in path and "isoexec_hetero_attn_gate_sm90" in path


def test_kernel_equals_the_literal_reference():
    from isoexec.ops.attention.hetero_gate import battery

    out = battery.reference(_side())
    print(f"\n[gate_sm90_100] REFERENCE: {out}")
    assert out["checks"] >= 17


def test_invariance_matrix():
    from isoexec.ops.attention.hetero_gate import battery

    out = battery.invariance(_side())
    print(f"\n[gate_sm90_100] INVARIANCE: {out}")
    assert out["checks"] > 45


def test_27b_scenarios_reproduce_the_committed_bundle():
    from isoexec.ops.attention.hetero_gate import battery

    out = battery.scenarios(_side())
    print(f"\n[gate_sm90_100] 27B SCENARIOS: {out}")
    assert out["twin_bundle_hashes_compared"] == out["records"] > 10


def test_the_op_table_binds_the_class_kernel(monkeypatch):
    """Under ``ISOEXEC_OP_CLASS=sm90_100`` the resolved gate is this package's. It is NOT asserted equal to the
    arch family's ``torch.compile``d gate (another program); the measured difference is printed."""
    from isoexec.core import op_class_env as env
    from isoexec.ops import _dispatch, _hetero_corpus as C, _op_class, _resolve
    from isoexec.ops.attention import hetero_recipe_gate as recipe

    def clear():
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()

    x, g = C.bf16("tbl|x", (300, 24, 256), 2.0).cuda(), C.bf16("tbl|g", (300, 24, 256), 4.0).cuda()
    monkeypatch.delenv(env.INCOMPLETE_ENV, raising=False)
    monkeypatch.setenv(env.CLASS_ENV, "sm90_100")
    clear()
    try:
        bound = _resolve.resolve("attention.gate", site="t", gate="sigmoid")
        assert (bound.impl, bound.provider) == (recipe.IMPL_ID, "ops.attention.gate_sm90_100")
        with torch.no_grad():
            y = bound.fn(x, g)
        assert C.same(y, _side().sigmoid_gate(x, g))
        with torch.no_grad():   # ATen's sigmoid (not the family's compiled one), for the record
            eager = (x.float() * torch.sigmoid(g.float())).to(torch.bfloat16)
        n = int((C.bits(y) != C.bits(eager)).sum())
        print(f"\n[gate_sm90_100] vs ATen x * sigmoid(g): {n} of {y.numel()} elements differ")
    finally:
        clear()
