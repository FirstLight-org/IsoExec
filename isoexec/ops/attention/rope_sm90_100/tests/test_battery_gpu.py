"""The Hopper side's RoPE / q/k-norm battery (``rope_sm90_100``). GPU-only: skips without an sm90 device."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="rope_sm90_100 runs on sm90 (Hopper) devices only",
)


def _side():
    from isoexec.ops.attention.hetero_rope import binding

    return binding.side("sm90")


def test_the_kernels_were_built_from_this_tree_for_this_arch():
    from isoexec.ops import _hetero_source as hs
    from isoexec.ops.attention import hetero_recipe_rope as recipe
    from isoexec.ops.attention.rope_sm90_100 import ops

    path = ops.build()
    assert str(hs.build_dir("rope", "sm90", recipe.source_digest())) in path and "isoexec_hetero_rope_sm90" in path
    assert ops.extension() is _side().ext()


def test_kernels_equal_the_literal_reference():
    from isoexec.ops.attention.hetero_rope import battery

    out = battery.reference(_side())
    print(f"\n[rope_sm90_100] REFERENCE: {out}")
    assert out["checks"] >= 50


def test_invariance_matrix():
    from isoexec.ops.attention.hetero_rope import battery

    out = battery.invariance(_side())
    print(f"\n[rope_sm90_100] INVARIANCE: {out}")
    assert out["checks"] > 80


def test_27b_scenarios_reproduce_the_committed_bundle():
    from isoexec.ops.attention.hetero_rope import battery

    out = battery.scenarios(_side())
    print(f"\n[rope_sm90_100] 27B SCENARIOS: {out}")
    assert out["twin_bundle_hashes_compared"] == out["records"] >= 10


def test_the_cpu_table_against_the_device_table_of_the_family():
    """The class's CPU table vs ``rope_sm90``'s device-libm table at the 27B constants: reported, and required to
    differ in at most a handful of entries (each a last-bit disagreement of the device's double cos / sin with
    the true value at an fp32 rounding boundary)."""
    from isoexec.ops.attention.hetero_rope.binding import cpu_table
    from isoexec.ops.attention.rope_sm90 import build_table

    cpu = cpu_table(1e7, 64, 262144).cuda()
    dev = build_table(1e7, 64, 262144, "cuda").table
    n = int((cpu.view(torch.int32) != dev.view(torch.int32)).sum())
    print(f"\n[rope_sm90_100] CPU table vs rope_sm90 device table: {n} of {cpu.numel()} entries differ")
    assert n <= 8


def test_the_op_table_binds_the_class_kernels(monkeypatch):
    """Under ``ISOEXEC_OP_CLASS=sm90_100`` the resolved ``norms.qk`` (owning ``rope.apply``) is this package's
    and computes the battery's bits on the 27B row; the sm90 family's bound op computes the same bits wherever
    the two tables agree (the kernel source is the same)."""
    from types import SimpleNamespace

    from isoexec.core import op_class_env as env
    from isoexec.ops import _dispatch, _hetero_corpus as C, _op_class, _resolve
    from isoexec.ops.attention import hetero_recipe_rope as recipe
    from isoexec.ops.attention.hetero_rope import battery

    def clear():
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()

    side = _side()
    q, k = C.bf16("tbl|q", (300, 24, 256), 2.0).cuda(), C.bf16("tbl|k", (300, 4, 256), 2.0).cuda()
    wq, wk = C.normal("tbl|wq", (256,), 0.3).to(torch.bfloat16).cuda(), C.normal("tbl|wk", (256,), 0.3).to(torch.bfloat16).cuda()
    pos = C.ints("tbl|p", (3, 300), 0, 262144).cuda()
    seq = SimpleNamespace(positions=pos)
    rotary = SimpleNamespace(style="neox", theta=1e7, rotary_dim=64)
    spec = SimpleNamespace(mrope_section=(11, 11, 10), mrope_interleaved=True)
    monkeypatch.delenv(env.INCOMPLETE_ENV, raising=False)
    monkeypatch.setenv(env.CLASS_ENV, "sm90_100")
    clear()
    try:
        bound = _resolve.resolve("norms.qk", site="t", convention="rms_zero_centered")
        assert (bound.impl, bound.provider) == (recipe.QK_IMPL, "ops.attention.rope_sm90_100")
        with torch.no_grad():
            yq, yk = bound.fn(q, k, wq, wk, 1e-6, seq=seq, rotary=rotary, spec=spec)
            wq_, wk_ = side.ops.qk_norm_rope(q, k, wq, wk, pos, battery.table(side), 1e-6, zero_centered=True)
        assert C.same(yq, wq_) and C.same(yk, wk_)
        monkeypatch.delenv(env.CLASS_ENV)
        clear()
        native = _resolve.resolve("norms.qk", site="t", convention="rms_zero_centered")
        assert native.impl == "sm90_qk_norm_rope_v2"
        with torch.no_grad():
            nq, nk = native.fn(q, k, wq, wk, 1e-6, seq=seq, rotary=rotary, spec=spec)
        dq, dk = int((C.bits(nq) != C.bits(yq)).sum()), int((C.bits(nk) != C.bits(yk)).sum())
        print(f"\n[rope_sm90_100] vs rope_sm90 family on the same rows: {dq} q and {dk} k elements differ")
    finally:
        clear()
