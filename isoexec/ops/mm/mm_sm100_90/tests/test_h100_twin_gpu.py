"""The Blackwell side's battery for ``mm_sm100_90``. GPU-only: skips without an sm100 device.

NOT YET EXECUTED ANYWHERE: this file was written on a Hopper node. It runs the battery ``mm_sm90_100`` runs
(``ops/mm/hetero_gemm/battery.py``, one code path for both sides) on the tcgen05 kernel:

* the committed B200 bundle (upstream's own Blackwell run) through the class's entry points -- on Blackwell this
  checks IsoExec's build of the kernels (c++20, the pinned CUTLASS) and its entry points, TP emulation included;
* the invariance matrix;
* the 27B scenarios against ``oracle/h100_gemm_isoexec.json``, which the Hopper side wrote: the cross-device
  comparison of IsoExec's own shapes. A mismatch there is this side refusing the twin claim.

``test_compile_cpu.py`` next to it compiles the sm_100a extensions on any host.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="mm_sm100_90 runs on sm100 (Blackwell) devices only",
)


def _side():
    from isoexec.ops.mm.hetero_gemm import binding

    side = binding.side("sm100")
    side.require_device()
    return side


def test_reproduces_the_committed_b200_hashes():
    from isoexec.ops.mm.hetero_gemm import battery

    out = battery.oracle(_side(), progress=print)
    print(f"\n[mm_sm100_90] B200 ORACLE: {out}")
    assert out["records"] == out["records_in_bundle"] == 557


def test_invariance_matrix():
    from isoexec.ops.mm.hetero_gemm import battery

    out = battery.invariance(_side())
    print(f"\n[mm_sm100_90] INVARIANCE: {out}")
    assert out["checks"] > 500


def test_27b_scenarios_equal_the_hopper_written_bundle():
    from isoexec.ops.mm.hetero_gemm import battery, corpus

    assert corpus.twin_bundle() is not None, "oracle/h100_gemm_isoexec.json is missing: nothing to be a twin of"
    out = battery.scenarios(_side())
    print(f"\n[mm_sm100_90] 27B SCENARIOS vs H100: {out}")
    assert out["twin_bundle_hashes_compared"] > 100


def test_provider_installs_as_the_class_mm(monkeypatch):
    from isoexec.ops import _dispatch, _op_class, _resolve
    from isoexec.ops.mm import hetero_recipe as recipe
    from isoexec.ops.mm import mm_batch_invariant as V
    from isoexec.ops.mm import trainer
    from isoexec.ops.mm.hetero_gemm import provider
    from isoexec.ops.mm.segtree import install_mm_segtree

    monkeypatch.setenv("ISOEXEC_OP_CLASS", "sm100_90")
    monkeypatch.delenv("ISOEXEC_OP_CLASS_INCOMPLETE", raising=False)
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    recorded = list(trainer._RECORDED)
    try:
        assert install_mm_segtree() is True and trainer.mm_impl_id() == recipe.IMPL_ID
        bound = _resolve.resolve("mm", site="test.mm")
        assert (bound.impl, bound.provider) == (recipe.IMPL_ID, "ops.mm.mm_sm100_90")
        g = torch.Generator().manual_seed(0)
        x = torch.randn((64, 5120), generator=g).to(torch.bfloat16).cuda()
        w = (torch.randn((1024, 5120), generator=g) * 5120 ** -0.5).to(torch.bfloat16).cuda()
        want = _side().reference(x, w, torch.bfloat16, segments=1)
        for got in (V.matmul_persistent(x, w.t()), bound.fn(x, w)):
            assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    finally:
        provider.uninstall_for_tests()
        trainer._RECORDED[:] = recorded
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()
