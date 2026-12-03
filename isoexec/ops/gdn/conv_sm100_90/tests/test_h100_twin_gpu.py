"""The Blackwell side's battery for ``hetero_conv_v1``. GPU-only: skips without an sm100 device.

Written on a Hopper node; passes on a B200 (first run at kernel tree 3453bb3ccc0c07b9: every SiLU / divide sweep
and every conv hash of the H100 bundle reproduced).

The convolution's whole numerical risk across devices is its scalar tail: ``expf`` (libdevice: ``MUFU.EX2``) and
``__fdividef`` (``MUFU.RCP``), neither an IEEE-specified operation. So the first test is the exhaustive sweep of
the SiLU composite and of the fast divide against the Hopper fingerprints; then the kernels against the literal
reference on this device and against the Hopper-written hashes.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from isoexec.ops.gdn.hetero_gdn.tests._gate import BLACKWELL  # noqa: E402

pytestmark = BLACKWELL


def test_the_silu_tail_sweeps_to_the_hopper_fingerprints():
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    bundle = corpus.twin_bundle()
    assert bundle is not None, f"{corpus.TWIN_BUNDLE} is missing: nothing to be a twin of"
    got = battery.scalar_sweeps(progress=print, selfcheck=True)
    for fn in ("exp", "silu", "rcp", "fdividef_pair"):
        assert got[fn] == bundle["sweeps"][fn], fn


def test_the_kernels_match_the_literal_reference_and_the_hopper_hashes():
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    out = battery.conv_battery(progress=print)
    hashes = out.pop("hashes")
    print(f"\n[conv_sm100_90] CONV: {out}")
    assert out["failed"] == 0 and out["cases"] == len(corpus.conv_cases())
    bundle = corpus.twin_bundle()
    for name, rec in hashes.items():
        want = bundle["conv"][name]
        assert rec["in"] == want["in"], f"{name}: the corpus is not portable to this host"
        assert rec["out"] == want["out"], f"{name}: this device's conv output differs from Hopper's"
        if "state" in want:
            assert rec["state"] == want["state"], name


def test_the_seam_installs_this_side_and_the_backward_runs(monkeypatch):
    from isoexec.ops import _dispatch, _resolve
    from isoexec.ops.gdn import hetero_recipe_conv as recipe
    from isoexec.ops.gdn import trainer
    from isoexec.ops.gdn.conv_sm100_90 import ops
    from isoexec.ops.gdn.hetero_gdn import conv_integration, corpus

    monkeypatch.setenv("ISOEXEC_OP_CLASS", "sm100_90")
    monkeypatch.delenv("ISOEXEC_OP_CLASS_INCOMPLETE", raising=False)
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    trainer._conv_kernel.cache_clear()
    try:
        bound = _resolve.resolve("conv.short", site="test.conv")
        assert (bound.impl, bound.provider) == (recipe.IMPL_ID, "ops.gdn.conv_sm100_90")
        assert _dispatch.backend_module("conv", "integration").install() is True
        x, w, cu, _, _ = corpus.conv_inputs(corpus.conv_cases()[0])
        xi = x.clone().requires_grad_(True)
        y = ops.conv(xi, w, None, cu_seqlens=cu, activation="silu")
        y.float().square().sum().backward()
        assert bool(torch.isfinite(xi.grad.float()).all()) and float(xi.grad.float().abs().max()) > 0
    finally:
        conv_integration.uninstall()
        trainer._conv_kernel.cache_clear()
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
