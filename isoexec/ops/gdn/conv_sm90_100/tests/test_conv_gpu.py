"""The Hopper side's battery for ``hetero_conv_v1`` (GPU-only: skips without an sm90 device).

* the kernels against the literal reference (``hetero_gdn/reference.py::conv``): packed forward, carried
  windows, decode updates, composition, on zeros / subnormals / large magnitudes and the 27B rank widths;
* the Hopper identity the recipe was chosen for: the class's convolution is ``conv_sm90``'s bits (forward,
  update and backward), so moving a Hopper deployment into the class does not move its conv numerics.

The class runs the schedule policy's tap chain (seeded with +0): ``conv_sm90`` recipe version 2. Against a tree
whose ``conv_sm90`` is still version 1 (the chain started from its first product) the identity is exact except
for the one stated corner -- all four tap products -0, where version 1 gives -0 and the policy's chain +0 -- and
the comparison below then requires exactly that: equal bits everywhere else, +0 against -0 there.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from isoexec.ops.gdn.hetero_gdn.tests._gate import HOPPER  # noqa: E402

pytestmark = HOPPER


def _family_recipe() -> int:
    from isoexec.ops.gdn.conv_sm90 import spec

    return int(spec.RECIPE_VERSION)


def _same_conv(mine, native) -> int:
    """Equal bits (returns 0), or -- only against a version-1 ``conv_sm90`` -- equal except where the class holds
    +0 and the family -0 (returns how many such elements)."""
    from isoexec.ops.gdn.hetero_gdn import battery

    if battery.biteq(mine, native):
        return 0
    assert _family_recipe() == 1, "conv_sm90 runs the policy's chain here: the class must match it bit for bit"
    a, b = mine.contiguous().view(torch.int16), native.contiguous().view(torch.int16)
    ne = a != b
    assert bool(((a[ne] == 0) & (b[ne] == -32768)).all()), "a difference that is not (+0 here, -0 in version 1)"
    return int(ne.sum())


def test_the_kernels_match_the_literal_reference():
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    out = battery.conv_battery(progress=print)
    out.pop("hashes")
    print(f"\n[conv_sm90_100] CONV: {out}")
    assert out["failed"] == 0 and out["cases"] == len(corpus.conv_cases()) and out["checks"] >= 4 * out["cases"]


def test_the_class_convolution_is_conv_sm90_bit_for_bit():
    from isoexec.ops.gdn.conv_sm90 import ops as native
    from isoexec.ops.gdn.conv_sm90_100 import ops as mine
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    n = corner = 0
    for case in corpus.conv_cases():
        x, w, cu, st0, _ = corpus.conv_inputs(case)
        k = len(case.lens)
        if st0 is None:
            a = mine.conv(x, w, None, cu_seqlens=cu, activation="silu")
            b = native.conv(x, w, None, cu_seqlens=cu, activation="silu")
        else:
            sa, sb = st0.clone(), st0.clone()
            kw = dict(cu_seqlens=cu, activation="silu", cache_indices=battery.ids(range(k)), null_block_id=-1,
                      has_initial_state=torch.ones(k, dtype=torch.bool, device=x.device))
            a = mine.varlen(x, w, None, conv_state=sa, **kw)
            b = native.varlen(x, w, None, conv_state=sb, **kw)
            assert battery.biteq(sa, sb), case.name
        corner += _same_conv(a, b)
        sa = torch.zeros(k, case.channels, 3, device=x.device, dtype=x.dtype)
        sb = sa.clone()
        rows = cu[:-1].long()
        ua = mine.update(x[rows].contiguous(), sa, w, None, activation="silu", cache_indices=battery.ids(range(k)), null_block_id=-1)
        ub = native.update(x[rows].contiguous(), sb, w, None, activation="silu", cache_indices=battery.ids(range(k)), null_block_id=-1)
        assert battery.biteq(sa, sb), case.name
        corner += _same_conv(ua, ub)
        n += 1
    assert n == len(corpus.conv_cases())
    print(f"\n[conv_sm90_100] conv_sm90 recipe version {_family_recipe()}: {corner} elements in the all-(-0) corner")
    if _family_recipe() == 1:
        assert corner > 0, "the corpus must reach the one corner where the policy's chain differs from version 1"
    else:
        assert corner == 0


def test_the_backward_is_conv_sm90_s_bit_for_bit():
    """The backward is not part of the recipe; on Hopper it is the same source as ``conv_sm90``'s."""
    from isoexec.ops.gdn.conv_sm90 import ops as native
    from isoexec.ops.gdn.conv_sm90_100 import ops as mine
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    for name in ("conv/boundary/normal", "conv/geometry/tp4"):
        x, w, cu, _, _ = corpus.conv_inputs(corpus.conv_cases()[[c.name for c in corpus.conv_cases()].index(name)])
        grads = []
        for impl in (mine, native):
            xi, wi = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
            y = impl.conv(xi, wi, None, cu_seqlens=cu, activation="silu")
            y.float().square().sum().backward()
            grads.append((xi.grad, wi.grad))
        for g_mine, g_native in zip(grads[0], grads[1]):
            if battery.biteq(g_mine, g_native):
                continue
            # against a version-1 conv_sm90 the forward differs in the sign of a zero output in the stated corner,
            # so the gradient of this loss (2 y dy/dx) may differ there in the sign of a zero and nowhere else
            assert _family_recipe() == 1, name
            a, b = g_mine.contiguous().view(torch.int16), g_native.contiguous().view(torch.int16)
            ne = a != b
            assert bool((((a[ne] & 0x7FFF) == 0) & ((b[ne] & 0x7FFF) == 0)).all()), name
        assert bool(torch.isfinite(grads[0][0].float()).all())


def test_the_seam_installs_this_side(monkeypatch):
    from isoexec.ops import _dispatch, _resolve
    from isoexec.ops.gdn import hetero_recipe_conv as recipe
    from isoexec.ops.gdn import trainer
    from isoexec.ops.gdn.hetero_gdn import battery, conv_integration, corpus, reference

    monkeypatch.setenv("ISOEXEC_OP_CLASS", "sm90_100")
    monkeypatch.delenv("ISOEXEC_OP_CLASS_INCOMPLETE", raising=False)
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    trainer._conv_kernel.cache_clear()
    try:
        bound = _resolve.resolve("conv.short", site="test.conv")
        assert (bound.impl, bound.provider) == (recipe.IMPL_ID, "ops.gdn.conv_sm90_100")
        assert _dispatch.backend_module("conv", "integration").install() is True
        x, w, cu, _, _ = corpus.conv_inputs(corpus.conv_cases()[0])
        got = bound.fn(x, w.unsqueeze(1), cu)
        assert battery.biteq(got, reference.conv(x, w, cu)[0])
    finally:
        conv_integration.uninstall()
        trainer._conv_kernel.cache_clear()
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
