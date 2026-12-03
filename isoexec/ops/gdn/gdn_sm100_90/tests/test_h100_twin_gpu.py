"""The Blackwell side's battery for ``gdn_sm100_90``. GPU-only: skips without an sm100 device.

Written on a Hopper node (8xH100), where the sm_100a extensions compile and load (``test_compile_cpu.py``) and the
SAME source, built for sm_90a, passes the same battery. First run on a B200 at kernel tree 3453bb3ccc0c07b9, the
full tier: steps 1, 2 and 4 pass; step 3 refused the committed bundle only because it names the previous tree's
recipe digests (the tree moved by a Blackwell-only fix in ``tc.cuh``), and with that one check set aside every
hash of it was reproduced. The H100 rewrites the bundle for this tree.

It runs the battery ``gdn_sm90_100`` runs (``hetero_gdn/battery.py``, one code path for both sides) on the
kernels built for sm_100a, in the order a run on a B200 should be read:

1. the K16 instruction alone on ten operand classes, then the scalar sweeps (every scalar function of the
   recipes on all 2^32 bit patterns), against the Hopper fingerprints -- ``mma.sync.m16n8k16``, libdevice
   ``expf`` / ``log1pf`` and the MUFU-backed ``__frsqrt_rn`` / ``__fdividef``;
2. the kernels against the literal reference ON THIS DEVICE (order, placement, pruning, launch structure);
3. the kernels against the Hopper-written twin bundle (``oracle/h100_gdn_isoexec.json``): the cross-device
   comparison. A mismatch there, with 1 and 2 clean, is ``mma.sync.m16n8k16`` differing between the two
   devices on some operand of the corpus -- this side refusing the twin claim;
4. the invariance matrix and the seam.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from isoexec.ops.gdn.hetero_gdn.tests._gate import BLACKWELL, tier  # noqa: E402

pytestmark = BLACKWELL


def test_the_kernels_under_test_are_this_trees_sm100_build():
    from isoexec.ops import _hetero_build as hb
    from isoexec.ops.gdn.gdn_sm100_90 import ops, spec
    from isoexec.ops.gdn.hetero_gdn import TREE, battery

    info = battery.device_info()
    key = hb.tree_digest(str(TREE))[:16]
    assert (spec.ARCH, info["arch"], info["capability"][0]) == ("sm100", "sm100", 10)
    assert "sm100" in info["core_built_from"] and key in info["core_built_from"], info["core_built_from"]
    assert ops.available() and dict(ops.extension().schedule()) == battery.recipe.module_schedule()
    print(f"\n[gdn_sm100_90] {info}")


def test_the_k16_instruction_equals_the_hopper_fingerprints():
    """The tensor-core instruction alone, on integer-generated operands: the first thing to read on a B200. A
    difference in a finite class refutes the twin claim at its root; ``raw-any`` (inf / NaN operands) is outside
    the recipe's stated domain and is reported apart."""
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    bundle = corpus.twin_bundle()
    assert bundle is not None, f"{corpus.TWIN_BUNDLE} is missing: nothing to be a twin of"
    got = battery.mma_probe(progress=print)
    for cls, rec in got.items():
        assert rec["in"] == bundle["mma"][cls]["in"], f"{cls}: the probe operands are not portable to this host"
    bad = [cls for cls, rec in got.items() if rec["out"] != bundle["mma"][cls]["out"]]
    assert [c for c in bad if c != "raw-any"] == [], f"mma.sync m16n8k16 differs from Hopper on FINITE operands: {bad}"
    assert bad == [], "mma.sync m16n8k16 differs from Hopper on non-finite operands only (class raw-any)"


def test_the_scalar_sweeps_equal_the_hopper_fingerprints():
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    bundle = corpus.twin_bundle()
    assert bundle is not None, f"{corpus.TWIN_BUNDLE} is missing: nothing to be a twin of"
    got = battery.scalar_sweeps(progress=print, selfcheck=True)
    assert got == bundle["sweeps"], {fn: (got[fn][:16], bundle["sweeps"][fn][:16]) for fn in got
                                    if got[fn] != bundle["sweeps"].get(fn)}


def test_the_kernels_match_the_literal_reference_on_this_device():
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    out = battery.reference_corpus(tier(), progress=print)
    hashes = out.pop("hashes")
    print(f"\n[gdn_sm100_90] REFERENCE: {out}")
    assert out["failed"] == 0 and out["cases"] >= 3
    bundle = corpus.twin_bundle()
    assert bundle is not None
    for name, rec in hashes.items():    # the reference itself, across devices
        assert bundle["gdn"][name] == rec, f"{name}: this device's REFERENCE differs from Hopper's"
    assert battery.reference_initial_state(progress=print) == {"checks": 6, "failed": 0, "execution": "portable"}


def test_the_kernels_equal_the_hopper_written_bundle():
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    out = battery.compare(progress=print)
    print(f"\n[gdn_sm100_90] vs H100: {out}")
    assert out["failed"] == 0 and out["twin_bundle_hashes_compared"] >= 3 * len(corpus.cases())


def test_invariance_matrix():
    from isoexec.ops.gdn.hetero_gdn import battery

    out = battery.invariance(tier(), progress=print)
    print(f"\n[gdn_sm100_90] INVARIANCE: {out}")
    assert out["failed"] == 0 and out["checks"] > (2500 if tier() == "full" else 300)
    assert [s.split(":")[0] for s in out["tp_layouts"]] == ["tp8", "tp4", "tp2", "tp1"]


def test_the_seam_resolves_to_this_side_and_the_backward_runs(monkeypatch):
    from isoexec.ops import _dispatch, _op_class, _resolve
    from isoexec.ops.gdn import hetero_recipe as recipe
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    monkeypatch.setenv("ISOEXEC_OP_CLASS", "sm100_90")
    monkeypatch.delenv("ISOEXEC_OP_CLASS_INCOMPLETE", raising=False)
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    try:
        bound = _resolve.resolve("gdn.core", site="test.gdn")
        assert (bound.impl, bound.provider) == (recipe.IMPL_ID, "ops.gdn.gdn_sm100_90")
        assert _op_class.record()["recipes"]["gdn"]["digest"] == recipe.digest()
        inp = corpus.inputs(corpus.case("geometry/tp4/normal"))
        want = battery.oneshot(inp)[0]
        q = inp.q.clone().requires_grad_(True)
        out = bound.fn(q, inp.k, inp.v, inp.a, inp.b, inp.A_log, inp.dt_bias, inp.cu)
        assert out.requires_grad and battery.biteq(out.detach(), want)
        out.float().square().sum().backward()
        assert bool(torch.isfinite(q.grad.float()).all()) and float(q.grad.float().abs().max()) > 0
    finally:
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
