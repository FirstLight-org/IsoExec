"""The Hopper side's oracle: ``gdn_sm90_100``'s kernels against the literal reference of ``hetero_gdn_cpr_v1``.

GPU-only: skips without an sm90 device. The reference (``hetero_gdn/reference.py``) is the stated DAG, one
explicitly rounded operation at a time; the kernels must reproduce it bit for bit on the fixed corpus (every
length around a block and chunk boundary, ragged packs, long sequences, extreme gates, zeros, subnormals, large
magnitudes). ``ISOEXEC_HETERO_GDN_TIER=full`` runs the whole corpus (the default is the smoke subset).

What this establishes for the Blackwell host: the hashes in ``hetero_gdn/oracle/h100_gdn_isoexec.json`` are the
reference's, not merely the Hopper kernels' -- ``gdn_sm100_90/tests/test_h100_twin_gpu.py`` must reproduce them.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from isoexec.ops.gdn.hetero_gdn.tests._gate import EXECUTIONS, HOPPER, tier  # noqa: E402

pytestmark = HOPPER

#: This side binds two executions of the recipe (``hetero_gdn/hopper.py``): each is held to the reference.
BOTH = pytest.mark.parametrize("execution", EXECUTIONS)


def test_the_kernels_under_test_are_this_trees_sm90_build():
    from isoexec.ops import _hetero_build as hb
    from isoexec.ops.gdn.gdn_sm90_100 import ops, spec
    from isoexec.ops.gdn.hetero_gdn import TREE, battery

    info = battery.device_info()
    key = hb.tree_digest(str(TREE))[:16]
    assert (spec.ARCH, info["arch"], info["capability"][0]) == ("sm90", "sm90", 9)
    assert "sm90" in info["core_built_from"] and key in info["core_built_from"], info["core_built_from"]
    assert ops.available() and ops.extension() is battery._extension.core_hopper()
    assert ops.EXECUTIONS["portable"].extension() is battery._extension.live_core()
    hopper_from = hb.built_from(ops.extension())
    assert "gdn_core_wg" in hopper_from and "sm90" in hopper_from and key in hopper_from, hopper_from
    for mod in (ops.extension(), battery._extension.live_core()):       # one schedule, both executions
        assert dict(mod.schedule()) == battery.recipe.module_schedule()
    assert battery.executions() == EXECUTIONS == ("hopper", "portable")
    print(f"\n[gdn_sm90_100] {info}; hopper execution built from {hopper_from}")


@BOTH
def test_the_kernels_match_the_literal_reference(execution):
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    out = battery.reference_corpus(tier(), progress=print, which=execution)
    out.pop("hashes")
    print(f"\n[gdn_sm90_100] REFERENCE ({execution}): {out}")
    want = len(corpus.cases()) if tier() == "full" else sum(c.tier == "smoke" for c in corpus.cases())
    assert out["failed"] == 0 and out["cases"] == want and out["checks"] >= 4 * want
    assert out["chunks"] >= (900 if tier() == "full" else 70) and out["execution"] == execution


@BOTH
def test_continuation_from_a_loaded_state_matches_the_reference(execution):
    from isoexec.ops.gdn.hetero_gdn import battery

    out = battery.reference_initial_state(progress=print, which=execution)
    assert out == {"checks": 6, "failed": 0, "execution": execution}


def test_the_two_executions_agree_on_the_crossover_shapes():
    """The portable execution is this side's witness: around each execution's plan rules the Hopper and the
    portable execution give equal bits, through the stateless forward, the side's entry, the trainer forward
    with its saves, and prefill + decode."""
    from isoexec.ops.gdn.hetero_gdn import battery

    out = battery.cross_execution(progress=print)
    print(f"\n[gdn_sm90_100] CROSS-EXECUTION: {out}")
    assert out["failed"] == 0 and out["executions"] == ["hopper", "portable"]
    assert out["checks"] >= 12 * out["shapes"]


def test_the_scalar_sweeps_are_the_sums_of_their_elementwise_results():
    from isoexec.ops.gdn.hetero_gdn import battery

    out = battery.scalar_sweeps(progress=print, selfcheck=True)
    assert set(out) == set(battery.SWEEPS) and len(set(out.values())) == len(battery.SWEEPS)


def test_the_instruction_probe_covers_its_classes():
    """The K16 probe the other device compares first: every class repeats here, only ``raw-any`` feeds non-finite
    operands, and the classes meant to overflow / stay finite do."""
    from isoexec.ops.gdn.hetero_gdn import battery

    out = battery.mma_probe(progress=print)
    assert tuple(out) == battery.MMA_CLASSES and len({r["out"] for r in out.values()}) == len(out)
    for cls in ("normal", "wide-exponents", "cancelling", "subnormal-operands", "zeros", "seeded-finite", "raw-mantissa"):
        assert out[cls]["nonfinite_results"] == 0, cls
    assert out["huge"]["nonfinite_results"] > 0 and out["raw-any"]["nonfinite_results"] > 0


def test_this_side_reproduces_the_twin_bundle_it_wrote():
    """The committed bundle is what the Blackwell host compares with; it must still be what Hopper computes."""
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    assert corpus.twin_bundle() is not None, f"{corpus.TWIN_BUNDLE} is missing: write it on an sm90 device"
    out = battery.compare(progress=None)
    print(f"\n[gdn_sm90_100] TWIN BUNDLE (self): {out}")
    assert out["failed"] == 0 and out["twin_bundle_hashes_compared"] >= 3 * len(corpus.cases())
    assert "H100" in out["written_by"] and out["executions"] == ["hopper", "portable"]      # both were hashed


def test_the_twin_bundle_hashes_are_the_references():
    """A bundle entry is trusted by the other device only because the literal reference produced the same bits
    here: for the smoke cases, recompute the reference and compare its hashes with the bundle's."""
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    bundle = corpus.twin_bundle()
    assert bundle is not None
    for execution in EXECUTIONS:
        out = battery.reference_corpus("smoke", which=execution)
        for name, rec in out["hashes"].items():
            assert bundle["gdn"][name] == rec, (execution, name)
