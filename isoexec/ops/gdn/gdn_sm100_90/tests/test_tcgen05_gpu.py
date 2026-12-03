"""The Blackwell side's deployed GDN path: the chunk-form execution with its chains on tcgen05. GPU-only: skips
without an sm100 device.

Written on a Hopper node (8xH100), where the sources compile and load for sm_100a (``test_compile_cpu.py``) and the
SAME sources with the chains on wgmma pass these batteries on an H100. On a B200 the chain protocol as first
written hung every chunk-form launch (``hetero_gdn/kernels/core_sm90/tc.cuh``: the commit's full-warp elect, a
completion barrier re-initialised per chain); with it fixed (kernel tree 3453bb3ccc0c07b9) every test here passes
on a B200 at the full tier.

Read a run on a B200 in this order (each step assumes the ones before it):

0. ``python -m isoexec.ops.gdn.hetero_gdn.tc_facts.run --report`` -- the device facts the tcgen05 chains rest
   on, one PASS/FAIL line each with the failing operands (the first test below runs the same thing);
1. the tcgen05 execution against the literal reference ON THIS DEVICE, and the reference against Hopper's;
2. the tcgen05 execution against the portable mma.sync source on this device (every entry of the side);
3. both against the Hopper-written twin bundle (``test_h100_twin_gpu.py`` holds the portable source's half);
4. the invariance matrix of the tcgen05 execution, and its record: the pool means the same bytes on both sides.
"""

from __future__ import annotations

import io

import pytest

torch = pytest.importorskip("torch")

from isoexec.ops.gdn.hetero_gdn.tests._gate import BLACKWELL, tier  # noqa: E402

pytestmark = BLACKWELL


def test_0_the_device_facts_under_the_tcgen05_chains_hold():
    from isoexec.ops.gdn.hetero_gdn.tc_facts import run

    out = io.StringIO()
    summary = run.run(report=True, out=out)
    print(out.getvalue())
    assert summary["tcgen05"] and summary["failed"] == 0, out.getvalue()


def test_the_deployed_path_is_the_tcgen05_build_of_this_tree():
    from isoexec.ops import _hetero_build as hb
    from isoexec.ops.gdn.gdn_sm100_90 import engine_state, ops
    from isoexec.ops.gdn.hetero_gdn import TREE, _extension, battery, ops_hopper

    assert battery.executions() == ("tcgen05", "portable") and set(ops.EXECUTIONS) == {"tcgen05", "portable"}
    built = hb.built_from(ops.extension())
    assert ops.extension() is _extension.core_tc() and "gdn_core_tc" in built and "sm100" in built
    assert hb.tree_digest(str(TREE))[:16] in built
    assert ops.prefill is ops_hopper.prefill and ops.decode is ops_hopper.decode and ops.CprState is ops_hopper.CprState
    layout = ops.record_layout()
    assert (layout["format"], layout["bytes"]) == (ops_hopper.RECORD_FORMAT, ops_hopper.RECORD_BYTES)
    assert engine_state.HopperGDN.OPS is ops_hopper


def test_the_tcgen05_execution_matches_the_literal_reference_on_this_device():
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    out = battery.reference_corpus(tier(), progress=print, which="tcgen05")
    hashes = out.pop("hashes")
    print(f"\n[gdn_sm100_90] REFERENCE (tcgen05): {out}")
    assert out["failed"] == 0 and out["cases"] >= 3 and out["execution"] == "tcgen05"
    bundle = corpus.twin_bundle()
    assert bundle is not None
    for name, rec in hashes.items():
        assert bundle["gdn"][name] == rec, f"{name}: this device's REFERENCE differs from Hopper's"
    assert battery.reference_initial_state(progress=print, which="tcgen05") == {"checks": 6, "failed": 0, "execution": "tcgen05"}


def test_the_tcgen05_execution_equals_the_portable_source_on_this_device():
    from isoexec.ops.gdn.hetero_gdn import battery

    out = battery.cross_execution(progress=print)
    print(f"\n[gdn_sm100_90] CROSS-EXECUTION: {out}")
    assert out["failed"] == 0 and out["executions"] == ["tcgen05", "portable"] and out["checks"] >= 12 * out["shapes"]


def test_the_tcgen05_execution_equals_the_hopper_written_bundle():
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    bundle = corpus.twin_bundle()
    assert bundle is not None, f"{corpus.TWIN_BUNDLE} is missing: nothing to be a twin of"
    got = battery.gdn_hashes(progress=print, which="tcgen05")
    assert set(got) == set(bundle["gdn"])
    assert all("out" in bundle["gdn"][name] for name in got)
    bad = [name for name in got if any(got[name][k] != bundle["gdn"][name][k] for k in got[name] if k in bundle["gdn"][name])]
    assert not bad, f"tcgen05 execution differs from the H100 bundle on {len(bad)} cases: {bad[:6]}"


def test_invariance_matrix_of_the_tcgen05_execution():
    from isoexec.ops.gdn.hetero_gdn import battery

    out = battery.invariance(tier(), progress=print, which="tcgen05")
    print(f"\n[gdn_sm100_90] INVARIANCE (tcgen05): {out}")
    assert out["failed"] == 0 and out["checks"] > (1500 if tier() == "full" else 300) and out["execution"] == "tcgen05"
