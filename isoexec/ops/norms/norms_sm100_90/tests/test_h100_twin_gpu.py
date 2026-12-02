"""The Blackwell side's norm battery (``norms_sm100_90``). GPU-only: skips without an sm100 device.

NOT YET EXECUTED ANYWHERE: this file was written on a Hopper node. It runs the battery ``norms_sm90_100`` runs
(``ops/norms/hetero_norms/battery.py``, one code path for both sides) on the sm_100a build of the same source:
the literal CPU reference, the invariance matrix, and the 27B scenarios against
``hetero_norms/oracle/h100_norms_isoexec.json``, which the Hopper side wrote -- the cross-device comparison. A
mismatch there is this side refusing the twin claim. ``test_compile_cpu.py`` next to it compiles the sm_100a
extension on any host.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="norms_sm100_90 runs on sm100 (Blackwell) devices only",
)


def _side():
    from isoexec.ops.norms.hetero_norms import binding

    return binding.side("sm100")


def test_kernels_equal_the_literal_reference():
    from isoexec.ops.norms.hetero_norms import battery

    out = battery.reference(_side())
    print(f"\n[norms_sm100_90] REFERENCE: {out}")
    assert out["checks"] >= 20


def test_invariance_matrix():
    from isoexec.ops.norms.hetero_norms import battery

    out = battery.invariance(_side())
    print(f"\n[norms_sm100_90] INVARIANCE: {out}")
    assert out["checks"] > 150


def test_27b_scenarios_equal_the_hopper_written_bundle():
    from isoexec.ops import _hetero_corpus as C
    from isoexec.ops.norms.hetero_norms import ORACLE, battery

    assert C.read_bundle(ORACLE) is not None, f"{ORACLE} is missing: nothing to be a twin of"
    out = battery.scenarios(_side())
    print(f"\n[norms_sm100_90] 27B SCENARIOS vs H100: {out}")
    assert out["twin_bundle_hashes_compared"] == out["records"] > 15
