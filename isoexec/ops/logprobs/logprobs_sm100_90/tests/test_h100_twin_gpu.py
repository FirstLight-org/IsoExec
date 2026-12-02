"""The Blackwell side's log-softmax battery (``logprobs_sm100_90``). GPU-only: skips without an sm100 device.

NOT YET EXECUTED ANYWHERE: written on a Hopper node. It runs the battery ``logprobs_sm90_100`` runs (one code path,
``ops/logprobs/hetero_logprobs/battery.py``) on the sm_100a build of the same source, and compares the 27B scenarios with
``hetero_logprobs/oracle/h100_logprobs_isoexec.json`` written on Hopper: the cross-device comparison.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="logprobs_sm100_90 runs on sm100 (Blackwell) devices only",
)


def _side():
    from isoexec.ops.logprobs.hetero_logprobs import binding

    return binding.side("sm100")


def test_kernel_equals_the_literal_reference():
    from isoexec.ops.logprobs.hetero_logprobs import battery

    assert battery.reference(_side())["checks"] >= 40


def test_invariance_matrix():
    from isoexec.ops.logprobs.hetero_logprobs import battery

    assert battery.invariance(_side())["checks"] > 100


def test_27b_scenarios_equal_the_hopper_written_bundle():
    from isoexec.ops import _hetero_corpus as C
    from isoexec.ops.logprobs.hetero_logprobs import ORACLE, battery

    assert C.read_bundle(ORACLE) is not None, f"{ORACLE} is missing: nothing to be a twin of"
    out = battery.scenarios(_side())
    print(f"\n[logprobs_sm100_90] 27B SCENARIOS vs H100: {out}")
    assert out["twin_bundle_hashes_compared"] == out["records"] >= 9
