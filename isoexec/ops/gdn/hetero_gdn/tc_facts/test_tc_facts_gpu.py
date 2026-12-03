"""The device facts, on the device this process has: mma.sync facts on sm_90a, mma.sync + tcgen05 on sm_100a."""

import io

import pytest
import torch

from isoexec.ops.gdn.hetero_gdn.tc_facts import run

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10),
                                reason="needs an sm_90a or sm_100a device")


def test_every_fact_holds_on_this_device():
    out = io.StringIO()
    summary = run.run(report=True, cases=8, out=out)
    print(out.getvalue())
    assert summary["failed"] == 0, out.getvalue()
    assert summary["tcgen05"] == (run.device_arch() == "sm100")
