"""Blackwell side: the schedule policy's configuration for every declared d_max other than the default reproduces
the hashes the Hopper side committed (``oracle/h100_gemm_isoexec_dmax.json``). GPU-only (skips without an sm100
device); it has not run anywhere yet."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="mm_sm100_90 runs on sm100 (Blackwell) devices only",
)


def test_reproduces_the_h100_hashes_at_every_other_declared_d_max():
    from isoexec.ops.mm.hetero_gemm import battery, binding, corpus

    assert corpus.twin_bundle(corpus.OTHER_D_MAXES) is not None, "oracle/h100_gemm_isoexec_dmax.json is missing"
    out = battery.scenarios(binding.side("sm100"), d_maxes=corpus.OTHER_D_MAXES)
    print(f"\n[mm_sm100_90] H100 TWIN, OTHER d_max: {out}")
    assert out["records"] == 32 and out["twin_bundle_hashes_compared"] > 200
