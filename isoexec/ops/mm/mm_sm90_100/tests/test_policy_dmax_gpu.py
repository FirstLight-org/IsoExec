"""The schedule policy's configuration for every declared d_max other than the default (1, 2, 4, 16) on the 27B
row-parallel weights, Hopper side: entry == literal reference, every TP degree's tree == the one-device root,
every hash == the committed H100 bundle ``oracle/h100_gemm_isoexec_dmax.json`` (the Blackwell side's twin
target). GPU-only (skips without an sm90 device)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="mm_sm90_100 runs on sm90 (Hopper) devices only",
)


def test_27b_row_parallel_weights_at_every_other_declared_d_max():
    from isoexec.ops.mm.hetero_gemm import battery, binding, corpus

    assert corpus.OTHER_D_MAXES == (1, 2, 4, 16)
    assert corpus.twin_bundle(corpus.OTHER_D_MAXES) is not None, "oracle/h100_gemm_isoexec_dmax.json is missing"
    out = battery.scenarios(binding.side("sm90"), d_maxes=corpus.OTHER_D_MAXES)
    print(f"\n[mm_sm90_100] 27B SCENARIOS, OTHER d_max: {out}")
    assert out["records"] == 32 and out["twin_bundle_hashes_compared"] > 200
