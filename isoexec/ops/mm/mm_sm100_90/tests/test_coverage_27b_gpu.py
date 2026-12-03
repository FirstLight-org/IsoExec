"""Blackwell side: the 27B deployment's coverage set (``corpus.COVERAGE``: column TP shards, decode Ms of both decode
tile heights, prefill Ms to 8192, row-parallel nodes at the declared d_max 4) is TP-invariant and matches the literal
reference on B200, and -- once the Hopper side has written ``oracle/h100_gemm_isoexec_cov27b.json``
(``python -m isoexec.ops.mm.hetero_gemm.corpus --write-coverage`` on an sm90 device) -- every hash equals Hopper's.
Until then its records are reported pending. GPU-only (skips without an sm100 device)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="mm_sm100_90 runs on sm100 (Blackwell) devices only",
)


def test_the_27b_coverage_set_is_tp_invariant_and_equals_the_hopper_hashes_when_written():
    from isoexec.ops.mm.hetero_gemm import battery, binding, corpus

    out = battery.coverage(binding.side("sm100"))
    print(f"\n[mm_sm100_90] 27B COVERAGE: {out}")
    assert out["records"] == 67 and out["checks"] > 100
    if corpus.coverage_bundle() is None:
        assert out["pending_h100"] == out["records"]
    else:
        assert out["pending_h100"] == 0 and out["h100_hashes_compared"] > 400
