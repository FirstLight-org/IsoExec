"""Compile and load the sm_100a log-softmax extensions on any host and compare the two targets' PTX.
Runs only on request: ISOEXEC_HETERO_COMPILE_TESTS=1."""

from __future__ import annotations

import os
import shutil

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("ISOEXEC_HETERO_COMPILE_TESTS") != "1",
                                reason="set ISOEXEC_HETERO_COMPILE_TESTS=1 to compile the sm_100a extensions")


def _toolkit():
    pytest.importorskip("torch")
    import torch.utils.cpp_extension as cpp

    if not cpp.CUDA_HOME or shutil.which("nvcc", path=os.path.join(cpp.CUDA_HOME, "bin")) is None:
        pytest.skip("no CUDA toolkit (nvcc) on this host")


def test_sm100_extensions_compile_and_load():
    _toolkit()
    from isoexec.ops.logprobs import hetero_recipe as recipe
    from isoexec.ops.logprobs.hetero_logprobs.binding import side
    from isoexec.ops.logprobs.logprobs_sm100_90 import ops

    path = ops.build()
    assert os.path.isfile(path) and "sm100" in path and recipe.source_digest()[:16] in path
    shard = side("sm100").build_shard().__file__
    assert os.path.isfile(shard) and "logprobs_shard-sm100" in shard
    print(f"\n[logprobs sm_100a] compiled and loaded: {path} ; {shard}")


def test_both_targets_do_the_same_floating_point_work():
    """Per kernel, both targets use the same set of rounded / approximate instructions, and the only
    hardware-approximate ones are ``ex2`` (inside libdevice ``expf``) and the fp64 ``rcp`` seed (inside libdevice
    ``log``), both measured identical on H100 and B200.

    The static COUNTS differ for most of these kernels: nvcc peels and duplicates their strip and shard loops
    differently per target (sm_90a 983 PTX lines for one merge kernel, sm_100a 745), so equal counts cannot be
    asserted here. The kernel-by-kernel equality claim rests on the Hopper-written bundle
    (``test_h100_twin_gpu.py``), not on this screen."""
    _toolkit()
    from isoexec.ops import _hetero_source as hs
    from isoexec.ops.logprobs import hetero_recipe as recipe

    for unit in ("logprobs.cu", "shard_sample.cu"):
        out = hs.compare_targets(recipe.CSRC, [unit], include_cccl=True)
        print(f"\n[logprobs {unit} sm_90a vs sm_100a PTX] kernels={out['kernels']} fp_instructions={out['fp_instructions']} "
              f"approx={out['approx']} differing_counts={len(out['differing'])} differing_kinds={out['differing_kinds']}")
        assert out["kernels"] >= 8 and out["differing_kinds"] == []
        assert {"ex2.approx.ftz.f32", "rcp.approx.ftz.f64"} <= set(out["approx"]) <= hs.MUFU_IDENTICAL
