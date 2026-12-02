"""Compile and load the sm_100a (Blackwell) norm extension on any host, and compare the two targets' PTX: the
only things a Hopper node can check about the Blackwell side. No GPU is needed to build or import the extension,
only to run it.

Minutes of nvcc when the build cache is cold, so it runs only on request: ISOEXEC_HETERO_COMPILE_TESTS=1.
"""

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


def test_sm100_extension_compiles_and_loads():
    _toolkit()
    from isoexec.ops import _hetero_source as hs
    from isoexec.ops.norms import hetero_recipe as recipe
    from isoexec.ops.norms.norms_sm100_90 import ops

    path = ops.build()
    assert os.path.isfile(path) and "sm100" in path and recipe.source_digest()[:16] in path
    assert str(hs.build_dir("norms", "sm100", recipe.source_digest())) in path
    print(f"\n[norms sm_100a] compiled and loaded: {path}")


def test_both_targets_do_the_same_floating_point_work():
    """Per forward kernel, the sm_90a and sm_100a PTX hold the same count of every rounded / approximate
    instruction, and the only hardware-approximate instructions are ones measured identical on H100 and B200.
    The backward unit (outside the recipe) must use the same set of instructions per kernel; nvcc unrolls its
    weight-gradient fold loop differently per target, which changes static counts only."""
    _toolkit()
    from isoexec.ops import _hetero_source as hs
    from isoexec.ops.norms import hetero_recipe as recipe

    fwd = hs.compare_targets(recipe.CSRC, ["launch_fwd.cu"])
    print(f"\n[norms forward, sm_90a vs sm_100a PTX] {fwd}")
    assert fwd["kernels"] > 100 and fwd["differing"] == []
    assert set(fwd["approx"]) == {"ex2.approx.ftz.f32", "rsqrt.approx.ftz.f32"} <= hs.MUFU_IDENTICAL
    bwd = hs.compare_targets(recipe.CSRC, ["launch_bwd.cu"])
    print(f"\n[norms backward, sm_90a vs sm_100a PTX] {bwd}")
    assert bwd["differing_kinds"] == [] and set(bwd["approx"]) <= hs.MUFU_IDENTICAL
