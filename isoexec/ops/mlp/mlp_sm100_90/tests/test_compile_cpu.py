"""Compile and load the sm_100a ``mlp.act`` extension on any host and compare the two targets' PTX.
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


def test_sm100_extension_compiles_and_loads():
    _toolkit()
    from isoexec.ops.mlp import hetero_recipe as recipe
    from isoexec.ops.mlp.mlp_sm100_90 import ops

    path = ops.build()
    assert os.path.isfile(path) and "sm100" in path and recipe.source_digest()[:16] in path
    print(f"\n[mlp.act sm_100a] compiled and loaded: {path}")


def test_both_targets_do_the_same_floating_point_work():
    _toolkit()
    from isoexec.ops import _hetero_source as hs
    from isoexec.ops.mlp import hetero_recipe as recipe

    out = hs.compare_targets(recipe.CSRC, ["silu_mul.cu"])
    print(f"\n[mlp.act sm_90a vs sm_100a PTX] {out}")
    # the vector kernels: the same count of every rounded instruction on both targets; the scalar-fallback
    # kernels: the same counts times one factor (sm_100a unrolls that loop four times plus a remainder copy)
    assert out["kernels"] >= 2 and out["differing_shape"] == [] and out["differing_kinds"] == []
    assert all("scalar" in k for k in out["differing"])
    assert set(out["approx"]) == {"ex2.approx.ftz.f32"} <= hs.MUFU_IDENTICAL
