"""Compile and load the sm_100a RoPE / q/k-norm extension on any host and compare the two targets' PTX.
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
    from isoexec.ops.attention import hetero_recipe_rope as recipe
    from isoexec.ops.attention.rope_sm100_90 import ops

    path = ops.build()
    assert os.path.isfile(path) and "sm100" in path and recipe.source_digest()[:16] in path
    print(f"\n[rope sm_100a] compiled and loaded: {path}")


#: The family's device table builder (fp64 libdevice cos / sin). The class never calls it: its table is built on
#: the CPU and pinned by SHA-256 (``hetero_rope/table.py``; ``test_recipe_cpu.py`` runs the class's table path with
#: this kernel's entry point removed). Measured with nvcc 13.0: its sm_100a PTX has two ``add.rn.f64`` where the
#: sm_90a PTX has two ``fma.rn.f64``, i.e. the two targets do NOT compile it to the same rounded operations.
FAMILY_TABLE_BUILDER = "table_kernel"


def test_both_targets_do_the_same_floating_point_work():
    """The kernels the class runs contain no approximate instruction at all and, per kernel, the same rounded
    instructions on both targets: equal counts, or equal up to one factor where a loop is unrolled differently
    (the weight-gradient folds and fp16 partials only). The one kernel that differs in kind is the family's device
    table builder, which the class does not use."""
    _toolkit()
    from isoexec.ops import _hetero_source as hs
    from isoexec.ops.attention import hetero_recipe_rope as recipe

    qk = hs.compare_targets(recipe.CSRC, ["qknorm.cu"], include_cccl=True)
    print(f"\n[qknorm sm_90a vs sm_100a PTX] kernels={qk['kernels']} fp_instructions={qk['fp_instructions']} "
          f"approx={qk['approx']} differing_counts={len(qk['differing'])} differing_shape={qk['differing_shape']}")
    assert qk["kernels"] >= 10 and qk["approx"] == [] and qk["differing_shape"] == [] and qk["differing_kinds"] == []
    # only weight-gradient kernels (fold / fp16 partials): never a forward kernel, never the input gradient
    assert all("qknorm_dw_" in k for k in qk["differing"]), qk["differing"]
    rope = hs.compare_targets(recipe.CSRC, ["rope.cu"], include_cccl=True)
    print(f"\n[rope sm_90a vs sm_100a PTX] {rope}")
    used = [k for k in rope["differing"] if FAMILY_TABLE_BUILDER not in k]
    assert rope["approx"] == [] and used == [], used
