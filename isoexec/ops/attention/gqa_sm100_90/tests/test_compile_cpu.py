"""Compile and load the sm_100a (Blackwell) extensions of the heterogeneous class on any host: no GPU is needed
to build or import them, only to run them. This is the one thing a Hopper node can check about the Blackwell side.

Minutes of nvcc when the build cache is cold, so it runs only on request: ISOEXEC_HETERO_COMPILE_TESTS=1.
"""

from __future__ import annotations

import os
import shutil

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("ISOEXEC_HETERO_COMPILE_TESTS") != "1",
                                reason="set ISOEXEC_HETERO_COMPILE_TESTS=1 to compile the sm_100a extensions")


def test_sm100_extensions_compile_and_load():
    pytest.importorskip("torch")
    import torch.utils.cpp_extension as cpp

    if not cpp.CUDA_HOME or shutil.which("nvcc", path=os.path.join(cpp.CUDA_HOME, "bin")) is None:
        pytest.skip("no CUDA toolkit (nvcc) on this host")
    from isoexec.ops import _hetero_build as hb
    from isoexec.ops.attention.hetero_attn import TREE, binding

    built = binding.side("sm100").build_all()
    assert set(built) == {"arch", "decode", "reference"}
    key = hb.tree_digest(str(TREE))[:16]
    for name, path in built.items():
        assert os.path.isfile(path) and "sm100" in path and key in path, (name, path)
    print(f"\n[attn sm_100a] compiled and loaded: {built}")
