"""Compile and load the sm_100a (Blackwell) GDN extensions of the heterogeneous class on any host: no GPU is
needed to build or import them, only to run them. This is the one thing a Hopper node can check about the
Blackwell side.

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
    from isoexec.ops.gdn import hetero_recipe as recipe
    from isoexec.ops.gdn.gdn_sm100_90 import ops
    from isoexec.ops.gdn.hetero_gdn import TREE, _extension

    built = ops.build_all()
    assert set(built) == {"core", "conv", "reference", "core_tc"}
    key = hb.tree_digest(str(TREE))[:16]
    for name, path in built.items():
        assert os.path.isfile(path) and "sm100" in path and key in path, (name, path)
    # the loaded sm_100a module was compiled with the policy's schedule and has the whole call surface
    core = _extension.core("sm100")
    assert dict(core.schedule()) == recipe.module_schedule()
    # (record_layout() asks the driver for occupancy and needs a device: not called here)
    for fn in ("prefill", "prefill_prepared", "decode", "decode_rows", "record_layout"):
        assert hasattr(core, fn), fn
    # the deployed path of this side: the chunk-form sources with their chains on tcgen05, the policy's schedule,
    # the Hopper execution's call surface -- and, instruction for instruction, the Hopper build's census with
    # every wgmma replaced by one tcgen05.mma (UTCHMMA) and the mma.sync count unchanged
    tc = _extension.core_tc()
    assert dict(tc.schedule()) == recipe.module_schedule() and "gdn_core_tc" in built["core_tc"]
    for fn in ("prefill", "decode", "record_layout", "schedule"):
        assert hasattr(tc, fn), fn
    cuobjdump = shutil.which("cuobjdump", path=os.path.join(cpp.CUDA_HOME, "bin"))
    if cuobjdump:
        import collections
        import re
        import subprocess

        def census(path):
            sass = subprocess.run([cuobjdump, "-sass", path], capture_output=True, text=True, check=True).stdout
            return collections.Counter(re.findall(r"\b(HGMMA|UTCHMMA|HMMA\.16816\.F32\.BF16)\b", sass))

        got = census(built["core_tc"])
        assert got["HGMMA"] == 0 and got["UTCHMMA"] > 0 and got["HMMA.16816.F32.BF16"] > 0, got
        try:
            hop = census(hb.built_from(_extension.core_hopper()))
        except Exception:  # noqa: BLE001 -- the sm_90a build is another test's subject
            hop = None
        if hop is not None:
            assert got["UTCHMMA"] == hop["HGMMA"] and got["HMMA.16816.F32.BF16"] == hop["HMMA.16816.F32.BF16"], (got, hop)
    for fn in ("dot", "ew", "rn", "sweep"):
        assert hasattr(_extension.reference("sm100"), fn), fn
    print(f"\n[gdn sm_100a] compiled and loaded: {built}")

