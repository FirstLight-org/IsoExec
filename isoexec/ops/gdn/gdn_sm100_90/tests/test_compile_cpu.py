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
    # the deployed path of this side: the chunk-form sources with their chains on tcgen05, the policy's schedule
    # and the Hopper execution's call surface
    tc = _extension.core_tc()
    assert dict(tc.schedule()) == recipe.module_schedule() and "gdn_core_tc" in built["core_tc"]
    for fn in ("prefill", "decode", "record_layout", "schedule"):
        assert hasattr(tc, fn), fn
    cuobjdump = shutil.which("cuobjdump", path=os.path.join(cpp.CUDA_HOME, "bin"))
    cufilt = shutil.which("cu++filt", path=os.path.join(cpp.CUDA_HOME, "bin"))
    if cuobjdump and cufilt:
        _check_mma_census(cuobjdump, cufilt, hb, _extension, built["core_tc"])
    for fn in ("dot", "ew", "rn", "sweep"):
        assert hasattr(_extension.reference("sm100"), fn), fn
    print(f"\n[gdn sm_100a] compiled and loaded: {built}")


#: The MMA census of the Blackwell-only translation units (kernels/core_sm100: ``_extension.TC_SOURCES`` minus
#: ``HOPPER_SOURCES``), per kernel: ``census_of`` names the Hopper unit whose every kernel the unit also holds with
#: the same census (each wgmma one tcgen05.mma, the mma.sync count unchanged); ``own`` lists every other kernel
#: and its exact counts. A change of these kernels' MMA instructions is deliberate and updates this table.
BLACKWELL_ONLY = {
    # pass 1: the w and u chains as mma.sync K16 steps on register accumulators, no tensor-memory chain
    "core_sm100/wy.cu": {"census_of": None, "own": {
        f"wy_kernel<{save}, {full}>": {"HMMA": 128} for save in ("false", "true") for full in ("false", "true")}},
    # the two-pass sweep: core_sm90/sweep.cu's state and output kernels (included as they are) and the register
    # sweep ms_state_kernel<WPS, NS>, its delta and boundary chains on mma.sync
    "core_sm100/pass2.cu": {"census_of": "core_sm90/sweep.cu", "own": {
        "ms_state_kernel<4, 1>": {"HMMA": 32}, "ms_state_kernel<2, 2>": {"HMMA": 64},
        "ms_state_kernel<1, 4>": {"HMMA": 128}}},
}


def _check_mma_census(cuobjdump, cufilt, hb, _extension, tc_path):
    """Per translation unit and kernel: the units both builds share hold the Hopper build's kernels with every
    wgmma (HGMMA) replaced by one tcgen05.mma (UTCHMMA) and the mma.sync (HMMA) count unchanged; the
    Blackwell-only units hold exactly what BLACKWELL_ONLY states; the Blackwell build has no wgmma at all."""
    import collections
    import re
    import subprocess
    import tempfile

    names = {"HGMMA": "HGMMA", "UTCHMMA": "UTCHMMA", "HMMA.16816.F32.BF16": "HMMA"}
    pat = re.compile(r"\b(HGMMA|UTCHMMA|HMMA\.16816\.F32\.BF16)\b")

    def kernel(mangled):
        demangled = subprocess.run([cufilt, mangled], capture_output=True, text=True, check=True).stdout.strip()
        name = demangled.removeprefix("void ")
        name = name[:name.rindex("(")].split("::")[-1]           # drop the parameters and namespaces
        name = name.replace("(bool)0", "false").replace("(bool)1", "true")
        return name.replace("(int)", "")                          # e.g. ms_state_kernel<4, 1>

    def census(so):        # {unit (source stem): {kernel: Counter}}
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([cuobjdump, "-xelf", "all", so], cwd=d, capture_output=True, check=True)
            out = {}
            for cubin in sorted(os.listdir(d)):
                sass = subprocess.run([cuobjdump, "-sass", os.path.join(d, cubin)], capture_output=True, text=True,
                                      check=True).stdout
                parts = re.split(r"\n\s*Function : (\S+)\n", sass)
                out[cubin.split(".")[0]] = {
                    kernel(f): collections.Counter(names[m] for m in pat.findall(body))
                    for f, body in zip(parts[1::2], parts[2::2])}
            return out

    def stem(src):
        return os.path.splitext(os.path.basename(src))[0]

    tc_units = [s for s in _extension.TC_SOURCES if s.endswith(".cu")]
    hop_units = [s for s in _extension.HOPPER_SOURCES if s.endswith(".cu")]
    assert len({stem(s) for s in tc_units}) == len(tc_units), tc_units
    only = [s for s in tc_units if s not in hop_units]
    assert set(only) == set(BLACKWELL_ONLY), (only, sorted(BLACKWELL_ONLY))
    got = census(tc_path)
    assert set(got) == {stem(s) for s in tc_units}, sorted(got)
    total = sum((c for unit in got.values() for c in unit.values()), collections.Counter())
    assert total["HGMMA"] == 0 and total["UTCHMMA"] > 0 and total["HMMA"] > 0, total

    def as_hopper(c):      # the Hopper census a Blackwell kernel stands for
        return {"HGMMA": c["UTCHMMA"], "HMMA": c["HMMA"]}

    def hop_view(c):
        return {"HGMMA": c["HGMMA"], "HMMA": c["HMMA"]}

    for src, want in BLACKWELL_ONLY.items():
        unit = got[stem(src)]
        own = {k: v for k, v in unit.items() if k in want["own"]}
        assert {k: dict(v) for k, v in own.items()} == {k: dict(v) for k, v in want["own"].items()}, (src, own)
    try:
        hop = census(hb.built_from(_extension.core_hopper()))
    except Exception:  # noqa: BLE001 -- the sm_90a build is another test's subject
        return
    for src in tc_units:
        if src in hop_units:     # shared: kernel for kernel, the Hopper census with each wgmma one tcgen05.mma
            mine, theirs = got[stem(src)], hop[stem(src)]
            assert set(mine) == set(theirs), (src, sorted(set(mine) ^ set(theirs)))
            for k in mine:
                assert as_hopper(mine[k]) == hop_view(theirs[k]), (src, k, mine[k], theirs[k])
        else:                    # Blackwell-only: the stated Hopper unit's kernels plus its own, nothing else
            want = BLACKWELL_ONLY[src]
            base = hop[stem(want["census_of"])] if want["census_of"] else {}
            mine = got[stem(src)]
            assert set(mine) == set(base) | set(want["own"]), (src, sorted(mine))
            for k in base:
                assert as_hopper(mine[k]) == hop_view(base[k]), (src, k, mine[k], base[k])
