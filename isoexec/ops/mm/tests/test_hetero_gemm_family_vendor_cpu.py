"""The plain SM90 family's GEMM kernel inside the heterogeneous op class: a VENDORED copy at one commit
(``hetero_gemm/csrc/mm_sm90``), launched as a Hopper-side plan for S = 1 (``plans.py`` kind ``m<cfg>``).

What is pinned here, without a GPU: the copy's text is the origin commit's, byte for byte; the class builds the
copy with the flags the family used at that commit and never loads ``ops/mm/mm_sm90``; the copy is outside the
tree the recipe digest covers; and the plan kind exists for one segment only. That the plans write the recipe's
bits is the GPU lane's (``mm_sm90_100/tests/test_plans_gpu.py``, ``test_b200_oracle_gpu.py``).
"""

from __future__ import annotations

import inspect
import re
import subprocess
from pathlib import Path

import pytest

from isoexec.ops import _hetero_build as hb
from isoexec.ops.mm import hetero_gemm
from isoexec.ops.mm.hetero_gemm import binding, plans

REPO = Path(binding.__file__).resolve().parents[4]


def _git(*args: str) -> bytes | None:
    """``git <args>`` in this checkout, or None when git, the repository or the object is not there."""
    try:
        done = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def _origin() -> dict:
    origin = binding.family_manifest()["origin"]
    if _git("cat-file", "-e", origin["commit"] + "^{commit}") is None:
        pytest.skip(f"origin commit {origin['commit'][:12]} is not in this checkout (the manifest's SHA-256s are "
                    f"still checked by test_the_copy_is_what_the_manifest_lists)")
    return origin


def test_the_copy_is_what_the_manifest_lists():
    man = binding.family_manifest()
    assert binding.verify_family() == []
    assert re.fullmatch(r"[0-9a-f]{40}", man["origin"]["commit"]) and man["isoexec_edits"] == []
    listed = {rec["file"] for rec in man["files"]}
    assert set(man["build"]["sources"]) <= listed and all(f.endswith(".cu") for f in man["build"]["sources"])
    assert {f for f in listed if f.endswith(".cu")} == set(man["build"]["sources"])   # every TU is compiled
    assert all(rec["origin"] == f"{man['origin']['path']}/{rec['file']}" for rec in man["files"])


def test_the_vendored_text_equals_the_origin_commit():
    origin = _origin()
    man = binding.family_manifest()
    for rec in man["files"]:
        blob = _git("show", f"{origin['commit']}:{rec['origin']}")
        assert blob is not None, rec["origin"]
        assert blob == (binding.FAMILY / rec["file"]).read_bytes(), f"{rec['file']} differs from {origin['commit'][:12]}"
    at_commit = _git("ls-tree", "--name-only", origin["commit"], origin["path"] + "/")
    assert at_commit is not None
    assert {Path(p).name for p in at_commit.decode().split()} == {rec["file"] for rec in man["files"]}   # nothing left behind


def test_the_copy_is_built_with_the_flags_the_family_used_at_that_commit():
    origin = _origin()
    ext_py = _git("show", f"{origin['commit']}:{str(Path(origin['path']).parent)}/_extension.py")
    cache_py = _git("show", f"{origin['commit']}:isoexec/ops/build_cache.py")
    assert ext_py is not None and cache_py is not None
    extra = re.search(r"EXTRA_CUDA_FLAGS = \(([^)]*)\)", ext_py.decode())
    numerics = re.search(r"NUMERICS_FLAGS = \(([^)]*)\)", cache_py.decode())
    family_flags = set(re.findall(r'"([^"]+)"', extra.group(1))) | set(re.findall(r'"([^"]+)"', numerics.group(1)))
    ours = set(hb.cuda_flags("sm90", "c++17", binding.FAMILY_FLAGS))
    assert family_flags <= ours, family_flags - ours
    assert {"--ftz=false", "--fmad=false", "-DCUTLASS_ENABLE_GDC_FOR_SM90"} <= ours
    assert binding.family_manifest()["build"]["cuda_flags_beyond_the_class_profile"] == list(binding.FAMILY_FLAGS)


def test_the_class_never_loads_the_live_family():
    for mod in (binding, plans):
        src = inspect.getsource(mod)
        assert "import mm_sm90" not in src and "mm_sm90 import" not in src and "mm_sm90._extension" not in src
    build = inspect.getsource(binding.Side.family_ext)
    assert "verify_family()" in build and "family_digest()" in build and 'owned=' in build


def test_the_copy_is_outside_the_recipe_digest():
    """``kernels/`` is the program both devices run and its bytes are the recipe digest's; a Hopper-only launch
    plan is ownership. Vendoring the family kernel must not move the digest a Blackwell peer compares."""
    kernels = (hetero_gemm.TREE / "kernels").resolve()
    assert kernels not in binding.FAMILY.resolve().parents
    assert hb.verify_tree(hetero_gemm.TREE) == []


def test_family_plans_are_one_segment_on_whole_k_tiles():
    assert plans.parse("m9") == ("family", 9, 1, 0) and plans.parse("m9:4") == ("family", 9, 4, 0)
    assert plans.parse("m9:2:1") == ("family", 9, 2, 1)
    with pytest.raises(ValueError):
        plans.parse("m9:1:0:3")
    assert plans.family_ok(16480, 5120, 1, False) and plans.family_ok(5120, 4352, 1, True)
    assert not plans.family_ok(5120, 4352, 2, True)        # S > 1 is the class kernels' tree, never the family's
    assert not plans.family_ok(1030, 5120, 1, False)       # unaligned N stays on the class's padded path
    assert not plans.family_ok(16480, 5128, 1, False)      # a K tail stays on the class kernel
    assert plans.family_candidates(64, 16480, 5120, 2, False, object()) == []
    assert plans.family_candidates(64, 16480, 5120, 1, False, None) == []


def test_the_owned_fp32_tiles_use_the_vendored_template_unchanged():
    """``f<id>`` plans: IsoExec-owned FP32-node builds of family tiles (``csrc/plan_family_f32.cu``). The source
    instantiates the vendored ``Gemm<>`` with ElementD = float and defines no kernel of its own."""
    src = (binding.CSRC / binding.FAMILY_F32_SOURCE).read_text()
    assert '#include "mm_sm90/mm_sm90_config.cuh"' in src
    assert "Gemm<128, 128, 2, 1, KPP, EPP, float, 0>" in src and "Gemm<128, 128, 1, 1, KPP, EPP, float, 0>" in src
    assert "__global__" not in src and "wgmma" not in src and "__fadd_rn" not in src
    assert binding.FAMILY_F32_SOURCE not in {rec["file"] for rec in binding.family_manifest()["files"]}
    assert plans.parse("f0") == ("family_f32", 0, 1, 0) and plans.parse("f1:1:2") == ("family_f32", 1, 1, 2)

    class Two:
        @staticmethod
        def num_tiles():
            return 2

    assert plans.family_f32_candidates(8192, 5120, 1536, 1, True, Two) == ["f0", "f1"]
    assert plans.family_f32_candidates(8192, 5120, 1536, 1, False, Two) == []     # an FP32 node only
    assert plans.family_f32_candidates(8192, 5120, 1536, 2, True, Two) == []      # one segment only
    assert plans.family_f32_candidates(64, 5120, 1536, 1, True, Two) == []        # 128-row tiles: not decode M
