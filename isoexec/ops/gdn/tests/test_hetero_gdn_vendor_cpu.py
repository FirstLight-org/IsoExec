"""The heterogeneous GDN source tree is its manifest's, and its manifest is the stated derivation of the arch
families' sources (no GPU, no build)."""

from __future__ import annotations

import json
import re

import pytest

from isoexec.ops import _hetero_build as hb
from isoexec.ops.gdn.hetero_gdn import KERNELS, TREE, _derive


def test_the_tree_is_exactly_its_manifest_cpu():
    assert hb.verify_tree(TREE) == []
    listed = {rec["file"] for rec in json.loads((TREE / "SOURCES.json").read_text())["files"]}
    on_disk = {str(p.relative_to(KERNELS)) for p in KERNELS.rglob("*") if p.is_file()}
    assert listed == on_disk
    assert {f.split("/")[0] for f in listed} == {"core", "core_sm90", "core_sm100", "conv", "reference", "RECIPE.md"}


def test_every_built_source_is_listed_cpu():
    from isoexec.ops.gdn.hetero_gdn import _extension

    listed = {rec["file"] for rec in _derive.manifest()["files"]}
    for src in (*_extension.CORE_SOURCES, *_extension.HOPPER_SOURCES, *_extension.TC_SOURCES,
                *_extension.CONV_SOURCES, *_extension.REFERENCE_SOURCES):
        assert src in listed, src
    # the Blackwell build is the Hopper sources with exactly the authored core_sm100 files in place of theirs
    swapped = {h: t for h, t in zip(_extension.HOPPER_SOURCES, _extension.TC_SOURCES) if h != t}
    assert swapped == {v: f"core_sm100/{k}" for k, v in _derive.BLACKWELL_AUTHORED.items()}


def test_the_manifest_records_the_commit_of_every_origin_cpu():
    """The portable core is the sm100 family's source at the commit the class branched from; the Hopper-side
    core and the conv are the sm90 families' at the schedule-policy commit."""
    man = _derive.manifest()
    assert man["isoexec_edits"] == _derive.EDITS
    assert man["origin"]["portable"]["commit"] == _derive.PORTABLE_COMMIT
    assert man["origin"]["policy"]["commit"] == _derive.POLICY_COMMIT
    want = {"core": ("isoexec/ops/gdn/gdn_cpr_sm100/csrc/", _derive.PORTABLE_COMMIT),
            "core_sm90": ("isoexec/ops/gdn/gdn_cpr_sm90/csrc/", _derive.POLICY_COMMIT),
            "conv": ("isoexec/ops/gdn/conv_sm90/csrc/", _derive.POLICY_COMMIT)}
    seen = {key: 0 for key in want}
    for rec in man["files"]:
        top = rec["file"].split("/")[0]
        authored = top in ("reference", "RECIPE.md", "core_sm100") or rec["file"] in {f"core_sm90/{n}" for n in _derive.HOPPER_AUTHORED}
        if authored:    # written for the class: the literal reference, the stated programs, the tcgen05 primitives
            assert rec["origin"] is None and rec["origin_commit"] is None
            continue
        base, commit = want[top]
        assert rec["origin"] == base + rec["file"].split("/", 1)[1] and rec["origin_commit"] == commit, rec
        seen[top] += 1
    assert seen == {"core": len(_derive.CORE_FILES), "core_sm90": len(_derive.HOPPER_FILES),
                    "conv": len(_derive.CONV_FILES)}


def test_the_tree_is_the_stated_derivation_of_the_arch_families_cpu():
    """Every core / core_sm90 / conv file re-derived from its origin at the recorded commit (read from the git
    object store; skipped where the commits are not available, e.g. an export without history)."""
    out = _derive.check()
    assert out["differs"] == [], out
    total = len(_derive.CORE_FILES) + len(_derive.HOPPER_FILES) + len(_derive.CONV_FILES)
    assert out["checked"] + len(out["origin_unavailable"]) == total == 29
    if out["origin_unavailable"]:
        pytest.skip(f"{len(out['origin_unavailable'])} origins are not in this checkout's object store")


def _origin(sub: str, name: str) -> str:
    base, commit, _ = _derive.ORIGINS[sub]
    try:
        return _derive.origin(commit, f"{base}/{name}").decode()
    except _derive.OriginUnavailable as e:
        pytest.skip(str(e))


def test_the_portable_core_is_the_sm100_family_with_the_policy_program_cpu():
    """Outside recipe.cuh's constants, bindings.cu's readback and decode.cu's literal +0 coefficients, a portable
    file is its origin with one token renamed: the arithmetic text is the arch family's."""
    for name in _derive.CORE_FILES:
        back = (KERNELS / "core" / name).read_text()
        if name == "decode.cu":
            for old, new in ((_derive.C2_OLD, _derive.C2_NEW),):
                assert new in back, new[:40]
                back = back.replace(new, old)
        if name == "bindings.cu":
            back = back.replace(_derive.BIND_NEW, _derive.BIND_OLD)
        back = back.replace("gdn_hetero", "gdn_cpr_sm100")
        if name == "recipe.cuh":
            back = back.replace(_derive.RECIPE_NEW.replace("gdn_hetero", "gdn_cpr_sm100"), _derive.RECIPE_OLD)
        assert back == _origin("core", name), name


def test_the_hopper_core_is_the_sm90_family_at_the_policy_commit_cpu():
    """Outside recipe.cuh's constants and the schedule readback, a Hopper-side file is the policy-aligned sm90
    family's with its prefixes renamed: no arithmetic token differs from what that family runs."""
    for name in _derive.HOPPER_FILES:
        want = re.sub(r"gdn_cpr(?!_sm100)", "gdn_hsm90", _origin("core_sm90", name).replace("gdn_cpr_sm90", "gdn_hetero_sm90"))
        mine = (KERNELS / "core_sm90" / name).read_text()
        if name == "recipe.cuh":
            new = _derive.RECIPE_NEW.replace("gdn_hetero", "gdn_hsm90").replace("bindings.cu reads", "prefill.cu reads")
            assert new in mine
            mine = mine.replace(new, _derive.RECIPE_OLD.replace("gdn_cpr_sm100", "gdn_hsm90"))
        if name == "prefill.cu":
            assert mine.endswith(_derive.HOP_SCHEDULE_FN)
            mine = mine[: -len(_derive.HOP_SCHEDULE_FN)].rstrip("\n")
            want = want.rstrip("\n")
        if name == "bindings.cpp":
            mine = mine.replace(_derive.HOP_BIND_DECL_NEW, _derive.HOP_BIND_DECL_OLD).replace(
                _derive.HOP_BIND_NEW, _derive.HOP_BIND_OLD)
        for file, old, new in _derive.TC_EDITS:     # the tcgen05 alternatives: each keeps the origin's text
            if file == name:
                assert mine.count(new) == 1, (name, old[:40])
                mine = mine.replace(new, old)
        assert mine == want, name
    # without the flag the preprocessor leaves exactly the origin's statements: every edit is `#if ... #else
    # <origin> #endif` or an `#if ... #endif` insertion
    for file, old, new in _derive.TC_EDITS:
        if file == "tile.cuh":
            continue
        rest = new
        while "#if GDN_CHAINS_TCGEN05\n" in rest:
            a = rest.index("#if GDN_CHAINS_TCGEN05\n")
            b = rest.index("#endif\n", a)
            block = rest[a:b]
            kept = block[block.index("#else\n") + 6:] if "#else\n" in block else ""
            rest = rest[:a] + kept + rest[b + 7:]
        assert rest == old, (file, old[:40])


def test_the_conv_is_the_sm90_family_at_the_policy_commit_cpu():
    for name in _derive.CONV_FILES:
        assert (KERNELS / "conv" / name).read_text().replace("conv_hetero", "conv_sm90") == _origin("conv", name), name
    # the policy's tap chain: seeded with +0 (conv_sm90 6ad605ce), stated in the class's recipe module
    assert "float acc = 0.f;" in (KERNELS / "conv" / "common.cuh").read_text()


def test_the_hopper_gate_battery_is_the_sm90_family_s_rebound_cpu():
    """``hetero_gdn/tests_hopper`` is ``gdn_cpr_sm90/tests`` at the policy commit with its imports rebound to the
    Hopper execution: no assertion of the family's battery is edited."""
    from isoexec.ops.gdn.hetero_gdn.tests_hopper import _derive as tests

    out = tests.check()
    assert out["differs"] == [], out
    if out["origin_unavailable"]:
        pytest.skip(out["origin_unavailable"])
    assert out["checked"] == len(tests.FILES) == 13
    for old, new in tests.EDITS:
        assert "import" in old or old.endswith("(") or old.endswith("tests."), old       # rebindings only
        assert "assert" not in new
