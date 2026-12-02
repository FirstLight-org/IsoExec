"""The heterogeneous op class's vendored kernels are the upstream bytes, and the recipe modules publish what
the vendored sources and the committed Blackwell hash bundles say."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess

import pytest

from isoexec.ops import _hetero_build as hb
from isoexec.ops.attention import hetero_attn, hetero_recipe as attn_recipe
from isoexec.ops.mm import hetero_gemm, hetero_recipe as mm_recipe

TREES = {"gemm": hetero_gemm.TREE, "attn": hetero_attn.TREE}
UPSTREAM_COMMIT = "53bdbadcfdfeab35c2408bb9d63cffaac36b18c0"


def _git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


@pytest.mark.parametrize("name", sorted(TREES))
def test_every_vendored_file_is_the_upstream_blob(name):
    tree = TREES[name]
    manifest = hb.manifest(tree)
    assert manifest["upstream"]["commit"] == UPSTREAM_COMMIT
    assert manifest["isoexec_edits"] == [], "the class binds upstream's kernels; an edit is a recipe change"
    assert len(manifest["files"]) >= 20
    for rec in manifest["files"]:
        data = (tree / "kernels" / rec["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == rec["sha256"], rec["file"]
        assert _git_blob(data) == rec["git_blob"], rec["file"]
        assert rec["upstream_path"] == f"kernels/{rec['file']}"
    assert hb.verify_tree(tree) == []


@pytest.mark.parametrize("name", sorted(TREES))
def test_an_edited_or_extra_file_is_named(name, tmp_path):
    import shutil

    copy = tmp_path / "tree"
    shutil.copytree(TREES[name], copy)
    first = hb.manifest(copy)["files"][0]["file"]
    with open(copy / "kernels" / first, "ab") as f:
        f.write(b"\n")
    (copy / "kernels" / "extra.cu").write_text("// not upstream\n")
    assert hb.verify_tree(copy) == [first, "unlisted:extra.cu"]
    hb.tree_digest.cache_clear()
    assert hb.tree_digest(str(copy)) != hb.tree_digest(str(TREES[name]))
    with pytest.raises(RuntimeError, match="differ from SOURCES.json"):
        hb.build("x", "sm90", copy, (first,))


def test_the_trees_are_tracked_whole():
    """Every vendored file is committed (a file .gitignore swallowed would be missing on the other host)."""
    root = hetero_gemm.TREE.parents[3]
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", "--",
                              *(str(t / "kernels" / r["file"]) for t in TREES.values() for r in hb.manifest(t)["files"])],
                             capture_output=True, text=True)
    except FileNotFoundError:
        pytest.skip("git unavailable")
    if "not a git repository" in out.stderr:
        pytest.skip("not a git checkout")
    assert out.returncode == 0, out.stderr[-2000:]


def test_numerics_profile_is_one_tuple():
    assert mm_recipe.NUMERICS_FLAGS == attn_recipe.NUMERICS_FLAGS == hb.NUMERICS_FLAGS
    for arch in ("sm90", "sm100"):
        flags = hb.cuda_flags(arch, "c++20")
        assert all(f in flags for f in hb.NUMERICS_FLAGS)
        assert not any("fast-math" in f or "fast_math" in f for f in flags)
    assert f"-gencode=arch=compute_90a,code=sm_90a" in hb.cuda_flags("sm90", "c++20")
    assert f"-gencode=arch=compute_100a,code=sm_100a" in hb.cuda_flags("sm100", "c++20")


def test_gemm_recipe_reads_the_vendored_policy():
    segments = hb.vendored_module(hetero_gemm.TREE, "gemm/segments.py")
    assert segments.POLICY_VERSION == mm_recipe.UPSTREAM_POLICY_VERSION
    assert segments.table_digest() == mm_recipe.UPSTREAM_TABLE_DIGEST
    # the class rule is NOT upstream's: it never reads N
    assert {mm_recipe.column_segments(k) for k in (8, 5120, 17408)} == {1}
    assert mm_recipe.row_segments(6144) == mm_recipe.row_segments(17408) == mm_recipe.ROW_LEAVES == 8
    assert mm_recipe.rank_segments(6144, 1) == (8, 768)
    assert mm_recipe.rank_segments(6144, 8) == (1, 768)
    assert mm_recipe.rank_segments(17408, 4) == (2, 2176)
    for bad in (lambda: mm_recipe.row_segments(6144 + 16), lambda: mm_recipe.rank_segments(6144, 3),
                lambda: mm_recipe.column_segments(5124)):
        with pytest.raises(mm_recipe.RecipeError):
            bad()


def test_attention_recipe_reads_the_vendored_policy():
    segments = hb.vendored_module(hetero_attn.TREE, "attention/segments.py")
    assert segments.seg_for() == segments.SEG_D128 == attn_recipe.SEG_KEYS
    assert segments.KEY_TILE == attn_recipe.KEY_TILE == 128
    for border in (0, 1, 8191, 8192, 8193, 16384, 16385):
        assert segments.segment_count(border, attn_recipe.SEG_KEYS) == attn_recipe.segment_count(border)
    assert attn_recipe.refuse_reason(128, 8, 2) is None
    # recipe v2 (IsoExec's extension of the vendored v1): the 27B model's full attention -- 24 x 4 heads of 256,
    # 12 x 2 and 6 x 1 on its TP ranks -- is served; these two lines used to assert that it refuses.
    assert attn_recipe.refuse_reason(256, 24, 4) is None and attn_recipe.refuse_reason(128, 24, 4) is None
    assert attn_recipe.refuse_reason(256, 12, 2) is None and attn_recipe.refuse_reason(256, 6, 1) is None
    assert attn_recipe.KEY_TILES == {128: segments.KEY_TILE, 256: 64} and attn_recipe.PAGE_MULTIPLE % 128 == 0
    assert "head dim 64" in attn_recipe.refuse_reason(64, 8, 2)
    assert "Hq / Hkv = 5" in attn_recipe.refuse_reason(128, 10, 2)
    assert attn_recipe.refuse_reason(128, 8, 3) is not None
    # the vendored dense kernels (the rectangle path) stay what upstream published: head dim 128, packed ratios
    assert attn_recipe.rectangle_refuse_reason(128, 8, 2) is None
    assert "head dim 256" in attn_recipe.rectangle_refuse_reason(256, 24, 4)
    assert "24/4" in attn_recipe.rectangle_refuse_reason(128, 24, 4)


def test_scale_log2_bits_is_the_ieee_single_product():
    np = pytest.importorskip("numpy")

    def upstream(scale):  # kernels/attention/api.py::scale_log2_bits
        s = np.float32(scale) * np.float32(1.4426950408889634)
        return int(np.array([s], dtype=np.float32).view(np.uint32)[0])

    assert struct.unpack("<I", struct.pack("<f", 1.4426950408889634))[0] == 0x3FB8AA3B
    for scale in (128 ** -0.5, 256 ** -0.5, 0.5, 1.0, 0.01, 1 / 3, 0.0883883, 7.25e-3, 1e-20, 3e20):
        assert attn_recipe.scale_log2_bits(scale) == upstream(scale), scale
    oracle = json.loads(hetero_attn.ORACLE.read_text())["records"]
    assert len(oracle) == 152
    for cid, rec in oracle.items():
        assert f"{attn_recipe.scale_log2_bits(rec['softmax_scale']):08x}" == rec["scale_log2_bits"], cid


def test_oracle_bundles_are_the_committed_blackwell_runs():
    for path, n in ((hetero_gemm.ORACLE, 557), (hetero_attn.ORACLE, 152)):
        bundle = json.loads(path.read_text())
        assert bundle["source"]["commit"] == UPSTREAM_COMMIT
        assert bundle["source"]["path"].startswith("kernels/results/b200/")
        assert bundle["env"]["sm"] == "100" and "B200" in bundle["env"]["gpu"]
        assert len(bundle["records"]) == n
    gemm = json.loads(hetero_gemm.ORACLE.read_text())["records"]
    # the corpus holds both segment counts the class runs: S = 1 and a forced S = 8 with K % 128 == 0
    assert sum(1 for r in gemm.values() if r.get("S", 1) == 1) > 300
    assert sum(1 for r in gemm.values() if r.get("S") == 8 and r["K"] % 128 == 0) >= 40
    for r in gemm.values():
        assert r["out_ref_bf16"] == r["out_fast_bf16"] and r["out_ref_fp32"] == r["out_fast_fp32"]


def test_digests_cover_the_constants_and_the_sources(monkeypatch):
    for recipe in (mm_recipe, attn_recipe):
        before = recipe.digest()
        assert len(before) == 24 and int(before, 16) >= 0
        recipe.digest.cache_clear()
        monkeypatch.setattr(recipe, "constants", lambda c=recipe.constants(): {**c, "probe": 1})
        assert recipe.digest() != before
        monkeypatch.undo()
        recipe.digest.cache_clear()
        recipe.source_digest.cache_clear()
        monkeypatch.setattr(hb, "tree_digest", lambda tree: "0" * 64)
        assert recipe.digest() != before
        monkeypatch.undo()
        recipe.digest.cache_clear()
        recipe.source_digest.cache_clear()
        assert recipe.digest() == before
    assert mm_recipe.digest() != attn_recipe.digest()
