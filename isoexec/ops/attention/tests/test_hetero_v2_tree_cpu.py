"""The heterogeneous attention's second kernel tree (``hetero_attn/v2``): IsoExec-MODIFIED copies of the vendored
upstream kernels. The upstream tree stays byte-identical (``ops/tests/test_hetero_vendor_cpu.py``); here every
file must say what it is -- unmodified, modified (from which upstream bytes, and why) or new -- and the manifest
must match the disk, so a kernel edit without a stated reason fails on CPU."""

from __future__ import annotations

import hashlib
import json

from isoexec.ops import _hetero_build as hb
from isoexec.ops.attention import hetero_attn, hetero_recipe as recipe

V1 = json.loads((hetero_attn.TREE / "SOURCES.json").read_text())
V2 = json.loads((hetero_attn.TREE_V2 / "SOURCES.json").read_text())


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_manifest_matches_the_disk_and_every_file_states_its_provenance():
    assert hb.verify_tree(hetero_attn.TREE_V2) == []          # listed sha256 == disk, nothing unlisted
    upstream = {r["file"]: r for r in V1["files"]}
    assert V2["upstream"] == V1["upstream"]
    counts = {"unmodified": 0, "modified": 0, "new": 0}
    for rec in V2["files"]:
        path = hetero_attn.TREE_V2 / "kernels" / rec["file"]
        assert _sha(path) == rec["sha256"], rec["file"]
        counts[rec["status"]] += 1
        src = upstream.get(rec["file"])
        if rec["status"] == "new":
            assert src is None and len(rec["reason"]) > 20, rec["file"]
            continue
        assert src is not None and rec["upstream_sha256"] == src["sha256"] and rec["upstream_path"] == src["upstream_path"]
        # the upstream bytes it was copied from are the vendored tree's, still on disk
        assert _sha(hetero_attn.TREE / "kernels" / rec["file"]) == rec["upstream_sha256"], rec["file"]
        if rec["status"] == "unmodified":
            assert rec["sha256"] == rec["upstream_sha256"] and "reason" not in rec, rec["file"]
        else:
            assert rec["status"] == "modified" and rec["sha256"] != rec["upstream_sha256"], rec["file"]
            assert len(rec["reason"]) > 20 and "TODO" not in rec["reason"], rec["file"]
    assert counts["modified"] + counts["new"] > 0
    print(f"\n[hetero_attn/v2] {counts}")


def test_the_recipe_digest_covers_both_trees(tmp_path, monkeypatch):
    before = recipe.digest()
    real = hb.tree_digest
    for tree in (recipe.TREE, recipe.TREE_V2):
        recipe.digest.cache_clear()
        recipe.source_digest.cache_clear()
        monkeypatch.setattr(hb, "tree_digest", lambda t, tree=tree: "0" * 64 if t == str(tree) else real(t))
        assert recipe.digest() != before, tree
    monkeypatch.setattr(hb, "tree_digest", real)
    recipe.digest.cache_clear()
    recipe.source_digest.cache_clear()
    assert recipe.digest() == before


def test_the_page_contract_is_a_multiple_of_the_key_tile():
    from isoexec.ops.attention.gqa_sm100_90 import integration as blackwell
    from isoexec.ops.attention.gqa_sm90_100 import integration as hopper

    assert recipe.PAGE_MULTIPLE % recipe.KEY_TILE == 0
    assert hopper.PAGE_MULTIPLE == blackwell.PAGE_MULTIPLE == recipe.PAGE_MULTIPLE
    assert hopper.KV_CACHE_LAYOUTS == blackwell.KV_CACHE_LAYOUTS == ("LBNHC",)
