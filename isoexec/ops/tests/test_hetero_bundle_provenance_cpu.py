"""A twin bundle re-keyed without a Hopper rerun says so itself.

The H100 bundles of the portable ops (``_hetero_corpus.write_bundle``: suite, recipe, env, records) are keyed by the
recipe digest of the source they were written under; the GQA twin bundle (``hetero_attn/corpus.write_twin_bundle``:
suite, recipe, schedule, spans) by ``recipe.sources``, the digest of its two kernel trees, one bundle for every span;
the GDN twin bundle (``hetero_gdn/battery.write_bundle``: recipe, conv_recipe, gdn, conv, sweeps, mma) by
``recipe.recipe_digest``, and it names a second recipe, the short convolution's ``conv_recipe.recipe_digest`` (both
hash the one kernel tree), whose re-key its note carries in ``conv``. When a later change provably leaves the sm_90a build's
machine code alone (sm_90a SASS identical between the two trees), the bundle may be re-keyed to the new digest
without re-running it on H100, and then it carries a top-level ``provenance`` note: the digest the H100 run was
written under, the digest it was re-keyed to, the date, that the hashes were not re-run on H100, and the basis.

``compare_bundle`` reads only ``recipe`` and ``records`` (``battery.scenarios``: ``recipe`` and ``spans``), so the note
changes no comparison; ``write_bundle`` (``write_twin_bundle``) writes a fresh document, so a Hopper rerun replaces
the bundle and drops the note. This test keeps a note complete and
in step with its bundle (a second re-key must update it: the earlier re-keys move to ``previous_rekeys``, and a
re-key whose sm_90a build gains kernels that build never launches lists them in ``basis.added_functions``)."""
import json
import re
from pathlib import Path

OPS = Path(__file__).resolve().parents[1]
NOTE = {"note", "rekeyed_on", "written_under_digest", "rekeyed_to_digest", "hashes_rerun_on_h100", "basis"}
BASIS = {"claim", "op", "functions", "sass_identical_functions", "tree_a", "tree_b", "toolkit", "built_on", "method",
         "b200_twin_hashes_equal"}
HEX24 = r"[0-9a-f]{24}"


def _key(doc):
    """The digest a bundle is keyed by: ``recipe.digest`` (records), ``recipe.sources`` (spans: the GQA twin bundle),
    ``recipe.recipe_digest`` (the GDN twin bundle)."""
    if {"suite", "recipe", "records"} <= set(doc) and "digest" in doc["recipe"]:
        return doc["recipe"]["digest"]
    if {"suite", "recipe", "spans"} <= set(doc) and "sources" in doc["recipe"]:
        return doc["recipe"]["sources"]
    if _GDN <= set(doc) and "recipe_digest" in doc["recipe"]:
        return doc["recipe"]["recipe_digest"]
    return None


_GDN = {"recipe", "conv_recipe", "gdn", "conv", "sweeps", "mma"}


def _second_key(doc):
    """The GDN twin bundle's second recipe digest (the short convolution's), else None."""
    return doc["conv_recipe"]["recipe_digest"] if _GDN <= set(doc) else None


def _corpus_bundles():
    for path in sorted(OPS.rglob("oracle/*.json")):
        doc = json.loads(path.read_text())
        if isinstance(doc, dict) and _key(doc) is not None:
            yield path, doc


def test_the_scan_sees_the_corpus_bundles():
    names = {path.name for path, _ in _corpus_bundles()}
    assert {"h100_norms_isoexec.json", "h100_mlp_act_isoexec.json", "h100_attn_isoexec.json",
            "h100_gdn_isoexec.json"} <= names, sorted(names)


def test_a_rekeyed_bundle_carries_a_complete_note():
    for path, doc in _corpus_bundles():
        note = doc.get("provenance")
        if note is None:
            continue
        where = path.relative_to(OPS)
        assert NOTE <= set(note) <= NOTE | {"previous_rekeys", "conv"}, (where, sorted(set(note) ^ NOTE))
        assert note["hashes_rerun_on_h100"] is False, where
        assert note["rekeyed_to_digest"] == _key(doc), f"{where}: re-keyed again without updating the note"
        second = _second_key(doc)
        assert ("conv" in note) == (second is not None), f"{where}: the conv digest's re-key belongs in note.conv"
        if second is not None:
            conv = note["conv"]
            assert set(conv) == {"written_under_digest", "rekeyed_to_digest"}, (where, sorted(conv))
            assert conv["rekeyed_to_digest"] == second, f"{where}: conv re-keyed again without updating the note"
            assert re.fullmatch(HEX24, conv["written_under_digest"]), where
            assert conv["written_under_digest"] != conv["rekeyed_to_digest"], where
        assert re.fullmatch(HEX24, note["written_under_digest"]), where
        assert note["written_under_digest"] != note["rekeyed_to_digest"], where
        chain = [note["written_under_digest"]] + [r["digest"] for r in note.get("previous_rekeys", [])]
        for r in note.get("previous_rekeys", []):
            assert set(r) == {"digest", "on", "commit"} and re.fullmatch(HEX24, r["digest"]), (where, r)
        assert len(set(chain + [note["rekeyed_to_digest"]])) == len(chain) + 1, f"{where}: a digest repeats"
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", note["rekeyed_on"]), where
        assert "NOT RE-RUN ON H100" in note["note"], where
        basis = note["basis"]
        assert BASIS <= set(basis) <= BASIS | {"added_functions"}, (where, sorted(set(basis) ^ BASIS))
        added = basis.get("added_functions")
        if added is not None:
            assert set(added) == {"count", "kernel", "launched_on_sm90", "why"} and added["count"] > 0, where
            assert added["launched_on_sm90"] is False and added["why"], where
        assert basis["claim"] == "sm_90a SASS identical", where
        assert basis["sass_identical_functions"] == basis["functions"] > 0, where
        assert note["written_under_digest"] in basis["tree_a"] and note["rekeyed_to_digest"] in basis["tree_b"], where
