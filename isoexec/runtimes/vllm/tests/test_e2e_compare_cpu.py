"""The end-to-end harness without an engine: the prompt manifest is fixed, and the comparer refuses a contract
difference before it counts bits, and counts every kind of bit difference."""

from __future__ import annotations

import copy
import json

import pytest

from isoexec.runtimes.vllm.e2e import compare, prompts

#: The manifest's SHA-256 at format 1: a change of the prompts is a change of every recorded result.
MANIFEST_SHA256 = "b56daec05a07e366b720b5c9fd8434dedcc5734413fef2add28a965a17e58ecf"


def test_the_manifest_is_fixed():
    rows = prompts.prompts()
    assert len(rows) == prompts.GSM8K_COUNT + prompts.RANDOM_COUNT
    assert prompts.manifest_sha256(rows) == MANIFEST_SHA256
    lens = sorted(len(r["ids"]) for r in rows if r["source"] == "random")
    assert (lens[0], lens[-1]) == (prompts.RANDOM_MIN_LEN, prompts.RANDOM_MAX_LEN)
    assert all(prompts.RANDOM_LOW <= t < prompts.RANDOM_HIGH for r in rows if r["source"] == "random" for t in r["ids"])
    assert {r["source"] for r in rows[:16]} == {"gsm8k", "random"}       # every wave mixes the two halves


def _side(tmp_path, name, reqs, **over):
    worker = {"op_class_record": {"twin_class": "t", "recipes": {"mm": {"digest": "a"}}, "d_max": 4, "incomplete": False},
              "switches": {"ISOEXEC_PIK_LEAVES": "4"}, "device": {"name": "B200", "uuid": "GPU-1"}}
    meta = {"arm": "isoexec", "workers": [worker, copy.deepcopy(worker)], "checkpoint": {"shards": {"a": "1"}, "files": {}},
            "prompts": {"sha256": "p"}, "engine": {}, "tree": {"commit": "c", "dirty_digest": None}, "versions": {},
            "format": 2, "checks": [{"label": "greedy:rows", "temperature": 0.0, "seed_base": None, "logprobs": -1,
                                     "max_tokens": 3, "concurrency": 128, "run_sha256": "r"}]}
    for k, v in over.items():
        meta[k] = v
    d = tmp_path / name
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps(meta))
    (d / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))
    return str(d)


def _req(i, ids, lp, rows, sha):
    return {"i": i, "source": "random", "index": i, "prompt_sha256": f"p{i}", "ids": ids, "lp_bits": lp,
            "row_sha256": rows, "sha256": sha}


def test_identical_sides_pass(tmp_path):
    reqs = [_req(0, [1, 2, 3], [7, 8, 9], ["a", "b", "c"], "s0")]
    assert compare.main([_side(tmp_path, "a", reqs), _side(tmp_path, "b", reqs)]) == 0


def test_a_rows_check_equals_an_ids_check_on_tokens_and_bits(tmp_path):
    """logprobs=-1 (gathered path) against logprobs=0 (the head): rows are not compared, tokens and bits are."""
    ids_check = [{"label": "greedy:ids", "temperature": 0.0, "seed_base": None, "logprobs": 0, "max_tokens": 3,
                  "concurrency": 128, "run_sha256": "q"}]
    rows = _side(tmp_path, "a", [_req(0, [1, 2, 3], [7, 8, 9], ["a", "b", "c"], "s0")])
    ids = _side(tmp_path, "b", [_req(0, [1, 2, 3], [7, 8, 9], None, "t0")], checks=ids_check)
    assert compare.main([rows, ids]) == 0
    flipped = _side(tmp_path, "c", [_req(0, [1, 2, 3], [7, 8, 1], None, "t0")], checks=ids_check)
    assert compare.main([rows, flipped]) == 1


def test_a_check_is_selected_by_index_and_format_1_reads_the_same(tmp_path):
    reqs = [_req(0, [1, 2, 3], [7, 8, 9], ["a", "b", "c"], "s0")]
    two = [{"label": "greedy:rows", "temperature": 0.0, "seed_base": None, "logprobs": -1, "max_tokens": 3,
            "concurrency": 128, "run_sha256": "r"},
           {"label": "t1:rows", "temperature": 1.0, "seed_base": 5, "logprobs": -1, "max_tokens": 3,
            "concurrency": 128, "run_sha256": "u"}]
    d = _side(tmp_path, "a", reqs, checks=two)
    (tmp_path / "a" / "requests.r1.jsonl").write_text(json.dumps(reqs[0]) + "\n")
    out = tmp_path / "r.json"
    assert compare.main([d, d + ":1", "--json", str(out)]) == 2          # greedy against a seeded T=1 draw
    assert "the draw differs" in json.loads(out.read_text())["refused"]
    old = _side(tmp_path, "old", reqs, format=1, checks=None, sampling={"temperature": 0.0, "max_tokens": 3, "logprobs": -1},
                check={"concurrency": 128, "run_sha256": "r", "repeats": [{"run_sha256": "r"}]})
    assert compare.main([d, old]) == 0


def test_a_top_k_top_p_draw_is_part_of_the_contract(tmp_path):
    """A check without top-k / top-p fields (written before they existed) drew with both off; a draw with other
    top-k / top-p values is another draw."""
    reqs = [_req(0, [1, 2, 3], [7, 8, 9], ["a", "b", "c"], "s0")]
    base = {"label": "t07:rows", "temperature": 0.7, "seed_base": 5, "logprobs": -1, "max_tokens": 3,
            "concurrency": 128, "run_sha256": "r"}
    a = _side(tmp_path, "a", reqs, checks=[base])
    b = _side(tmp_path, "b", reqs, checks=[dict(base, top_k=0, top_p=1.0)])
    assert compare.main([a, b]) == 0
    c = _side(tmp_path, "c", reqs, checks=[dict(base, label="t07k50p09:rows", top_k=50, top_p=0.9)])
    out = tmp_path / "r.json"
    assert compare.main([a, c, "--json", str(out)]) == 2
    assert "top_k, top_p" in json.loads(out.read_text())["refused"]


def test_every_kind_of_difference_is_counted(tmp_path):
    a = [_req(0, [1, 2, 3], [7, 8, 9], ["a", "b", "c"], "s0"), _req(1, [1, 2, 3], [7, 8, 9], ["a", "b", "c"], "s1"),
         _req(2, [1, 2, 3], [7, 8, 9], ["a", "b", "c"], "s2")]
    b = [_req(0, [1, 5, 3], [7, 6, 9], ["a", "x", "c"], "t0"),                      # tokens diverge at 1
         _req(1, [1, 2, 3], [7, 8, 0], ["a", "b", "c"], "t1"),                      # one logprob bit pattern
         _req(2, [1, 2, 3], [7, 8, 9], ["a", "b", "z"], "t2")]                      # one row hash only
    out = tmp_path / "r.json"
    assert compare.main([_side(tmp_path, "a", a), _side(tmp_path, "b", b), "--json", str(out)]) == 1
    r = json.loads(out.read_text())["bits"]
    assert [d["first"] for d in r["token_diverged"]] == [1]
    assert (r["lp_mismatch_positions"], r["row_mismatch_positions"], r["equal_requests"]) == (1, 1, 0)


@pytest.mark.parametrize("field,value,reason", [
    ("arm", "native", "arm"),
    ("checkpoint", {"shards": {"a": "2"}, "files": {}}, "checkpoint shards"),
    ("prompts", {"sha256": "q"}, "prompt manifests"),
])
def test_a_contract_difference_is_refused_before_bits(tmp_path, field, value, reason):
    reqs = [_req(0, [1], [7], ["a"], "s0")]
    out = tmp_path / "r.json"
    assert compare.main([_side(tmp_path, "a", reqs), _side(tmp_path, "b", reqs, **{field: value}),
                         "--json", str(out)]) == 2
    assert reason in json.loads(out.read_text())["refused"]


def test_a_record_or_switch_difference_is_refused(tmp_path):
    reqs = [_req(0, [1], [7], ["a"], "s0")]
    base = _side(tmp_path, "a", reqs)
    meta = json.loads((tmp_path / "a" / "manifest.json").read_text())
    for name, edit, reason in (("d", lambda w: w["op_class_record"].update(d_max=8), "op_class.d_max"),
                               ("s", lambda w: w["switches"].update(ISOEXEC_PIK_LEAVES="8"), "switches")):
        workers = copy.deepcopy(meta["workers"])
        for w in workers:
            edit(w)
        out = tmp_path / f"{name}.json"
        assert compare.main([base, _side(tmp_path, name, reqs, workers=workers), "--json", str(out)]) == 2
        assert reason in json.loads(out.read_text())["refused"]
