"""Independent CPU counterexamples for round 2; no GPU or framework imports."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cases
import compare
import fixture
import rowstore

V = 7


@pytest.fixture(autouse=True)
def small_model_vocab(monkeypatch):
    monkeypatch.setattr(cases, "MODEL_VOCAB", V)


def make_case(root: Path, name: str, values: np.ndarray, shard_rows: int = 256) -> Path:
    directory = root / name
    writer = rowstore.RowWriter(directory / "rows", values.shape[1], shard_rows=shard_rows)
    writer.append(values)
    writer.close()
    (directory / "tokens.json").write_text(json.dumps({
        "prompt_ids": [1, 2], "output_ids": [3] * values.shape[0],
    }))
    return directory


def test_same_short_vocab_is_refused(tmp_path):
    values = np.ones((2, V - 1), dtype=np.float32)
    result = compare.compare_pair(make_case(tmp_path, "a", values), make_case(tmp_path, "b", values))
    assert result.status == "refused" and not result.enabled_pass


def test_different_vocab_is_refused(tmp_path):
    result = compare.compare_pair(make_case(tmp_path, "a", np.ones((2, V), dtype=np.float32)),
                                  make_case(tmp_path, "b", np.ones((2, V - 1), dtype=np.float32)))
    assert result.status == "refused" and not result.valid_measurement


def test_std_with_large_mean_and_small_spread(tmp_path):
    a = np.full((3, V), -float(2 ** 16), dtype=np.float32)
    b = np.full_like(a, -1.0)
    b[::2] = np.float32(-1.001)
    result = compare.compare_pair(make_case(tmp_path, "a", a), make_case(tmp_path, "b", b))
    differences = np.abs(a.astype(np.float64) - b.astype(np.float64))
    assert result.abs_diff["std"] == pytest.approx(float(differences.std()), rel=1e-10, abs=1e-14)


def test_writer_never_concatenates_more_than_a_shard(tmp_path, monkeypatch):
    values = np.arange(1025 * V, dtype=np.float32).reshape(1025, V)
    copied_rows = []
    concatenate = np.concatenate
    def tracked(arrays, *args, **kwargs):
        copied_rows.append(sum(array.shape[0] for array in arrays))
        return concatenate(arrays, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(rowstore.np, "concatenate", tracked)
        case = make_case(tmp_path, "a", values)
    assert max(copied_rows) <= 256
    actual = np.concatenate([rows for _, rows in rowstore.iter_rows(rowstore.open_rows(case / "rows"))])
    np.testing.assert_array_equal(actual, values)


def test_second_writer_cannot_replace_published_rows(tmp_path):
    path = tmp_path / "shared"
    first = rowstore.RowWriter(path, V)
    with pytest.raises(FileExistsError):
        rowstore.RowWriter(path, V)
    first.append(np.ones((1, V), dtype=np.float32))
    first.close()


def pair_item():
    result = compare.Result(status="compared", valid_measurement=True, enabled_pass=True, bit_equal=True)
    return {"inference_runtime": "vllm", "scoring_runtime": "megatron", "mode": "enabled",
            "inference_case": "vllm-enabled-base", "scoring_case": "megatron-enabled-base", **asdict(result)}


def test_duplicate_matrix_cells_are_refused(tmp_path):
    item = pair_item()
    failed = {**item, "bit_equal": False, "enabled_pass": False, "bit_mismatch_elements": 1}
    (tmp_path / "pair-a.json").write_text(json.dumps(failed))
    (tmp_path / "pair-b.json").write_text(json.dumps(item))
    with pytest.raises(ValueError, match="duplicate"):
        compare.build_matrices(tmp_path)


def test_reference_case_builds_inference_consistency_table(tmp_path):
    item = pair_item()
    item.pop("scoring_case")
    item.pop("scoring_runtime")
    item["reference_case"] = "vllm-enabled-tp2"
    (tmp_path / "pair-reference.json").write_text(json.dumps(item))
    tables = compare.build_matrices(tmp_path)
    assert tables["vllmxvllm-enabled"]["vllm-enabled-base"]["vllm-enabled-tp2"]["enabled_pass"]


def good_fixture():
    ids = [1, 2]
    return {"model": cases.MODEL, "model_revision": cases.MODEL_REVISION, "dataset": cases.DATASET,
            "dataset_config": cases.DATASET_CONFIG, "dataset_split": cases.DATASET_SPLIT,
            "dataset_row": cases.DATASET_ROW, "dataset_revision": cases.DATASET_REVISION,
            "instruction": fixture.INSTRUCTION, "prompt_ids": ids, "prompt_ids_sha256": fixture.ids_sha256(ids),
            "prompt_len": len(ids), "max_model_len": cases.MAX_MODEL_LEN, "model_vocab": cases.MODEL_VOCAB,
            "max_new_tokens": cases.MAX_MODEL_LEN - len(ids), "stop_at_eos": cases.STOP_AT_EOS}


@pytest.mark.parametrize("changes", [
    {"prompt_len": 100, "max_new_tokens": 262044}, {"model_vocab": 1}, {"stop_at_eos": False},
    {"dataset_row": 1}, {"dataset_config": "socratic"}, {"dataset_split": "test"},
    {"prompt_ids": []}, {"prompt_ids": [-1]}, {"prompt_ids": [True]},
])
def test_fixture_rejects_wrong_length_identity_or_policy(tmp_path, changes):
    frozen = {**good_fixture(), **changes}
    frozen["prompt_ids_sha256"] = fixture.ids_sha256(frozen["prompt_ids"])
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(frozen))
    with pytest.raises(ValueError):
        fixture.load(path)


def test_valid_fixture_still_loads(tmp_path):
    frozen = good_fixture()
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(frozen))
    assert fixture.load(path) == frozen


@pytest.mark.parametrize("left,right", [(1, 33), (31, 64), (32, 33), (97, 97)])
def test_chunk_and_shard_boundaries_have_exact_coverage(tmp_path, left, right):
    a = np.arange(97 * V, dtype=np.float32).reshape(97, V)
    b = a.copy()
    changed = [0, 30, 31, 32, 63, 64, 96]
    b[changed, 1] += np.float32(0.5)
    output = tmp_path / "per-position.npz"
    result = compare.compare_pair(make_case(tmp_path, "a", a, left), make_case(tmp_path, "b", b, right),
                                  per_position=output)
    assert result.positions_compared == 97 and result.elements_compared == 97 * V
    assert result.bit_mismatch_elements == len(changed) and result.bit_mismatch_rows == len(changed)
    with np.load(output) as pp:
        assert np.flatnonzero(pp["mismatch_elements"]).tolist() == changed
    differences = np.abs(a.astype(np.float64) - b.astype(np.float64))
    assert result.abs_diff["mean"] == pytest.approx(float(differences.mean()))
    assert result.abs_diff["std"] == pytest.approx(float(differences.std()))


def test_per_position_stats_with_no_finite_pairs(tmp_path):
    a = np.array([[np.nan] * V, [1, 2, 3, 4, 5, 6, 7]], dtype=np.float32)
    b = np.array([[np.inf] * V, [3, np.nan, 2, 8, 5, np.inf, 10]], dtype=np.float32)
    output = tmp_path / "per-position.npz"
    with np.errstate(invalid="ignore"):
        result = compare.compare_pair(make_case(tmp_path, "a", a), make_case(tmp_path, "b", b), per_position=output)
    assert not result.valid_measurement
    with np.load(output) as pp:
        assert np.isnan([pp[key][0] for key in ("mean", "max", "min", "std")]).all()
        assert pp["max"][1] == 4 and pp["min"][1] == 0


@pytest.mark.parametrize("change", ["gap", "overlap", "positions", "shape"])
def test_lying_index_coverage_is_refused(tmp_path, change):
    case = make_case(tmp_path, "a", np.zeros((4, V), dtype=np.float32), shard_rows=2)
    index_path = case / "rows" / "index.json"
    index = json.loads(index_path.read_text())
    if change == "gap":
        index["shards"][1]["start"] += 1
    elif change == "overlap":
        index["shards"][1]["start"] -= 1
    elif change == "positions":
        index["positions"] += 1
    else:
        index["shards"][0]["shape"][1] += 1
    index_path.write_text(json.dumps(index))
    with pytest.raises(ValueError):
        rowstore.open_rows(case / "rows")
