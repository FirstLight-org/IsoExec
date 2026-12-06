"""CPU checks for the row store and the comparator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cases as matrix_cases
import compare
import rowstore

V = 7


@pytest.fixture(autouse=True)
def small_model_vocab(monkeypatch):
    monkeypatch.setattr(matrix_cases, "MODEL_VOCAB", V)


def make_case(root: Path, name: str, rows: np.ndarray, *, output_ids=None, prompt_ids=(1, 2, 3),
              shard_rows: int = 2) -> Path:
    case = root / name
    writer = rowstore.RowWriter(case / "rows", V, shard_rows=shard_rows)
    writer.append(rows)
    writer.close()
    ids = list(range(rows.shape[0])) if output_ids is None else list(output_ids)
    (case / "tokens.json").write_text(json.dumps({"prompt_ids": list(prompt_ids), "output_ids": ids,
                                                  "text": "", "stop_reason": "eos"}))
    return case


def rows_of(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, V)).astype(np.float32)


def test_identical_rows_are_bit_equal_with_different_shard_layouts(tmp_path):
    r = rows_of(5)
    a = make_case(tmp_path, "a", r, shard_rows=2)
    b = make_case(tmp_path, "b", r, shard_rows=3)
    res = compare.compare_pair(a, b)
    assert res.status == "compared" and res.bit_equal and res.enabled_pass
    assert res.positions_compared == 5 and res.elements_compared == 5 * V
    assert res.abs_diff == {"mean": 0.0, "max": 0.0, "min": 0.0, "std": 0.0}


def test_mismatch_stats_and_first_position(tmp_path):
    r = rows_of(4)
    s = r.copy()
    s[2, 5] += np.float32(0.5)
    s[3, 0] -= np.float32(0.25)
    res = compare.compare_pair(make_case(tmp_path, "a", r), make_case(tmp_path, "b", s))
    assert res.bit_mismatch_elements == 2 and res.bit_mismatch_rows == 2
    assert res.first_mismatch is not None
    assert (res.first_mismatch["position"], res.first_mismatch["token_id"]) == (2, 5)
    d = np.abs(r.astype(np.float64) - s.astype(np.float64)).ravel()
    assert res.abs_diff["mean"] == pytest.approx(d.mean())
    assert res.abs_diff["max"] == pytest.approx(d.max())
    assert res.abs_diff["min"] == 0.0
    assert res.abs_diff["std"] == pytest.approx(d.std())


def test_negative_zero_is_a_bit_mismatch(tmp_path):
    r = rows_of(2)
    r[0, 0] = 0.0
    s = r.copy()
    s[0, 0] = -0.0
    res = compare.compare_pair(make_case(tmp_path, "a", r), make_case(tmp_path, "b", s))
    assert res.bit_mismatch_elements == 1 and res.abs_diff["max"] == 0.0


def test_position_shift_is_refused(tmp_path):
    r = rows_of(3)
    res = compare.compare_pair(make_case(tmp_path, "a", r, output_ids=[5, 6, 7]),
                               make_case(tmp_path, "b", r, output_ids=[5, 7, 6]))
    assert res.status == "refused" and "differ at 1" in (res.reason or "")


def test_prompt_difference_is_refused(tmp_path):
    r = rows_of(2)
    res = compare.compare_pair(make_case(tmp_path, "a", r), make_case(tmp_path, "b", r, prompt_ids=(1, 2)))
    assert res.status == "refused"


@pytest.mark.parametrize("rows_b", [2, 4])  # a missing row, a duplicated row
def test_row_count_must_match_output_tokens(tmp_path, rows_b):
    r = rows_of(3)
    b_rows = np.concatenate([r, r[-1:]]) if rows_b == 4 else r[:2]
    res = compare.compare_pair(make_case(tmp_path, "a", r),
                               make_case(tmp_path, "b", b_rows, output_ids=[0, 1, 2]))
    assert res.status == "refused" and "rows for 3 output tokens" in (res.reason or "")


def test_nonfinite_is_counted_and_excluded_from_stats(tmp_path):
    r = rows_of(2)
    s = r.copy()
    r[0, 1] = -np.inf
    s[0, 1] = -np.inf  # equal bits: not a mismatch
    s[1, 2] = np.nan
    res = compare.compare_pair(make_case(tmp_path, "a", r), make_case(tmp_path, "b", s))
    assert (res.nonfinite_a, res.nonfinite_b) == (1, 2)
    assert res.nonfinite_pairs_unequal == 1 and res.bit_mismatch_elements == 1
    assert res.finite_pairs == 2 * V - 2 and res.abs_diff["max"] == 0.0
    assert not res.valid_measurement and not res.enabled_pass


def test_identical_nan_is_not_a_pass(tmp_path):
    r = rows_of(2)
    r[1, 1] = np.nan
    res = compare.compare_pair(make_case(tmp_path, "a", r), make_case(tmp_path, "b", r.copy()))
    assert res.bit_equal and not res.valid_measurement and not res.enabled_pass


def test_empty_output_is_never_a_pass(tmp_path):
    case = tmp_path / "e"
    rowstore.RowWriter(case / "rows", V).close()
    (case / "tokens.json").write_text(json.dumps({"prompt_ids": [1], "output_ids": []}))
    with pytest.raises(ValueError, match="no output tokens"):
        compare.compare_pair(case, case)


def test_incomplete_and_tampered_row_sets_are_refused(tmp_path):
    r = rows_of(3)
    a = make_case(tmp_path, "a", r)
    (a / "rows" / rowstore.INDEX).unlink()
    with pytest.raises(ValueError, match="incomplete"):
        rowstore.open_rows(a / "rows")
    b = make_case(tmp_path, "b", r)
    shard = b / "rows" / "shard-00000.npy"
    data = bytearray(shard.read_bytes())
    data[-1] ^= 1
    shard.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="hash mismatch"):
        rowstore.open_rows(b / "rows")


def test_writer_rejects_wrong_dtype_and_width(tmp_path):
    w = rowstore.RowWriter(tmp_path / "rows", V)
    with pytest.raises(TypeError):
        w.append(np.zeros((1, V), dtype=np.float64))
    with pytest.raises(ValueError):
        w.append(np.zeros((1, V + 1), dtype=np.float32))


def test_per_position_output(tmp_path):
    r = rows_of(3)
    s = r.copy()
    s[1, 3] += 1
    out = tmp_path / "pp.npz"
    compare.compare_pair(make_case(tmp_path, "a", r), make_case(tmp_path, "b", s), per_position=out)
    pp = np.load(out)
    assert pp["mismatch_elements"].tolist() == [0, 1, 0]
    assert pp["max"][1] == pytest.approx(abs(float(s[1, 3]) - float(r[1, 3])))
