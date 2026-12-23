#!/usr/bin/env python3
"""Compare full-logprob row sets and build the result matrices. CPU only.

A case directory holds ``tokens.json`` and ``rows/`` (see rowstore.py). ``tokens.json`` has
``prompt_ids``, ``output_ids``, ``text`` and ``stop_reason``. Row p predicts ``output_ids[p]``.

``pair A B`` compares two case directories that must hold the same token history: identical
prompt and output token IDs. Different histories are refused, never truncated or padded, because
rows after the first differing token read different contexts.

Raw bit equality decides mismatch (``-0.0`` and ``0.0`` differ; NaN payloads are compared as bits).
Difference statistics use float64 accumulation over elements finite on both sides; nonfinite
elements are counted separately.

Usage::

    compare.py pair CASE_A CASE_B --out result.json [--per-position per_position.npz]
    compare.py matrix RESULTS_DIR --out matrices.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases
from rowstore import iter_rows, open_rows

CHUNK_ROWS = 32


class HistoryMismatch(ValueError):
    """The two sides did not score the same tokens."""


def load_tokens(case_dir: Path) -> dict:
    tokens = json.loads((Path(case_dir) / "tokens.json").read_text())
    for key in ("prompt_ids", "output_ids"):
        ids = tokens.get(key)
        if not isinstance(ids, list) or not all(type(i) is int for i in ids):
            raise ValueError(f"{case_dir}: tokens.json {key} must be a list of ints")
    if not tokens["output_ids"]:
        raise ValueError(f"{case_dir}: no output tokens; an empty comparison is never a pass")
    return tokens


def first_difference(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def check_history(a: dict, b: dict) -> None:
    if a["prompt_ids"] != b["prompt_ids"]:
        raise HistoryMismatch(f"prompt ids differ at {first_difference(a['prompt_ids'], b['prompt_ids'])}")
    if a["output_ids"] != b["output_ids"]:
        raise HistoryMismatch(f"output ids differ at {first_difference(a['output_ids'], b['output_ids'])}")


def _aligned(rows_a, rows_b):
    """Yield (start, a_chunk, b_chunk) with equal position ranges across differing shard layouts."""
    it_a, it_b = iter_rows(rows_a), iter_rows(rows_b)
    sa, a = next(it_a, (None, None))
    sb, b = next(it_b, (None, None))
    while a is not None and b is not None:
        assert sa is not None and sb is not None
        start = max(sa, sb)
        stop = min(sa + a.shape[0], sb + b.shape[0])
        # Small slices bound the float64 temporaries (32 x 248,320 x 8 B = 64 MB each).
        for lo in range(start, stop, CHUNK_ROWS):
            hi = min(lo + CHUNK_ROWS, stop)
            yield lo, a[lo - sa:hi - sa], b[lo - sb:hi - sb]
        if sa + a.shape[0] == stop:
            sa, a = next(it_a, (None, None))
        if sb + b.shape[0] == stop:
            sb, b = next(it_b, (None, None))


@dataclass
class Result:
    status: str                       # "compared" or "refused"
    reason: str | None = None
    positions_expected: int = 0
    positions_compared: int = 0
    vocab: int = 0
    elements_compared: int = 0
    bit_mismatch_elements: int = 0
    bit_mismatch_rows: int = 0
    first_mismatch: dict | None = None
    nonfinite_a: int = 0
    nonfinite_b: int = 0
    nonfinite_pairs_unequal: int = 0
    finite_pairs: int = 0
    abs_diff: dict = field(default_factory=dict)  # mean, max, min, std of |B - A| over finite pairs
    signed_diff: dict = field(default_factory=dict)  # mean, max, min, std of B - A over finite pairs
    bit_equal: bool = False
    valid_measurement: bool = False  # complete coverage and no nonfinite value on either side
    enabled_pass: bool = False       # valid_measurement and zero bit mismatches


def compare_pair(case_a: Path, case_b: Path, *, per_position: Path | None = None,
                 verify_hashes: bool = True) -> Result:
    tokens_a, tokens_b = load_tokens(case_a), load_tokens(case_b)
    try:
        check_history(tokens_a, tokens_b)
    except HistoryMismatch as error:
        return Result(status="refused", reason=f"different token histories: {error}")
    rows_a = open_rows(Path(case_a) / "rows", verify_hashes=verify_hashes)
    rows_b = open_rows(Path(case_b) / "rows", verify_hashes=verify_hashes)
    expected = len(tokens_a["output_ids"])
    result = Result(status="compared", positions_expected=expected, vocab=rows_a.vocab)
    if rows_a.vocab != cases.MODEL_VOCAB or rows_b.vocab != cases.MODEL_VOCAB:
        return Result(status="refused", positions_expected=expected,
                      reason=f"expected vocabulary IDs [0, {cases.MODEL_VOCAB}); "
                             f"A={rows_a.vocab}, B={rows_b.vocab}")
    for name, rows in (("A", rows_a), ("B", rows_b)):
        if rows.positions != expected:
            return Result(status="refused", positions_expected=expected,
                          reason=f"side {name} has {rows.positions} rows for {expected} output tokens")

    finite_mean = finite_m2 = 0.0
    dmax, dmin = -np.inf, np.inf
    signed_mean = signed_m2 = 0.0
    smax, smin = -np.inf, np.inf
    per_pos = {k: np.zeros(expected, dtype=np.float64) for k in ("mean", "max", "min", "std")}
    per_pos_mismatch = np.zeros(expected, dtype=np.int64)
    for start, a, b in _aligned(rows_a, rows_b):
        n = a.shape[0]
        a_bits, b_bits = a.view(np.uint32), b.view(np.uint32)
        diff_bits = a_bits != b_bits
        row_mismatch = diff_bits.sum(axis=1)
        per_pos_mismatch[start:start + n] = row_mismatch
        result.bit_mismatch_elements += int(row_mismatch.sum())
        result.bit_mismatch_rows += int((row_mismatch > 0).sum())
        if result.first_mismatch is None and row_mismatch.any():
            r = int(np.flatnonzero(row_mismatch)[0])
            v = int(np.flatnonzero(diff_bits[r])[0])
            result.first_mismatch = {"position": start + r, "token_id": v,
                                     "output_token": tokens_a["output_ids"][start + r],
                                     "a": float(a[r, v]), "b": float(b[r, v]),
                                     "a_bits": f"0x{int(a_bits[r, v]):08x}", "b_bits": f"0x{int(b_bits[r, v]):08x}"}
        fa, fb = np.isfinite(a), np.isfinite(b)
        result.nonfinite_a += int((~fa).sum())
        result.nonfinite_b += int((~fb).sum())
        both = fa & fb
        result.nonfinite_pairs_unequal += int((diff_bits & ~both).sum())
        # FP64 holds the difference of two finite FP32 values exactly.
        signed = np.where(both, b.astype(np.float64) - a.astype(np.float64), np.nan)
        d = np.abs(signed)
        count = both.sum(axis=1)
        values = d[both]
        chunk_count = int(values.size)
        if chunk_count:
            old_count = result.finite_pairs
            new_count = old_count + chunk_count
            # Chan et al. parallel update of mean and M2, for |B - A| and for B - A.
            chunk_mean = float(values.mean())
            centered = values - chunk_mean
            chunk_m2 = float(np.sum(centered * centered, dtype=np.float64))
            delta = chunk_mean - finite_mean
            finite_mean += delta * (chunk_count / new_count)
            finite_m2 += chunk_m2 + delta * delta * (old_count * chunk_count / new_count)
            svalues = signed[both]
            schunk_mean = float(svalues.mean())
            scentered = svalues - schunk_mean
            schunk_m2 = float(np.sum(scentered * scentered, dtype=np.float64))
            sdelta = schunk_mean - signed_mean
            signed_mean += sdelta * (chunk_count / new_count)
            signed_m2 += schunk_m2 + sdelta * sdelta * (old_count * chunk_count / new_count)
            smax = max(smax, float(svalues.max()))
            smin = min(smin, float(svalues.min()))
            result.finite_pairs = new_count
        if count.any():
            dmax = max(dmax, float(np.nanmax(d)))
            dmin = min(dmin, float(np.nanmin(d)))
        with np.errstate(invalid="ignore"):
            per_pos["mean"][start:start + n] = np.where(count > 0, np.nansum(d, axis=1) / np.maximum(count, 1), np.nan)
            per_pos["max"][start:start + n] = np.where(count > 0, np.nanmax(np.where(both, d, -np.inf), axis=1), np.nan)
            per_pos["min"][start:start + n] = np.where(count > 0, np.nanmin(np.where(both, d, np.inf), axis=1), np.nan)
            per_pos["std"][start:start + n] = np.where(count > 0, np.nanstd(d, axis=1), np.nan)
        result.positions_compared += n
        result.elements_compared += a.size

    if result.positions_compared != expected or result.elements_compared != expected * result.vocab:
        result.status = "refused"
        result.reason = f"compared {result.positions_compared}/{expected} positions"
        return result
    if result.finite_pairs:
        var = max(finite_m2 / result.finite_pairs, 0.0)
        result.abs_diff = {"mean": finite_mean, "max": dmax, "min": dmin, "std": var ** 0.5}
        svar = max(signed_m2 / result.finite_pairs, 0.0)
        result.signed_diff = {"mean": signed_mean, "max": smax, "min": smin, "std": svar ** 0.5}
    result.bit_equal = result.bit_mismatch_elements == 0
    # Identical NaN patterns have zero bit mismatches; they are still not a valid measurement.
    result.valid_measurement = result.nonfinite_a == 0 and result.nonfinite_b == 0
    result.enabled_pass = result.valid_measurement and result.bit_equal
    if per_position is not None:
        np.savez(per_position, mismatch_elements=per_pos_mismatch, mean=per_pos["mean"], max=per_pos["max"],
                 min=per_pos["min"], std=per_pos["std"])
    return result


def build_matrices(results_dir: Path) -> dict:
    """Collect current pair results, expanding the validated Enabled inference cases."""
    matrices: dict[str, dict[str, dict[str, dict]]] = {}
    for path in sorted(Path(results_dir).glob("pair-*.json")):
        item = json.loads(path.read_text())
        if "reference_case" in item:
            if "scoring_case" in item:
                raise ValueError(f"{path}: both reference_case and scoring_case are present")
            item["scoring_case"] = item["reference_case"]
            item["scoring_runtime"] = cases.by_id(item["reference_case"]).runtime
        cell = {k: item.get(k) for k in (
            "status", "reason", "bit_equal", "valid_measurement", "enabled_pass",
            "bit_mismatch_elements", "bit_mismatch_rows", "positions_compared", "abs_diff",
            "signed_diff",
        )}
        represented = item.get("represents", [item["inference_case"]])
        if not represented or len(represented) != len(set(represented)):
            raise ValueError(f"{path}: empty or duplicate represents")
        for case_id in represented:
            source = cases.by_id(case_id)
            if source.phase != "inference" or source.mode != item["mode"]:
                raise ValueError(f"{path}: represents includes an incompatible case {case_id}")
            table = f"{source.runtime}x{item['scoring_runtime']}-{item['mode']}"
            row = matrices.setdefault(table, {}).setdefault(case_id, {})
            column = item["scoring_case"]
            if column in row:
                raise ValueError(f"{path}: duplicate result for {table}, {case_id}, {column}")
            row[column] = dict(cell)
    return matrices


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    pair = sub.add_parser("pair")
    pair.add_argument("case_a", type=Path)
    pair.add_argument("case_b", type=Path)
    pair.add_argument("--out", type=Path, required=True)
    pair.add_argument("--per-position", type=Path)
    pair.add_argument("--meta", type=json.loads, default={}, help="JSON fields copied into the result")
    matrix = sub.add_parser("matrix")
    matrix.add_argument("results_dir", type=Path)
    matrix.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "pair":
        result = compare_pair(args.case_a, args.case_b, per_position=args.per_position)
        payload = {**args.meta, "case_a": str(args.case_a), "case_b": str(args.case_b), **asdict(result)}
        args.out.write_text(json.dumps(payload, indent=2))
        print(json.dumps({k: payload[k] for k in ("status", "reason", "bit_equal", "bit_mismatch_elements",
                                                  "positions_compared")}))
        return 0 if result.status == "compared" else 3
    args.out.write_text(json.dumps(build_matrices(args.results_dir), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
