#!/usr/bin/env python3
"""Decide what each scoring case scores, check Enabled inference consistency, and run comparisons.

Results layout (one RUN directory per formal run)::

    RUN/inference/<case_id>.<attempt>/   tokens.json, rows/, receipt.json   (from infer_*.py)
    RUN/scoring/<case_id>.<attempt>/<input>/  tokens.json, rows/          (from score_megatron.py)
    RUN/compare/                         pair-*.json, consistency.json, matrices.json

A case's result is its newest attempt whose receipt says ``ok``; failed attempts stay on disk.

Subcommands::

    plan.py consistency RUN      # Enabled inference outputs vs each other; picks the common output
    plan.py inputs RUN CASE_ID   # input directories for one Megatron case, one per line
    plan.py pairs RUN            # compare every scored output with its inference source; matrices
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cases


def _receipt_ok(directory: Path, *, require_launch: bool = True) -> bool:
    try:
        if require_launch:
            launch = json.loads((directory / "launch.json").read_text())
            if (launch.get("status") != "ok" or launch.get("exit_code") != 0
                    or launch.get("case") != directory.name.split(".", 1)[0]):
                return False
        receipts = sorted(directory.glob("receipt*.json"))
        if not receipts or not all(json.loads(r.read_text()).get("status") == "ok" for r in receipts):
            return False
        root_path = directory / "receipt.json"
        if not root_path.exists():
            first = json.loads(receipts[0].read_text())
            case = cases.by_id(first["case"])
            if case.runtime == "megatron":
                expected = {f"receipt-rank{r}.json" for r in range(case.gpus)}
                return (
                    {r.name for r in receipts} == expected
                    and all(
                        (record := json.loads(r.read_text())).get("case") == case.case_id
                        and record.get("mode") == case.mode
                        for r in receipts
                    )
                )
            return True
        root = json.loads(root_path.read_text())
        case = cases.by_id(root["case"])
        if case.runtime != "vllm":
            return True
        reference = None
        for rank in range(case.parallel.dp):
            peer = directory if rank == 0 else directory / f"dp-rank-{rank}"
            record = json.loads((peer / "receipt.json").read_text())
            if (record.get("status") != "ok" or record.get("dp_rank") != rank
                    or record.get("case") != case.case_id or record.get("mode") != case.mode
                    or record.get("fixture_sha256") != root.get("fixture_sha256")):
                return False
            tokens = json.loads((peer / "tokens.json").read_text())
            index = json.loads((peer / "rows" / "index.json").read_text())
            if (not tokens["output_ids"] or index.get("complete") is not True
                    or index.get("positions") != len(tokens["output_ids"])
                    or index.get("vocab") != cases.MODEL_VOCAB):
                return False
            # RowWriter uses identical shard boundaries and hashes each .npy payload.
            signature = (tokens["prompt_ids"], tokens["output_ids"], tokens["stop_reason"], index)
            if reference is None:
                reference = signature
            elif signature != reference:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _finished_at(directory: Path) -> float:
    """When the launcher recorded the attempt as finished; directory mtimes change on cleanup."""
    try:
        return float(json.loads((directory / "launch.json").read_text())["finished_at"])
    except (OSError, ValueError, KeyError, TypeError):
        return float("-inf")


def latest_ok(run: Path, phase: str, case_id: str) -> Path | None:
    ok = [a for a in (run / phase).glob(f"{case_id}.*") if _receipt_ok(a)]
    return max(ok, key=_finished_at) if ok else None


def inference_results(run: Path, mode: str) -> dict[str, Path]:
    found = {}
    for c in cases.ordered(cases.CASES):
        if c.phase == "inference" and c.mode == mode and c.active:
            path = latest_ok(run, "inference", c.case_id)
            if path is not None:
                found[c.case_id] = path
    return found


def consistency(run: Path) -> dict:
    """Require every runnable Enabled inference case before publishing a common output."""
    import compare

    run = run.resolve()
    enabled = inference_results(run, "enabled")
    missing = [c.case_id for c in cases.CASES if c.phase == "inference" and c.mode == "enabled"
               and c.active and c.runnable() and c.case_id not in enabled]
    table: dict = {
        "reference": None, "rows": {}, "missing": missing, "status": "incomplete",
        "common_output": None, "attempts": {k: str(p.resolve()) for k, p in enabled.items()},
    }
    out = run / "compare"
    out.mkdir(parents=True, exist_ok=True)
    # Invalidate any previous common output even if validation below raises.
    (out / "consistency.json").write_text(json.dumps(table, indent=2))
    if not enabled:
        return table
    ref_id, ref = next(iter(enabled.items()))
    table["reference"] = ref_id
    for case_id, path in enabled.items():
        result = compare.compare_pair(ref, path)
        stops_equal = (json.loads((ref / "tokens.json").read_text())["stop_reason"]
                       == json.loads((path / "tokens.json").read_text())["stop_reason"])
        table["rows"][case_id] = {
            "status": result.status, "reason": result.reason, "bit_equal": result.bit_equal,
            "valid_measurement": result.valid_measurement,
            "enabled_pass": result.enabled_pass and stops_equal,
            "bit_mismatch_elements": result.bit_mismatch_elements,
            "positions_compared": result.positions_compared,
            "abs_diff": result.abs_diff, "signed_diff": result.signed_diff,
        }
    agree = all(r["status"] == "compared" and r["enabled_pass"] for r in table["rows"].values())
    table["status"] = "inconsistent" if not agree else ("incomplete" if missing else "consistent")
    if table["status"] == "consistent":
        table["common_output"] = str(ref.resolve())
    (out / "consistency.json").write_text(json.dumps(table, indent=2))
    return table


def inputs_for(run: Path, case_id: str, *, allow_early: bool = False) -> list[Path]:
    """Enabled scores the common Enabled output; Native scores every available Native output."""
    run = run.resolve()
    case = cases.by_id(case_id)
    if case.phase != "scoring":
        raise ValueError(f"{case_id} is not a scoring case")
    if case.mode == "enabled":
        path = run / "compare" / "consistency.json"
        settled = path.is_file() and json.loads(path.read_text()).get("status") == "consistent"
        # Only the launcher's `inputs` command may score early; `pairs` always requires a settled,
        # current consistency table.
        if allow_early and os.environ.get("PM_EARLY_SCORING") == "1" and not settled:
            # Score the reference output before every Enabled inference case has run, so small
            # Megatron cases can share an allocation with small vLLM cases. `consistency` later
            # selects the same reference (the first ordered Enabled case, vllm-enabled-base) as the
            # common output, and `pairs` refuses any scoring whose inputs differ from it.
            reference = next((c for c in cases.ordered(cases.CASES) if c.phase == "inference"
                              and c.mode == "enabled" and c.active), None)
            found = None if reference is None else latest_ok(run, "inference", reference.case_id)
            if found is None:
                raise ValueError("early scoring needs the reference Enabled inference output")
            return [found.resolve()]
        if not path.is_file():
            raise ValueError("run `plan.py consistency` first")
        table = json.loads(path.read_text())
        current = {k: str(p.resolve()) for k, p in inference_results(run, "enabled").items()}
        expected = {c.case_id for c in cases.CASES if c.phase == "inference" and c.mode == "enabled"
                    and c.active and c.runnable()}
        if (table.get("status") != "consistent" or not table.get("common_output")
                or table.get("attempts") != current or set(current) != expected
                or table["common_output"] != current.get(table.get("reference"))):
            raise ValueError("Enabled consistency is incomplete, inconsistent or stale; rerun `plan.py consistency`")
        return [Path(table["common_output"])]
    # Native Megatron scores only the Native vLLM shapes it mirrors; a vLLM shape that failed on
    # GPU contributes no input (user decision 2026-11-13: natively unsupported shapes are skipped).
    sources = [latest_ok(run, "inference", c.case_id) for c in cases.native_vllm_sources(case.parallel)]
    found = [p.resolve() for p in sources if p is not None]
    if not found:
        raise ValueError(f"{case_id}: no successful Native vLLM output with the same layout")
    return found


def _validated_sources(run: Path, c: cases.Case, scored: Path) -> list[Path]:
    sources = inputs_for(run, c.case_id)
    expected = [str(p.resolve()) for p in sources]
    receipts = [json.loads(p.read_text()) for p in sorted(scored.glob("receipt-rank*.json"))]
    if not receipts or any(r.get("inputs") != expected for r in receipts):
        raise ValueError(f"{scored}: scoring inputs differ from the currently selected inference attempts")
    if {p.name for p in scored.iterdir() if p.is_dir()} != {p.name for p in sources}:
        raise ValueError(f"{scored}: missing or unexpected scoring output directories")
    for source in sources:
        index = json.loads((scored / source.name / "rows" / "index.json").read_text())
        if index.get("scored_from") != str(source):
            raise ValueError(f"{scored / source.name}: scored_from differs from the assigned inference input")
    return sources


def pairs(run: Path) -> dict:
    import compare

    run = run.resolve()
    out = run / "compare"
    out.mkdir(parents=True, exist_ok=True)
    # These are derived outputs. Never read a pair left over from an earlier invocation.
    for pattern in ("pair-*.json", "pp-*.npz", "matrices.json", "refused-*.json"):
        for path in out.glob(pattern):
            path.unlink()
    for c in cases.ordered(cases.CASES):
        if c.phase != "scoring" or not c.active or not c.runnable():
            continue
        scored = latest_ok(run, "scoring", c.case_id)
        if scored is None:
            continue
        try:
            sources = _validated_sources(run, c, scored)
        except (OSError, ValueError) as error:
            # One refused scoring case leaves its cells missing (main() still returns 3) without
            # discarding every other comparison.
            (out / f"refused-{c.case_id}.json").write_text(json.dumps(
                {"scoring_case": c.case_id, "mode": c.mode, "scoring_dir": str(scored),
                 "reason": str(error)}, indent=2))
            continue
        for source in sources:
            target = scored / source.name
            inference_case = source.name.split(".", 1)[0]
            try:
                result = compare.compare_pair(
                    source, target, per_position=out / f"pp-{inference_case}--{c.case_id}.npz")
            except (OSError, ValueError, KeyError) as error:
                # A corrupt shard or missing file refuses this pair only; its cell stays missing.
                (out / f"refused-{inference_case}--{c.case_id}.json").write_text(json.dumps(
                    {"inference_case": inference_case, "scoring_case": c.case_id, "mode": c.mode,
                     "reason": f"{type(error).__name__}: {error}"}, indent=2))
                continue
            payload = {
                "inference_case": inference_case, "scoring_case": c.case_id, "mode": c.mode,
                "inference_runtime": cases.by_id(inference_case).runtime, "scoring_runtime": "megatron",
                "inference_dir": str(source), "scoring_dir": str(target), **compare.asdict(result),
            }
            if c.mode == "enabled":
                table = json.loads((out / "consistency.json").read_text())
                payload["represents"] = list(table["attempts"])
            (out / f"pair-{inference_case}--{c.case_id}.json").write_text(json.dumps(payload, indent=2))
    matrices = compare.build_matrices(out)
    (out / "matrices.json").write_text(json.dumps(matrices, indent=2))
    return matrices


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("consistency", "pairs"):
        sub.add_parser(name).add_argument("run", type=Path)
    inputs = sub.add_parser("inputs")
    inputs.add_argument("run", type=Path)
    inputs.add_argument("case_id")
    args = parser.parse_args(argv)
    if args.command == "consistency":
        table = consistency(args.run)
        print(json.dumps({k: table[k] for k in ("status", "reference", "missing")}))
        return 0 if table["status"] == "consistent" else 3
    if args.command == "inputs":
        print("\n".join(str(p) for p in inputs_for(args.run, args.case_id, allow_early=True)))
        return 0
    matrices = pairs(args.run)
    print(json.dumps({k: len(v) for k, v in matrices.items()}))
    complete = True
    for mode in ("enabled", "native"):
        inference = [c for c in cases.CASES if c.active and c.runnable()
                     and c.phase == "inference" and c.mode == mode]
        scoring = [c for c in cases.CASES if c.active and c.runnable()
                   and c.phase == "scoring" and c.mode == mode]
        for source in inference:
            for target in scoring:
                # Native compares only mirrored layouts, the same rule inputs_for uses.
                if mode == "native" and source not in cases.native_vllm_sources(target.parallel):
                    continue
                cell = matrices.get(f"{source.runtime}x{target.runtime}-{mode}", {}).get(
                    source.case_id, {}).get(target.case_id, {})
                if (cell.get("status") != "compared" or not cell.get("valid_measurement")
                        or (mode == "enabled" and not cell.get("enabled_pass"))):
                    complete = False
    return 0 if complete else 3


if __name__ == "__main__":
    sys.exit(main())
