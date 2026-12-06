#!/usr/bin/env python3
"""Summarize one run for publication: RUN/compare/{consistency,matrices}.json, the IsoExec-off control pair
and the tensor manifest -> summary.json and summary.md.

    report.py RUN --control RUN/compare-control/pair-vllm-native-base--megatron-native-base.json \
        --manifest RUN/manifest.json --out-dir DIR

Every number comes from the comparison files; nothing is recomputed here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cases


def layout(c: cases.Case) -> str:
    p = c.parallel
    parts = [f"TP{p.tp}"] if p.tp > 1 else []
    if p.sp:
        parts.append("SP")
    for name in ("ep", "cp", "dp", "pp"):
        if getattr(p, name) > 1:
            parts.append(f"{name.upper()}{getattr(p, name)}")
    return "+".join(parts) or "base (1 GPU)"


def fmt(x) -> str:
    return "-" if x is None else (f"{x:.3g}" if isinstance(x, float) else str(x))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    run = args.run
    consistency = json.loads((run / "compare" / "consistency.json").read_text())
    matrices = json.loads((run / "compare" / "matrices.json").read_text())
    control = json.loads(args.control.read_text())
    manifest = json.loads(args.manifest.read_text())
    reference = consistency["reference"]
    ref_positions = next(e["rowsets"][0]["positions"] for e in manifest["cases"] if e["case_id"] == reference)
    rows = []
    for c in cases.ordered(cases.CASES):
        if c.mode != "enabled":
            continue
        if c.runtime == "vllm":
            cell = consistency["rows"].get(c.case_id)
            compared_with = reference
        else:
            cell = matrices.get("vllmxmegatron-enabled", {}).get(reference, {}).get(c.case_id)
            compared_with = f"{reference} (scores its tokens)"
        cell = cell or {}
        rows.append({
            "case_id": c.case_id, "runtime": c.runtime, "gpus": c.gpus, "layout": layout(c),
            "group": c.group, "compared_with": compared_with,
            "status": cell.get("status", "not run"), "reason": cell.get("reason"),
            "positions_compared": cell.get("positions_compared"),
            "bit_mismatch_elements": cell.get("bit_mismatch_elements"),
            # consistency.json records mismatched values only; zero mismatched values means zero mismatched rows.
            "bit_mismatch_rows": cell.get("bit_mismatch_rows",
                                          0 if cell.get("bit_mismatch_elements") == 0 else None),
            "abs_diff_max": (cell.get("abs_diff") or {}).get("max"),
            "pass": bool(cell.get("enabled_pass")) and cell.get("status") == "compared",
        })
    summary = {
        "reference": reference, "vocab": cases.MODEL_VOCAB, "dtype": "float32",
        "reference_positions": ref_positions, "consistency_status": consistency["status"],
        "cases": rows,
        "control": {k: control.get(k) for k in ("case_a", "case_b", "positions_compared", "vocab",
                                                 "elements_compared", "bit_mismatch_elements",
                                                 "bit_mismatch_rows", "abs_diff", "signed_diff", "first_mismatch")},
        "total_tensor_bytes": manifest["total_tensor_bytes"],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    def table(select) -> list[str]:
        out = ["| # | Case | GPUs | Layout | Positions | Bit-mismatched values | Mismatched positions | Max abs diff | Result |",
               "|---:|---|---:|---|---:|---:|---:|---:|---|"]
        for i, r in enumerate([r for r in rows if select(r)], 1):
            result = "PASS (bitwise identical)" if r["pass"] else f"FAIL: {r['status']}{' - ' + r['reason'] if r['reason'] else ''}"
            out.append(f"| {i} | `{r['case_id']}` | {r['gpus']} | {r['layout']} | {fmt(r['positions_compared'])} | "
                       f"{fmt(r['bit_mismatch_elements'])} | {fmt(r['bit_mismatch_rows'])} | {fmt(r['abs_diff_max'])} | {result} |")
        return out

    vllm = [r for r in rows if r["runtime"] == "vllm"]
    meg = [r for r in rows if r["runtime"] == "megatron" and r["group"] != "cp4_eval"]
    cp4 = [r for r in rows if r["group"] == "cp4_eval"]
    lines = [
        "# Parallelism sweep on B200 (FirstLight IsoExec)", "",
        f"Reference: `{reference}` (1 GPU). Every comparison covers all {ref_positions} response positions x "
        f"{cases.MODEL_VOCAB:,} vocabulary entries, FP32, compared by raw bits.", "",
        "| Runtime | Configs | Bitwise identical | Mismatched positions (total) |", "|---|---:|---:|---:|",
        f"| vLLM inference | {len(vllm)} | {sum(r['pass'] for r in vllm)} | {sum(r['bit_mismatch_rows'] or 0 for r in vllm)} |",
        f"| Megatron trainer (scoring the reference tokens) | {len(meg)} | {sum(r['pass'] for r in meg)} | "
        f"{sum(r['bit_mismatch_rows'] or 0 for r in meg)} |",
        f"| Megatron CP4 evaluation (zigzag cp=4 admission) | {len(cp4)} | {sum(r['pass'] for r in cp4)} | "
        f"{sum(r['bit_mismatch_rows'] or 0 for r in cp4)} |", "",
        "## IsoExec off (control, 1 GPU): stock vLLM vs stock Megatron on the same tokens", "",
        f"{control.get('bit_mismatch_rows')}/{control.get('positions_compared')} positions mismatched; "
        f"{control.get('bit_mismatch_elements'):,} of {control.get('elements_compared'):,} values differ; "
        f"max abs diff {fmt((control.get('abs_diff') or {}).get('max'))}, mean abs diff "
        f"{fmt((control.get('abs_diff') or {}).get('mean'))}.", "",
        "## vLLM inference (each vs the 1-GPU vLLM reference)", "", *table(lambda r: r["runtime"] == "vllm"), "",
        "## Megatron trainer (full-vocabulary scoring of the reference tokens vs the reference vLLM rows)", "",
        *table(lambda r: r["runtime"] == "megatron" and r["group"] != "cp4_eval"), "",
        "## Megatron CP4 evaluation", "", *table(lambda r: r["group"] == "cp4_eval"), "",
        f"Tensors: {manifest['total_tensor_bytes']:,} bytes of FP32 rows (see manifest.json).", "",
    ]
    (args.out_dir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines[:12]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
