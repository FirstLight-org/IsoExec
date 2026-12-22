#!/usr/bin/env python3
"""Write a tensor manifest for one run: every full-logprob row set the selected attempts produced.

    manifest.py RUN --out RUN/manifest.json [--extra CASE_DIR ...]

One entry per case: its case id, attempt directory, token file, and every shard of its rows
(file relative to RUN, shape, dtype, bytes, sha256 from rows/index.json, re-hashed here). A
scoring case (Megatron) lists the rows it produced for each inference input it scored.
`compare.py pair A B` re-verifies bitwise equality of any two entries from these files alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cases
import plan
from rowstore import sha256_file


def rowset(run: Path, case_dir: Path) -> dict:
    index = json.loads((case_dir / "rows" / "index.json").read_text())
    tokens = json.loads((case_dir / "tokens.json").read_text())
    shards = []
    for shard in index["shards"]:
        path = case_dir / "rows" / shard["file"]
        digest = sha256_file(path)
        if digest != shard["sha256"]:
            raise ValueError(f"{path}: sha256 {digest} differs from index {shard['sha256']}")
        shards.append({"file": str(path.relative_to(run)), "positions": [shard["start"], shard["stop"]],
                       "shape": shard["shape"], "dtype": shard["dtype"], "bytes": shard["bytes"],
                       "sha256": digest})
    return {"dir": str(case_dir.relative_to(run)), "tokens": str((case_dir / "tokens.json").relative_to(run)),
            "positions": index["positions"], "vocab": index["vocab"], "output_len": len(tokens["output_ids"]),
            "stop_reason": tokens.get("stop_reason"), "scored_from": index.get("scored_from"),
            "bytes": sum(s["bytes"] for s in shards), "shards": shards}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    run = args.run.resolve()
    entries = []
    for c in cases.ordered(cases.CASES):
        if not c.active:
            continue
        found = plan.latest_ok(run, c.phase, c.case_id)
        if found is None:
            continue
        entry = {"case_id": c.case_id, "phase": c.phase, "runtime": c.runtime, "mode": c.mode, "gpus": c.gpus,
                 "parallel": c.parallel.__dict__, "attempt": str(found.relative_to(run)), "rowsets": []}
        if c.runtime == "vllm":
            entry["rowsets"].append(rowset(run, found))
        else:
            for sub in sorted(p for p in found.iterdir() if (p / "rows" / "index.json").is_file()):
                entry["rowsets"].append(rowset(run, sub))
        entries.append(entry)
    total = sum(r["bytes"] for e in entries for r in e["rowsets"])
    manifest = {"run": str(run), "vocab": cases.MODEL_VOCAB, "dtype": "float32",
                "layout": "rows/shard-NNNNN.npy = float32 [positions, vocab]; row p predicts output_ids[p]",
                "cases": entries, "total_tensor_bytes": total}
    args.out.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"cases": len(entries), "total_tensor_bytes": total}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
