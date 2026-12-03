"""Compare two sides of the end-to-end run (``run.py`` output directories): the contract first, then every bit.

    python -m isoexec.runtimes.vllm.e2e.compare A_DIR B_DIR [--json OUT]

1. The contract, refused on any difference: the op-class record of every worker of both sides
   (``ops/_op_class.require_same_record``; all workers of one side must agree first), the determinism switches
   (``core/flags.NUMERICS_SWITCHES``) of every worker, the checkpoint (shard SHA-256s and config files), the prompt
   manifest SHA-256, the draw (temperature, top-k, top-p, seed base, max_tokens), and the arm. Everything else (commit, TP, graph
   mode, GPUs, concurrency, logprobs=-1 vs 0, versions) is listed as a difference, not refused: a gate varies exactly
   those.
2. The bits, per request in manifest order: token divergence (the first differing position), and on the common
   prefix before it, positions whose chosen-token logprob bits differ and positions whose full-row SHA-256 differ
   (rows only when both sides kept them).

Exit status 0 only when the contract holds and nothing differs; 1 on a mismatch; 2 on a contract refusal.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(spec: str) -> tuple[dict, list[dict]]:
    """``DIR`` (check 0) or ``DIR:K`` (check K of ``--checks``, in the same engine). ``meta["check"]`` is that check:
    label, temperature, top_k, top_p, seed_base, logprobs, max_tokens, concurrency, run_sha256 (format 1, a greedy-only run with
    ``--check-repeats``, reads the same way)."""
    d, _, k = spec.rpartition(":") if not Path(spec).exists() and ":" in spec else (spec, "", "0")
    k = int(k or 0)
    meta = json.loads(Path(d, "manifest.json").read_text())
    reqs_file = Path(d, f"requests.r{k}.jsonl" if k else "requests.jsonl")
    reqs = [json.loads(line) for line in reqs_file.read_text().splitlines()] if reqs_file.exists() else []
    if meta.get("format", 1) >= 2:
        check = dict(meta["checks"][k]) if meta.get("checks") else {}
    else:
        s, c = meta["sampling"], meta["check"]
        check = {"label": "greedy:rows" if s["logprobs"] == -1 else "greedy:ids", "temperature": s["temperature"],
                 "seed_base": None, "logprobs": s["logprobs"], "max_tokens": s["max_tokens"],
                 "concurrency": c["concurrency"], **(c.get("repeats") or [c])[k]}
    if check:  # manifests before top-k / top-p checks drew with both off
        check.setdefault("top_k", 0)
        check.setdefault("top_p", 1.0)
    return dict(meta, check=check), reqs


class ContractRefusal(RuntimeError):
    pass


def _one(meta: dict, key: str, what: str):
    """The value every worker of one side reports for ``key`` (refused when the side's own workers disagree)."""
    vals = [w.get(key) for w in meta["workers"]]
    if any(v != vals[0] for v in vals):
        raise ContractRefusal(f"{what}: the workers of one side disagree on {key}: {vals}")
    return vals[0]


def contract(a: dict, b: dict) -> list[str]:
    """Refuse a contract difference; return the reported (allowed) differences."""
    from isoexec.ops._op_class import OpClassRefusal, require_same_record

    if a["arm"] != b["arm"]:
        raise ContractRefusal(f"arm: {a['arm']} vs {b['arm']}")
    try:
        require_same_record(_one(a, "op_class_record", "A"), _one(b, "op_class_record", "B"), who="B", here="A")
    except OpClassRefusal as e:
        raise ContractRefusal(str(e)) from e
    sa, sb = _one(a, "switches", "A"), _one(b, "switches", "B")
    bad = {k: (sa.get(k), sb.get(k)) for k in sorted(set(sa) | set(sb)) if sa.get(k) != sb.get(k)}
    if bad:
        raise ContractRefusal(f"determinism switches differ (A, B): {bad}")
    for key in ("shards", "files"):
        if a["checkpoint"].get(key) != b["checkpoint"].get(key):
            diff = sorted(k for k in set(a["checkpoint"][key]) | set(b["checkpoint"][key])
                          if a["checkpoint"][key].get(k) != b["checkpoint"][key].get(k))
            raise ContractRefusal(f"checkpoint {key} differ: {diff}")
    if a["prompts"]["sha256"] != b["prompts"]["sha256"]:
        raise ContractRefusal(f"prompt manifests differ: {a['prompts']} vs {b['prompts']}")
    draw = ("temperature", "top_k", "top_p", "seed_base", "max_tokens")
    if [a["check"].get(x) for x in draw] != [b["check"].get(x) for x in draw]:
        raise ContractRefusal(f"the draw differs (temperature, top_k, top_p, seed_base, max_tokens): "
                              f"{[a['check'].get(x) for x in draw]} vs {[b['check'].get(x) for x in draw]}")
    notes = []
    ea, eb = a.get("engine", {}), b.get("engine", {})
    for k in sorted(set(ea) | set(eb)):
        if ea.get(k) != eb.get(k) and k != "num_gpu_blocks":
            notes.append(f"engine.{k}: {ea.get(k)} | {eb.get(k)}")
    if a["tree"]["commit"] != b["tree"]["commit"] or a["tree"]["dirty_digest"] != b["tree"]["dirty_digest"]:
        notes.append(f"tree: {a['tree']['commit'][:12]}+{a['tree']['dirty_digest']} | "
                     f"{b['tree']['commit'][:12]}+{b['tree']['dirty_digest']}")
    da = [w["device"]["name"] + "/" + w["device"]["uuid"][-8:] for w in a["workers"]]
    db = [w["device"]["name"] + "/" + w["device"]["uuid"][-8:] for w in b["workers"]]
    if da != db:
        notes.append(f"devices: {da} | {db}")
    if a["check"]["concurrency"] != b["check"]["concurrency"]:
        notes.append(f"concurrency: {a['check']['concurrency']} | {b['check']['concurrency']}")
    for k in sorted(set(a["versions"]) | set(b["versions"])):
        if a["versions"].get(k) != b["versions"].get(k):
            notes.append(f"versions.{k}: {a['versions'].get(k)} | {b['versions'].get(k)}")
    if a["check"]["logprobs"] != b["check"]["logprobs"]:
        notes.append(f"logprobs: {a['check']['logprobs']} | {b['check']['logprobs']} (rows compared only if both kept; "
                     f"under the class, -1 is vLLM's gathered path and 0 the vocab-parallel head)")
    return notes


def bits(ra: list[dict], rb: list[dict]) -> dict:
    """Per request of the common manifest prefix (a side that checked ``--requests N`` covers the first N)."""
    n = min(len(ra), len(rb))
    ra, rb = ra[:n], rb[:n]
    if not n or [r["prompt_sha256"] for r in ra] != [r["prompt_sha256"] for r in rb]:
        raise ContractRefusal("the two sides' requests are not the same prompts in the same order")
    out = {"requests": n, "tokens": 0, "token_diverged": [], "lp_mismatch_positions": 0, "lp_mismatch_requests": 0,
           "row_mismatch_positions": 0, "row_mismatch_requests": 0, "rows_compared": 0, "equal_requests": 0}
    for x, y in zip(ra, rb):
        n = min(len(x["ids"]), len(y["ids"]))
        out["tokens"] += n
        first = next((k for k in range(n) if x["ids"][k] != y["ids"][k]), None)
        if first is None and len(x["ids"]) != len(y["ids"]):
            first = n
        upto = n if first is None else first
        lp = sum(1 for k in range(upto) if x["lp_bits"][k] != y["lp_bits"][k])
        rows = 0
        if x.get("row_sha256") is not None and y.get("row_sha256") is not None:
            out["rows_compared"] += upto
            rows = sum(1 for k in range(upto) if x["row_sha256"][k] != y["row_sha256"][k])
        if first is not None:
            first_lp = next((k for k in range(upto) if x["lp_bits"][k] != y["lp_bits"][k]), None)
            out["token_diverged"].append({"i": x["i"], "source": x["source"], "index": x["index"], "first": first,
                                          "first_lp_mismatch": first_lp, "len": n})
        out["lp_mismatch_positions"] += lp
        out["lp_mismatch_requests"] += bool(lp)
        out["row_mismatch_positions"] += rows
        out["row_mismatch_requests"] += bool(rows)
        out["equal_requests"] += first is None and not lp and not rows
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    (ma, ra), (mb, rb) = load(args.a), load(args.b)
    result: dict = {"a": args.a, "b": args.b}
    try:
        result["differences"] = contract(ma, mb)
        result["bits"] = bits(ra, rb)
    except ContractRefusal as e:
        result["refused"] = str(e)
        print(f"CONTRACT REFUSED: {e}")
        if args.json:
            Path(args.json).write_text(json.dumps(result, indent=1) + "\n")
        return 2
    r = result["bits"]
    clean = r["equal_requests"] == r["requests"]
    result["verdict"] = "IDENTICAL" if clean else "MISMATCH"
    for name, m in (("A", ma), ("B", mb)):
        print(f"{name}={args.a if name == 'A' else args.b} [{m['arm']} tp{m['engine'].get('tensor_parallel_size')} "
              f"{m['engine'].get('cudagraph_mode')} {m['check'].get('label')} c={m['check'].get('concurrency')}]")
    for note in result["differences"]:
        print(f"  differs (allowed): {note}")
    print(f"run_sha256 equal: {ma['check'].get('run_sha256') == mb['check'].get('run_sha256')}")
    print(f"{result['verdict']}: requests={r['requests']} tokens={r['tokens']} "
          f"token_divergent_requests={len(r['token_diverged'])} lp_bit_mismatch_positions={r['lp_mismatch_positions']} "
          f"(in {r['lp_mismatch_requests']} requests) row_hash_mismatch_positions={r['row_mismatch_positions']} "
          f"(in {r['row_mismatch_requests']} requests, {r['rows_compared']} rows compared) "
          f"identical_requests={r['equal_requests']}")
    for d in r["token_diverged"][:20]:
        print(f"  request {d['i']} ({d['source']}#{d['index']}): first token divergence at {d['first']}, "
              f"first logprob-bit mismatch at {d['first_lp_mismatch']}")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1) + "\n")
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
