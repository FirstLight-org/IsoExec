"""Compare completed full-model GSM8K waves from the SkyRL serving control."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path


def read(directory):
    def load(name):
        return json.loads((directory / name).read_bytes())

    summary = load("rollout.json")
    cfg = load("resolved.json")
    workers = load("worker-models.json")
    arm = summary["arm"]
    if arm not in ("isoexec", "native"):
        raise ValueError(f"unexpected serving arm at {directory}")
    expected_logprobs = "raw_logprobs" if arm == "isoexec" else "processed_logprobs"
    if cfg.pop("logprobs_mode") != expected_logprobs:
        raise ValueError(f"unexpected {arm} logprob provider")
    ranks = list(range(4))
    if cfg["tp"] != 4 or not cfg["ep"] or sorted(w["rank"] for w in workers) != ranks:
        raise ValueError(f"incomplete four-worker placement at {directory}")
    for worker in workers:
        if (worker["gpu_uuid"] != cfg["devices"][worker["rank"]]
                or worker["layers"] != list(range(45)) or len(worker["routed"]) != 42
                or worker["tp_members"] != ranks or worker["ep_members"] != ranks):
            raise ValueError(f"incomplete full-model worker {worker['rank']} at {directory}")
        if (worker["package"] == "isoexec.models.glm5_3_flash") != (arm == "isoexec"):
            raise ValueError(f"worker with unexpected model binding at {directory}")

    rounds = {}
    for line in (directory / "rounds.jsonl").read_text().splitlines():
        row = json.loads(line)
        size, repeat = key = row["offered_concurrency"], row["round"]
        if key in rounds or repeat not in ((0,) if size == 1 else (0, 1)):
            raise ValueError(f"duplicate or unexpected wave {key} at {directory}")
        if (len(row["lengths"]) != size or row["generated"] <= 0 or row["generated"] != sum(row["lengths"])
                or not math.isfinite(row["seconds"]) or row["seconds"] <= 0):
            raise ValueError(f"inconsistent wave counts at {directory} for {key}")
        declared = row["samples_per_prompt"]
        counts = row.get("samples_by_prompt", declared if isinstance(declared, list) else [declared] * row["source_prompts"])
        if (len(counts) != len(row["row_indices"]) or len(counts) != row["source_prompts"]
                or any(type(n) is not int or n < 1 for n in counts) or sum(counts) != size or row["requests"] != size):
            raise ValueError(f"inconsistent per-prompt sample counts at {directory} for {key}")
        row["samples_by_prompt"] = counts
        rounds[key] = row
    sizes = {size for size, _ in rounds}
    if (not {1, 128}.issubset(sizes) or
            any((size, 1) not in rounds or (size, 0) not in rounds for size in sizes if size != 1)):
        raise ValueError(f"incomplete serving waves at {directory}")
    primary = [rounds[128, r] for r in (0, 1)]
    tps = sum(r["generated"] for r in primary) / sum(r["seconds"] for r in primary)
    if not math.isclose(tps, summary["generated_tok_s"], rel_tol=1e-9):
        raise ValueError(f"primary throughput disagrees with per-wave records at {directory}")
    bindings = [
        dict(rank=w["rank"], model=w["model"], expert_providers=w["expert_providers"],
             program_digest=w["program"]["digest"] if w["program"] is not None else None)
        for w in sorted(workers, key=lambda w: w["rank"])
    ]
    return summary, cfg, rounds, bindings


def compare(native_dir, isoexec_dir):
    native, ncfg, nrows, nbindings = read(native_dir)
    iso, icfg, irows, ibindings = read(isoexec_dir)
    if (native["arm"], iso["arm"]) != ("native", "isoexec"):
        raise ValueError("expected native followed by IsoExec")
    for key in ("isoexec_commit", "checkpoint_index_sha256", "prompt_manifest_sha256", "launcher",
                "router", "generate_path", "engine_seed", "request_seed", "timed"):
        if native[key] != iso[key]:
            raise ValueError(f"serving arms differ in {key}")
    if native.get("skyrl_commit") != iso.get("skyrl_commit"):
        raise ValueError("serving arms differ in skyrl_commit")
    if ncfg != icfg or nrows.keys() != irows.keys():
        raise ValueError("arms differ in worker devices, engine settings or measured batch sizes")

    grouped = defaultdict(list)
    for key, nr in nrows.items():
        ir = irows[key]
        for field in ("row_indices", "prompt_lengths", "samples_by_prompt", "requests", "sampling_params",
                      "source_prompts", "max_output_tokens", "cache_salt"):
            if nr[field] != ir[field]:
                raise ValueError(f"wave {key} differs in {field}")
        grouped[key[0]].append((nr, ir))
    results = []
    for size, waves in sorted(grouped.items()):
        result = dict(offered_concurrency=size, rounds=len(waves))
        for index, arm in enumerate(("native", "isoexec")):
            generated = sum(pair[index]["generated"] for pair in waves)
            seconds = sum(pair[index]["seconds"] for pair in waves)
            result[arm] = dict(generated=generated, seconds=seconds, output_tok_s=generated / seconds)
        n, i = result["native"], result["isoexec"]
        result["elapsed_ratio_iso_over_native"] = i["seconds"] / n["seconds"]
        result["throughput_ratio_iso_over_native"] = i["output_tok_s"] / n["output_tok_s"]
        result["time_per_token_ratio_iso_over_native"] = (i["seconds"] / i["generated"]) / (n["seconds"] / n["generated"])
        results.append(result)
    primary = next(row for row in results if row["offered_concurrency"] == 128)
    return dict(revision=native["isoexec_commit"], skyrl_commit=native.get("skyrl_commit"),
                devices=ncfg["devices"], worker_bindings=dict(native=nbindings, isoexec=ibindings), rows=results,
                primary_under_10_percent_overhead=primary["time_per_token_ratio_iso_over_native"] < 1.10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("isoexec", type=Path)
    parser.add_argument("--require-under-10-percent", action="store_true",
                        help="require pooled BS128 seconds per generated token to be strictly below 1.10x native")
    args = parser.parse_args()
    comparison = compare(args.native, args.isoexec)
    print(json.dumps(comparison, indent=2))
    if args.require_under_10_percent and not comparison["primary_under_10_percent_overhead"]:
        raise SystemExit(1)
