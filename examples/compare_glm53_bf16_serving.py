"""Compare matched SkyRL serving waves from the full model or its released four-layer slice."""

import argparse
from collections import defaultdict
from hashlib import sha256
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
    # IsoExec's engine stores the recurrent (KDA) state in its own layout, passed to vLLM as additional config; the
    # native engine keeps vLLM's. It belongs to the arm, like the logprob provider, not to the matched settings.
    if cfg.pop("mamba_state_layout", None) is not None and arm == "native":
        raise ValueError("unexpected IsoExec recurrent-state layout in the native arm")
    load_profile = summary.get("scope") == "four-layer one-B200 production load"
    if load_profile:
        for filename, key in (("resolved.json", "resolved_sha256"), ("worker-models.json", "worker_identity_sha256")):
            if sha256((directory / filename).read_bytes()).hexdigest() != summary[key]:
                raise ValueError(f"{key} disagrees with actual serving receipt at {directory}")
        if (cfg["graph_mode"] != "FULL_AND_PIECEWISE" or cfg["graph_sizes"] != [1, 2, 4, 8, 16, 32, 64, 128]
                or cfg["max_num_seqs"] != 128 or cfg["max_num_batched_tokens"] != 4096
                or not cfg["chunked_prefill"] or not cfg["prefix_cache"]
                or cfg["cache_bytes_per_rank"] != summary["fixed_cache_bytes"]):
            raise ValueError(f"incomplete four-layer load capacity at {directory}")
    ranks = list(range(1 if load_profile else 4))
    layers = list(range(4 if load_profile else 45))
    if cfg["tp"] != len(ranks) or not cfg["ep"] or sorted(w["rank"] for w in workers) != ranks:
        raise ValueError(f"incomplete worker placement at {directory}")
    for worker in workers:
        if (worker["gpu_uuid"] != cfg["devices"][worker["rank"]]
                or worker["layers"] != layers or worker["routed"] != layers[3:]
                or worker["tp_members"] != ranks or worker["ep_members"] != ranks):
            raise ValueError(f"incomplete serving worker {worker['rank']} at {directory}")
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
        if load_profile and not (0 <= row["peak_decode_requests"] <= row["peak_scheduled_requests"]
                                 <= row["peak_running_requests"] <= size and row["peak_scheduled_requests"] > 0):
            raise ValueError(f"inconsistent observed concurrency at {directory} for {key}")
        row["samples_by_prompt"] = counts
        rounds[key] = row
    sizes = {size for size, _ in rounds}
    if load_profile:
        selection = summary["load_waves"] or [f"{size}/{r}" for size in (32, 64, 128) for r in range(2)]
        expected = {tuple(map(int, key.split("/"))) for key in selection}
    else:
        if not {1, 128}.issubset(sizes):
            raise ValueError(f"incomplete serving waves at {directory}")
        expected = {(size, r) for size in sizes for r in range(1 if size == 1 else 2)}
    if rounds.keys() != expected:
        raise ValueError(f"incomplete serving waves at {directory}")
    primary = [row for (size, _), row in rounds.items() if size == 128]
    if primary:
        if not load_profile and any(row["max_output_tokens"] != 1024 for row in primary):
            raise ValueError(f"full-model BS128 waves require the production 1024-token cap at {directory}")
        tps = sum(r["generated"] for r in primary) / sum(r["seconds"] for r in primary)
        if not math.isclose(tps, summary["generated_tok_s"], rel_tol=1e-9):
            raise ValueError(f"primary throughput disagrees with per-wave records at {directory}")
    elif summary["generated_tok_s"] is not None:
        raise ValueError(f"unexpected primary throughput without BS128 at {directory}")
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
    for key in ("scope", "skyrl_commit", "harness_commit", "load_token_limit", "policy_deployment_sha256"):
        if native.get(key) != iso.get(key):
            raise ValueError(f"serving arms differ in {key}")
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
            if native.get("load_token_limit"):
                result[arm]["waves"] = [
                    {k: row[k] for k in ("round", "generated", "seconds", "output_tok_s", "peak_running_requests",
                                        "peak_scheduled_requests", "peak_decode_requests", "observed_graph_replays")}
                    for row in (pair[index] for pair in waves)
                ]
        n, i = result["native"], result["isoexec"]
        result["elapsed_ratio_iso_over_native"] = i["seconds"] / n["seconds"]
        result["throughput_ratio_iso_over_native"] = i["output_tok_s"] / n["output_tok_s"]
        result["time_per_token_ratio_iso_over_native"] = (i["seconds"] / i["generated"]) / (n["seconds"] / n["generated"])
        results.append(result)
    primary = next((row for row in results if row["offered_concurrency"] == 128), None)
    scope = native.get("scope", "full-model four-B200 serving")
    within_limit = primary["time_per_token_ratio_iso_over_native"] < 1.10 if primary else None
    return dict(scope=scope, revision=native["isoexec_commit"], skyrl_commit=native.get("skyrl_commit"),
                devices=ncfg["devices"], worker_bindings=dict(native=nbindings, isoexec=ibindings), rows=results,
                primary_under_10_percent_overhead=within_limit,
                full_model_serving_target_met=within_limit if scope == "full-model four-B200 serving" else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("isoexec", type=Path)
    parser.add_argument("--require-under-10-percent", action="store_true",
                        help="require full-model four-B200 BS128 seconds per generated token below 1.10x native")
    args = parser.parse_args()
    comparison = compare(args.native, args.isoexec)
    print(json.dumps(comparison, indent=2))
    if args.require_under_10_percent and not comparison["full_model_serving_target_met"]:
        raise SystemExit(1)
