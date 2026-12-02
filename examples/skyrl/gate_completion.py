"""Classify reservations arriving while a gated serving process is finishing on Linux."""
import hashlib
import json
import math
import os


def yield_gate(process, verified_completion=None):
    """Return True only when this reservation must classify the run as yielded."""
    if verified_completion is None:
        if process.poll() is not None:
            return False
    elif verified_completion():
        # The workload's whole process group is gone. Its gate may still be
        # collecting the exit status. The caller waits for the actual status.
        return False
    process.terminate()
    return True


def completed_load(directory, arm, cap, sizes, isoexec_revision, skyrl_revision):
    try:
        shutdown = json.loads((directory / "server-shutdown.json").read_bytes())
        group = shutdown["inherited_pgid"]
        if type(group) is not int or group <= 1 or shutdown["remaining_children"] != []:
            return False
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            pass
        else:
            return False

        summary = json.loads((directory / "rollout.json").read_bytes())
        if (summary["arm"] != arm or summary["load_token_limit"] != int(cap)
                or not summary["isoexec_commit"].startswith(isoexec_revision)
                or not summary["skyrl_commit"].startswith(skyrl_revision)):
            return False
        for name, field in (("resolved.json", "resolved_sha256"), ("worker-models.json", "worker_identity_sha256")):
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != summary[field]:
                return False

        waves = [json.loads(line) for line in (directory / "rounds.jsonl").read_text().splitlines()]
        if [(w["requests"], w["round"]) for w in waves] != [(n, r) for n in sizes for r in range(2)]:
            return False
        for w in waves:
            if not (math.isfinite(w["seconds"]) and w["seconds"] > 0 and w["generated"] > 0
                    and 0 < w["peak_scheduled_requests"] <= w["requests"]):
                return False
            source = directory / w["trajectories"]
            if source.parent != directory:
                return False
            responses = [json.loads(line) for line in source.read_text().splitlines()]
            lengths = [len(r["ids"]) for r in responses]
            identities = [(row, repeat) for row in w["row_indices"] for repeat in range(w["samples_per_prompt"])]
            if ([(r["row"], r["repeat"]) for r in responses] != identities
                    or [r["finish"] for r in responses] != w["finish"] or w["max_output_tokens"] != int(cap)):
                return False
            if (len(responses) != w["requests"] or lengths != w["lengths"] or sum(lengths) != w["generated"]
                    or any(not 0 < n <= int(cap) or len(r["logprobs"]) != n or not r["finish"]
                           or not all(type(token) is int and token >= 0 for token in r["ids"])
                           or not all(map(math.isfinite, r["logprobs"])) for r, n in zip(responses, lengths))):
                return False
        return True
    except (KeyError, OSError, TypeError, ValueError):
        # A live or incomplete run must yield immediately when the receipt is
        # absent, still being written, inaccessible or inconsistent.
        return False
