"""Summarize actual vLLM scheduler and graph records inside one complete HTTP generation wave."""
from collections import Counter
import json


def wave_dispatch(directory, begin, end):
    modes = Counter()
    full_sizes = Counter()
    widths = Counter()
    running = waiting = rows = decode = hits = hit_tokens = preempted = 0
    for path in directory.glob("*.jsonl"):
        with path.open() as logs:
            for line in logs:
                # Another producer can be writing its final line while this wave closes.
                if not line.endswith("\n"):
                    continue
                event = json.loads(line)
                if not begin <= event["time_ns"] <= end:
                    continue
                kind = event["event"]
                if kind == "scheduled_batch":
                    widths[event["requests"]] += 1
                    running = max(running, event["active"])
                    waiting = max(waiting, event["waiting"])
                    rows = max(rows, event["batched_tokens"])
                    decode = max(decode, event["decode_requests"])
                    preempted += event.get("preempted", 0)
                elif kind == "replay":
                    modes[event["mode"]] += 1
                    if event["mode"] == "FULL":
                        full_sizes[event["captured_tokens"]] += 1
                elif kind == "cache_lookup" and event["hit"]:
                    hits += 1
                    hit_tokens += event["hit"]
    if not widths:
        raise RuntimeError("missing actual scheduler output for completed HTTP wave")
    return dict(begin_monotonic_ns=begin, end_monotonic_ns=end, scheduler_steps=sum(widths.values()),
                peak_running_requests=running, peak_scheduled_requests=max(widths), peak_decode_requests=decode,
                peak_waiting_requests=waiting, peak_batched_tokens=rows, preemptions=preempted,
                scheduled_widths=dict(sorted(widths.items())),
                observed_graph_replays=dict(modes), full_replay_token_counts=dict(sorted(full_sizes.items())),
                positive_cache_lookups=hits, lookup_hit_tokens=hit_tokens)
