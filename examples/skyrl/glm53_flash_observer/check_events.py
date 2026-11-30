"""Require a consumed local cache hit, a multi-dispatch prompt, and both CUDA replay modes on real requests."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

def check(path):
    events = sorted((json.loads(line) for f in Path(path).glob("*.jsonl") for line in f.read_text().splitlines()),
                    key=lambda e:e["time_ns"])
    lookups, prefills, executed = defaultdict(list), defaultdict(list), set()
    modes = Counter()
    publications = []
    for e in events:
        if e["event"] == "cache_lookup":
            lookups[e["request"]].append(e["hit"])
        elif e["event"] == "mamba_partial_publish":
            publications.append((e["request"], e["tokens"], e["hash_block"], e["physical_block"]))
        elif e["event"] == "scheduled_prefill":
            for key,start,n,prompt in e["entries"]:
                prefills[key].append((start,n,prompt))
        elif e["event"] == "replay":
            assert e["requests"] and min(e["requests"].values()) > 0
            if e["mode"] == "PIECEWISE":
                assert e["segments"] > 0
            modes[e["mode"]] += 1
            executed.update(e["requests"])
    hits = {k:v[0][0] for k,v in prefills.items() if k in executed and v[0][0] > 0 and v[0][0] in lookups[k]}
    chunks = {k:v for k,v in prefills.items() if k in executed and len(v) >= 2
              and any(a+n < prompt and any(b==a+n for b,_,_ in v[i+1:]) for i,(a,n,prompt) in enumerate(v))}
    result = {"real_requests_with_prefill":len(prefills), "cache_hit_requests":len(hits),"cache_hit_tokens":sum(hits.values()),
              "positive_cache_credits":hits, "multi_dispatch_prefills":len(chunks),"chunk_examples":dict(list(chunks.items())[:3]),
              "replay_counts":dict(modes), "mamba_partial_publish_events":len(publications),
              "published_boundaries":sorted({p[1] for p in publications}),
              "published_hash_units":sorted({p[2] for p in publications}),
              "published_physical_block_sizes":sorted({p[3] for p in publications})}
    passed = bool(hits and chunks and min(modes.get(m,0) for m in ("FULL","PIECEWISE"))>0)
    return result,passed

if __name__ == "__main__":
    evidence,passed=check(sys.argv[1])
    print(json.dumps(evidence,indent=2))
    raise SystemExit(0 if passed else 1)
