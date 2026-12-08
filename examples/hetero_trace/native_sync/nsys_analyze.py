#!/usr/bin/env python3
"""Per pass of an xsync.py Nsight Systems trace: forward wall time, GPU kernel-busy time (union of kernel
intervals), idle share, kernels, host-device synchronisations and device-to-host copies per forward.

  nsys_analyze.py TRACE.sqlite
"""

import json
import sqlite3
import sys
from collections import defaultdict


def union_len(intervals):
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def main(path):
    db = sqlite3.connect(path)
    q = lambda sql: db.execute(sql).fetchall()  # noqa: E731
    tables = {r[0] for r in q("select name from sqlite_master where type='table'")}
    strings = dict(q("select id, value from StringIds"))

    def text(row_text, row_tid):
        return row_text if row_text is not None else strings.get(row_tid)

    nvtx = [(s, e, text(t, tid)) for s, e, t, tid in q("select start, end, text, textId from NVTX_EVENTS where end is not null")]
    passes = [(s, e, n) for s, e, n in nvtx if n and n.startswith("pass:") and not n.endswith(":census")]
    fwds = sorted((s, e) for s, e, n in nvtx if n == "fwd")
    kernels = sorted(q("select start, end from CUPTI_ACTIVITY_KIND_KERNEL"))
    syncs = sorted(r[0] for r in q("select start from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION")) \
        if "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION" in tables else []
    d2h = sorted(r[0] for r in q("select start from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind = 2")) \
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables else []
    runtime = q("select r.start, s.value from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId = s.id")
    sync_api = sorted(t for t, name in runtime if "Synchronize" in name)

    import bisect

    def count(sorted_list, s, e):
        return bisect.bisect_left(sorted_list, e) - bisect.bisect_left(sorted_list, s)

    out = []
    for ps, pe, name in passes:
        rows = defaultdict(float)
        n = 0
        for s, e in fwds:
            if s < ps or e > pe:
                continue
            n += 1
            i = bisect.bisect_left(kernels, (s, s))
            # kernels launched in the forward end before its closing synchronize; include ones starting in range
            ks = []
            j = max(0, i - 64)
            while j < len(kernels) and kernels[j][0] < e:
                ks_, ke_ = kernels[j]
                if ke_ > s:
                    ks.append((max(ks_, s), min(ke_, e)))
                j += 1
            rows["wall_ns"] += e - s
            rows["busy_ns"] += union_len(ks)
            rows["kernels"] += len(ks)
            rows["cupti_syncs"] += count(syncs, s, e)
            rows["sync_api_calls"] += count(sync_api, s, e)
            rows["d2h_copies"] += count(d2h, s, e)
        if not n:
            continue
        out.append({"pass": name, "forwards": n, "wall_ms_per_fwd": rows["wall_ns"] / n / 1e6,
                    "busy_ms_per_fwd": rows["busy_ns"] / n / 1e6,
                    "idle_share": 1 - rows["busy_ns"] / rows["wall_ns"],
                    "kernels_per_fwd": rows["kernels"] / n, "cupti_syncs_per_fwd": rows["cupti_syncs"] / n,
                    "sync_api_calls_per_fwd": rows["sync_api_calls"] / n, "d2h_copies_per_fwd": rows["d2h_copies"] / n})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
