"""Verify actual Ray workers against a four-node GLM trainer and rollout deployment."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def verify(events, dep):
    errors = [e for e in events if e["event"] == "runtime_placement_error"]
    if errors:
        raise ValueError(f"runtime placement observer errors: {errors}")
    nodes, per_node = dep["nodes"], dep["gpus_per_node"]
    records = [e for e in events if e["event"] == "runtime_placement"]
    result = {}
    devices = {}
    for side in ("trainer", "engine"):
        layout = dep[side]
        rows = [e for e in records if e["side"] == side]
        if len(rows) != nodes * per_node:
            raise ValueError(f"{side}: expected {nodes*per_node} workers, observed {len(rows)}")
        hosts = Counter(r["hostname"] for r in rows)
        if len(hosts) != nodes or set(hosts.values()) != {per_node}:
            raise ValueError(f"{side}: uneven host occupancy {dict(hosts)}")
        devices[side] = {(r["hostname"], r["gpu_uuid"]) for r in rows}
        if len({r["gpu_uuid"] for r in rows}) != len(rows):
            raise ValueError(f"{side}: duplicate GPU UUID")
        worlds = defaultdict(list)
        for r in rows:
            if not r.get("endpoint") or r["endpoint"] == "env://":
                raise ValueError(f"{side}: missing process group rendezvous endpoint for rank {r['rank']}")
            # Independent one-host engines can reuse a loopback address/port on different nodes.
            host_local = side == "engine" and layout.get("per_node") == 1 and layout["count"] == nodes
            key = (r["hostname"] if host_local else None, r["endpoint"])
            worlds[key].append(r)
        count = layout.get("count", 1) if side == "engine" else 1
        if len(worlds) != count:
            raise ValueError(f"{side}: {len(worlds)} rendezvous endpoints, expected {count}")
        ep_hosts = []
        for (_, endpoint), world_rows in worlds.items():
            expected_world = len(rows) // count
            by_rank = {r["rank"]:r for r in world_rows}
            if len(by_rank) != len(world_rows) or set(by_rank) != set(range(expected_world)):
                raise ValueError(f"{side}: {endpoint} has incomplete or duplicate ranks {list(by_rank)}")
            for axis in ("world", "tp", "ep"):
                size = expected_world if axis == "world" else layout[axis]
                groups = set()
                for rank, r in by_rank.items():
                    members = tuple(r[axis]["members"])
                    if rank not in members or len(members) != size or len(set(members)) != size:
                        raise ValueError(f"{side}: rank {rank} reports invalid {axis} members {members}")
                    if any(i not in by_rank or tuple(by_rank[i][axis]["members"]) != members for i in members):
                        raise ValueError(f"{side}: peers disagree on {axis} members {members}")
                    groups.add(members)
                for members in sorted(groups):
                    membership = sorted({by_rank[i]["hostname"] for i in members})
                    if axis == "tp" and len(membership) != 1:
                        raise ValueError(f"{side}: TP group {members} crosses hosts {membership}")
                    if axis == "ep":
                        if side == "trainer" and size > per_node and len(membership) < 2:
                            raise ValueError(f"trainer: EP group {members} did not cross a host")
                        ep_hosts.append(dict(endpoint=endpoint, members=members, hosts=membership))
        result[side] = dict(hosts=dict(hosts), worlds=len(worlds), ep_groups=ep_hosts, rank_records=rows)
    if devices["trainer"] != devices["engine"]:
        raise ValueError("rollout and trainer GPU placement differs")
    return result


def read(events, deployment):
    records = [json.loads(line) for path in sorted(events.glob("*.jsonl"))
               for line in path.read_text().splitlines() if '"runtime_placement' in line]
    return verify(records, deployment)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("events", type=Path)
    ap.add_argument("deployment", type=Path)
    args = ap.parse_args()
    print(json.dumps(read(args.events, json.loads(args.deployment.read_text())), indent=2))


if __name__ == "__main__":
    main()
