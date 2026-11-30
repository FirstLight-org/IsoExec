"""Read the ``[GLM53-OPERANDS]`` lines of a GLM-5.3-Flash run (``ISOEXEC_GLM53_OPERAND_DIGEST=1``) and check that after
every weight update the engine's forward reads the trainer's FP8 operand bytes.

    python examples/check_glm53_operands.py RUN/skyrl.log

For runs with different TP or EP degrees, the checker reads canonical shards from every rank and matches the
checkpoint synchronization and one weight synchronization per optimizer step by update number. Worker output may
arrive out of order. On a single rank, every layer prints, on each side, a digest of its operand bytes at the load and after every refresh (the trainer:
after an optimizer step, ``requantize_master`` of the tensors whose master changed; the engine: after a weight update,
the registered operands it received). In log order: each engine line must state the digest the trainer stated LAST for
that layer (the load line before any optimizer step). An engine line that states FP8 masters (``masters=N``, N > 0)
fails the check: engines hold operands only. Prints one line per engine refresh and a verdict; exit code 1 if any
digest differs, an engine holds a master, or no update was seen.
"""
from __future__ import annotations

import json
import re
import sys

FIELD = re.compile(r"(\w+)=(\{[^}]*\}|\S+)")


def check_shards(records) -> int:
    """SkyRL sends the checkpoint before training, then syncs once after each optimizer step."""
    from collections import defaultdict

    states = defaultdict(dict)
    ranks = defaultdict(set)
    layouts = {}
    layer_counts = set()
    counts = defaultdict(set)
    for record in records:
        side = record["side"]
        event, count, layer = record["event"], record["count"], record["layer"]
        tp, ep = record["tp"], record["ep"]
        ranks_here = record["tp_rank"], record["ep_rank"]
        if (event, count) != ("load", 0) and not (event == "refresh" and count > 0):
            raise ValueError(f"unrecognized {side} event {event} at count {count}")
        if side not in ("trainer", "engine") or (side == "engine" and record["masters"] != 0):
            raise ValueError(f"invalid operand inventory on {side} rank {ranks_here}")
        if layouts.setdefault(side, (tp, ep)) != (tp, ep) or not (0 <= ranks_here[0] < tp and 0 <= ranks_here[1] < ep):
            raise ValueError(f"inconsistent {side} placement at rank {ranks_here}")
        layer_counts.add(record["layers"])
        counts[side].add(count)
        state = side, count, layer
        ranks[state].add(ranks_here)
        for group, digest in record["groups"].items():
            previous = states[state].setdefault(group, digest)
            if previous != digest:
                raise ValueError(f"{side} count {count} layer {layer}: replicas disagree on {group}")

    if len(layer_counts) != 1 or not counts["engine"] or not counts["trainer"]:
        raise ValueError("missing trainer or engine operand inventory")
    last = max(counts["trainer"])
    if last == 0 or counts["trainer"] != set(range(last + 1)) or counts["engine"] != set(range(last + 2)):
        raise ValueError("expected the initial engine synchronization and one synchronization per optimizer step")
    layers = layer_counts.pop()
    for count in sorted(counts["engine"]):
        trainer_count = max(0, count - 1)
        for layer in range(layers):
            keys = ("engine", count, layer), ("trainer", trainer_count, layer)
            for key in keys:
                tp, ep = layouts[key[0]]
                seen = ranks[key]
                if {r[0] for r in seen} != set(range(tp)) or {r[1] for r in seen} != set(range(ep)):
                    raise ValueError(f"missing rank report for {key}")
            if not states[keys[0]] or states[keys[0]] != states[keys[1]]:
                raise ValueError(f"engine update {count}, trainer update {trainer_count}, layer {layer}: "
                                 "operand shards differ")
    print(f"[GLM53-SHARDS] PASS: {layers} layers, checkpoint and {last} optimizer steps")
    return 0


def main(path: str) -> int:
    shards = []
    trainer: dict = {}
    updates: dict = {}
    order: list = []
    for line in open(path, errors="replace"):
        if "[GLM53-SHARDS] {" in line:
            payload = line.split("[GLM53-SHARDS] ", 1)[1].lstrip()
            shards.append(json.JSONDecoder().raw_decode(payload)[0])
            continue
        at = line.find("[GLM53-OPERANDS]")
        if at < 0:
            continue
        f = dict(FIELD.findall(line[at:]))
        layer, key = int(f["layer"]), (f["tp_rank"], f["ep_rank"])
        if f["side"] == "engine" and int(f.get("masters", 0)):
            # an engine holds no master of an FP8 tensor (its lines state how many it holds)
            print(f"[GLM53-OPERANDS] FAIL: engine rank {key} layer {layer} holds {f['masters']} FP8 masters; an engine "
                  f"registers operands only")
            return 1
        if f["side"] == "trainer":
            trainer[layer] = (f["digest"], f["event"], f["count"], f.get("refresh", ""))
            continue
        if f["event"] != "refresh":
            if layer in trainer and trainer[layer][0] != f["digest"]:
                print(f"[GLM53-OPERANDS] engine load, layer {layer}: digest {f['digest']} != trainer {trainer[layer][0]}")
                return 1
            continue
        update = (int(f["count"]), key)
        if update not in updates:
            updates[update] = []
            order.append(update)
        want = trainer.get(layer)
        updates[update].append((layer, int(f["bytes"]), f["digest"], want, f.get("refresh", "")))
    if shards:
        try:
            return check_shards(shards)
        except ValueError as err:
            print(f"[GLM53-SHARDS] FAIL: {err}")
            return 1
    bad = 0
    for update in order:
        rows = updates[update]
        differ = [r for r in rows if r[3] is None or r[3][0] != r[2]]
        bad += len(differ)
        steps = sorted({r[3][2] for r in rows if r[3] is not None})
        print(f"[GLM53-OPERANDS] engine update {update[0]} (rank {update[1]}): operand digests of {len(rows)} layers, "
              f"{sum(r[1] for r in rows)} bytes, vs the trainer's after its refresh {steps}: {len(differ)} differ"
              + (f" (layers {[r[0] for r in differ]})" if differ else ""))
    if not order:
        print("[GLM53-OPERANDS] no engine refresh in the log")
        return 1
    print(f"[GLM53-OPERANDS] {'PASS' if not bad else 'FAIL'}: {len(order)} engine updates, {bad} layer digests differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
