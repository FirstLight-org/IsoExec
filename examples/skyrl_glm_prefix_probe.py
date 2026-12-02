"""A real SkyRL request repeated before and after resetting vLLM prefix state."""
import json
import struct


def _consumed_prefix(directory, begin, end):
    lookups = {}
    first_prefills = {}
    for path in directory.glob("*.jsonl"):
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    continue
                event = json.loads(line)
                if not begin <= event["time_ns"] <= end:
                    continue
                if event["event"] == "cache_lookup":
                    lookups[event["request"]] = event["hit"]
                elif event["event"] == "scheduled_prefill":
                    for req, start, _, _ in event["entries"]:
                        first_prefills.setdefault(req, start)
    if len(lookups) != 1 or lookups != first_prefills:
        raise AssertionError(f"cache lookup and first scheduled prefill disagree: {lookups}, {first_prefills}")
    return next(iter(lookups.values()))


async def qualify(client, wave, rows, model, out, *, alignment):
    row = max(rows, key=lambda r: len(r["ids"]))
    if len(row["ids"]) <= alignment:
        raise ValueError("prefix probe requires a real prompt with at least one full hash unit")
    receipts = {}
    generated = []
    for stage in ("cold", "repeat", "warm", "reset"):
        if stage in ("cold", "reset"):
            await client.reset_prefix_cache()
        sample = out / f"prefix-{stage}-trajectories.jsonl"
        obs = await wave(client, [row], 1, 4, model, sample, greedy=True)
        obs["consumed_prefix_tokens"] = _consumed_prefix(out / "events", obs["client_begin_ns"], obs["client_end_ns"])
        rec = json.loads(sample.read_bytes())
        generated.append((rec["ids"], struct.pack(f"<{len(rec['logprobs'])}f", *rec["logprobs"])))
        receipts[stage] = obs
        (out / "prefix-probe.json").write_text(json.dumps(receipts, indent=2) + "\n")
    cold, warm, reset = (receipts[s]["consumed_prefix_tokens"] for s in ("cold", "warm", "reset"))
    if cold or reset or warm < alignment or warm % alignment:
        raise AssertionError(f"unexpected vLLM prefix lifecycle token counts: {cold}, {warm}, {reset}")
    if any(sample != generated[0] for sample in generated[1:]):
        raise AssertionError("warm/reset SkyRL response IDs or sampled logprobs differ from cold")
