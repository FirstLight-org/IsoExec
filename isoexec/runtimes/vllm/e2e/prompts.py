"""The fixed prompt manifest of the end-to-end comparison: the same token ids on every host, from no RNG library.

Two halves, interleaved in one fixed order:

* ``gsm8k``: the first 64 questions of the GSM8K test split, each a single user turn through the checkpoint's chat
  template (``add_generation_prompt``), stored as token ids in ``gsm8k_test64_qwen3_5.json`` (so neither host
  tokenizes, and a tokenizer version cannot split the hosts). ``write_gsm8k`` regenerates the file.
* ``random``: 64 prompts of uniform token ids in ``[RANDOM_LOW, RANDOM_HIGH)`` (ordinary BPE ids of the Qwen3.5
  vocabulary: no special, image or video token), lengths log-spaced from ``RANDOM_MIN_LEN`` to ``RANDOM_MAX_LEN``,
  so prefills cover one GDN chunk up to dozens and decode steps mix short and long contexts. Every id is a
  SHA-256 counter: the manifest is a pure function of this file.

``manifest_sha256`` covers the token ids in order; the run's manifest records it and the comparer refuses two runs
whose prompts differ.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

GSM8K_FILE = Path(__file__).with_name("gsm8k_test64_qwen3_5.json")
GSM8K_COUNT = 64
RANDOM_COUNT = 64
RANDOM_MIN_LEN, RANDOM_MAX_LEN = 16, 3072
RANDOM_LOW, RANDOM_HIGH = 10, 151000
SEED = "isoexec-e2e-v1"


def _u64(*key) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, (SEED, *key))).encode()).digest()[:8], "little")


def random_prompts(n: int = RANDOM_COUNT) -> list[list[int]]:
    lens = [round(RANDOM_MIN_LEN * (RANDOM_MAX_LEN / RANDOM_MIN_LEN) ** (i / (n - 1))) for i in range(n)]
    span = RANDOM_HIGH - RANDOM_LOW
    return [[RANDOM_LOW + _u64("tok", i, j) % span for j in range(L)] for i, L in enumerate(lens)]


def gsm8k_prompts() -> list[list[int]]:
    data = json.loads(GSM8K_FILE.read_text())
    return [list(map(int, p)) for p in data["prompts"]]


def prompts() -> list[dict]:
    """``[{"source", "index", "ids"}]`` in the manifest's fixed order (a SHA-256 key per prompt sorts the two halves
    together, so every wave of a closed-loop run mixes real text with random tokens of every length)."""
    rows = [{"source": "gsm8k", "index": i, "ids": p} for i, p in enumerate(gsm8k_prompts())]
    rows += [{"source": "random", "index": i, "ids": p} for i, p in enumerate(random_prompts())]
    rows.sort(key=lambda r: _u64("order", r["source"], r["index"]))
    return rows


def ids_sha256(ids) -> str:
    """SHA-256 over little-endian int32 token ids (``integrations/skyrl/evidence.prefix_digest``'s encoding)."""
    return hashlib.sha256(b"".join(int(t).to_bytes(4, "little", signed=True) for t in ids)).hexdigest()


def manifest_sha256(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(f"{r['source']}:{r['index']}:{ids_sha256(r['ids'])}\n".encode())
    return h.hexdigest()


def write_gsm8k(arrow: str, checkpoint: str, out: Path = GSM8K_FILE) -> None:
    """Regenerate the GSM8K file from the dataset's test split (``openai/gsm8k`` main, an HF ``datasets`` arrow
    file) and the checkpoint's tokenizer."""
    import pyarrow as pa
    from transformers import AutoTokenizer

    with pa.memory_map(arrow) as f:
        table = pa.ipc.open_stream(f).read_all()
    tok = AutoTokenizer.from_pretrained(checkpoint)
    questions = table.column("question").to_pylist()[:GSM8K_COUNT]
    ids = [list(tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                        tokenize=True, return_dict=True)["input_ids"]) for q in questions]
    out.write_text(json.dumps({"source": "openai/gsm8k main test[0:64], question as one user turn, chat template "
                                         "with add_generation_prompt",
                               "tokenizer": "Qwen3.6-27B (Qwen3.5 vocabulary)", "prompts": ids},
                              separators=(",", ":")) + "\n")


if __name__ == "__main__":
    import sys

    write_gsm8k(sys.argv[1], sys.argv[2])
