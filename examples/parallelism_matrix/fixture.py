#!/usr/bin/env python3
"""Freeze the single prompt every case uses: GSM8K main/train row 0 at a pinned revision.

The prompt follows SkyRL's GSM8K recipe (examples/train/gsm8k/gsm8k_dataset.py): the question
plus the instruction below, as one user message, rendered with the model's own chat template at
the pinned model revision with ``add_generation_prompt=True``. The output records the text, token
IDs, their SHA256 and every revision, so a case can refuse a prompt that differs from the frozen one.

Run once on DeltaAI (needs ``datasets``/``huggingface_hub`` and ``transformers``)::

    fixture.py --out /projects/.../fixture.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases

INSTRUCTION = 'Let\'s think step by step and output the final answer after "####".'


def ids_sha256(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def build(cache_dir: str | None = None) -> dict:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    rows = load_dataset(cases.DATASET, cases.DATASET_CONFIG, split=cases.DATASET_SPLIT,
                        revision=cases.DATASET_REVISION, cache_dir=cache_dir)
    row = rows[cases.DATASET_ROW]
    messages = [{"role": "user", "content": row["question"] + " " + INSTRUCTION}]
    tokenizer = AutoTokenizer.from_pretrained(cases.MODEL, revision=cases.MODEL_REVISION, cache_dir=cache_dir)
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = [int(i) for i in tokenizer(text, add_special_tokens=False)["input_ids"]]
    template_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    # Newer transformers return a BatchEncoding here; older ones return the ID list.
    if not isinstance(template_ids, list):
        template_ids = template_ids["input_ids"]
    if list(map(int, template_ids)) != prompt_ids:
        raise ValueError("chat template tokenization differs from text tokenization; freeze one explicitly")
    if len(prompt_ids) >= cases.MAX_MODEL_LEN:
        raise ValueError(f"prompt has {len(prompt_ids)} tokens; max_model_len is {cases.MAX_MODEL_LEN}")
    return {
        "model": cases.MODEL, "model_revision": cases.MODEL_REVISION,
        "dataset": cases.DATASET, "dataset_config": cases.DATASET_CONFIG, "dataset_split": cases.DATASET_SPLIT,
        "dataset_row": cases.DATASET_ROW, "dataset_revision": cases.DATASET_REVISION,
        "question": row["question"], "answer": row["answer"], "instruction": INSTRUCTION,
        "messages": messages, "prompt_text": text, "prompt_ids": prompt_ids,
        "prompt_ids_sha256": ids_sha256(prompt_ids), "prompt_len": len(prompt_ids),
        "eos_token_id": tokenizer.eos_token_id, "tokenizer_len": len(tokenizer),
        "model_vocab": cases.MODEL_VOCAB,
        "max_model_len": cases.MAX_MODEL_LEN, "max_new_tokens": cases.MAX_MODEL_LEN - len(prompt_ids),
        "stop_at_eos": cases.STOP_AT_EOS,
    }


def load(path: Path) -> dict:
    """Read a frozen fixture and check its self-consistency and fixed policy."""
    fixture = json.loads(Path(path).read_text())
    ids = fixture.get("prompt_ids")
    if (not isinstance(ids, list) or not ids
            or any(type(i) is not int or not 0 <= i < cases.MODEL_VOCAB for i in ids)):
        raise ValueError(f"{path}: prompt_ids must be nonempty valid token IDs")
    if len(ids) >= cases.MAX_MODEL_LEN:
        raise ValueError(f"{path}: prompt has no room for output tokens")
    if ids_sha256(ids) != fixture.get("prompt_ids_sha256"):
        raise ValueError(f"{path}: prompt_ids do not match their SHA256")
    fixed = {
        "model": cases.MODEL, "model_revision": cases.MODEL_REVISION,
        "dataset": cases.DATASET, "dataset_config": cases.DATASET_CONFIG,
        "dataset_split": cases.DATASET_SPLIT, "dataset_row": cases.DATASET_ROW,
        "dataset_revision": cases.DATASET_REVISION, "instruction": INSTRUCTION,
        "max_model_len": cases.MAX_MODEL_LEN, "model_vocab": cases.MODEL_VOCAB,
        "stop_at_eos": cases.STOP_AT_EOS,
        "prompt_len": len(ids), "max_new_tokens": cases.MAX_MODEL_LEN - len(ids),
    }
    for key, want in fixed.items():
        got = fixture.get(key)
        if type(got) is not type(want) or got != want:
            raise ValueError(f"{path}: {key}={got!r}, expected {want!r}")
    return fixture


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir")
    args = parser.parse_args(argv)
    if args.out.exists():
        sys.exit(f"{args.out} exists; the fixture is frozen once")
    fixture = build(args.cache_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fixture, indent=2, ensure_ascii=False))
    print(json.dumps({k: fixture[k] for k in ("prompt_len", "prompt_ids_sha256", "max_new_tokens")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
