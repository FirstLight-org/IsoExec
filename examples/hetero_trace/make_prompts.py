#!/usr/bin/env python3
"""Write the prompt file ``record.py`` reads: the first N GSM8K main/train rows at a pinned revision, as
token ids. CPU only.

The prompt text follows the parallelism-matrix harness's fixture (SkyRL's GSM8K recipe): the question plus
the instruction below as one user message, rendered with the model's own chat template
(``add_generation_prompt=True``, template defaults). The parquet is read from the HF cache at the pinned
dataset revision (``--download`` fetches it once). One JSON object per line: ``prompt_ids``, ``source``.
Any JSONL with ``prompt_ids`` works as a prompt file; the trainer host never needs it (the bundle carries
the ids).

    make_prompts.py --model CKPT --count 40 --out prompts-gsm8k-40.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DATASET = "openai/gsm8k"
DATASET_FILE = "main/train-00000-of-00001.parquet"
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
INSTRUCTION = 'Let\'s think step by step and output the final answer after "####".'


def build(model_path: str, count: int, download: bool = False) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    path = hf_hub_download(DATASET, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION, token=False,
                           local_files_only=not download)
    rows = pq.read_table(path).slice(0, count).to_pylist()
    if len(rows) != count:
        raise ValueError(f"{DATASET} has {len(rows)} rows, {count} requested")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    prompts = []
    for index, row in enumerate(rows):
        messages = [{"role": "user", "content": row["question"] + " " + INSTRUCTION}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = [int(i) for i in tokenizer(text, add_special_tokens=False)["input_ids"]]
        prompts.append({"prompt_ids": ids, "source": f"{DATASET}@{DATASET_REVISION} main/train[{index}]"})
    return prompts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="checkpoint directory (its tokenizer and chat template)")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="fetch the pinned parquet if not cached")
    args = parser.parse_args(argv)
    if args.out.exists():
        sys.exit(f"{args.out} exists; a prompt file is written once")
    prompts = build(args.model, args.count, args.download)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(p) + "\n" for p in prompts))
    lengths = [len(p["prompt_ids"]) for p in prompts]
    print(json.dumps({"prompts": len(prompts), "prompt_tokens": sum(lengths), "min": min(lengths), "max": max(lengths)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
