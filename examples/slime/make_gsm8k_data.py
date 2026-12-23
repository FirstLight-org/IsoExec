"""Write GSM8K as the parquet files the slime example reads.

Usage: python make_gsm8k_data.py SOURCE_DIR TARGET_DIR

SOURCE_DIR holds ``train.parquet`` and ``test.parquet`` with GSM8K's raw ``question`` and ``answer``
columns (the ``main`` config of ``openai/gsm8k``). TARGET_DIR must not exist; it receives ``train.parquet``
and ``test.parquet`` with the columns ``messages`` (one user message: the question and the instruction)
and ``label`` (the text after ``#### `` with commas removed), for slime's
``--input-key messages --label-key label``.
"""

import os
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq

INSTRUCTION = 'Let\'s think step by step and output the final answer after "####".'


def ground_truth(answer: str) -> str:
    match = re.search(r"#### (\-?[0-9\.\,]+)", answer)
    if match is None:
        raise ValueError(f"no '#### <number>' in answer: {answer[-80:]!r}")
    return match.group(1).replace(",", "")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    source, target = sys.argv[1], sys.argv[2]
    os.makedirs(target, exist_ok=False)
    for split in ("train", "test"):
        table = pq.read_table(f"{source}/{split}.parquet", columns=["question", "answer"])
        messages = [[{"role": "user", "content": f"{question} {INSTRUCTION}"}]
                    for question in table.column("question").to_pylist()]
        labels = [ground_truth(answer) for answer in table.column("answer").to_pylist()]
        pq.write_table(pa.table({"messages": messages, "label": labels}), f"{target}/{split}.parquet")
        print(f"{split}: {len(labels)} rows -> {target}/{split}.parquet")


if __name__ == "__main__":
    main()
