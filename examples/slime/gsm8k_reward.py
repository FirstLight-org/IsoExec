"""Strict GSM8K reward for slime: ``--custom-rm-path gsm8k_reward.gsm8k_reward``.

The answer is the last ``#### <number>`` in the final 300 characters of the response, with commas and
``$`` removed; the reward is 1.0 when it equals the label string and 0.0 otherwise. Labels come from
``make_gsm8k_data.py``. This directory must be on ``PYTHONPATH`` of the rollout processes.
"""

import re

_SOLUTION_CLIP_CHARS = 300


def extract_solution(response: str) -> str | None:
    matches = re.findall(r"#### (\-?[0-9\.\,]+)", response[-_SOLUTION_CLIP_CHARS:])
    return matches[-1].replace(",", "").replace("$", "") if matches else None


def compute_score(response: str, label: str) -> float:
    return 1.0 if extract_solution(response) == label else 0.0


async def gsm8k_reward(args, sample, **kwargs) -> float:
    return compute_score(sample.response, sample.label)
