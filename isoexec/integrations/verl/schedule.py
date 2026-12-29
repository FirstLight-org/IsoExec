"""Which attention schedule the computing parties of a verl run bound, compared before a token is generated.

Two kinds of process compute the bits that must agree: the Megatron training workers (the trainer forward that
rescoring and the update run) and the vLLM engine workers (the rollout). Each binds its attention schedule at
import from its own environment (``ops/attention/target_batch.py``). The task runner, which hosts verl's
trainer class and reads the receipts, computes no attention and is not a party.

A training worker writes the record it bound when its model is built (``engine.IsoExecMegatronEngine.initialize``);
an engine worker puts its record in every weight acknowledgement (``worker_extension``). At every weight sync
:func:`require_same_schedules` compares all of them and refuses a difference or a party that recorded nothing.
This module imports nothing of verl.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from typing import Any

from isoexec.checks import Refusal


def trainer_schedule(rank: int) -> dict[str, Any]:
    """Report the schedule bound by this worker, not the task runner."""
    from isoexec.ops.attention.target_batch import schedule_record

    return {"rank": int(rank), "pid": os.getpid(), "attention_schedule": schedule_record()}


def require_same_schedules(records: list[dict[str, Any]], acks: Iterable[Mapping[str, Any]],
                           trainer_ranks: int) -> dict[str, Any]:
    """Refuse unless every one of the ``trainer_ranks`` training workers recorded an attention schedule and all of
    them and every engine worker of ``acks`` bound the same one. Returns the schedule they share."""
    from isoexec.ops.attention.target_batch import require_same_schedule

    records = sorted(records, key=lambda record: (record["rank"], record["pid"]))
    ranks = sorted({record["rank"] for record in records})
    if ranks != list(range(trainer_ranks)):
        raise Refusal(f"attention_schedule.missing: {trainer_ranks} training workers compute the trainer forward, "
                      f"but ranks {ranks} recorded the attention schedule they bound")
    first = records[0]
    shared, here = first["attention_schedule"], f"training worker rank {first['rank']}"
    for record in records[1:]:
        require_same_schedule(shared, record.get("attention_schedule"), here=here,
                              who=f"training worker rank {record['rank']} (pid {record['pid']})")
    for ack in acks:
        require_same_schedule(shared, ack.get("attention_schedule"), here=here,
                              who=f"engine worker replica {ack['replica_rank']} dp {ack['dp_rank']} rank {ack['rank']}")
    return shared


__all__ = ["trainer_schedule", "require_same_schedules"]
