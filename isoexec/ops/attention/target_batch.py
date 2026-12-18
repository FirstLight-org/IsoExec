"""The deployment's optional target batch, and the record two parties compare before they start.

The target batch is the decode batch (sequences per engine replica) the numerical schedule is tuned for. It is
optional. Absent (the default), the schedule policy takes ``p = workers(sms) = 1``: one segment per shard of the
declared longest context, the schedule for throughput. Declared, the policy cuts a row into as many segments as
the device has workers free at that batch. Every batch size, including 1, runs under either and gives the same
bits as any other batch size under the same declaration; the declaration only says which batch is fast. Two
different declarations are two different numerical programs.

One place states it: ``ISOEXEC_TARGET_BATCH`` in the environment of the launch (declared in ``core/flags.py``,
FUNCTION). ``runtimes/environment.resolved_environment`` carries it with the other flags: SkyRL puts that
environment into the job's Ray runtime environment (trainer and engine actors alike), and verl's
``isoexec.enable`` expansion forwards the driver's value to every Ray worker the same way
(``integrations/verl/config.py``). The operators read it through :func:`declared` when their schedule is bound
(import), never on a call.

:func:`schedule_record` is what a process bound; :func:`require_same_schedule` compares two of them and refuses by
name. In the verl integration every training worker records what it bound when its model is built and every
engine worker reports it in its weight acknowledgement; each weight sync compares them all, the first one before
a token is generated (``integrations/verl/schedule.py``).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from isoexec.checks import Refusal

#: The environment key of the declaration. Empty or unset: no target batch.
FLAG = "ISOEXEC_TARGET_BATCH"

#: SMs of the device generation the SM100 attention operators compile for (B200). Hardware: the workers a declared
#: target batch is divided into (``gqa_sm100.ops.DEVICE_SMS`` and ``mla_sm100.fwd.DEVICE_SMS`` are this value).
DEVICE_SMS = 148

#: SMs of the device generation the SM90 attention operators compile for (H100 SXM5): 132, NVIDIA's H100 datasheet
#: and ``torch.cuda.get_device_properties(i).multi_processor_count`` on an H100. The workers a declared
#: target batch is divided into for ``gqa_sm90`` (``gqa_sm90/schedule.py``).
DEVICE_SMS_SM90 = 132


def parse(text: str | None) -> int | None:
    """``None`` for an absent declaration (unset or empty), else the positive batch it states in ASCII decimal
    digits (no sign, no underscore, no other digit set)."""
    if text is None or not text.strip():
        return None
    digits = text.strip()
    if not (digits.isascii() and digits.isdigit()):
        raise ValueError(f"{FLAG} must be a positive integer or empty (no target batch), got {text!r}")
    batch = int(digits)
    if batch < 1:
        raise ValueError(f"{FLAG} must be a positive integer or empty (no target batch), got {text!r}")
    return batch


def declared() -> int | None:
    """The target batch this process was launched with; ``None`` when the deployment declares none."""
    return parse(os.environ.get(FLAG))


def _row_parallel_record() -> dict[str, Any]:
    from isoexec.ops.collectives.pik_tp_invariant import _num_leaves
    from isoexec.ops.collectives.tp_tree import recipe_record

    return recipe_record(_num_leaves())


def _gqa_sm90_record() -> dict[str, Any]:
    from isoexec.ops.attention.gqa_sm90 import schedule

    return schedule.record()


def schedule_record() -> dict[str, Any]:
    """The attention schedules this process bound, as plain data: the policy version, the target batch and, per
    SM100 operator, its declarations and the segment span every call hands the kernel."""
    from isoexec.ops import schedule_policy
    from isoexec.ops.attention.gqa_sm100 import ops as gqa
    from isoexec.ops.attention.gqa_sm100 import spec as gqa_spec
    from isoexec.ops.attention.mla_sm100 import fwd as mla
    from isoexec.ops.attention.mla_sm100 import spec as mla_spec
    from isoexec.ops.attention.mla_sm90 import fwd as mla90
    from isoexec.ops.attention.mla_sm90 import spec as mla90_spec
    from isoexec.ops.mm.mm_sm100 import segments as mm_segments

    return {
        # the dense GEMM reads the same declaration (ops/mm/mm_sm100/segments.py): its specifications, its digest
        # and the region widths this process's components bound
        "mm_sm100": mm_segments.schedule_record(),
        # the row-parallel K reduction: which recipe, under which declared d_max (ops/collectives/tp_tree.py)
        "row_parallel": _row_parallel_record(),
        "policy": schedule_policy.VERSION,
        "gqa_sm100": {
            "target_batch": gqa_spec.TARGET_BATCH,
            "longest_context": gqa_spec.LONGEST_CONTEXT,
            "model_kv_heads": gqa_spec.MODEL_KV_HEADS,
            "seg_tokens": {str(d): gqa.segment_span(d) for d in gqa_spec.HEAD_DIMS},
        },
        # SM90 GQA (FA3): the same declaration, H100's specifications (gqa_sm90/schedule.py)
        "gqa_sm90": _gqa_sm90_record(),
        "mla_sm100": {
            "target_batch": mla_spec.TARGET_BATCH,
            "longest_context": mla_spec.LONGEST_CONTEXT,
            "model_heads": mla_spec.MODEL_HEADS,
            "seg_tokens": mla.segment_span(),
        },
        # SM90 absorbed MLA: the span and the lanes every segment is cut into (mla_sm90/spec.py, fwd.bind_schedule)
        "mla_sm90": {
            "target_batch": mla90_spec.TARGET_BATCH,
            "longest_context": mla90_spec.LONGEST_CONTEXT,
            "model_heads": mla90_spec.MODEL_HEADS,
            "seg_tokens": mla90.segment_span(),
            "lanes": mla90.bound_lanes(),
            "lane_block": mla90_spec.LANE_BLOCK,
        },
    }


def require_same_schedule(mine: Mapping[str, Any], theirs: Mapping[str, Any] | None, *, who: str,
                          here: str = "here") -> None:
    """Refuse unless ``theirs`` (the record of ``who``) is the record ``mine`` (of ``here``); the message names the
    first field that differs. A party that reports no record is refused: it cannot be shown to run the same
    schedule."""
    if theirs is None:
        raise Refusal(f"attention_schedule.missing: {who} reported no attention schedule record; the trainer and "
                      f"the engine must run the same IsoExec version with the same {FLAG}")

    def differ(a: Any, b: Any, path: str) -> str | None:
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            for key in sorted(set(a) | set(b)):
                found = differ(a.get(key, "<absent>"), b.get(key, "<absent>"), f"{path}.{key}" if path else str(key))
                if found:
                    return found
            return None
        return None if type(a) is type(b) and a == b else f"{path}: {here} {a!r}, {who} {b!r}"

    found = differ(mine, theirs, "")
    if found:
        raise Refusal(
            f"attention_schedule.{found}. The two parties were launched with different schedule declarations "
            f"({FLAG} or the operator's spec.py); they would compute different bits, so they do not start. "
            f"Run the trainer and the engine with the same IsoExec version and the same {FLAG}."
        )


__all__ = ["DEVICE_SMS", "DEVICE_SMS_SM90", "FLAG", "declared", "parse", "require_same_schedule", "schedule_record"]
