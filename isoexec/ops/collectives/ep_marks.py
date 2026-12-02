"""Marks of EP-replicated trainer parameters, recorded so the trainer build can check that they survived.

A router or shared expert that every rank of an EP group holds whole has its gradient summed over that group by the
component itself (in its backward, or once per step: ``ep_step_sum``). Megatron must then reduce it as an expert
tensor (``allreduce = False``: over the expert data-parallel group, the replicas of the EP group), not over the
data-parallel group again, and the weight stream sends it whole (``ep_replicated``). Placement sets these marks on the
meta Parameters, before the trainer allocates them; :func:`missing_marks` lets the build check the Parameters it
trains still carry them (``runtimes/megatron/_binding.verify_ep_marks``).
"""
from __future__ import annotations

import torch

MARKS_ATTR = "_isoexec_ep_marks"
_UNSET = object()


def mark_replicated(owner: torch.nn.Module, named, extra: dict | None = None) -> None:
    """Mark ``named`` (``(name, Parameter)`` of ``owner``, names relative to it) EP-replicated: ``allreduce = False``,
    ``ep_replicated = True`` and the ``extra`` attributes. ``owner`` records the marks (:func:`missing_marks`)."""
    marks = {"allreduce": False, "ep_replicated": True, **(extra or {})}
    names = []
    for name, p in named:
        for attr, value in marks.items():
            setattr(p, attr, value)
        names.append(name)
    setattr(owner, MARKS_ATTR, (tuple(names), marks))


def missing_marks(owner: torch.nn.Module):
    """``None`` when ``owner`` marked nothing; otherwise the ``name.attr`` marks its current Parameters lack (``[]``:
    every mark is there, the same object)."""
    recorded = getattr(owner, MARKS_ATTR, None)
    if recorded is None:
        return None
    names, marks = recorded
    parameters = dict(owner.named_parameters())
    lost = []
    for name in names:
        p = parameters.get(name)
        if p is None:
            lost.append(f"{name} (no longer a Parameter of the owner)")
            continue
        lost += [f"{name}.{attr}" for attr, value in marks.items() if getattr(p, attr, _UNSET) is not value]
    return lost
