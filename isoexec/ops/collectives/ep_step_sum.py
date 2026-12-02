"""One ordered expert-parallel sum per optimizer step for EP-replicated trainer parameters.

A parameter that every rank of an EP group holds whole and differentiates on its own tokens (GLM's router and
shared expert) needs the sum of the ranks' gradients. Summing it inside every microbatch's backward moves the whole
parameter over the EP group once per microbatch. Instead, each rank accumulates its own partial into the parameter's
FP32 ``main_grad`` over the step's microbatches (Megatron's DDP contract), and the trainer's gradient finalizer
(``finalize_model_grads``, after the last microbatch, on every rank including ranks without a batch) runs ONE ordered
sum of those ``main_grad`` buffers over the group (``ordered_sum``: rank-ascending FP32 additions at the column owners,
then an all-gather of the completed columns). Every replica then holds the same bits; nothing is atomic, and the
transport carries the FP32 partials as they are.

Roles:

* the placed component names its EP-replicated parameters and their group (:func:`register`; GLM marks them through
  ``ep_marks.mark_replicated`` with this module's group attribute, so the trainer build checks it survived);
* the trainer runtime, once its DDP has given them ``main_grad``, marks them deferred (:func:`defer`) and calls
  :func:`sum_main_grads` from its finalizer; a component's backward asks :func:`deferred` per parameter and, when
  it is, hands autograd the rank's own partial instead of summing it.

Only a component whose backward asks :func:`deferred` may :func:`register` its parameters: a backward that sums them
itself would be summed twice. The trainer runtime resolves ONE mode for all registered parameters (:func:`plan`):

* ``per_step``: every registered parameter has an FP32 ``main_grad`` and DDP does not reduce during backward;
* ``per_microbatch``: otherwise (no FP32 ``main_grad``: ``grad_reduce_in_fp32=False``; ``overlap_grad_reduce``; or
  the debug knob ``ISOEXEC_EP_GRAD_SUM_PER_STEP=0``) -- nothing is deferred and each backward sums;
* ``none``: nothing is registered (EP 1, no MoE layer, a binding that sums in its own backward).

The runtime logs the mode and why (:func:`report`: ``[ISOEXEC-EP-SUM]``, and a per-rank JSON receipt under
``$ISOEXEC_RUN_RECEIPTS``), and refuses to build when ``$ISOEXEC_EP_GRAD_SUM_REQUIRE`` names another mode
(:func:`require`; the BF16 4x8 launcher requires ``per_step``).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

GROUP_ATTR = "_isoexec_ep_sum_group"
DEFERRED_ATTR = "_isoexec_ep_sum_deferred"
ENV = "ISOEXEC_EP_GRAD_SUM_PER_STEP"
REQUIRE_ENV = "ISOEXEC_EP_GRAD_SUM_REQUIRE"
RECEIPTS_ENV = "ISOEXEC_RUN_RECEIPTS"
PER_STEP, PER_MICROBATCH, NONE = "per_step", "per_microbatch", "none"
MODES = (PER_STEP, PER_MICROBATCH, NONE)
#: elements per ordered sum (FP32): one MoE layer's router and shared expert is ~26M at GLM-5.3 scale
BATCH_ELEMENTS = 1 << 26


def enabled() -> bool:
    return os.environ.get(ENV, "1") != "0"


def register(parameters, group) -> None:
    """The EP group over which these parameters' gradients are summed (``None``: no group, nothing deferred)."""
    if group is None:
        return
    for p in parameters:
        setattr(p, GROUP_ATTR, group)


def deferred(p) -> bool:
    """Whether ``p``'s EP sum runs once per step at the finalizer (its backward hands autograd the local partial)."""
    return bool(getattr(p, DEFERRED_ATTR, False))


@dataclass(frozen=True)
class Plan:
    """The gradient-sum mode of a trainer's EP-replicated parameters, why, and (``per_step``) its sum sites."""
    mode: str
    reason: str
    sites: list = field(default_factory=list)
    parameters: int = 0
    elements: int = 0

    def record(self) -> dict:
        return {"ep_grad_sum": self.mode, "reason": self.reason, "parameters": self.parameters,
                "elements": self.elements, "sums_per_step": len(self.sites),
                ENV: os.environ.get(ENV), REQUIRE_ENV: os.environ.get(REQUIRE_ENV)}


def _fp32_main_grad(p) -> bool:
    mg = getattr(p, "main_grad", None)
    return mg is not None and mg.dtype == torch.float32 and mg.shape == p.shape


def plan(modules, *, overlap_grad_reduce: bool = False) -> Plan:
    """Resolve the mode for every registered trainable parameter of ``modules`` (all or nothing) and, for
    ``per_step``, mark them deferred and return the sum sites ``[(group, [parameters])]`` in model order
    (consecutive parameters of one group, at most ``BATCH_ELEMENTS`` elements a site)."""
    registered: list = []
    seen: set = set()
    for module in modules:
        for p in module.parameters():
            if getattr(p, GROUP_ATTR, None) is None or id(p) in seen or not p.requires_grad:
                continue
            seen.add(id(p))
            registered.append(p)
    count, elements = len(registered), sum(p.numel() for p in registered)
    if not registered:
        return Plan(NONE, "no EP-replicated parameter registered (EP 1, no MoE layer, or a binding that sums "
                          "in its own backward)")
    if not enabled():
        return Plan(PER_MICROBATCH, f"{ENV}=0 (debug knob)", [], count, elements)
    if overlap_grad_reduce:
        return Plan(PER_MICROBATCH, "overlap_grad_reduce=True (DDP reduces buckets during backward)", [], count,
                    elements)
    lacking = [p for p in registered if not _fp32_main_grad(p)]
    if lacking:
        return Plan(PER_MICROBATCH, f"{len(lacking)} of {count} registered parameters have no FP32 main_grad "
                                    "(grad_reduce_in_fp32=False, or no DDP)", [], count, elements)
    sites: list = []
    for p in registered:
        setattr(p, DEFERRED_ATTR, True)
        group = getattr(p, GROUP_ATTR)
        if (sites and sites[-1][0] is group
                and sum(q.numel() for q in sites[-1][1]) + p.numel() <= BATCH_ELEMENTS):
            sites[-1][1].append(p)
        else:
            sites.append((group, [p]))
    return Plan(PER_STEP, "FP32 main_grad, no overlapped DP reduction: one ordered EP sum per optimizer step",
                sites, count, elements)


def defer(modules) -> list:
    """``plan(modules).sites``: the sum sites when every registered parameter can be deferred, else ``[]``."""
    return plan(modules).sites


def _rank():
    import torch.distributed as dist

    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def report(resolved: Plan, *, log=print) -> dict:
    """Log the resolved mode (global rank 0) and write this rank's receipt under ``$ISOEXEC_RUN_RECEIPTS``."""
    rank = _rank()
    record = dict(resolved.record(), rank=rank)
    if rank == 0:
        log(f"[ISOEXEC-EP-SUM] mode={resolved.mode} ({resolved.reason}); {resolved.parameters} EP-replicated "
            f"parameters, {resolved.elements} elements, {len(resolved.sites)} ordered sums per step; "
            f"{ENV}={record[ENV]} {REQUIRE_ENV}={record[REQUIRE_ENV]}")
    root = os.environ.get(RECEIPTS_ENV)
    if root:
        path = Path(root)
        path.mkdir(parents=True, exist_ok=True)
        (path / f"trainer-ep-grad-sum-rank{rank:05d}.json").write_text(json.dumps(record, sort_keys=True) + "\n")
    return record


def require(resolved: Plan) -> None:
    """Refuse a mode other than ``$ISOEXEC_EP_GRAD_SUM_REQUIRE`` (unset: any mode)."""
    want = os.environ.get(REQUIRE_ENV)
    if not want:
        return
    if want not in MODES:
        raise ValueError(f"{REQUIRE_ENV}={want!r}: expected one of {MODES}")
    if resolved.mode != want:
        raise RuntimeError(f"ISOEXEC_EP_GRAD_SUM_REFUSED: the trainer's EP gradient sum resolved to "
                           f"{resolved.mode} ({resolved.reason}), but {REQUIRE_ENV}={want}")


@torch.no_grad()
def sum_main_grads(sites) -> int:
    """Replace each deferred parameter's ``main_grad`` by the ordered sum of all its group's ranks' ``main_grad``.
    Every rank of every group must call it, in the same order (sites come from the same model). Returns the
    elements summed."""
    import torch.distributed as dist

    from .ordered_sum import ordered_sum

    total = 0
    for group, params in sites:
        world = dist.get_world_size(group)
        if world == 1:
            continue
        flat = torch.cat([p.main_grad.reshape(-1) for p in params])
        summed = ordered_sum(flat, group, chunk_elements=max(1, -(-flat.numel() // world)))
        offset = 0
        for p in params:
            n = p.numel()
            p.main_grad.copy_(summed[offset:offset + n].view_as(p.main_grad))
            offset += n
        total += flat.numel()
    return total


def finalizer(finalize, sites):
    """``finalize`` (Megatron's ``finalize_model_grads``) preceded by the per-step EP sums of ``sites``: the sums
    complete the replicated gradients before the data-parallel reduction and the token-count scaling see them, the
    point where the per-microbatch sums used to leave them."""
    if not sites:
        return finalize

    def finalize_with_ep_sums(model, num_tokens=None, *args, **kwargs):
        sum_main_grads(sites)
        return finalize(model, num_tokens, *args, **kwargs)

    finalize_with_ep_sums.ep_sum_sites = sites
    return finalize_with_ep_sums


__all__ = ["BATCH_ELEMENTS", "DEFERRED_ATTR", "ENV", "GROUP_ATTR", "MODES", "NONE", "PER_MICROBATCH", "PER_STEP",
           "Plan", "RECEIPTS_ENV", "REQUIRE_ENV", "defer", "deferred", "enabled", "finalizer", "plan", "register",
           "report", "require", "sum_main_grads"]
