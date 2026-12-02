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

* the placed component names its EP-replicated parameters and their group (:func:`register`);
* the trainer runtime, once its DDP has given them ``main_grad``, marks them deferred (:func:`defer`) and calls
  :func:`sum_main_grads` from its finalizer; a component's backward asks :func:`deferred` per parameter and, when
  it is, hands autograd the rank's own partial instead of summing it.

A parameter that is not deferred keeps the per-microbatch sum (no DDP, a runtime without the finalizer, or
``ISOEXEC_EP_GRAD_SUM_PER_STEP=0``).
"""
from __future__ import annotations

import os

import torch

GROUP_ATTR = "_isoexec_ep_sum_group"
DEFERRED_ATTR = "_isoexec_ep_sum_deferred"
ENV = "ISOEXEC_EP_GRAD_SUM_PER_STEP"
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


def defer(modules) -> list:
    """Mark every registered parameter of ``modules`` that has an FP32 ``main_grad`` as deferred; return the sum
    sites ``[(group, [parameters])]`` in model order (consecutive parameters of one group, at most
    ``BATCH_ELEMENTS`` elements a site). Empty when disabled."""
    if not enabled():
        return []
    sites: list = []
    seen: set = set()
    for module in modules:
        for p in module.parameters():
            group = getattr(p, GROUP_ATTR, None)
            if group is None or id(p) in seen or not p.requires_grad:
                continue
            mg = getattr(p, "main_grad", None)
            if mg is None or mg.dtype != torch.float32 or mg.shape != p.shape:
                continue
            seen.add(id(p))
            setattr(p, DEFERRED_ATTR, True)
            if (sites and sites[-1][0] is group
                    and sum(q.numel() for q in sites[-1][1]) + p.numel() <= BATCH_ELEMENTS):
                sites[-1][1].append(p)
            else:
                sites.append((group, [p]))
    return sites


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


__all__ = ["BATCH_ELEMENTS", "DEFERRED_ATTR", "ENV", "GROUP_ATTR", "defer", "deferred", "enabled", "finalizer",
           "register", "sum_main_grads"]
